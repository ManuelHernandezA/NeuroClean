from warnings import warn
from scipy.signal import iirfilter, filtfilt, welch
from tqdm import tqdm
import numpy as np
from meegkit.dss import dss_line
from sklearn.decomposition import FastICA
from sklearn.cluster import DBSCAN
from numpy.matlib import repmat
from scipy.optimize import curve_fit
from scipy.stats import skew
from math import floor
from datetime import datetime
import os
from contextlib import redirect_stdout

def steps_subset():
    substeps = [
            "Bandpass",
            "ZapFilter",
            "BadChannelRejection",
            "ClusterMARA",
        ]
    return substeps



class NeuroClean:

    def __init__(self, 
                    lowpass : float = 1., 
                    highpass : float = 500., 
                    linefreq : float = 60.,
                    verbose : bool = True,
                    random_state : int = None,
                    ica_max_iters : int = 500,
                    ica_tol : float = 0.0001,
                    sub_outputs : bool = False,
                    sub_outputs_path : str = None,
                    chunk_size : int = None,
                    block_size : int = 8192,
                    spike_window : int = 5
                    ) -> None:
        """
        NeuroClean class constructor.

        Parameters
        ----------
        lowpass : float
            Low-pass value in Hz for band-pass filter.
        highpass : float
            High-pass value in Hz for band-pass filter.
        linefreq : float
            Frequency for the line noise/power-line noise, passed onto ZapLine filter.
        verbose : bool
            Boolean flag to control verbosity of the pipeline.
        random_state : int
            Integer value associated to the FastICA algorithm.
        ica_max_iters : int
            Maximum iterations for FastICA algorithm.
        ica_tol : float
            Tolerance of the FastICA algorithm.
        sub_outputs : bool
            Flag to enable outputting intermediate signals after each step while preprocessing.
        sub_outputs_path : str
            String of path where the intermediate signals will be saved. Only used if sub_outputs is True.
        chunk_size : int
            Size in Mb of data chunking for memory optimization. May affect performance if not enough RAM is available when preprocessing the data.
        block_size : int
            Size of block for ZapLine filter
        spike_window : int
            Window size of spike removal in ms
        """
        
        self.data = None
        self.components = None
        self.steps_performed = None
        self.lp = lowpass
        self.hp = highpass
        self.verbose = verbose
        self.linefreq = linefreq
        self.random_state = random_state
        self.ica = None
        self.max_iter = ica_max_iters
        self.tol = ica_tol
        self.chunk_size = chunk_size*1024*1024
        self.__chunk_data = None
        self.block_size = block_size
        self.spike_window = spike_window

        if sub_outputs and sub_outputs_path is None:
            raise Exception("sub_outputs_path requires a path to a directory save the outputs.")
        
        if sub_outputs:
            if not os.path.isdir(sub_outputs_path):
               raise Exception("sub_outputs_path needs to be a directory.")
            if sub_outputs_path[-1] not in ["/", "\\"]:
                sub_outputs_path += "/"

        
        self.s_outs = sub_outputs
        self.s_path = sub_outputs_path

    
    def preprocess(self, 
                   data : np.ndarray, 
                   frequency : int | float, 
                   class_info : np.ndarray = None, 
                   substeps : list[str] = None, 
                   file_names : str= None,
                   copy : bool = False,
                   spike_info : np.ndarray = None
                   ) -> np.ndarray:
        """
        Preprocess given data with the NeuroClean pipeline. Requires associated sampling frequency of the data.

        Parameters
        ----------
        data : np.ndarray, shape=(n_channels, n_samples)
            Numpy array containing EEG/LFP signal, given in channels x time.
        frequency : int | float
            Sampling frequency associated with the data.
        class_info : np.ndarray
            (TODO) Class information of the epochs for epoching step.
        substeps : list[str], from ("Bandpass", "ZapFilter", "BadChannelRejection", "ClusterMARA")
            List of string containg all/some the following steps: "Bandpass", "ZapFilter", "BadChannelRejection", "ClusterMARA". Use steps_subset() to recover available steps.
        file_names : str
            Naming convention of the file outputs of intermediate steps as <file_names>_<sub_step>.npy. Defaults to %d-%m-%Y_<sub_step>.npy if left as None.
        copy : bool
            Boolean flag to control if the data is replaced or a copy is returned.
        spike_info : np.ndarray, shape=(spikes, spikes_pair)
            Information for spike removal, consists of pairs of time and channel where index 0 of axis 1 is time in s and index 1 of axis 1 is index of channel.
        Returns
        ----------

        data : np.ndarray
            If `copy` set to `True` returns a copy of the data stored, else returns a reference of the data that was replaced.
        """
        
        self.fs = frequency
        # Acquire and extract what substeps to be performed
        if substeps is None:
            substeps = steps_subset()
        else:
            for s in substeps:
                if s not in steps_subset():
                    raise Exception(str(s) + " is not a step in the subsets. Please use steps_subset() to recover posible steps.")

        # Naming convention for intermediate outputs, defaults to datetime based names.
        if file_names and not self.s_outs:
            warn("[WARNING] file_names specified with NeuroClean with sub_outputs on False. If you wish to save a file after each " \
            "step please initialize the NeuroClean object with (sub_outs=True,sub_path=<directory path>)")
        name_file = None
        if file_names:
            name_file = file_names
        else:
            name_file = datetime.now().strftime("%d-%m-%Y")
        
        # Data is replaced on the object to avoid memory problems
        if self.data is not None:
            warn("[WARNING] Calling preprocess with previously processed data replaces former data.")
        
        # Copy data if necessary
        if copy:
            self.data = data.copy()
        else:
            self.data = data

        if not (spike_info is None):
            counter = 0
            period = 1 / self.fs
            fwd_window = int((self.spike_window/1000) / period)
            base_x = np.arange(0, self.data.shape[1])
            for spike_t, spike_channel in spike_info:
                index_spike = int(np.round(spike_t / period))
                channel_dat = self.data[spike_channel]

                interp_x = np.concatenate([base_x[index_spike-fwd_window:index_spike], base_x[index_spike+fwd_window : index_spike+fwd_window+fwd_window]])
                interp_y = np.concatenate([channel_dat[index_spike-fwd_window:index_spike], channel_dat[index_spike+fwd_window : index_spike+fwd_window+fwd_window]])
                #print("x",interp_x.shape, ", y",interp_y.shape)
                if not(interp_x.shape[0] == 0 or interp_y.shape[0] == 0):

                    self.data[spike_channel, index_spike:index_spike+fwd_window] = np.interp(base_x[index_spike:index_spike+fwd_window], interp_x, interp_y)

        # Chunking if necessary.
        chunk_step = self.data.shape[1]
        if self.chunk_size:
            chunk_step = self.chunk_size//(self.data.shape[0]*self.data.itemsize)
            self.__chunk_data = self.data
            base_name_file = name_file

        self.steps_performed = substeps
        for ind in tqdm(range(0, self.data.shape[1], chunk_step), desc="NeuroClean processing"):
            if self.chunk_size:
                self.data = self.__chunk_data[:,ind:ind+chunk_step]
                if self.verbose:
                    print("Shape of the numpy chunk: ",
                        self.data.shape)
                    print("Memory size of numpy chunk in Mega bytes:",
                        self.data.size * self.data.itemsize // (1024*1024))
                name_file = base_name_file + "_chunk_" + str(ind)

            if "Bandpass" in substeps:
                self.__bandpass()
                if self.s_outs:
                    np.save(self.s_path + name_file + "_bandpass", self.data)
            if "ZapFilter" in substeps:
                self.__zapfilter()
                if self.s_outs:
                    np.save(self.s_path + name_file + "_zapfilter", self.data)

            if "BadChannelRejection" in substeps and self.chunk_size is None:
                self.__badchannelrej()
                if self.s_outs:
                    np.save(self.s_path + name_file + "_badchannelrej", self.data)
            
            if "ClusterMARA" in substeps and self.chunk_size is None:
                self.__ica()
                self.__clustermara()
                del self.data
                self.data = self.components.T
                if self.s_outs:
                    np.save(self.s_path + name_file + "_clustermara", self.data)
            
            if self.chunk_size:
                self.__chunk_data[:,ind:ind+chunk_step] = self.data

        if self.chunk_size:
            self.data = self.__chunk_data
            if "BadChannelRejection" in substeps:
                self.__badchannelrej()
                if self.s_outs:
                    np.save(self.s_path + base_name_file + "_full_badchannelrej", self.data)
            

        if self.chunk_size and "ClusterMARA" in substeps:
            print("Performing ICA...")
            self.__ica()
            self.__clustermara()
            del self.data
            self.data = self.components.T
            if self.s_outs:
                np.save(self.s_path + base_name_file + "_full_clustermara", self.data)


        return self.data

    def save_data(self,
                  path : str,
                  dump : bool= False
                  ) -> None:
        """
        Function that saves the current data inside the object to path. If dump is True, then the data is deleted from the object.

        Parameters
        ----------
        path : str
            String of path where the data will be saved.
        dump : bool
            Boolean flag, if True, then data will be deleted from the object after saving.
        """
        np.save(path, self.data)
        if dump:
            del self.data
            self.data = None


    def __bandpass(self):
        b,a = iirfilter(3, [self.lp/self.fs,self.hp/self.fs], btype='bandpass', ftype='butter')
        for i, d in enumerate(self.data):
            self.data[i] = filtfilt(b, a, d)

    def __zapfilter(self):
        self.data = np.transpose(self.data, (1, 0))
        self.data = self.data.reshape((self.data.shape[0], self.data.shape[1], 1))
        self.data = self.data.astype(np.float64)
        
        __block_size = self.block_size
        if self.data.shape[0] <= self.block_size:
            __block_size = None

        with open(os.devnull, "w") as f, redirect_stdout(f):
            self.data, _ = dss_line(self.data, fline=self.linefreq,sfreq=self.fs,blocksize=__block_size)

        self.data = self.data.reshape((self.data.shape[0], self.data.shape[1]))
        self.data = np.transpose(self.data, (1, 0))
        self.data = self.data.astype(np.int16)

    def __std_bad_channels(self):
        all_channels = np.arange(self.data.shape[0])
        remaining_channels = all_channels.copy()
        k = 0  # iteration counter
        sd_pk = np.inf  # std of all individual channel std's
        std_all = np.std(self.data, axis=1)
        while sd_pk > 5:
            sd_k = std_all[remaining_channels] # std of each channel
            m_k = np.median(sd_k)  # median of channel std's
            third_quartile = np.percentile(sd_k, 75)
            temp = np.std(sd_k)
            if sd_pk == temp:  # if no channels are removed (not in paper)
                break
            sd_pk = temp
            bad_channels_k = []
            for ch in remaining_channels:
                sd_jk = std_all[ch]
                if sd_jk < 10e-1:
                    bad_channels_k.append(ch)
                elif sd_jk > 100:
                    bad_channels_k.append(ch)
                elif abs(sd_jk - m_k) > third_quartile:
                    bad_channels_k.append(ch)
            remaining_channels = np.setdiff1d(remaining_channels, bad_channels_k)
            k+=1
        bad_channels = np.setdiff1d(all_channels, remaining_channels)
        #print("\trejecting channels:", bad_channels)
        return remaining_channels, bad_channels

    def __badchannelrej(self):
        remaining_channels, bad_channels = self.__std_bad_channels()
        if self.verbose:
            print(f"[BadChannelRejection] Rejected {len(bad_channels)} channels")
        self.data = self.data[remaining_channels]
    
    def __ica(self):
        self.data = np.transpose(self.data)
        n_channels = self.data.shape[1]

        # Create an instance of ICA
        self.ica = FastICA(n_components=n_channels, random_state=self.random_state, max_iter=self.max_iter, tol=self.tol)

        # Fit the ICA model to your data
        self.components = self.ica.fit_transform(self.data)

    def __mara(self, ica, eeg_d, freq):
        #print("MARA...")
        patterns = ica.mixing_
        patterns = patterns/repmat(np.std(patterns,axis=0), patterns.shape[0], 1)
        features = [[0 for _ in range(patterns.shape[0])] for _ in range(6)]

        #print("\tComputing features...")
        # =========================================================
        # Compute spatial range
        # =========================================================
        spatial_range = np.log(patterns.max(axis=0)-patterns.min(axis=0))

        features[0] = spatial_range

        # =========================================================
        # time and frequency features
        # =========================================================

        eeg_d = np.transpose(eeg_d)
        # downsample to 100-200Hz
        factor = max(floor(freq/100),1)
        eeg_data_ds = eeg_d[:,0:eeg_d.shape[1]:factor]
        freq_ds = round(freq/factor)

        icacomps = (np.dot(ica.components_,eeg_data_ds)).conj().T
        icacomps = icacomps/repmat(np.std(icacomps,axis=0), icacomps.shape[0], 1)
        icacomps = icacomps.conj().T


        def myfun(xdata, *x):
            return np.exp(x[0])/np.power(xdata, np.exp(x[1])) - x[2]

        for ic in range(icacomps.shape[0]): # icacomps.shape[0]
            #print(".",end="")
            # =========================================================
            # Proc spectrum for channel
            # =========================================================
            frq, pxx = welch(icacomps[ic],window=[1]*freq_ds,noverlap=None,fs=freq_ds)
            pxx = 10*np.log10(pxx * freq_ds/2)

            # =========================================================
            # Average log band power between 8 and 13Hz
            # =========================================================
            p = 0
            for i in range(8,14):
                p += pxx[np.where(frq == i)[0][0]]
            Hz8_13 = p / (13-8+1)

            # =========================================================
            # lambda and FitError: deviation of a component's spectrum from
            # a protoptypical 1/frequency curve 
            # =========================================================
            # first point
            p1 = [0,0]
            p1[0] = 2
            p1[1] = pxx[np.where(frq == p1[0])[0][0]]
            # second point
            p2 = {}
            p2[0] = 3
            p2[1] = pxx[np.where(frq == p2[0])[0][0]]
            # third point
            p3 = {}
            p3[1] = pxx[np.where(frq == 5)[0][0]:np.where(frq == 13)[0][0]].min()
            p3[0] = frq[np.where(pxx == p3[1])[0][0]]
            # fourth point
            p4 = {}
            p4[0] = p3[0] - 1
            p4[1] = pxx[np.where(frq == p4[0])[0][0]]
            # fifth point
            p5 = {}
            p5[1] = pxx[np.where(frq == 5)[0][0]:np.where(frq == 13)[0][0]].min()
            p5[0] = frq[np.where(pxx == p5[1])[0][0]]
            # sixth point
            p6 = {}
            p6[0] = p5[0] + 1
            p6[1] = pxx[np.where(frq == p6[0])[0][0]]

            pX = [p1[0], p2[0], p3[0], p4[0], p5[0], p6[0]]
            pY = [p1[1], p2[1], p3[1], p4[1], p5[1], p6[1]]
            xstart = [4, -2, 54]
            popt, pcov = curve_fit(myfun, pX, pY, p0=xstart, method='trf', maxfev=1000000)
            
            #FitError: mean squared error of the fit to the real spectrum in the band 2-40 Hz.
            ts_8to15 = frq[np.where(frq == 8)[0][0]:np.where(frq == 16)[0][0]]
            fs_8to15 = pxx[np.where(frq == 8)[0][0]:np.where(frq == 16)[0][0]]
            fiterror = np.log(np.power(np.linalg.norm(myfun(ts_8to15, *tuple(popt.tolist()))-fs_8to15),2))
            # lambda: parameter of the fit
            lambda_par = popt[1]

            # =========================================================
            # Averaged local skewness 15s
            # =========================================================
            interval = 15
            abs_local_skewness = []
            mean_abs_local_skewness_15 = 0

            for i in range(0,icacomps.shape[1]//freq_ds-interval+1,interval):
                fstart = i*freq_ds
                fstop = (i+interval)*freq_ds+1
                abs_local_skewness.append(np.abs(skew(icacomps[ic, fstart:fstop])))
            if not abs_local_skewness:
                print("bad")
            else:
                mean_abs_local_skewness_15 = np.log(np.mean(abs_local_skewness))

            features[1][ic] = mean_abs_local_skewness_15
            features[2][ic] = lambda_par
            features[3][ic] = Hz8_13 # type: ignore
            features[4][ic] = fiterror
        #print("\nCompleted")
        return np.array(features).T

    def __clustermara(self):
        clustering = DBSCAN(eps=2, min_samples=2)
        mara_features = self.__mara(self.ica, self.components, self.fs)
        fitted = clustering.fit(mara_features)
        rejected = np.where(fitted.labels_ == -1)[0]
        if self.verbose:
            print(f"[ICA] Rejected")
            print(len(rejected))
        self.components[:, rejected] = 0
        self.ica.inverse_transform(self.components, copy=False)