# Cleaned up version of process_A

import mne
import random
import re
import numpy as np
from fractions import Fraction
from mne_icalabel import label_components
from mne.preprocessing import ICA
from scipy.signal import savgol_filter, kaiserord, firwin, lfilter, upfirdn
from scipy.stats import zscore
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt


class PreprocessedData:
    """EEG preprocessing manager built around MNE Raw"""

    def __init__(self,
                 raw,
                 experiment=None,
                 subject=None,
                 session=None,
                 run=None,
                 event_id=None,
                 movement_id=None,
                 ch_names_eeg=None,
                 eeg_times=None,
                 mocap_data=None,
                 mocap_times=None,
                 ch_names_mocap=None,
                 fs_mocap=None):
        
        self.raw = raw
        self.experiment_id = experiment
        self.participant_id = subject
        self.session = session
        self.run = run
        self.event_id = event_id
        self.movement_id = movement_id
        self.ch_names_eeg = ch_names_eeg
        self.eeg_times = eeg_times
        self.mocap_data = mocap_data
        self.mocap_times = mocap_times
        self.ch_names_mocap = ch_names_mocap
        self.fs_mocap = fs_mocap
        self.pipeline_steps = []  # To log what processing steps have been applied
        self.interpolated_chans = []
        self.excluded_annots_short = []
        self.excluded_annots_times = []
        self.excluded_annots_moves = []
        self.number_of_excluded_trials = 0
        self.excluded_trials_moves = []
        self.trial_counts = []
        self.processing_details = {}

    def __getattr__(self, name):
        """Delegate unknown attributes/methods to MNE Raw"""
        # Makes the class act like an mne.io.Raw object

        return getattr(self.raw, name)
 
    def count_trials(self, step, n_input, n_retained, **details):
        """Record one stage. Reasons may overlap; n_excluded always counts once."""
        n_input, n_retained = int(n_input), int(n_retained)
        if not 0 <= n_retained <= n_input:
            raise ValueError(f"Invalid trial counts for {step}: {n_input}, {n_retained}")
        self.trial_counts.append({"step": step, "n_input": n_input, "n_retained": n_retained,
                                  "n_excluded": n_input - n_retained, "details": details})

    def interpolation_channels(self):
        """Union of saved interpolation passes; historical NaN repairs assumed absent."""
        if not isinstance(self.interpolated_chans, list):
            raise ValueError("Missing or invalid interpolation metadata")
        names = []
        for group in self.interpolated_chans:
            group = [group] if isinstance(group, str) else group
            if not isinstance(group, list) or any(not isinstance(ch, str) for ch in group):
                raise ValueError("Invalid interpolation channel list")
            names.extend(group)
        return sorted(set(names))

    def log_step(self, step):
        """To log the performed processing steps"""

        self.pipeline_steps.append(step)
        print(f"--- {step} done ---")

    def correct_chan_names_types(self, eog_inds, other_inds):
        """
        Corrects the channel types and names.
        Input:
            eog_idx (array): EOG channel indices
            other_idx (array): Other non-EEG channel indices
        """

        ch_names_old = self.raw.info.ch_names
        # Correct channel types
        eog_mapping = {self.raw.ch_names[i]: "eog" for i in eog_inds}
        other_mapping = {self.raw.ch_names[i]: "bio" for i in other_inds}
        self.raw.set_channel_types(eog_mapping)
        self.raw.set_channel_types(other_mapping)
        # Set channel names to EEG electrode names
        eeg_mapping = {ch_names_old[i]: name for i, name in enumerate(self.ch_names_eeg)}
        mne.rename_channels(self.raw.info, eeg_mapping)
        # Set EEG montage
        self.raw.set_montage("standard_1005")
        self.log_step("correct_chan_names_types")

    def crop_nan(self):
        """
        Removes the last columns of the data that contain NaN values.
        Raises an error if any other columns also contain NaN values.
        Output:
            nan_chs (array): Channel indices outside the trailing region containing NaN values
        """

        fs = self.raw.info["sfreq"]
        data = self.raw.get_data()
        invalid_columns = np.any(np.isnan(data), axis=0)
        valid_columns = ~invalid_columns
        # Define trailing region (last columns of the data to be cropped)
        first_good = np.where(valid_columns)[0][0]
        last_good = np.where(valid_columns)[0][-1]

        trailing_nan_mask = np.zeros_like(invalid_columns, dtype=bool)
        trailing_nan_mask[last_good + 1 :] = True
        non_trailing_nan_mask = (invalid_columns & ~trailing_nan_mask)  # NaN columns that are not in the trailing region
        nan_chs = np.array([], dtype=int)  # Channels containing NaNs outside the trailing region
        if np.any(non_trailing_nan_mask):
            nan_cols = np.where(non_trailing_nan_mask)[0]
            nan_chs = np.unique(np.where(np.isnan(data[:, nan_cols]))[0])
            ch_names = [self.raw.ch_names[i] for i in nan_chs]
            print("NaN values detected outside the trailing region!")
            print(f"Affected columns (timepoints): {nan_cols}")
            print(f"Affected channels: {ch_names}")

        self.raw.crop(tmin=first_good / fs, tmax=last_good / fs)
        self.log_step("crop_nan")

        return nan_chs

    def scale_data(self, scaling):
        """
        Scales the data by a scaling factor.
        Input:
            scaling (float/int): Factor by which to multiply the data
        """

        self.raw._data = self.raw._data * scaling
        self.log_step(f"scale_data_{scaling}")
 
    def filter_data(self, notch_freqs=None, bp_low=None, bp_high=None):
        """
        Filters the data using a Notch and Bandpass filter.
        Uses causal 4th order Butterworth filters.
        Input:
            notch_freqs (list of int): Notch filter frequencies
            bp_low (int): Lower bandpass frequency
            bp_high (int): Higher bandpass frequency
        """
        iir_params = dict(order=4, ftype="butter")

        if notch_freqs:
            for f in notch_freqs:
                self.raw.notch_filter(
                    f,
                    picks=["eeg", "eog"],
                    method="iir",
                    iir_params=iir_params,
                    phase="forward")
        if bp_low and bp_high:
            self.raw.filter(
                bp_low,
                bp_high,
                picks=["eeg", "eog"],
                method="iir",
                iir_params=iir_params,
                phase="forward")

        self.log_step("filter_data")

    def interpolate_bad_chans(self, fmin=0.5, fmax=90, k=3.5, plot_psd=False, plot_timeseries=True):
        """
        Identify bad channels based on their PSD.
        Interpolates manually chosen bad channels.
        Input:
            fmin (float/int): Minimum frequency of interest
            fmax (float/int): Maximum frequency of interest
            k (float/int): Threshold for z-score based rejection
        Output:
            bads_final (list): Channels marked as bad that are now interpolated
        """

        picks = mne.pick_types(self.raw.info, eeg=True)
        ch_names = [self.raw.ch_names[i] for i in picks]

        # Identify channels with NaN values
        data = self.raw.get_data()
        nan_ch_names = []
        if np.any(np.isnan(data)):
            nan_chans = np.unique(np.where(np.isnan(data))[0])
            nan_ch_names = [self.raw.ch_names[i] for i in nan_chans]
            print(f"\nInterpolating NaN channels: {nan_ch_names}")
            self.raw.info["bads"] = nan_ch_names
            self.raw.interpolate_bads(reset_bads=True, mode="accurate")

        psd = self.raw.compute_psd(picks=picks, fmin=fmin, fmax=fmax)
        psd_data = psd.get_data()
        psd_db = 10 * np.log10(psd_data)
        mean_psd_db = psd_db.mean(axis=1)

        if plot_psd:
            # Plot PSD
            freqs = psd.freqs  # frequency vector
            plt.figure(figsize=(12, 10))
            for ch, psd_ch in zip(ch_names, psd_db):
                plt.plot(freqs, psd_ch, alpha=0.4, label=ch)
            plt.xlabel("Frequency (Hz)")
            plt.ylabel("Power Spectral Density (dB)")
            plt.title("EEG Channel Power Spectral Density (log scale)")
            plt.legend(loc="upper right", fontsize="small", ncol=2)
            plt.tight_layout()
            plt.show()

        # Identify bad channels based on z-score
        z_scores_global = zscore(mean_psd_db)
        z_scores_per_freq = zscore(psd_db, axis=0)
        outliers_gobal = np.where(np.abs(z_scores_global) > k)[0]
        outliers_per_freq = np.where(np.any(np.abs(z_scores_per_freq) > k, axis=1))[0]
        outliers = np.unique(np.concatenate((outliers_gobal, outliers_per_freq)))
        outlier_names = [ch_names[c] for c in outliers]

        print("Z-score based outlier detection")
        print(f"\nMean PSD z-scores (|z| > {k}):")
        for idx, name in zip(outliers, outlier_names):
            print(f"{name}")
        if not outlier_names:
            print("No outliers detected")
            self.interpolated_chans.append(list(nan_ch_names))
            if nan_ch_names:
                self.log_step("interpolate_bad_chans")
            return list(nan_ch_names)
        print("\nIn the plot: Click on channels to mark/unmark them as bad.")
        print("Close the plot to confirm the selection.")

        raw_copy = self.raw.copy()
        if plot_timeseries:
            raw_copy.plot(
                scalings="auto",
                picks="eeg",
                n_channels=len(ch_names),
                duration=10,
                block=True)
            # Pause execution until plot window is closed

        bads_final = raw_copy.info["bads"]
        print(f"Final confirmed bad channels: {bads_final}")

        # Update the bad channels
        self.raw.info["bads"] = bads_final

        # Interpolate bad channels
        self.raw.interpolate_bads(reset_bads=True, mode="accurate")
        # Combine with NaN channels to store interpolated channels
        bads_final = list(set(nan_ch_names + bads_final))
        self.interpolated_chans.append(bads_final)

        if len(bads_final) != 0:
            self.log_step("interpolate_bad_chans")

        return bads_final
    
    @staticmethod
    def _design_antialias_fir(fs, fp=120.0, fst=128.0, ripple_db=0.1, attn_db=60.0):
        """
        Causal linear-phase FIR lowpass using Kaiser window.
        - fs: sample rate at which this filter will be applied
        - fp: passband edge (Hz)
        - fst: stopband start (Hz)
        - attn_db: stopband attenuation target (dB), e.g. 60
        """
        if fs/2 <= fst:
            raise ValueError(f"Need fs/2 > {fst} Hz. Got fs={fs} Hz (Nyquist={fs/2} Hz).")
            
        width_hz = fst - fp
        if width_hz <= 0:
            raise ValueError("StopbandFrequency must be > PassbandFrequency.")
        
        width = width_hz / (fs/2) # normalized transition width (0..1)
        numtaps, beta = kaiserord(attn_db, width) # Kaiser estimate
        
        # Make numtaps odd for Type-I linear-phase FIR (nice symmetric impulse response)
        if numtaps % 2 == 0:
            numtaps += 1
        
        # Put cutoff midway through transition band
        fc = 0.5 * (fp + fst)
        b = firwin(numtaps, fc, window=('kaiser', beta), fs=fs)
        
        # Normalize (unity gain)
        b /= np.sum(b)
        
        return b
    
    @staticmethod
    def _causal_resampling(x, Fs, fs_new=256.0, fp=120.0, fst=128.0, attn_db=60.0, frac_max_den=100000):
        """
        Convert x sampled at Fs to 256 Hz.
        - Always causal (uses lfilter / upfirdn, no filtfilt).
        - If Fs/256 is integer -> filter then downsample.
        - fs_new -> New sampling frequency
        - Else -> rational conversion using upfirdn to hit exactly 256 Hz.
        """
        # Check integer factor possibility
        M_float = Fs / fs_new
        M_round = int(round(M_float))
        
        if abs(M_float - M_round) < 1e-12:
            # Integer factor: filter @ Fs, then downsample
            b = PreprocessedData._design_antialias_fir(Fs, fp=fp, fst=fst, attn_db=attn_db)
            x_f = lfilter(b, 1.0, x) # causal
            y = x_f[::M_round]
            
            return y, 256.0
        
        else:
            # Non-integer: rational conversion Fs -> 256 exactly
            frac = Fraction(fs_new / Fs).limit_denominator(frac_max_den)
            L, M = frac.numerator, frac.denominator
            # For exactness, design the FIR at the upsampled rate Fs*L
            fs_up = Fs * L
            b = PreprocessedData._design_antialias_fir(fs_up, fp=fp, fst=fst, attn_db=attn_db)
            # Polyphase resampling (causal FIR)
            y = upfirdn(b, x, up=L, down=M)
            # compensate amplitude
            y *= L
            
            return y, Fs * L / M   # should be 256.0 (or extremely close)
    
    def resample_causal(self, fs_new):
        """
        Resamples the data to a specified sampling frequency using a causal anti-aliasing filter.
        Input:
            fs_new (int/float): New sampling frequency
        """
        fs_old = self.raw.info['sfreq']
        data_old = self.raw.get_data()
        info_old = self.raw.info
        annotations_old = self.raw.annotations
        meas_date = self.raw.info['meas_date']
        
        data_resampled = []
        for ch in range(data_old.shape[0]):
            y, fs_out = PreprocessedData._causal_resampling(data_old[ch], fs_old, fs_new=fs_new)
            data_resampled.append(y)
            if round(fs_out) != fs_new:
                raise Exception(f'New sampling frequency is not the expected one ({fs_out} != {fs_new}')
            
        data_resampled = np.vstack(data_resampled)
        
        # Rebuild info
        info_new = mne.create_info(ch_names = info_old['ch_names'],
                                   ch_types = info_old.get_channel_types(),
                                   sfreq = fs_new)
        info_new.set_montage(info_old.get_montage())
        # Recreate RawArray
        self.raw = mne.io.RawArray(data_resampled, info_new)
        self.raw.set_meas_date(meas_date)
        # Rebuild annotations
        if annotations_old is not None:
            self.raw.set_annotations(annotations_old)
        
        self.log_step(f"resample_{fs_new}")

    def _annot_descs_to_array(self):
        """
        Updates the annotaitons to only keep the relevant ones specified in event_id.
        Converts the annotation descriptions into an per-sample array.
        Output:
            annot_array (array): Annotation descriptions in a per-sample array
        """

        event_id = self.event_id
        fs = self.raw.info["sfreq"]
        n_samples = self.raw.n_times
        valid_annots = set(event_id.keys())
        self.raw.set_annotations(mne.Annotations(
                onset=[a["onset"] for a in self.raw.annotations if a["description"] in valid_annots],
                duration=[a["duration"] for a in self.raw.annotations if a["description"] in valid_annots],
                description=[a["description"]
                             for a in self.raw.annotations
                             if a["description"] in valid_annots]))

        annot_array = np.zeros(n_samples, dtype=int)
        for annot in self.raw.annotations:
            desc = annot["description"]
            onset_sample = int(round(annot["onset"] * fs))
            annot_array[onset_sample] = int(desc)

        return annot_array

    def _get_move_data(self, ch_idx, rest_range=None):
        """
        Get the data from the movement channel and calculate upper/lower limits.
        Input:
            ch_idx (int): Channel index of the movement channel
            rest_range (float): portion of the max magnitude for the rest class
        Output:
            move_data (array): data of the movement channel centered around 0
            upper_limit (array): upper limit for trial rejection
            lower_limit (array): lower limit for trial rejection
        """

        move_data = np.squeeze(self.raw.get_data(picks=[ch_idx]))
        move_data = move_data - np.mean(move_data)  # Center around 0
        upper_limit = None
        lower_limit = None
        if rest_range:
            offset = rest_range * (np.abs(np.min(move_data)) + np.abs(np.max(move_data)))
            upper_limit = move_data + offset
            lower_limit = move_data - offset

        return move_data, upper_limit, lower_limit

    def _plot_moves(self, ch_idx, move_name, annots_to_plot, rest_range):
        """
        Plots the movement channel together with corresponding annotations
        Input:
            ch_idx (int): Index of the movement channel to plot
            move_name (str): Name of the movement to plot
            annots_to_plot (list of str): movement annotations to plot as given in the self.move_id dict
            rest_range (float): portion of the max magnitude for the rest class
        """

        style_dict = {
            "elbow_flexion": ["orange", "-"],
            "elbow_extension": ["green", "-"],
            "wrist_supination": ["blue", "-"],
            "wrist_pronation": ["violet", "-"],
            "hand_closing": ["olivedrab", "-"],
            "hand_opening": ["brown", "-"],
            "active_rest": ["indigo", "-"],
            "elbow_flexion_onset": ["orange", "--"],
            "elbow_extension_onset": ["green", "--"],
            "wrist_supination_onset": ["blue", "--"],
            "wrist_pronation_onset": ["violet", "--"],
            "hand_closing_onset": ["olivedrab", "--"],
            "hand_opening_onset": ["brown", "--"],
            "active_rest_onset": 15420,
        }

        fs = self.raw.info["sfreq"]
        move_id = self.movement_id
        descs_array = self._annot_descs_to_array()
        time = self.times

        move_data, upper_limit, lower_limit = self._get_move_data(ch_idx, rest_range)
        mean_val = np.mean(move_data)
        min_val, max_val = np.min(move_data), np.max(move_data)

        plt.figure()
        plt.plot(time, move_data, color="black", label=f"channel: {move_name}")
        plt.fill_between(
            time,
            lower_limit,
            upper_limit,
            color="gray",
            alpha=0.3,
            label=f"±{rest_range * 100}% range")
        plt.axhline(mean_val, color="red", linestyle="--")
        plt.axhline(mean_val - (1 / 6) * np.abs(min_val), color="red", linestyle=":")
        plt.axhline(mean_val + (1 / 6) * np.abs(max_val), color="red", linestyle=":")
        plt.axhline(mean_val - (2 / 3) * np.abs(min_val), color="red", linestyle=":")
        plt.axhline(mean_val + (2 / 3) * np.abs(max_val), color="red", linestyle=":")
        x_text = -10  # small offset from left
        plt.text(x_text, mean_val, "mean", color="red", va="center", ha="left")
        plt.text(
            x_text,
            mean_val - (1 / 6) * abs(min_val),
            "1/6min",
            color="red",
            va="center",
            ha="left")
        plt.text(
            x_text,
            mean_val + (1 / 6) * abs(max_val),
            "1/6max",
            color="red",
            va="center",
            ha="left")
        plt.text(
            x_text,
            mean_val - (2 / 3) * abs(min_val),
            "2/3min",
            color="red",
            va="center",
            ha="left")
        plt.text(
            x_text,
            mean_val + (2 / 3) * abs(max_val),
            "2/3max",
            color="red",
            va="center",
            ha="left")
        for move in annots_to_plot:
            annot = np.where(descs_array == move_id[move])[0] / fs
            plt.vlines(
                annot,
                ymin=min_val,
                ymax=max_val,
                color=style_dict[move][0],
                linestyle=style_dict[move][1],
                label=move)
        plt.legend()

    def remove_bad_annots_A(self, elbow_chan, prosup_chan, index_chan, k, rest_range, plot_moves=False):
        """
        Removes bad annotations based on the movement data;
        Tailored to dataset A
        Input:
            elbow_chan (int): Channel index of the elbow movement channel
            prosup_chan (int): Channel index of the ProSupination movement channel
            index_chan (int): Channel index of the index_long movement channel
            k (float): Threshold defining the movement onset
            rest_range (float): Decision boundary for the rest class
            plot_moves (bool): Whether to plot the movement channels with annotations
        Output:
            excluded_annots_short (list of int): Indices of the excluded annotations
            excluded_times (array): Timestamps in s of the excluded annotations
            excluded_moves (list of str): Names of the excluded annotations
        """

        fs = self.raw.info["sfreq"]
        move_id = self.movement_id

        descs_array = self._annot_descs_to_array()
        descs_array_orig = np.copy(descs_array)

        elbow_data, upper_elbow, lower_elbow = self._get_move_data(elbow_chan, rest_range)
        prosup_data, upper_prosup, lower_prosup = self._get_move_data(prosup_chan, rest_range)
        index_data, upper_index, lower_index = self._get_move_data(index_chan, rest_range)

        # Plot the movements and annotations
        if plot_moves:
            self._plot_moves(
                elbow_chan,
                "elbow",
                ["elbow_flexion", "elbow_extension", "active_rest"],
                rest_range)
            self._plot_moves(
                prosup_chan,
                "ProSupination",
                ["wrist_pronation", "wrist_supination", "active_rest"],
                rest_range)
            self._plot_moves(
                index_chan,
                "index_far",
                ["hand_opening", "hand_closing", "active_rest"],
                rest_range)
            plt.pause(0.1)

        # Remove bad annotations from descs_array and output excluded annotations
        excluded_annots = []  # Indices to remove in the per-sample array
        excluded_annots_short = []  # Indices to remove in the raw.annotations
        annot_short_idx = 0
        roi_before = 1
        roi_after = 2.5
        for idx, desc in enumerate(descs_array_orig):
            if desc == 0:
                continue
            conds_defined = False
            roi_idx = np.arange(idx - roi_before*fs, 1 + idx + roi_after*fs, dtype=int)  # 3s after cue
            if desc == move_id["elbow_flexion"]:
                roi = elbow_data[roi_idx]
                cond1 = elbow_data[idx] < (2 / 3) * np.max(elbow_data)  # start position in range
                cond2 = np.max(roi) > elbow_data[idx]  # flexion executed
                cond3 = np.abs(np.max(roi) - elbow_data[idx]) > np.abs(k * np.max(elbow_data))  # surpasses threshold
                conds_defined = True
            elif desc == move_id["elbow_extension"]:
                roi = elbow_data[roi_idx]
                cond1 = elbow_data[idx] > (2 / 3) * np.min(elbow_data)  # start position in range
                cond2 = np.min(roi) < elbow_data[idx]  # extension executed
                cond3 = np.abs(np.min(roi) - elbow_data[idx]) > np.abs(k * np.min(elbow_data))  # surpasses threshold
                conds_defined = True
            elif desc == move_id["wrist_pronation"]:
                roi = prosup_data[roi_idx]
                cond1 = prosup_data[idx] < (2 / 3) * np.max(prosup_data)  # start position in range
                cond2 = np.max(roi) > prosup_data[idx]  # pronation executed
                cond3 = np.abs(np.max(roi) - prosup_data[idx]) > np.abs(k * np.max(prosup_data))  # surpasses threshold
                conds_defined = True
            elif desc == move_id["wrist_supination"]:
                roi = prosup_data[roi_idx]
                cond1 = prosup_data[idx] > (2 / 3) * np.min(prosup_data)  # start position in range
                cond2 = np.min(roi) < prosup_data[idx]  # pronation executed
                cond3 = np.abs(np.min(roi) - prosup_data[idx]) > np.abs(k * np.min(prosup_data))  # surpasses threshold
                conds_defined = True
            elif desc == move_id["hand_opening"]:
                roi = index_data[roi_idx]
                cond1 = index_data[idx] > (2 / 3) * np.min(index_data)  # start position in range
                cond2 = np.min(roi) < index_data[idx]  # opening executed
                cond3 = np.abs(np.min(roi) - index_data[idx]) > np.abs(k * np.min(index_data))  # surpasses threshold
                conds_defined = True
            elif desc == move_id["hand_closing"]:
                roi = index_data[roi_idx]
                cond1 = index_data[idx] < (2 / 3) * np.max(index_data)  # start position in range
                cond2 = np.max(roi) > index_data[idx]  # closing executed
                cond3 = np.abs(np.max(roi) - index_data[idx]) > np.abs(k * np.max(index_data))  # surpasses threshold
                conds_defined = True
            if desc == move_id["active_rest"]:
                roi_elbow = elbow_data[roi_idx]
                roi_prosup = prosup_data[roi_idx]
                roi_index = index_data[roi_idx]
                cond1 = (np.max(roi_elbow) < upper_elbow[idx] and np.min(roi_elbow) > lower_elbow[idx])
                cond2 = (np.max(roi_prosup) < upper_prosup[idx]and np.min(roi_prosup) > lower_prosup[idx])
                cond3 = (np.max(roi_index) < upper_index[idx] and np.min(roi_index) > lower_index[idx])
                conds_defined = True

            if conds_defined and not (cond1 and cond2 and cond3):  # if any condition fails
                descs_array[idx] = 0
                excluded_annots.append(idx)
                excluded_annots_short.append(annot_short_idx)

            annot_short_idx += 1

        excluded_times = np.array(excluded_annots) / fs
        excluded_times = excluded_times.tolist()
        excluded_moves = [key
                          for i in descs_array_orig[excluded_annots]
                          for key, value in move_id.items()
                          if value == i]

        # Remove the bad annotations
        self.raw.set_annotations(
            mne.Annotations(
                onset=np.delete(self.raw.annotations.onset, excluded_annots_short),
                duration=np.delete(self.raw.annotations.duration, excluded_annots_short),
                description=np.delete(self.raw.annotations.description, excluded_annots_short)))
        self.excluded_annots_short.extend(excluded_annots_short)
        self.excluded_annots_times.extend(excluded_times)
        self.excluded_annots_moves.extend(excluded_moves)
        self.number_of_excluded_trials += len(self.excluded_annots_short)
        self.log_step("remove_bad_annots")

        return excluded_annots_short, excluded_times, excluded_moves

    def annotate_move_onsets_A(
        self,
        elbow_chan,
        prosup_chan,
        index_chan,
        k=1 / 10,
        plot_moves=False,
        rest_range=1e-20):
        """
        Finds and annotates the movement onsets based on the movement data;
        Tailored to dataset A
        Input:
            elbow_chan (int): Channel index of the elbow movement channel
            prosup_chan (int): Channel index of the ProSupination movement channel
            index_chan (int): Channel index of the index_long movement channel
            k (float): Threshold defining the movement onset
            plot_moves (bool): Whether to plot the movement channels with annotations
            rest_range (float): Decision boundary for the rest class (just for plotting)
        """
        descriptions_new = []
        onsets_new = []
        durations_new = []
        onsets = self.raw.annotations.onset
        durations = self.raw.annotations.duration
        fs = self.raw.info["sfreq"]
        move_id = self.movement_id
        descs_array = self._annot_descs_to_array()
        descs_array_orig = np.copy(descs_array)

        def get_move_onset(movement):
            descriptions_new.append(desc)
            onsets_new.append(onsets[short_idx])
            durations_new.append(durations[short_idx])
            # Get movement onset
            if movement == "elbow_flexion" or movement == "elbow_extension":
                data_to_use, _, _ = self._get_move_data(elbow_chan)
            elif movement == "wrist_supination" or movement == "wrist_pronation":
                data_to_use, _, _ = self._get_move_data(prosup_chan)
            elif movement == "hand_opening" or movement == "hand_closing":
                data_to_use, _, _ = self._get_move_data(index_chan)

            roi = data_to_use[roi_idx]
            val_at_cue = data_to_use[idx]
            delta = roi - val_at_cue
            if movement in ["elbow_flexion", "wrist_pronation", "hand_closing"]:
                surpass = np.where(delta > k * np.max(delta))[0][0]
            else:
                surpass = np.where(delta < k * np.min(delta))[0][0]

            # Add movement onset annotation
            onset_idx = idx + surpass + 1
            move_onset = onset_idx / fs
            onset_str = movement + "_onset"
            descriptions_new.append(move_id[onset_str])
            onsets_new.append(move_onset)
            durations_new.append(1 / fs)  # set duration to one sample

        short_idx = 0
        for idx, desc in enumerate(descs_array_orig):
            if desc == 0:
                continue
            if desc == move_id["active_rest"]:
                # Keep old description, onset and duration; Don't add a movement onset
                descriptions_new.append(desc)
                onsets_new.append(onsets[short_idx])
                durations_new.append(durations[short_idx])
            roi_idx = np.arange(1 + idx, 1 + idx + 3 * fs, dtype=int)  # 3s after cue
            if desc == move_id["elbow_flexion"]:
                get_move_onset("elbow_flexion")
            elif desc == move_id["elbow_extension"]:
                get_move_onset("elbow_extension")
            elif desc == move_id["wrist_supination"]:
                get_move_onset("wrist_supination")
            elif desc == move_id["wrist_pronation"]:
                get_move_onset("wrist_pronation")
            elif desc == move_id["hand_opening"]:
                get_move_onset("hand_opening")
            elif desc == move_id["hand_closing"]:
                get_move_onset("hand_closing")
            short_idx += 1

        # Set annotations with onsets
        self.raw.set_annotations(
            mne.Annotations(onset=onsets_new,
                            duration=durations_new,
                            description=descriptions_new))
        self.log_step("annotate_movement_onsets")

        # Plot the updated movements and annotations
        if plot_moves:
            self._plot_moves(
                elbow_chan,
                "elbow",
                ["elbow_flexion",
                 "elbow_extension",
                 "active_rest",
                 "elbow_flexion_onset",
                 "elbow_extension_onset"],
                rest_range)
            self._plot_moves(
                prosup_chan,
                "ProSupination",
                ["wrist_pronation",
                 "wrist_supination",
                 "active_rest",
                 "wrist_pronation_onset",
                 "wrist_supination_onset"],
                rest_range)
            self._plot_moves(
                index_chan,
                "index_far",
                ["hand_opening",
                 "hand_closing",
                 "active_rest",
                 "hand_opening_onset",
                 "hand_closing_onset"],
                rest_range)
            plt.pause(0.1)

    def annotate_rest_onset_A(self):
        """
        Annotates virtual movement onsets for the rest class.
        Timings of the rest onsets are based on the movement onsets of the movment classes.
        """
        onsets = self.raw.annotations.onset
        descriptions = self.raw.annotations.description
        durations = self.raw.annotations.duration
        move_id = self.movement_id
        fs = self.raw.info["sfreq"]

        # Get average delay between cue and movement onset for the movement classes
        cue_move_delays = []
        for idx in range(1, len(descriptions)):
            desc = int(descriptions[idx])
            previous_desc = int(descriptions[idx - 1])
            if (desc == previous_desc * 10):  # Check if cue is followed by a corresponding movement onset
                delay = onsets[idx] - onsets[idx - 1]
                cue_move_delays.append(delay)

        # Set rest onset with a delay after its cue that is the average onset delay of the movement classes
        avg_delay = np.mean(cue_move_delays)
        std_delay = np.std(cue_move_delays)
        onsets_new = list(onsets)
        descriptions_new = list(descriptions)
        durations_new = list(durations)
        for on, dur, desc in zip(onsets, durations, descriptions):
            if desc == str(move_id["active_rest"]):
                onsets_new.append(on + avg_delay + random.uniform(-1,1)*std_delay)
                descriptions_new.append(move_id["active_rest_onset"])
                durations_new.append(1 / fs)

        # Set new annotations
        self.raw.set_annotations(
            mne.Annotations(onset=onsets_new,
                            duration=durations_new,
                            description=descriptions_new))
        self.log_step("annotate_rest_onset")

    def annotate_move_onset_D(self, marker, marker_time, k=1/10, plot_moves=False):
        """
        Finds and annotates the movement onsets based on the MoCap data;
        Tailored to dataset D
        Input:
            marker (array): Paradigm markers
            marker_time (array): Paradigm marker timestamps
            k (float): Threshold defining the movement onset
            plot_moves (bool): Whether to plot the movement onsets
        """
        # Extract cue onsets
        eeg_times = self.raw.times
        mocap_data = self.mocap_data
        mocap_times = self.mocap_times
        fs_mocap = self.fs_mocap
        move_id = self.movement_id
        fs = self.raw.info["sfreq"]
        onsets_cue = []
        for c, t in zip(marker, marker_time):
            if c == move_id["reaching_onset"]:
                onsets_cue.append(t)

        # Filter the MoCap data
        filter_win_length = int(0.2 * fs_mocap)
        if filter_win_length % 2 == 0:
            filter_win_length += 1  # Need odd window length
        mocap_data_x_filtered = savgol_filter(mocap_data[0, :], window_length=filter_win_length, polyorder=1)
        mocap_data_y_filtered = savgol_filter(mocap_data[1, :], window_length=filter_win_length, polyorder=1)

        # Velocity and speed calculation
        vx = np.diff(mocap_data_x_filtered) * fs_mocap
        vy = np.diff(mocap_data_y_filtered) * fs_mocap
        mocap_speed = np.sqrt(vx**2 + vy**2)
        mocap_speed = np.concatenate(([0], mocap_speed))

        # Extract regions of interest
        roi_before = 1  # in s; region of interest before cue onset
        roi_after = 2.5  # in s; region of interest after cue onset
        baseline_before = roi_before + 1  # in s; baseline region before cue onset
        rois = []
        for on in onsets_cue:
            start_idx = np.argmin(np.abs(mocap_times - (on - roi_before)))
            end_idx = np.argmin(np.abs(mocap_times - (on + roi_after)))
            roi = mocap_speed[start_idx : end_idx + 1]
            rois.append(roi)
        rois = np.concatenate(rois, axis=0)
        max_rois = np.max(rois)
        thresh = max_rois * k

        # Create annotations by finding movement onsets
        onsets_move = []
        num_excluded = 0
        failed_baseline = 0
        failed_threshold = 0
        for on in onsets_cue:
            start_idx = np.argmin(np.abs(mocap_times - (on - roi_before)))
            end_idx = np.argmin(np.abs(mocap_times - (on + roi_after)))
            baseline_start_idx = np.argmin(np.abs(mocap_times - (on - baseline_before)))
            roi = mocap_speed[start_idx : end_idx + 1]
            baseline = mocap_speed[baseline_start_idx : start_idx + 1]
            median = np.median(baseline)
            # Exclude if the baseline region surpasses the threshold
            if np.any(baseline > thresh):
                num_excluded += 1
                failed_baseline += 1
                continue
            # Exclude if the roi does not surpass the threshold
            surpass = np.where(roi > median + thresh)[0]
            if len(surpass) == 0:
                num_excluded += 1
                failed_threshold += 1
                continue
            # Calculate timing of movement onset
            onset_idx = start_idx + surpass[0]
            onset = mocap_times[onset_idx]
            onsets_move.append(onset)

        # Translate movement onset times from mocap_times to eeg_times
        onsets_move_eeg = []
        descs_move = []
        durations_move = []
        for on in onsets_move:
            idx_closest = np.argmin(np.abs(eeg_times - on))
            onsets_move_eeg.append(eeg_times[idx_closest])
            descs_move.append(str(move_id["reaching_onset"]))
            durations_move.append(1 / fs)

        # Create movement annotations
        annotations_movements = mne.Annotations(
            onset=onsets_move_eeg, duration=durations_move, description=descs_move)
        self.raw.set_annotations(annotations_movements)
        self.number_of_excluded_trials += num_excluded
        self.count_trials('movement_onset_detection', len(onsets_cue), len(onsets_move),
                          failed_baseline=failed_baseline, failed_threshold=failed_threshold,
                          baseline_relative_to_cue_seconds=[-2, -1])
        self.count_trials('onset_annotation_mapping', len(onsets_move), len(onsets_move_eeg),
                          annotation_sampling_frequency=fs)

        # Visualize the cue onsets and movement onsets
        if plot_moves:
            plt.figure()
            plt.plot(mocap_times, mocap_speed, color="black", label="mocap speed")
            plt.axhline(thresh, color="gray", linestyle="--", label="threshold")
            for i, on in enumerate(onsets_cue):
                if i == 0:
                    plt.axvline(on, color="red", linestyle=":", label="cue onset")
                else:
                    plt.axvline(on, color="red", linestyle=":")
            for i, on in enumerate(onsets_move):
                if i == 0:
                    plt.axvline(on, color="green", linestyle="--", label="movement onset")
                else:
                    plt.axvline(on, color="green", linestyle="--")
            plt.legend()
            plt.pause(0.1)

        self.log_step("annotate_move_onset")

        return annotations_movements

    def annotate_rest_onset_D(self, marker, marker_time):
        """
        Finds and annotates the rest onsets based on the SGEYESUB recording;
        Tailored to dataset D
        Input:
            marker (array): Paradigm markers
            marker_time (array): Paradigm marker timestamps
        """
        # Extract cue onsets
        rest_id = self.movement_id
        fs = self.raw.info["sfreq"]
        onsets_cue = []
        offsets_cue = []
        for i in range(len(marker)):
            if marker[i] == rest_id["active_rest_onset"]:
                if i == 0 or i + 1 >= len(marker):
                    raise ValueError('C rest marker lacks surrounding duration markers')
                onsets_cue.append(marker_time[i - 1])
                offsets_cue.append(marker_time[i + 1])
        durations = np.array(offsets_cue) - np.array(onsets_cue)
        if np.any(durations < 5):
            raise Exception("Rest period shorter than 5s")

        onsets_rest = []
        descs_rest = []
        durations_rest = []
        if np.all(durations > 7):
            onsets_rest = [o + 2 for o in onsets_cue]  # create virtual onset 2s after cue onset
        else:
            onsets_rest = onsets_cue

        descs_rest = [str(rest_id["active_rest_onset"])] * len(onsets_rest)
        durations_rest = [1 / fs] * len(onsets_rest)

        annotations_rest = mne.Annotations(onset=onsets_rest, duration=durations_rest, description=descs_rest)
        self.raw.set_annotations(annotations_rest)
        self.count_trials('rest_onset_generation', len(onsets_cue), len(onsets_rest),
                          minimum_period_seconds=5,
                          virtual_onset_shift_seconds=2 if np.all(durations > 7) else 0)
        self.log_step("annotate_rest_onset")

        return annotations_rest

    def annotate_move_onset_E(self, vx_chan, vy_chan, k=1 / 20, plot_moves=False):
        """
        Finds and annotates the movement onsets based on the MoCap data;
        Tailored to dataset E
        Input:
            vx_chan (int): Channel index of the MoCap x-velocity
            vy_chan (int): Channel indes of the MoCap y-velocity
            k (float): Threshold defining the movement onset
            plot_moves (bool): Whether to plot the movement onsets
        """
        fs = self.raw.info["sfreq"]
        move_id = self.movement_id

        # Get the MoCap velocity data
        vx = self.get_data(picks="vx")[0]
        vy = self.get_data(picks="vy")[0]
        speed = np.sqrt(vx**2 + vy**2)
        # Filter the mocap speed data
        filter_win_length = int(0.2 * fs)
        if filter_win_length % 2 == 0:
            filter_win_length += 1  # Need odd window length
        speed_filtered = savgol_filter(speed, window_length=filter_win_length, polyorder=1)

        # Annotation descriptions
        descs_array = self._annot_descs_to_array()
        descs_array_orig = np.copy(descs_array)

        # Extract regions of interest and infer threshold
        roi_start = 0
        roi_end = 5
        rois = []
        for idx, desc in enumerate(descs_array_orig):
            if desc == 0:
                continue
            else:
                roi = speed_filtered[idx + int(roi_start * fs) : idx + int(roi_end * fs)]
                rois.append(roi)
        rois = np.concatenate(rois, axis=0)
        max_rois = np.max(rois)
        thresh = max_rois * k

        # Find movement onsets and remove bad annotations
        baseline_before = roi_start - 1
        descs_new = []
        onsets_new = []
        durations_new = []
        num_excluded = 0
        failed_baseline = 0
        failed_threshold = 0
        for idx, desc in enumerate(descs_array_orig):
            if desc == 0:
                continue
            baseline = speed_filtered[idx + int(baseline_before * fs) : idx + int(roi_start * fs)]
            onsets_new.append(idx / fs)
            descs_new.append(desc)
            durations_new.append(1 / fs)
            # Do not use annotation if the baseline period surpasses the threshold
            if np.any(baseline > thresh):
                num_excluded += 1
                failed_baseline += 1
                continue
            # Exclude annotation if the ROI does not surpass the threshold
            roi = speed_filtered[idx + int(roi_start * fs) : idx + int(roi_end * fs)]
            surpass = np.where(roi > thresh)[0]
            if len(surpass) == 0:
                num_excluded += 1
                failed_threshold += 1
                continue
            # Calculate timing of movement onset
            onset_idx = idx + surpass[0] + int(roi_start * fs)
            descs_array[onset_idx] = desc + 1
            onsets_new.append(onset_idx / fs)
            descs_new.append(desc + 1)
            durations_new.append(1 / fs)

        # Create movement annotations
        annotations_new = mne.Annotations(
            onset=onsets_new, duration=durations_new, description=descs_new)
        self.raw.set_annotations(annotations_new)
        self.number_of_excluded_trials += num_excluded
        n_candidates = int(np.count_nonzero(descs_array_orig))
        self.count_trials("movement_onset_detection", n_candidates,
                          n_candidates - num_excluded,
                          failed_baseline=failed_baseline,
                          failed_threshold=failed_threshold)

        # Visualize the cue onsets and movement onsets
        if plot_moves:
            time = np.linspace(0, len(speed_filtered) / fs, len(speed_filtered))
            plt.figure()
            plt.plot(time, speed_filtered, color="black", label="mocap speed")
            plt.axhline(thresh, color="gray", linestyle="--", label="baseline threshold")
            for idx, desc in enumerate(descs_array):
                if desc == 0:
                    continue
                key = [k for k, v in move_id.items() if v == desc][0]
                if "onset" in key:
                    plt.axvline(idx / fs, color="green", linestyle="--", label="movement onset")
                else:
                    plt.axvline(idx / fs, color="red", linestyle=":", label="cue onset")
            plt.xlabel("Time (s)")
            plt.ylabel("Mocap Speed")
            handles, labels = plt.gca().get_legend_handles_labels()
            by_label = dict(zip(labels, handles))
            plt.legend(by_label.values(), by_label.keys())
            plt.pause(0.1)

        self.log_step("annotate_move_onset")

    def annotate_rest_onset_E(self):
        """
        Finds and annotates the rest onsets based on the SGEYESUB recording;
        Tailored to dataset E
        """
        onsets = self.raw.annotations.onset
        descs = self.raw.annotations.description
        rest_id = self.movement_id
        fs = self.raw.info["sfreq"]

        # Check duration of the rest periods
        onsets_cue = []
        offsets_cue = []
        for i, (desc, on) in enumerate(zip(descs, onsets)):
            desc = int(desc)
            if desc == rest_id["active_rest"]:
                onsets_cue.append(onsets[i - 1])
                offsets_cue.append(onsets[i + 1])
        durations = np.array(offsets_cue) - np.array(onsets_cue)
        if np.any(durations < 5):
            raise Exception("Rest period shorter than 5s")

        # Create virtual rest onsets
        onsets_rest = []
        if np.all(durations > 7):
            onsets_rest = [o + 2 for o in onsets_cue]  # create virtual onsets 2s after cue onsets
        else:
            onsets_rest = onsets_cue
        descs_rest = [str(rest_id["active_rest_onset"])] * len(onsets_rest)
        durations_rest = [1 / fs] * len(onsets_rest)

        # Create new annotations
        annotations_rest = mne.Annotations(
            onset=onsets_rest, duration=durations_rest, description=descs_rest
        )
        self.raw.set_annotations(annotations_rest)
        self.log_step("annotate_rest_onset")
        
        self.count_trials("rest_onset_generation", len(onsets_cue), len(onsets_rest))
    
    def annotate_move_onset_H(self, marker, marker_time, k=1/10, plot_moves=False):
        """
        Finds and annotates the movement onsets based on the MoCap data;
        Tailored to dataset H
        Input:
            marker (array): Paradigm markers
            marker_time (array): Paradigm marker timestamps
            plot_moves (bool): Whether to plot the movement onsets
        """
        mocap_data = self.mocap_data
        mocap_times = self.mocap_times
        ch_names_mocap = self.ch_names_mocap
        eeg_times = self.eeg_times
        move_id = self.movement_id
        fs = self.raw.info['sfreq']
        fs_mocap = self.fs_mocap
        
        # MoCap velocity data
        filter_win_length = int(0.2 * fs_mocap)
        mocap_data_x = mocap_data[ch_names_mocap.index('x'),:]
        mocap_data_y = mocap_data[ch_names_mocap.index('y'),:]
        mocap_data_x_filtered = savgol_filter(mocap_data_x, window_length=filter_win_length, polyorder=1)
        mocap_data_y_filtered = savgol_filter(mocap_data_y, window_length=filter_win_length, polyorder=1)
        
        vx = np.diff(mocap_data_x_filtered) * fs_mocap
        vy = np.diff(mocap_data_y_filtered) * fs_mocap
        mocap_speed = np.sqrt(vx**2 + vy**2)
        mocap_speed = np.concatenate(([0], mocap_speed))
        
        # Get timesteps of grasp cues
        cue_onsets_time = marker_time[np.where(marker==move_id['hand_closing'])]
        
        # Find movement onsets around cue onsets
        roi_before = 1
        roi_after = 2.5
        # Use the one-second interval immediately before the movement ROI.
        # Previously this equaled roi_before, leaving the baseline slice empty.
        baseline_before = roi_before + 1
        rois = []
        for cue in cue_onsets_time:
            # ROI around cue onset
            start_idx = np.argmin(np.abs(mocap_times - (cue - roi_before)))
            end_idx = np.argmin(np.abs(mocap_times - (cue + roi_after)))
            roi = mocap_speed[start_idx : end_idx+1]
            rois.append(roi)
        rois = np.concatenate(rois, axis=0)
        max_rois = np.max(rois)
        thresh = max_rois * k
        
        # Reject bad movement annotations and annotate movement onsets
        excluded_cues_time = []
        move_timings = []
        for cue in cue_onsets_time:
            start_idx = np.argmin(np.abs(mocap_times - (cue - roi_before)))
            end_idx = np.argmin(np.abs(mocap_times - (cue + roi_after)))
            baseline_start_idx = np.argmin(np.abs(mocap_times - (cue - baseline_before)))
            roi = mocap_speed[start_idx : end_idx+1]
            baseline = mocap_speed[baseline_start_idx : start_idx]
            # Exclude if the baseline region surpasses the threshold
            if np.any(baseline > thresh):
                excluded_cues_time.append(cue)
                continue
            # Exclude if the ROI does not surpass the threshold
            surpass = np.where(roi > thresh)[0]
            if len(surpass) == 0:
                excluded_cues_time.append(cue)
                continue
            # Calculate the timing of the movement onset
            onset_time = mocap_times[start_idx + surpass[0]]
            move_timings.append(onset_time)
        
        num_excluded = len(excluded_cues_time)
        print(f"Excluded annotations times: {[round(t,2) for t in excluded_cues_time]}")
        print("Check movement onset annotations. Close plot to continue...")
        
        # Translate movement and cue onset times from mocap_times to eeg_times
        onsets_eeg = []
        descs = []
        durations = []
        for on in move_timings:
            idx_closest = np.argmin(np.abs(eeg_times - on))
            onsets_eeg.append(eeg_times[idx_closest])
            descs.append(str(move_id['hand_closing_onset']))
            durations.append(1/fs)
        for on in cue_onsets_time:
            idx_closest = np.argmin(np.abs(eeg_times - on))
            onsets_eeg.append(eeg_times[idx_closest])
            descs.append(str(move_id['hand_closing']))
            durations.append(1/fs)
        
        # create movement annotations
        annotations_movements = mne.Annotations(onset=onsets_eeg, duration=durations, description=descs)
        self.raw.set_annotations(annotations_movements)
        self.number_of_excluded_trials += num_excluded
        
        if plot_moves:
            plt.figure()
            plt.plot(mocap_times, mocap_speed, color='black', label='MoCap visibility')
            for i, on in enumerate(cue_onsets_time):
                if i == 0:
                    plt.axvline(on, color='red', linestyle=':', label='cue onset')
                else:
                    plt.axvline(on, color='red', linestyle=':')
            for i, on in enumerate(move_timings):
                if i == 0:
                    plt.axvline(on, color='green', linestyle='--', label='move onset')
                else:
                    plt.axvline(on, color='green', linestyle='--')
            plt.axhline(thresh, color='gray', linestyle='--', label='treshold')
            plt.xlabel('Time (s)')
            plt.legend()
            plt.pause(0.1)
        
        self.log_step("annotate_move_onset")
        
    def annotate_rest_onset_HIJ(self, marker, marker_time):
        """
        Finds and annotates the rest onsets based on the SGEYESUB recording;
        Tailored to datasets H, I, J
        Input:
            marker (array): Paradigm markers
            marker_time (array): Paradigm marker timestamps
        """
        # Extract cue onsets
        rest_id = self.movement_id
        fs = self.raw.info["sfreq"]
        eeg_times = self.eeg_times
        excluded_descs = []
        excluded_cues_time_eeg = []

        onsets_cue = []
        offsets_cue = []
        for i in range(len(marker)):
            if marker[i] == rest_id["active_rest_onset"]:
                if i == 0 or i + 1 >= len(marker):
                    # A duration cannot be established without both surrounding markers.
                    continue
                onsets_cue.append(marker_time[i - 1])
                offsets_cue.append(marker_time[min([i + 1, len(marker)-1])])
        self.count_trials('rest_marker_pairing',
                          sum(m == rest_id['active_rest_onset'] for m in marker), len(onsets_cue))
        
        durations = np.array(offsets_cue) - np.array(onsets_cue)
        keep = durations >= 7
        for i, dur in enumerate(durations):
            if not keep[i]:
                excluded_descs.append('active_rest_onset')
                excluded_cues_time_eeg.append(eeg_times[np.argmin(np.abs(eeg_times - onsets_cue[i]))])
        n_candidates = len(onsets_cue)
        onsets_cue = np.asarray(onsets_cue)[keep].tolist()
        offsets_cue = np.asarray(offsets_cue)[keep].tolist()
        durations = durations[keep]
        self.count_trials('rest_duration', n_candidates, len(onsets_cue),
                          shorter_than_7_seconds=int((~keep).sum()))

        onsets_rest = []
        if np.all(durations > 10):
            onsets_rest = [o + 2 for o in onsets_cue]
        else:
            onsets_rest = onsets_cue
            
        # Translate rest onset times from marker_time to eeg_time
        onsets_eeg = []
        descs = []
        durations = []
        for on in onsets_rest:
            idx_closest = np.argmin(np.abs(eeg_times - on))
            onsets_eeg.append(eeg_times[idx_closest])
            descs.append(str(rest_id['active_rest_onset']))
            durations.append(1/fs)

        annotations_rest = mne.Annotations(onset=onsets_eeg, duration=durations, description=descs)
        self.excluded_annots_moves.extend(excluded_descs)
        self.excluded_annots_times.extend(excluded_cues_time_eeg)
        self.number_of_excluded_trials += len(excluded_descs)
        self.raw.set_annotations(annotations_rest)
        self.count_trials('rest_annotation_storage', len(onsets_rest), len(self.raw.annotations))
        self.log_step("annotate_rest_onset")

        return annotations_rest
    
    def annotate_move_onset_I(self, marker, marker_time, k=1/10, plot_moves=False):
        """
        Finds and annotates the movement onsets based on the MoCap data;
        Tailored to dataset I.
        Input:
            marker (array): Paradigm markers
            marker_time (array): Paradigm marker timestamps
            k (float): Factor for the movement detection threshold
            plot_moves (bool): Whether to plot the movement onsets
        """
        mocap_data = self.mocap_data
        mocap_times = self.mocap_times
        ch_names_mocap = self.ch_names_mocap
        eeg_times = self.eeg_times
        move_id = self.movement_id
        fs = self.raw.info['sfreq']
        fs_mocap = self.fs_mocap
        
        # MoCap velocity data
        filter_win_length = int(0.2 * fs_mocap)
        mocap_data_x = mocap_data[ch_names_mocap.index('x'),:]
        mocap_data_y = mocap_data[ch_names_mocap.index('y'),:]
        mocap_data_valid = mocap_data[ch_names_mocap.index('validity'),:]
        mocap_data_x_filtered = savgol_filter(mocap_data_x, window_length=filter_win_length, polyorder=1)
        mocap_data_y_filtered = savgol_filter(mocap_data_y, window_length=filter_win_length, polyorder=1)
        vx = np.diff(mocap_data_x_filtered) * fs_mocap
        vy = np.diff(mocap_data_y_filtered) * fs_mocap
        mocap_speed = np.sqrt(vx**2 + vy**2)
        mocap_speed = np.concatenate(([0], mocap_speed))
        mocap_flanks = np.concatenate(([0], np.diff(mocap_data_valid)))
        
        # Extract only the movement related markers (move type and cue onset)
        move_id_short = move_id.copy()
        move_id_short.pop('move_cue')
        move_inds = [i for i, m in enumerate(marker) if m in move_id.values()]
        moves = [m for i, m in enumerate(marker) if m in move_id.values()]
        
        cue_onsets = [] # cue onsets of all movements+rest
        cue_onsets_time = [] # relative to marker time
        for i, move in enumerate(moves):
            if i != len(moves)-1:
                if move in move_id_short.values():
                    next_move = moves[i+1]
                    next_move_idx = move_inds[i+1]
                    if next_move == move_id['move_cue']:
                        cue_onsets.append(move)
                        cue_onsets_time.append(marker_time[next_move_idx])        

        # Count only protocol trial labels, not cue markers or onset codes.
        trial_codes = {value for name, value in move_id.items()
                       if name != 'move_cue' and not name.endswith('_onset')}
        n_candidates = sum(m in trial_codes for m in marker)
        self.count_trials('cue_pairing', n_candidates, len(cue_onsets),
                          reason='trial label not followed by a cue marker')
        if not cue_onsets:
            self.raw.set_annotations(mne.Annotations([], [], []))
            self.count_trials('onset_detection', 0, 0)
            self.count_trials('onset_annotation_storage', 0, 0)
            self.log_step('annotate_move_onset')
            return
        
        # Extract regions of interest and set threshold
        roi_before = 1 # in s; region of interest before cue onset
        roi_after = 2.5 # in s; region of interest after cue onset
        baseline_before = roi_before + 1 # in s; baseline region before cue onset
        rois = []
        for on in cue_onsets_time:
            start_idx = np.argmin(np.abs(mocap_times - (on - roi_before)))
            end_idx = np.argmin(np.abs(mocap_times - (on + roi_after)))
            roi = mocap_speed[start_idx : end_idx+1]
            rois.append(roi)
        rois = np.concatenate(rois, axis=0)
        max_rois = np.max(rois)
        thresh = max_rois * k

        if plot_moves:
            plt.figure()
            plt.plot(mocap_times, mocap_speed, color='black')
            plt.xlabel('Time (s)')
            plt.ylabel('MoCap Speed')
            for on, t in zip(cue_onsets, cue_onsets_time):
                if on == move_id['hand_closing']:
                    plt.axvline(t, color='darkgreen', linestyle='--', label='fist cue')
                elif on == move_id['pincer_grasp']:
                    plt.axvline(t, color='blue', linestyle='--', label='pincer cue')
                elif on == move_id['pistol_gesture']:
                    plt.axvline(t, color='orange', linestyle='--', label='pistol cue')
                elif on == move_id['y_gesture']:
                    plt.axvline(t, color='purple', linestyle='--', label='y cue')
                elif on == move_id['active_rest']:
                    plt.axvline(t, color='red', linestyle='--', label='rest cue')
            plt.axhline(thresh, color='gray', linestyle='--', label='threshold')
            handles, labels = plt.gca().get_legend_handles_labels()
            by_label = dict(zip(labels, handles))
            plt.legend(by_label.values(), by_label.keys())
        
        # Reject bad movement annotations and annotate movement onsets
        excluded_cues = []
        excluded_cues_time = []
        cue_move_onsets = [] # cue and move onsets
        cue_move_onsets_time = [] # timestamps of cue and move onsets
        cue_move_diffs = [] # Time difference between cue and move onset
        failure_counts = dict(baseline_motion=0, no_speed_or_validity_onset=0,
                              rest_motion=0, no_movement_timing_for_rest=0)
        for cue, cue_time in zip(cue_onsets, cue_onsets_time):
            if cue in move_id_short.values():
                if cue == move_id['active_rest']:
                    continue
                start_idx = np.argmin(np.abs(mocap_times - (cue_time - roi_before)))
                end_idx = np.argmin(np.abs(mocap_times - (cue_time + roi_after)))
                baseline_start_idx = np.argmin(np.abs(mocap_times - (cue_time - baseline_before)))
                roi_speed = mocap_speed[start_idx : end_idx+1]
                baseline = mocap_speed[baseline_start_idx : start_idx]
                roi_flanks = mocap_flanks[start_idx : end_idx+1]
                # Exclude if the baseline region surpasses the threshold
                if np.any(baseline > thresh):
                    excluded_cues.append(cue)
                    excluded_cues_time.append(cue_time)
                    failure_counts['baseline_motion'] += 1
                    continue
                # Exclude if the ROI does not surpass the threshold and there is no falling flank in the mocap validity
                # If the ROI surpasses the threshold, use that as onset, otherwise the timng of the falling flank
                surpass = np.where(roi_speed > thresh)[0]
                falling = np.where(roi_flanks == -1)[0]
                if len(surpass) == 0:
                    if len(falling) == 0:
                        excluded_cues.append(cue)
                        excluded_cues_time.append(cue_time)
                        failure_counts['no_speed_or_validity_onset'] += 1
                        continue
                    else:
                        onset_idx = falling[0]
                else:
                    onset_idx = surpass[0]
                # Calculate the timing of the movement onset
                onset_time = mocap_times[start_idx + onset_idx]
                # Save cue and movement onsets
                cue_move_onsets.extend([cue, cue*10])
                cue_move_onsets_time.extend([cue_time, onset_time])
                cue_move_diffs.append(onset_time - cue_time)
                
        mean_diff = np.mean(cue_move_diffs) if cue_move_diffs else np.nan
        std_diff = np.std(cue_move_diffs) if cue_move_diffs else np.nan
        
        # Reject bad rest annotations and annotate virtual rest onset
        for cue, cue_time in zip(cue_onsets, cue_onsets_time):
            if cue == move_id['active_rest']:
                start_idx = np.argmin(np.abs(mocap_times - (cue_time - baseline_before)))
                end_idx = np.argmin(np.abs(mocap_times - (cue_time + roi_after)))
                roi = mocap_speed[start_idx : end_idx+1]
                # Exclude if the ROI surpasses the threshold
                if np.any(roi > thresh):
                    excluded_cues.append(cue)
                    excluded_cues_time.append(cue_time)
                    failure_counts['rest_motion'] += 1
                    continue
                if not cue_move_diffs:
                    # A virtual rest onset cannot be inferred without movement timings.
                    excluded_cues.append(cue)
                    excluded_cues_time.append(cue_time)
                    failure_counts['no_movement_timing_for_rest'] += 1
                    continue
                # Annotate virtual rest onset based on averaged movement onset
                onset_time = mocap_times[np.argmin(np.abs(mocap_times - (cue_time + mean_diff + random.uniform(-1,1)*std_diff)))]
                # Save cue and rest onsets
                cue_move_onsets.extend([cue, cue*10])
                cue_move_onsets_time.extend([cue_time, onset_time])
        
        if plot_moves:
            plt.figure()
            plt.plot(mocap_times, mocap_speed, color='black')
            plt.xlabel('Time (s)')
            plt.ylabel('MoCap Speed')
            for on, t in zip(cue_move_onsets, cue_move_onsets_time):
                if on == move_id['hand_closing']:
                    plt.axvline(t, color='darkgreen', linestyle='--', label='fist cue')
                elif on == move_id['hand_closing_onset']:
                    plt.axvline(t, color='darkgreen', linestyle=':', label='fist onset')
                elif on == move_id['pincer_grasp']:
                    plt.axvline(t, color='blue', linestyle='--', label='pincer cue')
                elif on == move_id['pincer_grasp_onset']:
                    plt.axvline(t, color='blue', linestyle=':', label='pincer onset')
                elif on == move_id['pistol_gesture']:
                    plt.axvline(t, color='orange', linestyle='--', label='pistol cue')
                elif on == move_id['pistol_gesture_onset']:
                    plt.axvline(t, color='orange', linestyle=':', label='pistol onset')
                elif on == move_id['y_gesture']:
                    plt.axvline(t, color='purple', linestyle='--', label='y cue')
                elif on == move_id['y_gesture_onset']:
                    plt.axvline(t, color='purple', linestyle=':', label='y onset')
                elif on == move_id['active_rest']:
                    plt.axvline(t, color='red', linestyle='--', label='rest cue')
                elif on == move_id['active_rest_onset']:
                    plt.axvline(t, color='red', linestyle=':', label='rest onset')
            plt.axhline(thresh, color='gray', linestyle='--', label='threshold')
            handles, labels = plt.gca().get_legend_handles_labels()
            by_label = dict(zip(labels, handles))
            plt.legend(by_label.values(), by_label.keys())
        
        excluded_descs = [key for cue in excluded_cues for key,value in move_id.items() if value==cue]
        print(f"Excluded annotations: {excluded_descs}")
        print(f"Excluded times: {[round(t,2) for t in excluded_cues_time]}")
        print("Check movement onset annotations. Close plot to continue...")
        
        # Translate excluded timestamps to eeg_times
        excluded_cues_time_eeg = []
        for t in excluded_cues_time:
            idx_closest = np.argmin(np.abs(eeg_times - t))
            excluded_cues_time_eeg.append(eeg_times[idx_closest])
        self.excluded_annots_moves.extend(excluded_descs)
        self.excluded_annots_times.extend(excluded_cues_time_eeg)
        self.number_of_excluded_trials += len(excluded_descs)
        # Translate movement and cue onset times from mocap_times to eeg_times
        self.count_trials('onset_detection', len(cue_onsets), len(cue_move_onsets) // 2,
                          **failure_counts)
        onsets_eeg = []
        descs = []
        durations = []
        for cue, t in zip(cue_move_onsets, cue_move_onsets_time):
            idx_closest = np.argmin(np.abs(eeg_times - t))
            onsets_eeg.append(eeg_times[idx_closest])
            descs.append(str(cue))
            durations.append(1/fs)
        
        # Create movement annotations
        annotations_cue_move = mne.Annotations(onset=onsets_eeg, duration=durations, description=descs)
        self.raw.set_annotations(annotations_cue_move)
        onset_codes = {str(v) for name, v in move_id.items() if name.endswith('_onset')}
        n_stored = sum(a['description'] in onset_codes for a in self.raw.annotations)
        self.count_trials('onset_annotation_storage', len(cue_move_onsets) // 2, n_stored)
        self.log_step('annotate_move_onset')      
        
    def annotate_move_onset_F(self, ch_name_button, plot_moves=False):
        """
        Finds and annotates the movement onsets based on the pressure button data;
        Tailored to dataset F.
        Input:
            ch_name_button (str): Name of the channel containing the pressure button data
            plot_moves (bool): Whether to plot the pressure button data with annotations
        """
        
        annot_array = self._annot_descs_to_array()
        move_id = self.movement_id
        timestamps = self.raw.times
        fs = self.raw.info['sfreq']
        button_data = np.squeeze(self.raw.get_data(picks=ch_name_button))
        pipeline_steps = self.pipeline_steps
        move_id_short = move_id.copy()
        move_id_short.pop('move_cue')
        cue_codes = {value for key, value in move_id_short.items() if 'onset' not in key}
        source_cue_count = sum(annotation['description'] in {str(code) for code in cue_codes}
                               for annotation in self.raw.annotations)
        mapped_cue_count = int(np.isin(annot_array, list(cue_codes)).sum())
        
        # Reverse any scaling of the button data
        scale_factors = []
        scale_pattern = re.compile(r"scale_data_(.+)")
        for step in pipeline_steps:
            match = scale_pattern.search(step)
            if match:
                scale_factors.append(match.group(1))
        for fac in scale_factors:
            button_data /= float(fac)
        if not len(timestamps) == len(annot_array) == len(button_data):
            raise Exception('len(timestamps) is not equal to len(annot_array) and len(button_data)')
        
        # Preprocess button data (transform into step function)
        # Hysteresis approach
        th_high = 0.7
        th_low = 0.3
        button_data_clean = np.zeros_like(button_data)
        for i, b in enumerate(button_data):
            if b > th_high:
                button_data_clean[i] = 1
            elif b < th_low:
                button_data_clean[i] = 0
        # Get rising and falling flanks (falling flank is equivalent to button release)
        flanks = np.concatenate(([0], np.diff(button_data_clean)))
        
        # Only keep cue onsets with preceding movement class annotation
        annot_array_new = annot_array.copy()
        cue_class_diffs = []
        last_annot = None
        last_time = None
        for i, annot in enumerate(annot_array):
            if annot == move_id['move_cue']:
                if last_annot in move_id_short.values():
                    annot_array_new[i] = last_annot
                    cue_class_diffs.append(timestamps[i] - last_time)
                else:
                    annot_array_new[i] = 0
                last_annot = annot
            elif annot in move_id_short.values():
                if annot == move_id['active_rest']:
                    continue
                else:
                    annot_array_new[i] = 0
                    last_annot = annot
                    last_time = timestamps[i]

        # Annotate movement onsets based on falling flanks of button data
        roi_before = 1
        roi_after = 2.5
        baseline_before = 1
        cue_move_onsets = []
        cue_move_onsets_time = []
        cue_move_diffs = []
        excluded_cues = []
        excluded_cues_time = []
        failed_baseline = failed_release = failed_both = failed_rest_button = 0
        for i, cue in enumerate(annot_array_new):
            if cue in move_id_short.values():
                if cue == move_id['active_rest']:
                    continue
                else:
                    cue_time = timestamps[i]
                    start_idx = i - round(roi_before*fs)
                    end_idx = i + round(roi_after*fs)+1
                    baseline_start_idx = start_idx - round(baseline_before*fs)
                    roi = flanks[start_idx : end_idx]
                    baseline = flanks[baseline_start_idx : start_idx]
                    falling = np.where(roi==-1)[0]
                    if np.any(baseline != 0) or len(falling) == 0:
                        failed_baseline += int(np.any(baseline != 0))
                        failed_release += int(len(falling) == 0)
                        failed_both += int(np.any(baseline != 0) and len(falling) == 0)
                        excluded_cues.append(cue)
                        excluded_cues_time.append(cue_time)
                    else:
                        onset_time = timestamps[start_idx + falling[0]]
                        cue_move_onsets.extend([cue, cue*10])
                        cue_move_onsets_time.extend([cue_time, onset_time])
                        cue_move_diffs.append(onset_time - cue_time)
        mean_cue_move_diff = np.mean(cue_move_diffs)
        std_cue_move_diff = np.std(cue_move_diffs)
        mean_cue_class_diff = np.mean(cue_class_diffs)
        std_cue_class_diff = np.std(cue_class_diffs)
        mean_diff = mean_cue_move_diff + mean_cue_class_diff
        mean_std = np.mean([std_cue_move_diff, std_cue_class_diff])
        
        # Reject bad rest annotations and annotate virtual rest onsets
        # Reject if the button is not continuously pressed throughout the ROI
        for i, cue in enumerate(annot_array_new):
            if cue == move_id['active_rest']:
                cue_time = timestamps[i]
                start_idx = i - round(roi_before*fs)
                end_idx = i + round(roi_after*fs)+1
                roi = flanks[start_idx : end_idx]
                roi_flanks = np.where(roi!=0)[0]
                if len(roi_flanks)!=0 or button_data_clean[i]==0:
                    failed_rest_button += 1
                    excluded_cues.append(cue)
                    excluded_cues_time.append(cue_time)
                else:
                    cue_move_onsets.extend([cue, cue*10])
                    onset_time = cue_time + mean_diff + random.uniform(-1,1)*mean_std
                    cue_time_est = cue_time + mean_cue_class_diff + random.uniform(-1,1)*mean_std
                    cue_move_onsets_time.extend([cue_time_est, onset_time])
        
        excluded_descs = [key for cue in excluded_cues for key,value in move_id.items() if value==cue]
        print(f"Excluded annotations: {excluded_descs}")
        print(f"Excluded times: {[round(t,2) for t in excluded_cues_time]}")
        print("Check movement onset annotations. Close plot to continue...")
        self.excluded_annots_moves.extend(excluded_descs)
        self.excluded_annots_times.extend(excluded_cues_time)
        self.number_of_excluded_trials += len(excluded_descs)
        
        # Set annotations
        # Create movement annotations
        duration = [1/fs] * len(cue_move_onsets)
        annotations_cue_move = mne.Annotations(onset=cue_move_onsets_time, duration=duration, description=cue_move_onsets)
        self.raw.set_annotations(annotations_cue_move)
        eligible_cues = int(np.isin(annot_array_new, list(cue_codes)).sum())
        self.count_trials('cue_annotation_sample_mapping', source_cue_count, mapped_cue_count)
        self.count_trials('cue_class_assignment', mapped_cue_count, eligible_cues)
        self.count_trials('movement_and_active_rest_onset_detection', eligible_cues, len(cue_move_onsets) // 2,
                          failed_movement_baseline=failed_baseline,
                          failed_movement_no_release=failed_release,
                          failed_movement_both=failed_both,
                          failed_active_rest_button=failed_rest_button,
                          reason_counts_overlap=True)
        self.count_trials('onset_annotation_mapping', len(cue_move_onsets) // 2, len(cue_move_onsets) // 2)
        
        self.log_step('annotate_move_onset')
        if plot_moves:
            self.raw.plot(
                scalings="auto",
                picks=[ch_name_button],
                n_channels=len(self.raw.ch_names),
                duration=10,
                block=True)
    
    def annotate_rest_onset_F(self, move_chan_names, before, after, plot_moves=False):
        """
        Creates virtual rest onsets from the rest recording.
        Tailored to dataset F.
        Input:
            move_chan_inds (list of str): Names of the channels containing the movement data
            before (int/float): Time in s before rest onset to consider for trial rejection
            after (int/float): Time in s after rest onset to consider for trial rejection
            plot_moves (bool): Whether to plot the movement data data with annotations
        """

        all_data = self.raw.get_data()
        ch_names = self.raw.ch_names
        pipeline_steps = self.pipeline_steps
        fs = self.raw.info['sfreq']
        timestamps = self.raw.times
        annots = self.raw.annotations
        rest_id = self.movement_id
        
        move_data = [all_data[ch_names.index(ch_name),:] for ch_name in move_chan_names]
        start_time = annots.onset[np.where(annots.description == str(rest_id['start']))[0]][0]
        end_times = annots.onset[np.where(annots.description == str(rest_id['end']))[0]]
        if len(end_times) == 0:
            end_time = timestamps[-1]
        else:
            end_time = end_times[0]
        start_idx = np.where(timestamps==start_time)[0][0]
        end_idx = np.where(timestamps==end_time)[0][0]
        
        # Crop data
        move_data = [data[start_idx:end_idx+1] for data in move_data]
        timestamps = timestamps[start_idx:end_idx+1]
        
        # Reverse any scaling of the button data
        scale_factors = []
        scale_pattern = re.compile(r"scale_data_(.+)")
        for step in pipeline_steps:
            match = scale_pattern.search(step)
            if match:
                scale_factors.append(match.group(1))
        for data in move_data:
            for fac in scale_factors:
                data /= float(fac)
        
        # Calculate speed
        filter_win_length = int(0.2 * fs)
        move_data_filtered = [savgol_filter(data, window_length=filter_win_length, polyorder=1) for data in move_data]
        speed = [np.abs(np.diff(data)*fs) for data in move_data_filtered]
        median_speed = [np.median(s) for s in speed]
        std_speed = [np.std(s) for s in speed]
        
        k = 10
        thresholds = [median_speed[i] + k*std_speed[i] for i in range(len(speed))]
        # Get all indices where the speed of any channel is above the threshold
        above_thresh = []
        for i in range(len(speed)):
            above = np.where(speed[i] > thresholds[i])[0]
            above_thresh.extend(above)
        # Create rest onset annotations and remove the ones with movement
        rest_onset_inds = np.arange(before*fs, len(timestamps)-after*fs, (before+after)*fs)
        descs = []
        onsets = []
        durations = []
        removed_onsets = []
        for on in rest_onset_inds:
            on = int(on)
            roi_inds = np.arange(on-before*fs, on+after*fs)
            if any(i in above_thresh for i in roi_inds):
                removed_onsets.append(timestamps[on])
            else:
                onsets.append(timestamps[on])
                descs.append(rest_id['passive_rest_onset'])
                durations.append(1/fs)
        
        if plot_moves:
            colors = ['black', 'slategray', 'darkslategray', 'darkslateblue', 'indigo']
            plt.figure()
            for i in range(len(move_chan_names)):
                plt.plot(timestamps, move_data[i], color=colors[i], label=f'{move_chan_names[i]}')
            for on in onsets:
                plt.axvline(on, linestyle='--', color='green', label='Rest onset')
            for on in removed_onsets:
                plt.axvline(on, linestyle=':', color='red', label='Removed rest onset')
            plt.xlabel('Time (s)')
            plt.ylabel('Data Glove')
            handles, labels = plt.gca().get_legend_handles_labels()
            by_label = dict(zip(labels, handles))
            plt.legend(by_label.values(), by_label.keys())
            plt.pause(0.1)
        
        annotations_rest = mne.Annotations(onset=onsets, duration=durations, description=descs)
        self.raw.set_annotations(annotations_rest)
        self.count_trials('passive_rest_window_generation', len(rest_onset_inds), len(rest_onset_inds),
                          window_seconds=before + after)
        self.count_trials('passive_rest_movement_screen', len(rest_onset_inds), len(onsets),
                          reason='glove speed threshold exceeded within candidate window')
        self.processing_details['passive_rest_window_screen'] = {
            'candidate_onsets': [float(timestamps[int(index)]) for index in rest_onset_inds],
            'rejected_onsets': [float(onset) for onset in removed_onsets]}
        self.number_of_excluded_trials += len(removed_onsets)
        self.log_step('annotate_rest_onset')
    
    def annotate_rest_onset_J(self, before, after):
        """
        Creates virtual rest onsets from the rest recording.
        Tailored to dataset F.
        Input:
            before (int/float): Time in s before rest onset for epoching
            after (int/float): Time in s after rest onset for epoching
        """

        timestamps = self.raw.times
        fs = self.raw.info['sfreq']
        rest_id = self.movement_id
        
        # Remove parts at the beginning and end of the recording to cut it to the 2min
        duration = timestamps[-1] - timestamps[0]
        intended_duration = 120 # According to paper, rest recording was 2min
        overtime = duration - intended_duration
        start_idx = np.argmin(np.abs(timestamps - (overtime/2 + timestamps[0])))
        end_idx = np.argmin(np.abs(timestamps - (timestamps[-1] - overtime/2)))
        time_cut = timestamps[start_idx:end_idx]
        rest_onset_inds = np.arange(before*fs, len(time_cut)-after*fs, (before+after)*fs)
        
        descs = []
        onsets = []
        durations = []
        for on in rest_onset_inds:
            on = int(on)
            onsets.append(time_cut[on])
            descs.append(rest_id['passive_rest_onset'])
            durations.append(1/fs)
        annotations_rest = mne.Annotations(onset=onsets, duration=durations, description=descs)
        self.raw.set_annotations(annotations_rest)
        self.log_step('annotate_rest_onset')
    
    def annotate_move_onset_J(self, marker, marker_time, k=1/10, plot_moves=False):
        """
        Finds and annotates the movement onsets based on the MoCap data;
        Tailored to dataset J.
        Input:
            marker (array): Paradigm markers
            marker_time (array): Paradigm marker timestamps
            k (float): Factor for the movement detection threshold
            plot_moves (bool): Whether to plot the movement onsets
        """
        mocap_data = self.mocap_data
        mocap_times = self.mocap_times
        eeg_times = self.eeg_times
        ch_names_mocap = self.ch_names_mocap
        move_id = self.movement_id
        fs = self.raw.info['sfreq']
        fs_mocap = self.fs_mocap
        
        # MoCap data
        filter_win_length = int(0.2 * fs_mocap)
        mocap_data_x = mocap_data[ch_names_mocap.index('x'),:]
        mocap_data_y = mocap_data[ch_names_mocap.index('y'),:]
        mocap_data_valid = mocap_data[ch_names_mocap.index('validity'),:]
        mocap_data_x_filtered = savgol_filter(mocap_data_x, window_length=filter_win_length, polyorder=1)
        mocap_data_y_filtered = savgol_filter(mocap_data_y, window_length=filter_win_length, polyorder=1)
        vx = np.diff(mocap_data_x_filtered) * fs_mocap
        vy = np.diff(mocap_data_y_filtered) * fs_mocap
        mocap_speed = np.sqrt(vx**2 + vy**2)
        mocap_speed = np.concatenate(([0], mocap_speed))
        mocap_flanks = np.concatenate(([0], np.diff(mocap_data_valid)))
        
        # Extract only the movement related markers (move type and cue onset)
        move_id_short = move_id.copy()
        move_id_short.pop('move_cue')
        move_inds = [i for i,m in enumerate(marker) if m in move_id.values()]
        moves = [m for i,m in enumerate(marker) if m in move_id.values()]
        
        cue_onsets = [] # cue onsets of all movements
        cue_onsets_time = [] # relative to marker time
        for i, on in enumerate(moves):
            if i != len(moves)-1:
                if on in move_id_short.values():
                    next_on = moves[i+1]
                    next_on_idx = move_inds[i+1]
                    if next_on == move_id['move_cue']:
                        cue_onsets.append(on)
                        cue_onsets_time.append(marker_time[next_on_idx])
        
        self.count_trials('source_hand_cue_pairing',
                          sum(int(m in [move_id[name] for name in ('hand_closing', 'pistol_gesture', 'y_gesture', 'pincer_grasp')]) for m in marker),
                          len(cue_onsets))
        # Extract regions of interest for the speed and set threshold
        roi_before = 1 # in s; region of interest before cue onset
        roi_after = 2.5 # in s; region of interest after cue onset
        baseline_before = roi_before + 1 # in s; baseline region before cue onset
        rois = []
        for on in cue_onsets_time:
            start_idx = np.argmin(np.abs(mocap_times - (on - roi_before)))
            end_idx = np.argmin(np.abs(mocap_times - (on + roi_after)))
            roi = mocap_speed[start_idx : end_idx+1]
            rois.append(roi)
        rois = np.concatenate(rois, axis=0)
        max_rois = np.max(rois)
        thresh = max_rois * k
        
        if plot_moves:
            plt.figure()
            plt.plot(mocap_times, mocap_speed, color='black')
            plt.xlabel('Time (s)')
            plt.ylabel('MoCap Speed')
            for on, t in zip(cue_onsets, cue_onsets_time):
                if on == move_id['hand_closing']:
                    plt.axvline(t, color='darkgreen', linestyle=':', label='fist cue')
                elif on == move_id['pincer_grasp']:
                    plt.axvline(t, color='blue', linestyle=':', label='pincer cue')
                elif on == move_id['pistol_gesture']:
                    plt.axvline(t, color='orange', linestyle=':', label='pistol cue')
                elif on == move_id['y_gesture']:
                    plt.axvline(t, color='purple', linestyle=':', label='y cue')
                plt.axhline(thresh, color='gray', linestyle=':', label='threshold')
                handles, labels = plt.gca().get_legend_handles_labels()
                by_label = dict(zip(labels, handles))
                plt.legend(by_label.values(), by_label.keys())
        
        # Reject bad movement annotations and annotate movement onsets
        excluded_cues = []
        excluded_cues_time = []
        cue_move_onsets = [] # cue and move onsets
        cue_move_onsets_time = [] # timestamps of the cue and move onsets
        failed_baseline = 0
        failed_onset = 0
        fallback_validity = 0
        for cue, cue_time in zip(cue_onsets, cue_onsets_time):
            if cue in move_id_short.values():
                start_idx = np.argmin(np.abs(mocap_times - (cue_time - roi_before)))
                end_idx = np.argmin(np.abs(mocap_times - (cue_time + roi_after)))
                baseline_start_idx = np.argmin(np.abs(mocap_times - (cue_time - baseline_before)))
                roi_speed = mocap_speed[start_idx : end_idx+1]
                baseline_speed = mocap_speed[baseline_start_idx : start_idx]
                roi_flanks = mocap_flanks[start_idx : end_idx+1]
                # Exclude if the baseline region surpasses the threshold
                if np.any(baseline_speed > thresh):
                    failed_baseline += 1
                    excluded_cues.append(cue)
                    excluded_cues_time.append(cue_time)
                    continue
                # Exclude if the ROI does not surpass the threshold and there is no falling flank in the mocap validity
                # If the ROI surpasses the threshold, use that as onset, otherwise the timing of the falling flank
                surpass = np.where(roi_speed > thresh)[0]
                falling = np.where(roi_flanks == -1)[0]
                if len(surpass) == 0:
                    if len(falling) == 0:
                        failed_onset += 1
                        excluded_cues.append(cue)
                        excluded_cues_time.append(cue_time)
                        continue
                    else:
                        onset_idx = falling[0]
                        fallback_validity += 1
                else:
                    onset_idx = surpass[0]
                # Calculate the timing of the movement onset
                onset_time = mocap_times[start_idx + onset_idx]
                # Save cue and movement onsets
                cue_move_onsets.extend([cue, cue*10])
                cue_move_onsets_time.extend([cue_time, onset_time])
        
        if plot_moves:
            plt.figure()
            plt.plot(mocap_times, mocap_speed, color='black')
            plt.xlabel('Time (s)')
            plt.ylabel('MoCap Speed')
            for on, t in zip(cue_move_onsets, cue_move_onsets_time):
                if on == move_id['hand_closing']:
                    plt.axvline(t, color='darkgreen', linestyle=':', label='fist cue')
                elif on == move_id['hand_closing_onset']:
                    plt.axvline(t, color='darkgreen', linestyle='--', label='fist onset')
                elif on == move_id['pincer_grasp']:
                    plt.axvline(t, color='blue', linestyle=':', label='pincer cue')
                elif on == move_id['pincer_grasp_onset']:
                    plt.axvline(t, color='blue', linestyle='--', label='pincer onset')
                elif on == move_id['pistol_gesture']:
                    plt.axvline(t, color='orange', linestyle=':', label='pistol cue')
                elif on == move_id['pistol_gesture_onset']:
                    plt.axvline(t, color='orange', linestyle='--', label='pistol onset')
                elif on == move_id['y_gesture']:
                    plt.axvline(t, color='purple', linestyle=':', label='y cue')
                elif on == move_id['y_gesture_onset']:
                    plt.axvline(t, color='purple', linestyle='--', label='y onset')
            plt.axhline(thresh, color='gray', linestyle='--', label='threshold')
            handles, labels = plt.gca().get_legend_handles_labels()
            by_label = dict(zip(labels, handles))
            plt.legend(by_label.values(), by_label.keys())
        
        excluded_descs = [key for cue in excluded_cues for key,value in move_id.items() if value==cue]
        print(f"Excluded annotations: {excluded_descs}")
        print(f"Excluded times: {[round(t,2) for t in excluded_cues_time]}")
        print("Check movement onset annotations. Close plot to continue...")
        
        # Translate excluded timestamps to eeg_times
        excluded_cues_time_eeg = []
        for t in excluded_cues_time:
            idx_closest = np.argmin(np.abs(eeg_times - t))
            excluded_cues_time_eeg.append(eeg_times[idx_closest])
        self.excluded_annots_moves.extend(excluded_descs)
        self.excluded_annots_times.extend(excluded_cues_time_eeg)
        self.number_of_excluded_trials += len(excluded_descs)
        
        # Translate movement and cue onset times from mocap_times to eeg_times
        onsets_eeg = []
        descs = []
        durations = []
        for cue, t in zip(cue_move_onsets, cue_move_onsets_time):
            idx_closest = np.argmin(np.abs(eeg_times - t))
            # MNE Raw time zero is EEG start, which can follow the shared stream zero.
            onsets_eeg.append(eeg_times[idx_closest] - eeg_times[0])
            descs.append(str(cue))
            durations.append(1/fs)
        
        # Create movement annotations
        annotations_cue_move = mne.Annotations(onset=onsets_eeg, duration=durations, description=descs)
        self.raw.set_annotations(annotations_cue_move)
        detected = len(cue_move_onsets) // 2
        self.count_trials('movement_onset_detection', len(cue_onsets), detected,
                          failed_baseline=failed_baseline, failed_speed_and_validity=failed_onset,
                          used_validity_fallback=fallback_validity, threshold_factor=float(k), threshold=float(thresh))
        self.count_trials('onset_annotation_storage', detected,
                          sum(a['description'] in {str(v) for name, v in move_id.items() if name.endswith('_onset')} for a in self.raw.annotations))
        self.processing_details['movement_annotation_EEG_origin_shift_seconds'] = float(eeg_times[0])
        self.log_step('annotate_move_onset')
        
    def annotate_move_onset_G(self, marker, marker_time, k=1/10, plot_moves=False):
        """
        Finds and annotates the movement onsets based on the Accelerometer data;
        Tailored to dataset G.
        Input:
            marker (array): Paradigm markers
            marker_time (array): Paradigm marker timestamps
            k (float): Factor for the movement detection threshold
            plot_moves (bool): Whether to plot the movement onsets
        """
        accel_data = self.mocap_data
        accel_times = self.mocap_times
        eeg_times = self.eeg_times
        move_id = self.movement_id
        fs = self.raw.info['sfreq']
        fs_accel = self.fs_mocap
        n_grasp_candidates = sum(int(value == move_id['grasp']) for value in marker)
        
        # Center accelerometer data around 0
        accel_data = accel_data - np.mean(accel_data, axis=1, keepdims=True)
        # Savgol fiter
        filter_win_length = int(0.2 * fs_accel)
        accel_diff = np.hstack((np.zeros((len(accel_data), 1)), np.diff(accel_data, axis=1)))
        accel_diff_filtered = [savgol_filter(np.abs(d), window_length=filter_win_length, polyorder=1) for d in accel_diff]
        accel_diff_filtered = np.array(accel_diff_filtered)
        # Calculate mean over all accelerometer channels
        accel_all = np.mean(accel_diff_filtered, axis=0)
        
        # Extract only the movement related markers (move type and cue onset)
        move_id_short = move_id.copy()
        move_id_short.pop('move_cue')
        move_inds = [i for i,m in enumerate(marker) if m in move_id.values()]
        moves = [m for i,m in enumerate(marker) if m in move_id.values()]
        
        cue_onsets = [] # cue onsets of all movements
        cue_onsets_time = [] # relative to marker time
        for i, on in enumerate(moves):
            if i != len(moves)-1:
                if on in move_id_short.values():
                    next_on = moves[i+1]
                    next_on_idx = move_inds[i+1]
                    if next_on == move_id['move_cue']:
                        cue_onsets.append(on)
                        cue_onsets_time.append(marker_time[next_on_idx])
        
        self.count_trials('source_grasp_cue_pairing', n_grasp_candidates, len(cue_onsets),
                          candidate_definition='grasp-class marker followed by movement cue in relevant marker sequence')
        # Extract regions of interest for the accelaration and set threshold
        roi_before = 1 # in s; region of interest before cue onset
        roi_after = 2.5 # in s; region of interest after cue onset
        baseline_before = roi_before + 1 # in s; baeline region before cue onset
        rois = []
        for on in cue_onsets_time:
            start_idx = np.argmin(np.abs(accel_times - (on - roi_before)))
            end_idx = np.argmin(np.abs(accel_times - (on + roi_after)))
            roi = accel_all[start_idx : end_idx+1]
            rois.append(roi)
        rois = np.concatenate(rois, axis=0)
        max_rois = np.max(rois)
        thresh = max_rois * k
        
        if plot_moves:
            plt.figure()
            plt.plot(accel_times, accel_all, color='black', label='Accelerometer data')
            plt.xlabel('Time (s)')
            plt.ylabel('Accelerometer filtered')
            for on, t in zip(cue_onsets, cue_onsets_time):
                plt.axvline(t, color='red', linestyle=':', label='cue onset')
            plt.axhline(thresh, color='gray', linestyle=':', label='threshold')
            handles, labels = plt.gca().get_legend_handles_labels()
            by_label = dict(zip(labels, handles))
            plt.legend(by_label.values(), by_label.keys())
        
        # Reject bad movement annotations and annotate movement onsets
        excluded_cues = []
        excluded_cues_time = []
        cue_move_onsets = [] # cue and move onsets
        cue_move_onsets_time = [] # timestamps of the cue and move onsets
        failed_baseline = 0
        failed_threshold = 0
        for cue, cue_time in zip(cue_onsets, cue_onsets_time):
            if cue in move_id_short.values():
                start_idx = np.argmin(np.abs(accel_times - (cue_time - roi_before)))
                end_idx = np.argmin(np.abs(accel_times - (cue_time + roi_after)))
                baseline_start_idx = np.argmin(np.abs(accel_times - (cue_time - baseline_before)))
                roi_accel = accel_all[start_idx : end_idx+1]
                baseline_accel = accel_all[baseline_start_idx : start_idx]
                # Exclude i fthe baseline region surpasses the threshold
                if np.any(baseline_accel > thresh):
                    failed_baseline += 1
                    excluded_cues.append(cue)
                    excluded_cues_time.append(cue_time)
                    continue
                # Exclude if the ROI does not surpass the threshold
                surpass = np.where(roi_accel > thresh)[0]
                if len(surpass) == 0:
                    failed_threshold += 1
                    excluded_cues.append(cue)
                    excluded_cues_time.append(cue_time)
                    continue
                onset_idx = surpass[0]
                # Calculate the timing of the movement onset
                onset_time = accel_times[start_idx + onset_idx]
                # Save cue and movement onsets
                cue_move_onsets.extend([cue, cue*10])
                cue_move_onsets_time.extend([cue_time, onset_time])
        
        if plot_moves:
            plt.figure()
            plt.plot(accel_times, accel_all, color='black', label='Accelerometer data')
            plt.xlabel('Time (s)')
            plt.ylabel('Accelerometer filtered')
            for on, t in zip(cue_move_onsets, cue_move_onsets_time):
                desc = next(k for k,v in move_id_short.items() if v==on)
                if 'onset' in desc:
                    plt.axvline(t, color='green', linestyle='--', label='movemnet onset')
                else:
                    plt.axvline(t, color='red', linestyle=':', label='cue onset')
            plt.axhline(thresh, color='gray', linestyle='--', label='threshold')
            handles, labels = plt.gca().get_legend_handles_labels()
            by_label = dict(zip(labels, handles))
            plt.legend(by_label.values(), by_label.keys())
        
        excluded_descs = [key for cue in excluded_cues for key,value in move_id.items() if value==cue]
        print(f"Excluded annotations: {excluded_descs}")
        print(f"Excluded times: {[round(t,2) for t in excluded_cues_time]}")
        print("Check movement onset annotations. Close plot to continue...")
        
        # Translate excluded timestamps to eeg_times
        excluded_cues_time_eeg = []
        for t in excluded_cues_time:
            idx_closest = np.argmin(np.abs(eeg_times - t))
            excluded_cues_time_eeg.append(eeg_times[idx_closest])
        self.excluded_annots_moves.extend(excluded_descs)
        self.excluded_annots_times.extend(excluded_cues_time_eeg)
        self.number_of_excluded_trials += len(excluded_descs)
        
        # Translate movement and cue onset times from accel_times to eeg_times
        onsets_eeg = []
        descs = []
        durations = []
        for cue, t in zip(cue_move_onsets, cue_move_onsets_time):
            idx_closest = np.argmin(np.abs(eeg_times - t))
            onsets_eeg.append(eeg_times[idx_closest])
            descs.append(str(cue))
            durations.append(1/fs)
        
        # Create movement annotations
        annotations_cue_move = mne.Annotations(onset=onsets_eeg, duration=durations, description=descs)
        self.raw.set_annotations(annotations_cue_move)
        n_detected = len(cue_move_onsets) // 2
        self.count_trials('movement_onset_detection', len(cue_onsets), n_detected,
                          failed_baseline=failed_baseline, failed_threshold=failed_threshold,
                          threshold_factor=float(k), threshold=float(thresh),
                          baseline_window_seconds=[-2, -1], roi_window_seconds=[-1, 2.5])
        self.count_trials('onset_annotation_storage', n_detected,
                          sum(a['description'] == str(move_id['grasp_onset']) for a in self.raw.annotations))
        
        self.log_step('annotate_move_onset')


    def perform_ica(self, plot_raw=False):
        """
        Perform ICA for eye artifact removal.
        Input:
            plot_comparison (bool): Whether to plot the raw signal before/after ICA for comparison
        """
        # Remove slow drifts and apply CAR (only for ICA)
        filt_raw = self.raw.copy().filter(l_freq=1.0, h_freq=None)
        # Cut the first 3s where there are strong artifacts from filtering
        filt_raw_trimmed = filt_raw.copy().crop(tmin=3.0)
        picks_eeg = mne.pick_types(filt_raw.info, eeg=True, eog=False, bio=False, misc=False)

        # Fit ICA
        # --- Determine number of PCA components adaptively ---
        target_var = 0.998   # high explained variance
        min_comps  = 20      # never below this
        max_comps  = 70      # never above this
        
        # Extract EEG data (channels × samples)
        data = filt_raw.get_data(picks=picks_eeg)
        
        # Compute PCA on EEG channels
        pca = PCA(n_components=min(max_comps, len(picks_eeg)))
        pca.fit(data.T)  # sklearn expects shape (n_samples, n_features)
        cumvar = pca.explained_variance_ratio_.cumsum()
        
        # Find smallest number reaching target variance
        n_by_variance = int(np.searchsorted(cumvar, target_var) + 1)
        
        # Enforce bounds
        n_components = max(min_comps, min(n_by_variance, max_comps))
        
        print("\nAdaptive ICA selection:")
        print(f"  PCA suggested: {n_by_variance}")
        print(f"  Using:         {n_components} components "
              f"(target_var={target_var}, bounds={min_comps}-{max_comps})")
        
        # --- Fit ICA ---
        ica = ICA(n_components=n_components,
                  method="picard",
                  max_iter="auto",
                  random_state=42,
                  fit_params=dict(ortho=False, extended=True))
        ica.fit(filt_raw, picks=picks_eeg)

        # Run ICLabel for automatic classification
        print("\nRunning ICLabel classification...")
        ic_labels = label_components(
            mne.set_eeg_reference(filt_raw, "average")[0],
            ica,
            method="iclabel")
        labels = ic_labels["labels"]
        label_probs = ic_labels["y_pred_proba"]

        # Prepare display info
        label_info = [f"{l} ({p:.2f})" for l, p in zip(labels, label_probs)]

        # Print summary
        print("\nICLabel classification results:")
        for i, info in enumerate(label_info):
            print(f"  IC {i:02d}: {info}")

        ica.exclude = []
        # Automatically mark components likely to be EOG (eye)
        auto_eog = [i for i, lab in enumerate(labels) if lab == "eye"]
        print(f"\nICs classified as 'eye' by ICLabel: {auto_eog}")

        # find which ICs match the EOG pattern, set threshold so that at least 2 components are excluded
        num_excluded = 0
        max_ic = 2
        z_thresh = 3.5
        z_step = 0.1
        eog_picks = mne.pick_types(self.raw.info, eog=True)
        eog_ch_names = [self.raw.ch_names[p] for p in eog_picks]
        while num_excluded < max_ic:
            eog_indices, eog_scores = ica.find_bads_eog(
                filt_raw_trimmed, ch_name=eog_ch_names, threshold=z_thresh)
            num_excluded = len(eog_indices)
            z_thresh -= z_step

        # Merge both detections
        ica.exclude = list(set(auto_eog + eog_indices))
        print(f"\nInitial automated exclusion (EOG + ICLabel): {ica.exclude}")

        # Allow manual inspection
        print("\n####################################################\n")
        print("Inspect ICA results: Click to (un)mark components for exclusion.")
        print("Close the plot to confirm your selection.\n")

        # Plot and allow manual selection
        # ica.plot_scores(eog_scores)  # Barplots of the scores per IC
        ica.plot_components()  # Topoplots
        ica.plot_sources(filt_raw, show_scrollbars=False, block=True)  # ICs Timeseries

        print(f"Final components marked for exclusion: {ica.exclude}")
        self.processing_details['ica_excluded_components'] = list(ica.exclude)
        self.processing_details['ica_random_state'] = 42
        print("\n####################################################\n")

        # --- Apply ICA cleaning ---
        ica.apply(self.raw)

        self.log_step("perform_ica")

        if plot_raw:
            print("Check if EOG artifacts were removed. Close the plot to continue.")
            self.raw.plot(scalings="auto",
                          picks=["eeg", "eog"],
                          n_channels=len(self.raw.ch_names),
                          duration=10,
                          block=True)

    def create_epochs(self, before, after):
        """
        Creates epochs centered around movement onset.
        Input:
            before (float): Time in seconds before movement onset to include in the epoch
            after (float): Time in seconds after movement onset to include in the epoch
        Output:
            epochs (array (n_trials, n_chans, timepoints)): Array of movement epochs centered around movement onset
            events (array (n_trials, timepoints)): Array indicating movement onset (2) and cue onset (1)
            move_types (array): List specifying the movement class for each epoch
        """
        fs = self.raw.info["sfreq"]
        move_id = self.movement_id
        onset_values = {val for key, val in move_id.items() if "onset" in key}
        onset_descriptions = {str(value) for value in onset_values}
        n_onset_annotations = sum(
            a["description"] in onset_descriptions
            and a["description"] in self.event_id
            for a in self.raw.annotations)
        descs_array = self._annot_descs_to_array()
        n_mapped = int(np.isin(descs_array, list(onset_values)).sum())
        self.count_trials("onset_sample_mapping", n_onset_annotations, n_mapped,
                          reason="eligible onsets lost in existing annotation-to-sample mapping")
        data_eeg = self.raw.get_data(picks="eeg")
        chnames_epochs = [self.raw.ch_names[i]
                          for i in mne.pick_types(self.raw.info, eeg=True, eog=False, bio=False)]
        chnames_epochs.append("cue_move_onset")
        move_onset_codes = [val for key, val in move_id.items() if "onset" in key]
        cue_onset_codes = [val for key, val in move_id.items() if "onset" not in key]

        before = int(before * fs)
        after = int(after * fs)
        epochs = []
        events = []
        move_types = []
        onset_samples = []
        excluded = 0
        for idx, desc in enumerate(descs_array):
            if desc == 0:
                continue
            if desc in move_onset_codes:
                key = next(k for k, v in move_id.items() if v == desc)
                start = idx - before
                end = idx + after
                if (end > data_eeg.shape[1]) or (start < 0):
                    excluded += 1
                    continue
                move_types.append(key[:-6])
                onset_samples.append(idx)
                epoch = data_eeg[:, start:end]
                epoch_events = descs_array[start:end].copy()
                for i, a in enumerate(epoch_events.copy()):
                    if a in move_onset_codes:  # movement onset
                        epoch_events[i] = 1
                    elif a in cue_onset_codes:  # cue onset
                        epoch_events[i] = 0
                epochs.append(epoch)
                events.append(epoch_events)
        
        if len(epochs) != 0:
            epochs = np.stack(epochs, axis=0)
            events = np.stack(events, axis=0)
        else:
            # Keep valid dimensions even when all candidate epochs are excluded.
            epochs = np.empty((0, data_eeg.shape[0], before + after))
            events = np.empty((0, before + after), dtype=int)
        move_types = np.array(move_types)
        self.epochs = epochs
        self.events = events
        self.move_types = move_types
        self.epoch_onset_samples = np.array(onset_samples, dtype=int)
        self.trial_interpolated_channels = [self.interpolation_channels() for _ in epochs]
        self.number_of_excluded_trials += excluded
        self.count_trials("epoch_boundaries", n_mapped, len(epochs))
        self.log_step("create_epochs")

        return epochs, events, move_types

    def reject_trials(self, stds_chan, thresh_std=5, thresh_amp=8, plot_bad_trials=False):
        """
        Rejects channels based on the channel-wise standard deviation of all trials.
        Input:
            stds_chan (array (chans)): Standard deviation per channel across trials and timepoints
            thresh_std (int/float): Threshold for std-based trial rejection
            thresh_amp (int/float): Threshold for amplitude-based trial rejection
            plot_bad_trials (bool): Whether to plot the rejected trials
        """
        epochs = self.epochs
        events = self.events
        move_types = self.move_types

        stds_chan_trials = np.std(epochs, axis=2)  # std per channel and trials across timepoints
        # Reject trial if...
        # ... its std in any channel is larger than X times the channel's overall std
        bad_std = np.any(stds_chan_trials > thresh_std * stds_chan, axis=1)
        # ... any channel value is above X times the channel's overall std
        bad_amp = np.any(np.any(np.abs(epochs) > thresh_amp * stds_chan[None, :, None], axis=2), axis=1)
        # Get indices of trials to reject
        bad_trials_inds = np.where(bad_std | bad_amp)[0]
        self.count_trials("artifact_rejection", len(epochs), len(epochs) - len(bad_trials_inds),
                          failed_sd=int(bad_std.sum()), failed_amplitude=int(bad_amp.sum()),
                          failed_both=int((bad_std & bad_amp).sum()),
                          rejected_indices=bad_trials_inds.tolist())
        print(f"Number of bad epochs: {len(bad_trials_inds)} / {len(epochs)}")
        print("Movement types of bad epochs:")
        print(f"{move_types[bad_trials_inds]}")

        if plot_bad_trials and len(bad_trials_inds):
            print("Check the rejected trials. Close the plot to continue.")
            info = mne.create_info(self.ch_names_eeg,
                                   self.raw.info["sfreq"],
                                   self.raw.get_channel_types(picks="eeg"))
            epochs_mne = mne.EpochsArray(epochs, info)
            bad_epochs = epochs_mne[bad_trials_inds]
            if np.array(bad_epochs).size == 0:
                print("No bad epochs to plot")
            else:
                bad_epochs.plot(n_epochs=10,
                                n_channels=len(self.ch_names_eeg),
                                scalings="auto",
                                title="Bad Trials",
                                block=True)

        excluded_trials_moves = move_types[bad_trials_inds]
        self.number_of_excluded_trials += len(bad_trials_inds)
        self.excluded_trials_moves.extend(excluded_trials_moves.tolist())
        # Delete rejected epochs
        self.epochs = np.delete(epochs, bad_trials_inds, axis=0)
        self.events = np.delete(events, bad_trials_inds, axis=0)
        self.move_types = np.delete(move_types, bad_trials_inds, axis=0)
        keep = np.ones(len(epochs), dtype=bool)
        keep[bad_trials_inds] = False
        self.epoch_onset_samples = self.epoch_onset_samples[keep]
        self.trial_interpolated_channels = [
            channels for channels, retained in zip(self.trial_interpolated_channels, keep) if retained]
        self.log_step("reject_trials")

    def expand_channel_layout(self, all_chans):
        """
        Maps the EEG epochs to the large channel layout containing all channels from all experiments.
        Channels not present in this dataset are filled with NaN values.
        Input:
            all_chans (list): Names of channels in the large layout
        """
        exp_chans = self.ch_names_eeg
        epochs = self.epochs
        n_trials, _, n_times = epochs.shape
        n_all_chans = len(all_chans)

        # Initialize expanded epochs
        expanded_epochs = np.full((n_trials, n_all_chans, n_times), np.nan, dtype=float)

        # Map epochs into expanded epochs
        for i, ch in enumerate(exp_chans):
            if ch in all_chans:
                idx = all_chans.index(ch)
                expanded_epochs[:, idx, :] = epochs[:, i, :]
            else:
                raise Exception(f"Channel {ch} not found in all_channels")

        self.epochs = expanded_epochs
        self.log_step("expand_channel_layout")
