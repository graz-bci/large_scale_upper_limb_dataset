# Process original recordings and export EEG epochs.
# Edit participant, source/output paths and recording selections below.

import os
import sys
import json
import h5py as hdf
import numpy as np
import matplotlib.pyplot as plt

os.environ.setdefault("MNE_LOGGING_LEVEL", "WARNING")
import mne
import pyxdf
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_processing import PreprocessedData

mne.set_log_level("WARNING")
# TODO: Set the output participant number; input filenames are configured independently.
sub_nr = 25
show_plots = False
pilot = False  # True automatically accepts runs/participants.
# TODO: Set the input folder and paradigm/eye-rest .xdf filenames.
# Paradigm streams: BrainVision RDA, MoCap (including x/y channels), and
# BrainClick_paradigm_markers (hand-closing cue code 90).
# Eye/rest streams: BrainVision RDA and eyeblock-marker (active-rest marker 1).
# EEG streams must retain channel metadata and their trailing marker channel;
# the first four retained channels are EOG. All streams require original timestamps.
input_dir = ""
paradigm_filename = ""
rest_filename = ""
# TODO: Set the run identifiers for metadata; these are independent of filenames.
paradigm_run = 1
rest_run = 1
# TODO: Set the output folder and HDF5 filename (including .hdf5 or .h5).
# Accepted participants/sessions are appended to this file; choose a separate file for pilots.
output_dir = ""
output_filename = ""
# TODO: Set the path to the supplied all_channels.txt (one output EEG channel name per line).
channel_names_path = ""

# Epoch window in seconds and output sampling frequency in Hz.
before, after = 3, 5
fs_new = 256
trial_len_samples = int(before * fs_new) + int(after * fs_new)
experiment_id = "G"
sub_id = experiment_id + str(sub_nr).zfill(2)
source_root = Path(input_dir).expanduser()
path_paradigm = str(source_root / paradigm_filename)
path_sgeyesub = str(source_root / rest_filename)
output_root = Path(output_dir).expanduser()
output_root.mkdir(parents=True, exist_ok=True)
output_file = output_root / output_filename
all_chans = np.loadtxt(Path(channel_names_path).expanduser(), dtype=str).tolist()
streams_paradigm, header_paradigm = pyxdf.load_xdf(path_paradigm)
streams_sgeyesub, header_sgeyesub = pyxdf.load_xdf(path_sgeyesub)
streamnames_paradigm = []
for i in range(len(streams_paradigm)):
    name = streams_paradigm[i]["info"]["name"][0]
    streamnames_paradigm.append(name)
streamnames_sgeyesub = []
for i in range(len(streams_sgeyesub)):
    name = streams_sgeyesub[i]["info"]["name"][0]
    streamnames_sgeyesub.append(name)
eeg_data_paradigm = streams_paradigm[streamnames_paradigm.index("BrainVision RDA")]["time_series"].T
eeg_time_paradigm = streams_paradigm[streamnames_paradigm.index("BrainVision RDA")]["time_stamps"]
eeg_data_paradigm = eeg_data_paradigm[:-1, :]
mocap_data_paradigm = streams_paradigm[streamnames_paradigm.index("MoCap")]["time_series"].T
mocap_time_paradigm = streams_paradigm[streamnames_paradigm.index("MoCap")]["time_stamps"]
marker_paradigm = np.squeeze(
    streams_paradigm[streamnames_paradigm.index("BrainClick_paradigm_markers")]["time_series"]
)
marker_time_paradigm = streams_paradigm[streamnames_paradigm.index("BrainClick_paradigm_markers")][
    "time_stamps"
]
fs_mocap = round(streams_paradigm[streamnames_paradigm.index("MoCap")]["info"]["effective_srate"])
fs = round(
    streams_paradigm[streamnames_paradigm.index("BrainVision RDA")]["info"]["effective_srate"]
)
eeg_data_sgeyesub = streams_sgeyesub[streamnames_sgeyesub.index("BrainVision RDA")]["time_series"].T
eeg_time_sgeyesub = streams_sgeyesub[streamnames_sgeyesub.index("BrainVision RDA")]["time_stamps"]
eeg_data_sgeyesub = eeg_data_sgeyesub[:-1, :]
marker_sgeyesub = np.squeeze(
    streams_sgeyesub[streamnames_sgeyesub.index("eyeblock-marker")]["time_series"].T
)
marker_time_sgeyesub = streams_sgeyesub[streamnames_sgeyesub.index("eyeblock-marker")][
    "time_stamps"
]
ch_location_paradigm = streams_paradigm[streamnames_paradigm.index("BrainVision RDA")]["info"][
    "desc"
][0]["channels"][0]["channel"]
ch_names_paradigm = [i["label"][0] for i in ch_location_paradigm][:-1]
ch_location_sgeyesub = streams_sgeyesub[streamnames_sgeyesub.index("BrainVision RDA")]["info"][
    "desc"
][0]["channels"][0]["channel"]
ch_names_sgeyesub = [i["label"][0] for i in ch_location_sgeyesub][:-1]
ch_location_mocap = streams_paradigm[streamnames_paradigm.index("MoCap")]["info"]["desc"][0][
    "channels"
][0]["channel"]
ch_names_mocap = [i["label"][0] for i in ch_location_mocap]
ch_types = ["eog"] * 4 + ["eeg"] * (len(ch_names_paradigm) - 4)
ch_names_eeg_paradigm = [n for n, t in zip(ch_names_paradigm, ch_types) if t == "eeg"]
ch_names_eeg_sgeyesub = [n for n, t in zip(ch_names_sgeyesub, ch_types) if t == "eeg"]
t0_paradigm = min(eeg_time_paradigm[0], mocap_time_paradigm[0], marker_time_paradigm[0])
t0_sgeyesub = min(eeg_time_sgeyesub[0], marker_time_sgeyesub[0])
eeg_time_paradigm = eeg_time_paradigm - t0_paradigm
mocap_time_paradigm = mocap_time_paradigm - t0_paradigm
marker_time_paradigm = marker_time_paradigm - t0_paradigm
eeg_time_sgeyesub = eeg_time_sgeyesub - t0_sgeyesub
marker_time_sgeyesub = marker_time_sgeyesub - t0_sgeyesub
movement_id = {"hand_closing": 90, "hand_closing_onset": 900}
event_id_move = {"90": 90, "900": 900}
rest_id = {"active_rest_onset": 1}
event_id_rest = {"1": 1}
info_paradigm = mne.create_info(ch_names=ch_names_paradigm, sfreq=fs, ch_types=ch_types)
info_sgeyesub = mne.create_info(ch_names=ch_names_sgeyesub, sfreq=fs, ch_types=ch_types)
notch_freqs = [50, 100]
bp_low = 0.5
bp_high = 90
k = 3.5
raw_mne_movements = mne.io.RawArray(data=eeg_data_paradigm, info=info_paradigm)
raw_mne_rest = mne.io.RawArray(data=eeg_data_sgeyesub, info=info_sgeyesub)
raw_move = PreprocessedData(
    raw_mne_movements,
    experiment=experiment_id,
    subject=sub_id,
    session=1,
    run=paradigm_run,
    event_id=event_id_move,
    movement_id=movement_id,
    ch_names_eeg=ch_names_eeg_paradigm,
    eeg_times=eeg_time_paradigm,
    mocap_data=mocap_data_paradigm,
    mocap_times=mocap_time_paradigm,
    ch_names_mocap=ch_names_mocap,
    fs_mocap=fs_mocap,
)
raw_rest = PreprocessedData(
    raw_mne_rest,
    experiment=experiment_id,
    subject=sub_id,
    session=1,
    run=rest_run,
    event_id=event_id_rest,
    movement_id=rest_id,
    ch_names_eeg=ch_names_eeg_sgeyesub,
    eeg_times=eeg_time_sgeyesub,
)
raw_move.set_montage("standard_1005")
raw_rest.set_montage("standard_1005")
scaling = 1e-06
raw_move.scale_data(scaling)
raw_rest.scale_data(scaling)
raw_move.filter_data(notch_freqs, bp_low, bp_high)
raw_rest.filter_data(notch_freqs, bp_low, bp_high)
raw_move.interpolate_bad_chans(bp_low, bp_high, k, plot_psd=show_plots, plot_timeseries=show_plots)
raw_rest.interpolate_bad_chans(bp_low, bp_high, k, plot_psd=show_plots, plot_timeseries=show_plots)
raw_move.resample_causal(fs_new)
raw_rest.resample_causal(fs_new)
raw_move.annotate_move_onset_H(
    marker_paradigm, marker_time_paradigm, k=1 / 20, plot_moves=show_plots
)
raw_rest.annotate_rest_onset_HIJ(marker_sgeyesub, marker_time_sgeyesub)
if show_plots:
    plt.show(block=True)
raw_move.perform_ica(plot_raw=show_plots)
raw_rest.perform_ica(plot_raw=show_plots)
scaling = 1000000.0
raw_move.scale_data(scaling)
raw_rest.scale_data(scaling)
epochs_move, events_move, move_types_moves = raw_move.create_epochs(before, after)
epochs_rest, events_rest, move_types_rest = raw_rest.create_epochs(before, after)
stds_chan_move = np.std(epochs_move, axis=(0, 2))
stds_chan_rest = np.std(epochs_rest, axis=(0, 2))
thresh_std = 5
thresh_amp = 8
raw_move.reject_trials(stds_chan_move, thresh_std, thresh_amp, plot_bad_trials=show_plots)
raw_rest.reject_trials(stds_chan_move, thresh_std, thresh_amp, plot_bad_trials=show_plots)
raw_move.expand_channel_layout(all_chans)
raw_rest.expand_channel_layout(all_chans)
rest_moves = ["active_rest"]
grasp_moves = ["hand_closing"]
move_names_rest = []
move_names_grasp = []
epochs_rest = []
epochs_grasp = []
events_rest = []
events_grasp = []
interpolated_rest = []
interpolated_grasp = []
for r in [raw_move, raw_rest]:
    for i, move in enumerate(r.move_types):
        move = str(move)
        if move in rest_moves:
            epochs_rest.append(r.epochs[i, :, :])
            events_rest.append(r.events[i, :])
            move_names_rest.append(move)
            interpolated_rest.append(json.dumps(r.trial_interpolated_channels[i]))
        elif move in grasp_moves:
            epochs_grasp.append(r.epochs[i, :, :])
            events_grasp.append(r.events[i, :])
            move_names_grasp.append(move)
            interpolated_grasp.append(json.dumps(r.trial_interpolated_channels[i]))
        else:
            raise Exception(f"{move}: Trial does not belong to any of the movement classes")
epochs_rest = (
    np.stack(epochs_rest, axis=0)
    if epochs_rest
    else np.empty((0, len(all_chans), trial_len_samples))
)
epochs_grasp = (
    np.stack(epochs_grasp, axis=0)
    if epochs_grasp
    else np.empty((0, len(all_chans), trial_len_samples))
)
events_rest = (
    np.stack(events_rest, axis=0)
    if events_rest
    else np.empty((0, trial_len_samples), dtype=np.int16)
)
events_grasp = (
    np.stack(events_grasp, axis=0)
    if events_grasp
    else np.empty((0, trial_len_samples), dtype=np.int16)
)
epochs_rest = epochs_rest.astype(np.float32)
epochs_grasp = epochs_grasp.astype(np.float32)
str_dtype = hdf.string_dtype(encoding="utf-8")
attribute_rest = {
    "Participant ID": sub_id,
    "Movement Group": "Rest",
    "Movement Details": np.array(move_names_rest, dtype=str_dtype),
    "Interpolated Channels": np.array(interpolated_rest, dtype=str_dtype),
}
attribute_grasp = {
    "Participant ID": sub_id,
    "Movement Group": "Hand Movement",
    "Movement Details": np.array(move_names_grasp, dtype=str_dtype),
    "Interpolated Channels": np.array(interpolated_grasp, dtype=str_dtype),
}
while True:
    answer = (
        "y"
        if pilot
        else input(
            "\n\n++++++++++ Use and save this participant for the dataset? ++++++++++\n(y/n): "
        )
    )
    if answer.lower() == "y":
        print("Saving and proceeding...\n")
        with hdf.File(output_file, "a") as file:
            attribute_file = {
                "Experiment ID": experiment_id,
                "Reference": "Right Mastoid",
                "GND": "FPz",
                "Channel Names (standard_1005)": np.array(all_chans, dtype=str_dtype),
                "Sampling Frequency (Hz)": fs_new,
                "Event Codes": [0, 1],
                "Event Codes Meanings": np.array(["None", "Movement onset"], dtype=str_dtype),
                "Notch Filter Frequencies (Hz)": np.array(notch_freqs),
                "Bandpass Filter Frequencies (Hz)": np.array([bp_low, bp_high]),
            }
            for key, val in attribute_file.items():
                file.attrs[key] = val
            grp_part = file.create_group(f"Participant_{sub_id}", track_order=True)
            grp_part.attrs["Acceptance Status"] = "pending_pilot" if pilot else "accepted"

            def write_movement(group, epochs, events, attrs):
                group.create_dataset(
                    "eeg_data",
                    data=epochs,
                    compression="gzip",
                    compression_opts=5,
                    shuffle=True,
                    dtype=np.float32,
                )
                group.create_dataset(
                    "events",
                    data=events.astype(np.int16),
                    compression="gzip",
                    compression_opts=5,
                    shuffle=True,
                )
                if (
                    not len(epochs)
                    == len(events)
                    == len(attrs["Movement Details"])
                    == len(attrs["Interpolated Channels"])
                ):
                    raise ValueError("Trial metadata alignment failure")
                for key, val in attrs.items():
                    group.attrs[key] = val

            if len(epochs_rest):
                write_movement(
                    grp_part.create_group("Rest", track_order=True),
                    epochs_rest,
                    events_rest,
                    attribute_rest,
                )
            if len(epochs_grasp):
                write_movement(
                    grp_part.create_group("Hand Movement", track_order=True),
                    epochs_grasp,
                    events_grasp,
                    attribute_grasp,
                )
        print("\n\n+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-")
        print("          Final report:")
        print(f"Trials rest: {len(epochs_rest)}")
        print(f"Trials grasp: {len(epochs_grasp)}")
        print("+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-\n\n")
        break
    elif answer.lower() == "n":
        print("Skipping this participant...\n")
        print("\n\n+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-")
        print("          Final report:")
        print("+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-\n\n")
        break
    else:
        print("Invalid input, please enter 'y' or 'n'.\n")
