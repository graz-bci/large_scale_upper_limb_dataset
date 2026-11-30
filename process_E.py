# Process original recordings and export EEG epochs.
# Edit participant, source/output paths and recording selections below.

import os
import sys
from pathlib import Path
import json

os.environ.setdefault("MNE_LOGGING_LEVEL", "WARNING")
import biosig
import mne
import h5py as hdf
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_processing import PreprocessedData

mne.set_log_level("WARNING")
# TODO: Set the output participant number; input filenames are configured independently.
sub_nr = 15
show_plots = True
pilot = False  # True automatically accepts runs/participants.
# TODO: Set the input folder and the movement/rest .gdf filenames relative to it.
# List entries may include subfolders. Set rest_filenames=[] to omit passive-rest files.
# Expected layout: 61 EEG + 3 EOG channels followed by auxiliary channels.
# Movement files require Joystick Button-2, thumb_index and index_near channels,
# movement cue 1638 and condition codes 17-20. Rest files require start/end markers
# 786/33536 and glove channels thumb_index, index_near, middle_ring, ring_little, litte_near.
input_dir = ""
movement_filenames = [""]
rest_filenames = [""]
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
mne.set_log_level("WARNING")
experiment_id = "E"
sub_id = f"E{sub_nr:02d}"
source_root = Path(input_dir).expanduser()
movement_files = [source_root / filename for filename in movement_filenames]
rest_files = [source_root / filename for filename in rest_filenames]
output_root = Path(output_dir).expanduser()
output_root.mkdir(parents=True, exist_ok=True)
output_file = output_root / output_filename
all_chans = np.loadtxt(Path(channel_names_path).expanduser(), dtype=str).tolist()
notch_freqs, bp_low, bp_high = ([50, 100], 0.5, 90)
movement_id = {
    "move_cue": 1638,
    "palmar_grasp_reaching": 17,
    "pincer_grasp_reaching": 18,
    "lateral_grasp_reaching": 19,
    "active_rest": 20,
    "palmar_grasp_reaching_onset": 170,
    "pincer_grasp_reaching_onset": 180,
    "lateral_grasp_reaching_onset": 190,
    "active_rest_onset": 200,
}
event_id_move = {
    "1638": 1638,
    "17": 17,
    "18": 18,
    "19": 19,
    "20": 20,
    "170": 170,
    "180": 180,
    "190": 190,
    "200": 200,
}
rest_id = {"start": 786, "end": 33536, "passive_rest_onset": 3}
event_id_rest = {"786": 786, "33536": 33536, "1": 1, "3": 3}
raws_rest = []
for r, path in enumerate(rest_files):
    stream_name = f"rest_run_{r}"
    print("\n\n#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#")
    print(f"Starting processing for subject {sub_nr} REST run {r}")
    print("#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#\n\n")
    print(f"Source recording: {path.name} ({stream_name})")
    raw_data = mne.io.read_raw_gdf(path, preload=True)
    raw_data._data = biosig.data(str(path)).T
    ch_names_eeg = raw_data.ch_names[:61]
    raw_rest = PreprocessedData(
        raw_data,
        experiment=experiment_id,
        subject=sub_id,
        session=1,
        run=r,
        event_id=event_id_rest,
        movement_id=rest_id,
        ch_names_eeg=ch_names_eeg,
    )
    eog_inds = np.arange(61, 64)
    other_inds = np.arange(64, 89)
    raw_rest.correct_chan_names_types(eog_inds=eog_inds, other_inds=other_inds)
    nan_chs = raw_rest.crop_nan()
    scaling = 1e-06
    raw_rest.scale_data(scaling)
    notch_freqs = [50, 100]
    bp_low = 0.5
    bp_high = 90
    raw_rest.filter_data(notch_freqs, bp_low, bp_high)
    k = 3.5
    interpolated_chans = raw_rest.interpolate_bad_chans(bp_low, bp_high, k, plot_psd=show_plots)
    raw_rest.resample_causal(fs_new)
    move_chan_names = ["thumb_index", "index_near", "middle_ring", "ring_little", "litte_near"]
    raw_rest.annotate_rest_onset_F(
        move_chan_names, before=before, after=after, plot_moves=show_plots
    )
    if show_plots:
        plt.show(block=True)
    raw_rest.perform_ica(plot_raw=show_plots)
    scaling = 1000000.0
    raw_rest.scale_data(scaling)
    epochs_rest, events_rest, move_types_rest = raw_rest.create_epochs(before, after)
    while True:
        answer = (
            "y"
            if pilot
            else input("\n\n++++++++++ Use and save this run for the dataset? ++++++++++ \n(y/n): ")
            .strip()
            .lower()
        )
        if answer.lower() == "y":
            print("Saving and proceeding...\n")
            raws_rest.append(raw_rest)
            break
        elif answer == "n":
            print("Skipping this run...\n")
            break
        else:
            print("Invalid input, please enter 'y' or 'n'.\n")
epochs_rest_all = []
if len(raws_rest) != 0:
    for r in raws_rest:
        epochs_rest_all.append(r.epochs)
    epochs_rest_all = np.concatenate(epochs_rest_all, axis=0)
    stds_chan_rest = (
        np.std(epochs_rest_all, axis=(0, 2)) if len(epochs_rest_all) else np.full(61, np.nan)
    )
    thresh_std = 5
    thresh_amp = 8
    for r in raws_rest:
        r.reject_trials(stds_chan_rest, thresh_std, thresh_amp, plot_bad_trials=False)
        r.expand_channel_layout(all_chans)
raws = []
for r, path in enumerate(movement_files):
    stream_name = f"movement_run_{r}"
    print(f"Source recording: {path.name} ({stream_name})")
    print("\n\n#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#")
    print(f"Starting processing for subject {sub_nr} run {r}")
    print("#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#\n\n")
    raw_data = mne.io.read_raw_gdf(path, preload=True)
    raw_data._data = biosig.data(str(path)).T
    ch_names_eeg = raw_data.ch_names[:61]
    raw_move = PreprocessedData(
        raw_data,
        experiment=experiment_id,
        subject=sub_id,
        session=1,
        run=r,
        event_id=event_id_move,
        movement_id=movement_id,
        ch_names_eeg=ch_names_eeg,
    )
    eog_inds = np.arange(61, 64)
    other_inds = np.arange(64, 89)
    raw_move.correct_chan_names_types(eog_inds=eog_inds, other_inds=other_inds)
    nan_chs = raw_move.crop_nan()
    scaling = 1e-06
    raw_move.scale_data(scaling)
    notch_freqs = [50, 100]
    bp_low = 0.5
    bp_high = 90
    raw_move.filter_data(notch_freqs, bp_low, bp_high)
    k = 3.5
    interpolated_chans = raw_move.interpolate_bad_chans(bp_low, bp_high, k, plot_psd=show_plots)
    raw_move.resample_causal(fs_new)
    raw_move.annotate_move_onset_F(ch_name_button="Joystick Button-2", plot_moves=show_plots)
    if show_plots:
        plt.show(block=True)
    raw_move.perform_ica(plot_raw=show_plots)
    scaling = 1000000.0
    raw_move.scale_data(scaling)
    epochs_move, events_move, move_types_move = raw_move.create_epochs(before, after)
    while True:
        answer = (
            "y"
            if pilot
            else input("\n\n++++++++++ Use and save this run for the dataset? ++++++++++ \n(y/n): ")
            .strip()
            .lower()
        )
        if answer.lower() == "y":
            print("Saving and proceeding...\n")
            raws.append(raw_move)
            break
        elif answer == "n":
            print("Skipping this run...\n")
            break
        else:
            print("Invalid input, please enter 'y' or 'n'.\n")
epochs_move_all = []
for r in raws:
    epochs_move_all.append(r.epochs)
epochs_move_all = (
    np.concatenate(epochs_move_all, axis=0)
    if epochs_move_all
    else np.empty((0, 61, trial_len_samples))
)
stds_chan_move = (
    np.std(epochs_move_all, axis=(0, 2)) if len(epochs_move_all) else np.full(61, np.nan)
)
thresh_std = 5
thresh_amp = 8
for r in raws:
    r.reject_trials(stds_chan_move, thresh_std, thresh_amp, plot_bad_trials=False)
    r.expand_channel_layout(all_chans)
if len(raws_rest):
    raws.extend(raws_rest)
rest_moves = ["active_rest", "passive_rest"]
reach_grasp_moves = ["palmar_grasp_reaching", "pincer_grasp_reaching", "lateral_grasp_reaching"]
move_names_rest = []
move_names_reach_grasp = []
epochs_rest = []
epochs_reach_grasp = []
events_rest = []
events_reach_grasp = []
interpolated_rest, interpolated_reach_grasp = ([], [])
for r in raws:
    for i, move in enumerate(r.move_types):
        move = str(move)
        if move in rest_moves:
            epochs_rest.append(r.epochs[i, :, :])
            events_rest.append(r.events[i, :])
            move_names_rest.append(move)
            interpolated_rest.append(json.dumps(r.trial_interpolated_channels[i]))
        elif move in reach_grasp_moves:
            epochs_reach_grasp.append(r.epochs[i, :, :])
            events_reach_grasp.append(r.events[i, :])
            move_names_reach_grasp.append(move)
            interpolated_reach_grasp.append(json.dumps(r.trial_interpolated_channels[i]))
        else:
            raise Exception("Trial does not belong to any of the movement classes")
if not epochs_rest and (not epochs_reach_grasp):
    print("No retained trials; no participant exported.")
    raise SystemExit()
epochs_rest = (
    np.stack(epochs_rest, axis=0)
    if epochs_rest
    else np.empty((0, len(all_chans), trial_len_samples))
)
epochs_reach_grasp = (
    np.stack(epochs_reach_grasp, axis=0)
    if epochs_reach_grasp
    else np.empty((0, len(all_chans), trial_len_samples))
)
events_rest = np.stack(events_rest, axis=0) if events_rest else np.empty((0, trial_len_samples))
events_reach_grasp = (
    np.stack(events_reach_grasp, axis=0) if events_reach_grasp else np.empty((0, trial_len_samples))
)
epochs_rest = epochs_rest.astype(np.float32)
epochs_reach_grasp = epochs_reach_grasp.astype(np.float32)
str_dtype = hdf.string_dtype(encoding="utf-8")
attribute_rest = {
    "Participant ID": sub_id,
    "Movement Group": "Rest",
    "Movement Details": np.array(move_names_rest, dtype=str_dtype),
    "Interpolated Channels": np.array(interpolated_rest, dtype=str_dtype),
}
attribute_reach_grasp = {
    "Participant ID": sub_id,
    "Movement Group": "Arm and Hand Movement",
    "Movement Details": np.array(move_names_reach_grasp, dtype=str_dtype),
    "Interpolated Channels": np.array(interpolated_reach_grasp, dtype=str_dtype),
}
with hdf.File(output_file, "a") as file:
    attribute_file = {
        "Experiment ID": experiment_id,
        "Reference": "Right Earlobe",
        "GND": "AFz",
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
        if (
            not len(epochs)
            == len(events)
            == len(attrs["Movement Details"])
            == len(attrs["Interpolated Channels"])
        ):
            raise ValueError("E trial metadata alignment failure")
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
        for key, val in attrs.items():
            group.attrs[key] = val

    if len(epochs_rest):
        write_movement(
            grp_part.create_group("Rest", track_order=True),
            epochs_rest,
            events_rest,
            attribute_rest,
        )
    if len(epochs_reach_grasp):
        write_movement(
            grp_part.create_group("Arm and Hand Movement", track_order=True),
            epochs_reach_grasp,
            events_reach_grasp,
            attribute_reach_grasp,
        )
print("\n\n+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-")
print("          Final report:")
print(f"Trials rest: {len(epochs_rest)}")
print(f"Trials reach and grasp: {len(epochs_reach_grasp)}")
print("+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-\n\n")
