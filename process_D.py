# Process original recordings and export EEG epochs.
# Edit participant, source/output paths and recording selections below.

import os
import sys
from pathlib import Path

os.environ.setdefault("MNE_LOGGING_LEVEL", "WARNING")
import mne
import h5py as hdf
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_processing import PreprocessedData
import json

# TODO: Set the output participant number; input filenames are configured independently.
sub_nr = 20
show_plots = False
pilot = False  # True automatically accepts runs/participants.
# TODO: Set the folder and EEGLAB .set filenames for paradigm and eye/rest recordings.
# Keep any accompanying .fdt data files accessible beside their .set files.
# Paradigm layout: 4 EOG, 60 EEG, 5 bio and 2 misc channels (including vx/vy motion).
# Eye/rest layout: 4 EOG + 60 EEG channels. Preserve the original annotations:
# reaching cues 1300/2300 and the active-rest marker 1 with its surrounding markers.
input_dir = ""
paradigm_filename = ""
rest_filename = ""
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
experiment_id = "D"
sub_id = experiment_id + str(sub_nr).zfill(2)
source_root = Path(input_dir).expanduser()
path_paradigm = str(source_root / paradigm_filename)
path_sgeyesub = str(source_root / rest_filename)
output_root = Path(output_dir).expanduser()
output_root.mkdir(parents=True, exist_ok=True)
output_file = output_root / output_filename
all_chans = np.loadtxt(Path(channel_names_path).expanduser(), dtype=str).tolist()
notch_freqs, bp_low, bp_high = ([50, 100], 0.5, 90)
print("\n\n#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#")
print(f"Starting processing for subject {sub_id}")
print("#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#\n\n")
raw_paradigm = mne.io.read_raw_eeglab(path_paradigm, preload=True)
raw_sgeyesub = mne.io.read_raw_eeglab(path_sgeyesub, preload=True)
ch_names_paradigm = raw_paradigm.ch_names
ch_names_sgeyesub = raw_sgeyesub.ch_names
ch_types_paradigm = ["eog"] * 4 + ["eeg"] * 60 + ["bio"] * 5 + ["misc"] * 2
ch_types_sgeyesub = ["eog"] * 4 + ["eeg"] * 60
fs_paradigm = raw_paradigm.info["sfreq"]
fs_sgeyesub = raw_sgeyesub.info["sfreq"]
info_paradigm = mne.create_info(
    ch_names=ch_names_paradigm, sfreq=fs_paradigm, ch_types=ch_types_paradigm
)
info_sgeyesub = mne.create_info(
    ch_names=ch_names_sgeyesub, sfreq=fs_sgeyesub, ch_types=ch_types_sgeyesub
)
raw_paradigm.info = info_paradigm
raw_sgeyesub.info = info_sgeyesub
movement_id = {
    "reaching_outward": 1300,
    "reaching_inward": 2300,
    "reaching_outward_onset": 1301,
    "reaching_inward_onset": 2301,
}
event_id_move = {"1300": 1300, "2300": 2300, "1301": 1301, "2301": 2301}
rest_id = {"active_rest": 1, "active_rest_onset": 10}
event_id_rest = {"10": 10}
ch_names_eeg = [n for n, t in zip(ch_names_paradigm, ch_types_paradigm) if t == "eeg"]
raw_move = PreprocessedData(
    raw=raw_paradigm,
    experiment=experiment_id,
    subject=sub_id,
    session=1,
    event_id=event_id_move,
    movement_id=movement_id,
    ch_names_eeg=ch_names_eeg,
)
raw_rest = PreprocessedData(
    raw=raw_sgeyesub,
    experiment=experiment_id,
    subject=sub_id,
    session=1,
    event_id=event_id_rest,
    movement_id=rest_id,
    ch_names_eeg=ch_names_eeg,
)
raw_move.set_montage("standard_1005")
raw_rest.set_montage("standard_1005")
notch_freqs = [50, 100]
bp_low = 0.5
bp_high = 90
raw_move.filter_data(notch_freqs, bp_low, bp_high)
raw_rest.filter_data(notch_freqs, bp_low, bp_high)
k = 3.5
interpolated_chans_move = raw_move.interpolate_bad_chans(
    bp_low, bp_high, k, plot_psd=show_plots, plot_timeseries=show_plots
)
interpolated_chans_rest = raw_rest.interpolate_bad_chans(
    bp_low, bp_high, k, plot_psd=show_plots, plot_timeseries=show_plots
)
raw_move.resample_causal(fs_new)
raw_rest.resample_causal(fs_new)
vx_chan = 66
vy_chan = 67
k = 1 / 20
raw_move.annotate_move_onset_E(vx_chan, vy_chan, k, plot_moves=show_plots)
raw_rest.annotate_rest_onset_E()
if show_plots:
    plt.show(block=True)
raw_move.perform_ica(plot_raw=show_plots)
raw_rest.perform_ica(plot_raw=show_plots)
scaling = 1000000.0
raw_move.scale_data(scaling)
raw_rest.scale_data(scaling)
epochs_move, events_move, move_types_moves = raw_move.create_epochs(before, after)
epochs_rest, events_rest, move_types_rest = raw_rest.create_epochs(before, after)
if not len(epochs_move):
    raise ValueError("No movement epochs available to compute the original D rejection reference")
stds_chan_move = np.std(epochs_move, axis=(0, 2))
stds_chan_rest = np.std(epochs_rest, axis=(0, 2)) if len(epochs_rest) else None
thresh_std = 5
thresh_amp = 8
raw_move.reject_trials(stds_chan_move, thresh_std, thresh_amp, plot_bad_trials=show_plots)
raw_rest.reject_trials(stds_chan_move, thresh_std, thresh_amp, plot_bad_trials=show_plots)
raw_move.expand_channel_layout(all_chans)
raw_rest.expand_channel_layout(all_chans)
rest_moves = ["active_rest"]
reach_moves = ["reaching_inward", "reaching_outward"]
move_names_rest = []
move_names_reach = []
epochs_rest = []
epochs_reach = []
events_rest = []
events_reach = []
interpolated_rest = []
interpolated_reach = []
for r in [raw_move, raw_rest]:
    for i, move in enumerate(r.move_types):
        move = str(move)
        if move in rest_moves:
            epochs_rest.append(r.epochs[i, :, :])
            events_rest.append(r.events[i, :])
            move_names_rest.append(move)
            interpolated_rest.append(json.dumps(r.trial_interpolated_channels[i]))
        elif move in reach_moves:
            epochs_reach.append(r.epochs[i, :, :])
            events_reach.append(r.events[i, :])
            move_names_reach.append(move)
            interpolated_reach.append(json.dumps(r.trial_interpolated_channels[i]))
        else:
            raise Exception(f"{move}: Trial does not belong to any of the movement classes")
epochs_rest = (
    np.stack(epochs_rest, axis=0)
    if epochs_rest
    else np.empty((0, len(all_chans), trial_len_samples))
)
epochs_reach = (
    np.stack(epochs_reach, axis=0)
    if epochs_reach
    else np.empty((0, len(all_chans), trial_len_samples))
)
events_rest = (
    np.stack(events_rest, axis=0)
    if events_rest
    else np.empty((0, trial_len_samples), dtype=np.int16)
)
events_reach = (
    np.stack(events_reach, axis=0)
    if events_reach
    else np.empty((0, trial_len_samples), dtype=np.int16)
)
epochs_rest = epochs_rest.astype(np.float32)
epochs_reach = epochs_reach.astype(np.float32)
str_dtype = hdf.string_dtype(encoding="utf-8")
attribute_rest = {
    "Participant ID": sub_id,
    "Movement Group": "Rest",
    "Movement Details": np.array(move_names_rest, dtype=str_dtype),
    "Interpolated Channels": np.array(interpolated_rest, dtype=str_dtype),
}
attribute_reach = {
    "Participant ID": sub_id,
    "Movement Group": "Arm Movement",
    "Movement Details": np.array(move_names_reach, dtype=str_dtype),
    "Interpolated Channels": np.array(interpolated_reach, dtype=str_dtype),
}
dataset_path = str(output_root) + "/"
output_name = output_filename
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
        with hdf.File(dataset_path + output_name, "a") as file:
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
            if len(epochs_reach):
                write_movement(
                    grp_part.create_group("Arm Movement", track_order=True),
                    epochs_reach,
                    events_reach,
                    attribute_reach,
                )
        print("\n\n+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-")
        print("          Final report:")
        print(f"Trials rest: {len(epochs_rest)}")
        print(f"Trials reaching: {len(epochs_reach)}")
        print("+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-\n\n")
        break
    elif answer.lower() == "n":
        print("Skipping this participant...\n")
        print("\n\n+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-")
        print("          Final report:")
        print("+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-\n\n")
        break
    else:
        print("Invalid input, please enter 'y', or 'n'.\n")
