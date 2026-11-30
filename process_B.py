# Process original recordings and export EEG epochs.
# Edit participant, source/output paths and recording selections below.

import sys
from pathlib import Path
import json
import mne
import h5py as hdf
import numpy as np
import matplotlib.pyplot as plt
from scipy import io

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_processing import PreprocessedData

# TODO: Set the output participant number; input filenames are configured independently.
sub_nr = 15
show_plots = False
pilot = False  # True automatically accepts runs/participants.
# TODO: Set the input folder and participant .mat filename.
# Expected MATLAB contents: header (channel labels/types and sample_rate),
# signal (channels x samples), and events with codes and sample positions.
# The file contains movement, rest and eye recordings; movement codes are 503587/503588,
# and passive-rest start/end codes are 768/769. Source sampling frequency is 256 Hz.
input_dir = ""
input_filename = ""
# TODO: Set the output folder and HDF5 filename (including .hdf5 or .h5).
# Accepted participants/sessions are appended to this file; choose a separate file for pilots.
output_dir = ""
output_filename = ""
# TODO: Set the path to the supplied all_channels.txt (one output EEG channel name per line).
channel_names_path = ""

# Epoch window in seconds; B keeps the sampling frequency stored in the MATLAB header.
before, after = 3, 5
mne.set_log_level("WARNING")
experiment_id = "B"
sub_id = f"B{sub_nr:02d}"
path = Path(input_dir).expanduser() / input_filename
output_root = Path(output_dir).expanduser()
output_root.mkdir(parents=True, exist_ok=True)
output_file = output_root / output_filename
all_chans = np.loadtxt(Path(channel_names_path).expanduser(), dtype=str).tolist()
notch_freqs, bp_low, bp_high = ([50, 100], 0.5, 90)
print(f"Starting B processing for {sub_id}: {path}")
raw_data = io.loadmat(path, simplify_cells=True)
header = raw_data["header"]
signal = raw_data["signal"]
ch_names = [ch.strip() for ch in header["channels_labels"]]
ch_types = []
for i in range(len(ch_names)):
    if i + 1 in header["channels_eeg"]:
        ch_types.append("eeg")
    elif i + 1 in header["channels_eog"]:
        ch_types.append("eog")
    else:
        ch_types.append("misc")
ch_names_eeg = np.array(ch_names)[np.array(ch_types) == "eeg"]
ch_names_eeg = ch_names_eeg.tolist()
fs = header["sample_rate"]
trial_len_samples = int(before * fs) + int(after * fs)
event_codes = raw_data["events"]["codes"]
event_timings = raw_data["events"]["positions"]
move_types = ["palmar_grasp_reach", "lateral_grasp_reach", "active_rest"]
relevant_moves = {
    "palmar_grasp_reaching_onset": 503587,
    "lateral_grasp_reaching_onset": 503588,
    "passive_rest_onset": 768,
    "passive_rest_offset": 769,
}
movement_id = {
    "palmar_grasp_reaching_onset": 503587,
    "lateral_grasp_reaching_onset": 503588,
    "passive_rest_onset": 768,
}
event_id = {"503587": 503587, "503588": 503588, "768": 768}
info = mne.create_info(ch_names=ch_names, sfreq=fs, ch_types=ch_types)
first_rest = np.where(event_codes == relevant_moves["passive_rest_onset"])[0][0]
last_rest = np.where(event_codes == relevant_moves["passive_rest_offset"])[0][-1]
event_codes_movements = event_codes[:first_rest]
event_timings_movements = event_timings[:first_rest]
event_codes_rest = event_codes[first_rest : last_rest + 1]
event_timings_rest = event_timings[first_rest : last_rest + 1]
signal_movements = signal[:, : event_timings[first_rest]]
signal_rest = []
for i, (code, timing) in enumerate(zip(event_codes_rest, event_timings_rest)):
    if (
        code == relevant_moves["passive_rest_onset"]
        and event_codes_rest[i + 1] == relevant_moves["passive_rest_offset"]
    ):
        signal_rest.append(signal[:, timing : event_timings_rest[i + 1]])
signal_rest = np.concatenate(signal_rest, axis=1)
signal_rest = signal_rest
raw_mne_movements = mne.io.RawArray(signal_movements, info)
raw_mne_rest = mne.io.RawArray(signal_rest, info)
onsets_mov = []
durations_mov = []
descs_mov = []
for i, c in enumerate(event_codes_movements):
    if c == relevant_moves["palmar_grasp_reaching_onset"]:
        descs_mov.append(str(movement_id["palmar_grasp_reaching_onset"]))
        onsets_mov.append(event_timings_movements[i] / fs)
        durations_mov.append(1 / fs)
    elif c == relevant_moves["lateral_grasp_reaching_onset"]:
        descs_mov.append(str(movement_id["lateral_grasp_reaching_onset"]))
        onsets_mov.append(event_timings_movements[i] / fs)
        durations_mov.append(1 / fs)
annotations_movements = mne.Annotations(
    onset=onsets_mov, duration=durations_mov, description=descs_mov
)
raw_mne_movements.set_annotations(annotations_movements)
rest_data = raw_mne_rest.get_data(picks="eeg")
end = rest_data.shape[1] / fs - after
onsets_rest = np.arange(before, end, before + after).tolist()
descs_rest = np.repeat(str(movement_id["passive_rest_onset"]), len(onsets_rest)).tolist()
durations_rest = np.repeat(1 / fs, len(onsets_rest)).tolist()
annotations_rest = mne.Annotations(
    onset=onsets_rest, duration=durations_rest, description=descs_rest
)
raw_mne_rest.set_annotations(annotations_rest)
raw_move = PreprocessedData(
    raw_mne_movements,
    experiment=experiment_id,
    subject=sub_id,
    session=1,
    event_id=event_id,
    movement_id=movement_id,
    ch_names_eeg=ch_names_eeg,
)
raw_rest = PreprocessedData(
    raw_mne_rest,
    experiment=experiment_id,
    subject=sub_id,
    session=1,
    event_id=event_id,
    movement_id=movement_id,
    ch_names_eeg=ch_names_eeg,
)
raw_move.set_montage("standard_1005")
raw_rest.set_montage("standard_1005")
scaling = 1e-06
raw_move.scale_data(scaling)
raw_rest.scale_data(scaling)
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
raw_move.perform_ica(plot_raw=show_plots)
raw_rest.perform_ica(plot_raw=show_plots)
if show_plots:
    plt.show(block=True)
scaling = 1000000.0
raw_move.scale_data(scaling)
raw_rest.scale_data(scaling)
for stream, obj in [("move", raw_move), ("rest", raw_rest)]:
    if obj.raw.info["sfreq"] != 256:
        raise ValueError("B requires the original 256 Hz source sampling frequency")
    n = len(obj.raw.annotations)
    step = "source_movement_onsets" if stream == "move" else "passive_rest_window_generation"
epochs_move, events_move, move_types_move = raw_move.create_epochs(before, after)
epochs_rest, events_rest, move_types_rest = raw_rest.create_epochs(before, after)
if not len(epochs_move):
    raise ValueError("No movement epochs for the supplied B rejection reference")
stds_chan_move = np.std(epochs_move, axis=(0, 2))
stds_chan_rest = np.std(raw_rest.get_data(picks="eeg"), axis=1)
thresh_std = 5
thresh_amp = 8
raw_move.reject_trials(stds_chan_move, thresh_std, thresh_amp, plot_bad_trials=show_plots)
raw_rest.reject_trials(stds_chan_rest, thresh_std, thresh_amp, plot_bad_trials=show_plots)
raw_move.expand_channel_layout(all_chans)
raw_rest.expand_channel_layout(all_chans)
grasp_reach_moves = ["palmar_grasp_reaching", "lateral_grasp_reaching"]
rest_moves = ["passive_rest"]
move_names_rest = []
move_names_grasp_reach = []
epochs_rest = []
epochs_grasp_reach = []
events_rest = []
events_grasp_reach = []
interpolated_rest, interpolated_grasp_reach = ([], [])
for r in [raw_move, raw_rest]:
    for i, move in enumerate(r.move_types):
        move = str(move)
        if move in rest_moves:
            epochs_rest.append(r.epochs[i, :, :])
            events_rest.append(r.events[i, :])
            move_names_rest.append(move)
            interpolated_rest.append(json.dumps(r.trial_interpolated_channels[i]))
        elif move in grasp_reach_moves:
            epochs_grasp_reach.append(r.epochs[i, :, :])
            events_grasp_reach.append(r.events[i, :])
            move_names_grasp_reach.append(move)
            interpolated_grasp_reach.append(json.dumps(r.trial_interpolated_channels[i]))
        else:
            raise Exception("Trial does not belong to any of the movement classes")
epochs_rest = (
    np.stack(epochs_rest, axis=0)
    if epochs_rest
    else np.empty((0, len(all_chans), trial_len_samples))
)
epochs_grasp_reach = (
    np.stack(epochs_grasp_reach, axis=0)
    if epochs_grasp_reach
    else np.empty((0, len(all_chans), trial_len_samples))
)
events_rest = (
    np.stack(events_rest, axis=0)
    if events_rest
    else np.empty((0, trial_len_samples), dtype=np.int16)
)
events_grasp_reach = (
    np.stack(events_grasp_reach, axis=0)
    if events_grasp_reach
    else np.empty((0, trial_len_samples), dtype=np.int16)
)
epochs_rest = epochs_rest.astype(np.float32)
epochs_grasp_reach = epochs_grasp_reach.astype(np.float32)
str_dtype = hdf.string_dtype(encoding="utf-8")
attribute_rest = {
    "Participant ID": sub_id,
    "Movement Group": "Rest",
    "Movement Details": np.array(move_names_rest, dtype=str_dtype),
    "Interpolated Channels": np.array(interpolated_rest, dtype=str_dtype),
}
attribute_grasp_reach = {
    "Participant ID": sub_id,
    "Movement Group": "Arm and Hand Movement",
    "Movement Details": np.array(move_names_grasp_reach, dtype=str_dtype),
    "Interpolated Channels": np.array(interpolated_grasp_reach, dtype=str_dtype),
}
while True:
    answer = (
        "y"
        if pilot
        else input("\nUse and save this participant for the dataset? (y/n): ").strip().lower()
    )
    if answer in ("y", "n"):
        break
    print("Invalid input, please enter 'y' or 'n'.")
if answer == "y":
    with hdf.File(output_file, "a") as file:
        attribute_file = {
            "Experiment ID": "B",
            "Reference": "Right Earlobe",
            "GND": "AFz",
            "Channel Names (standard_1005)": np.array(all_chans, dtype=str_dtype),
            "Sampling Frequency (Hz)": raw_move.raw.info["sfreq"],
            "Event Codes": [0, 1],
            "Event Codes Meanings": np.array(["None", "Movement onset"], dtype=str_dtype),
            "Notch Filter Frequencies (Hz)": np.array(notch_freqs),
            "Bandpass Filter Frequencies (Hz)": np.array([bp_low, bp_high]),
        }
        for key, value in attribute_file.items():
            if key in file.attrs and (not np.array_equal(file.attrs[key], value)):
                raise ValueError(f"Existing B file metadata mismatch: {key}")
        for key, value in attribute_file.items():
            file.attrs[key] = value
        participant_name = f"Participant_{sub_id}"
        staging_name = f"_pending_{sub_id}"
        if participant_name in file or staging_name in file:
            raise ValueError("B participant or unfinished write already exists")
        grp_part = file.create_group(staging_name, track_order=True)
        try:
            grp_part.attrs["Acceptance Status"] = "pending_pilot" if pilot else "accepted"

            def write_movement(group, epochs, events, attrs):
                if (
                    not len(epochs)
                    == len(events)
                    == len(attrs["Movement Details"])
                    == len(attrs["Interpolated Channels"])
                ):
                    raise ValueError("B trial metadata alignment failure")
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
                for key, value in attrs.items():
                    group.attrs[key] = value

            if len(epochs_rest):
                write_movement(
                    grp_part.create_group("Rest"), epochs_rest, events_rest, attribute_rest
                )
            if len(epochs_grasp_reach):
                write_movement(
                    grp_part.create_group("Arm and Hand Movement"),
                    epochs_grasp_reach,
                    events_grasp_reach,
                    attribute_grasp_reach,
                )
            if not len(grp_part):
                raise ValueError("B participant has no retained trials")
            file.move(staging_name, participant_name)
        except Exception:
            if staging_name in file:
                del file[staging_name]
            raise
print("\n+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-")
print("          Final report:")
if answer == "y":
    print(f"Trials rest: {len(epochs_rest)}")
    print(f"Trials reach and grasp: {len(epochs_grasp_reach)}")
print("+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-")
