# Process original recordings and export EEG epochs.
# Edit participant, source/output paths and recording selections below.

import os
import sys
from pathlib import Path
import json

os.environ.setdefault("MNE_LOGGING_LEVEL", "WARNING")
import mne
import h5py as hdf
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_processing import PreprocessedData
from scipy import io

mne.set_log_level("WARNING")
sub_nr = 2
show_plots = True
pilot = False
# TODO: Set the input folder and participant .mat filename.
# Expected fields: round01_paradigm/round02_paradigm and round01_sgeyesub/round02_sgeyesub.
# Paradigm fields contain BrainVisionRDA_data/time, MoCap_data/time and ParadigmMarker_data/time;
# rest fields contain BrainVisionRDA_data/time and EyeblockMarker_data/time.
# Expected layout: 4 EOG + 60 EEG channels; EEG 500 Hz and MoCap 30 Hz.
input_dir = ""
input_filename = ""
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


def cut_paradigm(data, time, marker_time):
    """
    Cuts the paradigm data and timesteps to only contain the actual paradigm and no training.
    Cutting is based on the timestamps of the marker data.
    Input:
        data (array): Data to be cut
        time (array): Timestamps to be cut
        marker_time (array): Timestamps of how the data should be cut
    Output:
        data_cut (array): Shortened data
        time_cut (array): Shortened timestampts
    """
    start_idx = np.argmin(np.abs(time - marker_time[0]))
    end_idx = np.argmin(np.abs(time - marker_time[-1]))
    data_cut = data[:, start_idx : end_idx + 1]
    time_cut = time[start_idx : end_idx + 1]
    return (data_cut, time_cut)


experiment_id = "C"
sub_id = experiment_id + str(sub_nr).zfill(2)
path = Path(input_dir).expanduser() / input_filename
output_root = Path(output_dir).expanduser()
output_root.mkdir(parents=True, exist_ok=True)
output_file = output_root / output_filename
all_chans = np.loadtxt(Path(channel_names_path).expanduser(), dtype=str).tolist()
notch_freqs, bp_low, bp_high = ([50, 100], 0.5, 90)
raw_data = io.loadmat(path, simplify_cells=True)
ch_names = [
    "EOGL1",
    "EOGL2",
    "EOGL3",
    "EOGR1",
    "AF7",
    "AF3",
    "AFz",
    "AF4",
    "AF8",
    "F7",
    "F5",
    "F3",
    "F1",
    "Fz",
    "F2",
    "F4",
    "F6",
    "F8",
    "FT7",
    "FC5",
    "FC3",
    "FC1",
    "FCz",
    "FC2",
    "FC4",
    "FC6",
    "FT8",
    "T7",
    "C5",
    "C3",
    "C1",
    "Cz",
    "C2",
    "C4",
    "C6",
    "T8",
    "TP7",
    "CP5",
    "CP3",
    "CP1",
    "CPz",
    "CP2",
    "CP4",
    "CP6",
    "TP8",
    "P7",
    "P5",
    "P3",
    "P1",
    "Pz",
    "P2",
    "P4",
    "P6",
    "P8",
    "PPO1h",
    "PPO2h",
    "PO7",
    "PO3",
    "POz",
    "PO4",
    "PO8",
    "O1",
    "Oz",
    "O2",
]
movement_id = {"reaching_onset": 4}
event_id_move = {"4": 4}
rest_id = {"active_rest_onset": 1}
event_id_rest = {"1": 1}
# TODO: Choose source run numbers matching round0{run}_paradigm and round0{run}_sgeyesub fields.
runs = [1, 2]
excluded_rest_runs = []
raws_move = []
raws_rest = []
for r in runs:
    use_rest = r not in excluded_rest_runs
    raw_rest = None
    print("\n\n#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#")
    print(f"Starting processing for subject {sub_nr} run {r}")
    print("#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#\n\n")
    ch_types = ["eog"] * 4 + ["eeg"] * (len(ch_names) - 4)
    ch_names_eeg = np.array(ch_names)[np.array(ch_types) == "eeg"].tolist()
    fs = 500
    fs_mocap = 30
    info = mne.create_info(ch_names=ch_names, sfreq=fs, ch_types=ch_types)
    round_paradigm = raw_data[f"round0{r}_paradigm"]
    paradigm_eeg = round_paradigm["BrainVisionRDA_data"].T
    paradigm_eeg_time = round_paradigm["BrainVisionRDA_time"]
    paradigm_mocap = round_paradigm["MoCap_data"].T
    paradigm_mocap_time = round_paradigm["MoCap_time"]
    paradigm_marker = round_paradigm["ParadigmMarker_data"]
    paradigm_marker_time = round_paradigm["ParadigmMarker_time"]
    round_sgeyesub = raw_data[f"round0{r}_sgeyesub"]
    sgeyesub_eeg = round_sgeyesub["BrainVisionRDA_data"].T
    sgeyesub_eeg_time = round_sgeyesub["BrainVisionRDA_time"]
    sgeyesub_marker = round_sgeyesub["EyeblockMarker_data"]
    sgeyesub_marker_time = round_sgeyesub["EyeblockMarker_time"]
    start_paradigm_code = 40
    end_paradigm_code = 70
    start_idx_marker = np.where(paradigm_marker == start_paradigm_code)[0][0]
    end_idx_marker = np.where(paradigm_marker == end_paradigm_code)[0][0]
    paradigm_marker = paradigm_marker[start_idx_marker : end_idx_marker + 1]
    paradigm_marker_time = paradigm_marker_time[start_idx_marker : end_idx_marker + 1]
    paradigm_eeg, paradigm_eeg_time = cut_paradigm(
        paradigm_eeg, paradigm_eeg_time, paradigm_marker_time
    )
    paradigm_mocap, paradigm_mocap_time = cut_paradigm(
        paradigm_mocap, paradigm_mocap_time, paradigm_marker_time
    )
    t0 = min(paradigm_eeg_time[0], paradigm_mocap_time[0], paradigm_marker_time[0])
    paradigm_eeg_time = paradigm_eeg_time - paradigm_eeg_time[0]
    paradigm_mocap_time = paradigm_mocap_time - paradigm_mocap_time[0]
    paradigm_marker_time = paradigm_marker_time - paradigm_marker_time[0]
    sgeyesub_eeg_time = sgeyesub_eeg_time - sgeyesub_eeg_time[0]
    sgeyesub_marker_time = sgeyesub_marker_time - sgeyesub_marker_time[0]
    raw_mne_movements = mne.io.RawArray(data=paradigm_eeg, info=info)
    if use_rest:
        raw_mne_rest = mne.io.RawArray(data=sgeyesub_eeg, info=info)
    raw_move = PreprocessedData(
        raw_mne_movements,
        experiment=experiment_id,
        subject=sub_id,
        session=1,
        run=r,
        event_id=event_id_move,
        movement_id=movement_id,
        ch_names_eeg=ch_names_eeg,
        eeg_times=paradigm_eeg_time,
        mocap_data=paradigm_mocap,
        mocap_times=paradigm_mocap_time,
        fs_mocap=fs_mocap,
    )
    if use_rest:
        raw_rest = PreprocessedData(
            raw_mne_rest,
            experiment=experiment_id,
            subject=sub_id,
            session=1,
            run=r,
            event_id=event_id_rest,
            movement_id=rest_id,
            ch_names_eeg=ch_names_eeg,
            eeg_times=sgeyesub_eeg_time,
        )
    raw_move.set_montage("standard_1005")
    if use_rest:
        raw_rest.set_montage("standard_1005")
    scaling = 1e-06
    raw_move.scale_data(scaling)
    if use_rest:
        raw_rest.scale_data(scaling)
    notch_freqs = [50, 100]
    bp_low = 0.5
    bp_high = 90
    raw_move.filter_data(notch_freqs, bp_low, bp_high)
    if use_rest:
        raw_rest.filter_data(notch_freqs, bp_low, bp_high)
    k = 3.5
    interpolated_chans_move = raw_move.interpolate_bad_chans(
        bp_low, bp_high, k, plot_psd=show_plots
    )
    if use_rest:
        interpolated_chans_rest = raw_rest.interpolate_bad_chans(
            bp_low, bp_high, k, plot_psd=show_plots
        )
    k = 1 / 10
    annotations_move = raw_move.annotate_move_onset_D(
        marker=paradigm_marker, marker_time=paradigm_marker_time, k=k, plot_moves=show_plots
    )
    if use_rest:
        annotations_rest = raw_rest.annotate_rest_onset_D(
            marker=sgeyesub_marker, marker_time=sgeyesub_marker_time
        )
    if show_plots:
        plt.show(block=True)
    raw_move.resample_causal(fs_new)
    if use_rest:
        raw_rest.resample_causal(fs_new)
    raw_move.perform_ica(plot_raw=show_plots)
    if use_rest:
        raw_rest.perform_ica(plot_raw=show_plots)
    scaling = 1000000.0
    raw_move.scale_data(scaling)
    if use_rest:
        raw_rest.scale_data(scaling)
    for stream, obj in [("move", raw_move), ("rest", raw_rest)]:
        if obj is None:
            continue
        obj.processing_details["source"] = {"recording": str(path), "run": r, "stream": stream}
    epochs_move, events_move, move_types_move = raw_move.create_epochs(before, after)
    epochs_rest = []
    if use_rest:
        epochs_rest, events_rest, move_types_rest = raw_rest.create_epochs(before, after)
    while True:
        answer = (
            "y"
            if pilot
            else input("\n\n++++++++++ Use and save this run for the dataset? ++++++++++ \n(y/n): ")
            .strip()
            .lower()
        )
        if answer in ("y", "n"):
            if not pilot:
                for obj in (raw_move, raw_rest):
                    if obj is None:
                        continue
        if answer.lower() == "y":
            print("Saving and proceeding...\n")
            raws_move.append(raw_move)
            raws_rest.append(raw_rest)
            break
        elif answer == "n":
            print("Skipping this run...\n")
            break
        else:
            print("Invalid input, please enter 'y' or 'n'.\n")
if not raws_move:
    print("All runs rejected; no participant exported.")
    raise SystemExit()
epochs_all_move = []
epochs_all_rest = []
for m, r in zip(raws_move, raws_rest):
    epochs_all_move.append(m.epochs)
    if r is not None:
        epochs_all_rest.append(r.epochs)
epochs_all_move = np.concatenate(epochs_all_move, axis=0)
epochs_all_rest = (
    np.concatenate(epochs_all_rest, axis=0)
    if epochs_all_rest
    else np.empty((0, len(ch_names_eeg), trial_len_samples))
)
if not len(epochs_all_move):
    raise ValueError("No movement epochs available for the original C rejection reference")
stds_chan_move = np.std(epochs_all_move, axis=(0, 2))
stds_chan_rest = (
    np.std(epochs_all_rest, axis=(0, 2)) if len(epochs_all_rest) else stds_chan_move * np.nan
)
thresh_std = 5
thresh_amp = 8
for m, r in zip(raws_move, raws_rest):
    m.reject_trials(stds_chan_move, thresh_std, thresh_amp, plot_bad_trials=False)
    if r is not None:
        r.reject_trials(stds_chan_rest, thresh_std, thresh_amp, plot_bad_trials=False)
    m.expand_channel_layout(all_chans)
    if r is not None:
        r.expand_channel_layout(all_chans)
rest_moves = ["active_rest"]
reach_moves = ["reaching"]
move_names_rest = []
move_names_reach = []
epochs_rest = []
epochs_reach = []
events_rest = []
events_reach = []
interpolated_rest, interpolated_reach = ([], [])
for m, r in zip(raws_move, raws_rest):
    for i, move in enumerate(m.move_types):
        move = str(move)
        if move in reach_moves:
            epochs_reach.append(m.epochs[i, :, :])
            events_reach.append(m.events[i, :])
            move_names_reach.append(move)
            interpolated_reach.append(json.dumps(m.trial_interpolated_channels[i]))
        else:
            raise Exception("Trial does not belong to any of the movement classes")
    if r is None:
        continue
    for i, rest in enumerate(r.move_types):
        rest = str(rest)
        if rest in rest_moves:
            epochs_rest.append(r.epochs[i, :, :])
            events_rest.append(r.events[i, :])
            move_names_rest.append(rest)
            interpolated_rest.append(json.dumps(r.trial_interpolated_channels[i]))
        else:
            raise Exception("Trial does not belong to any of the movement classes")
epochs_reach = (
    np.stack(epochs_reach, axis=0)
    if epochs_reach
    else np.empty((0, len(all_chans), trial_len_samples))
)
epochs_rest = (
    np.stack(epochs_rest, axis=0)
    if epochs_rest
    else np.empty((0, len(all_chans), trial_len_samples))
)
events_reach = np.stack(events_reach, axis=0) if events_reach else np.empty((0, trial_len_samples))
events_rest = np.stack(events_rest, axis=0) if events_rest else np.empty((0, trial_len_samples))
epochs_reach = epochs_reach.astype(np.float32)
epochs_rest = epochs_rest.astype(np.float32)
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
        if (
            not len(epochs)
            == len(events)
            == len(attrs["Movement Details"])
            == len(attrs["Interpolated Channels"])
        ):
            raise ValueError("C trial metadata alignment failure")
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
    if len(epochs_reach):
        write_movement(
            grp_part.create_group("Arm Movement", track_order=True),
            epochs_reach,
            events_reach,
            attribute_reach,
        )
for obj in [*raws_move, *raws_rest]:
    if obj is None:
        continue
print("\n\n+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-")
print("          Final report:")
print(f"Trials rest: {len(epochs_rest)}")
print(f"Trials reaching: {len(epochs_reach)}")
print("+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-\n\n")
