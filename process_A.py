# Process original recordings and export EEG epochs.
# Edit participant, source/output paths and recording selections below.

import biosig
import mne
import sys
import json
import random
from pathlib import Path
import h5py as hdf
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_processing import PreprocessedData

# TODO: Set the output participant number (1-15); this does not determine input filenames.
sub_nr = 15
show_plots = False
pilot = False  # True automatically accepts runs; choose a separate output file for pilots.

# TODO: Set the folder containing this participant's original GDF recordings.
# Each .gdf must contain the experiment-A layout: 61 EEG, 3 EOG and 32 auxiliary
# channels in their original order, including movement signals and cue codes
# 0x600-0x606. Renamed files are supported; other acquisition layouts require adaptation.
input_dir = ""

# TODO: Map each selected original run number to its .gdf filename, relative to input_dir.
# Add/remove entries as needed, e.g. {1: "renamed_recording.gdf", 3: "another_run.gdf"}.
# Use the original run numbers for metadata.
run_files = {1: ""}

# TODO: Set the output folder and HDF5 filename (including .hdf5 or .h5).
# Accepted participants are appended to this file; an existing participant is not overwritten.
output_dir = ""
output_filename = ""

# TODO: Set the path to the supplied all_channels.txt (one output EEG channel name per line).
# Use the publication channel list to preserve the exported channel layout and order.
channel_names_path = ""

# Epoch window in seconds and output sampling frequency in Hz.
before, after = 3, 5
fs_new = 256
trial_len_samples = int(before * fs_new) + int(after * fs_new)

mne.set_log_level("WARNING")
experiment_id = "A"
sub_id = f"A{sub_nr:02d}"
source_root = Path(input_dir).expanduser()
run_paths = {run: source_root / filename for run, filename in run_files.items()}
runs = sorted(run_paths)
channel_file = Path(channel_names_path).expanduser()
output_root = Path(output_dir).expanduser()
output_root.mkdir(parents=True, exist_ok=True)
output_file = output_root / output_filename
all_chans = np.loadtxt(channel_file, dtype=str).tolist()
notch_freqs, bp_low, bp_high = ([50, 100], 0.5, 90)
event_id = {
    str(int("0x600", 16)): int("0x600", 16),
    str(int("0x601", 16)): int("0x601", 16),
    str(int("0x602", 16)): int("0x602", 16),
    str(int("0x603", 16)): int("0x603", 16),
    str(int("0x604", 16)): int("0x604", 16),
    str(int("0x605", 16)): int("0x605", 16),
    str(int("0x606", 16)): int("0x606", 16),
    "15360": 15360,
    "15370": 15370,
    "15380": 15380,
    "15390": 15390,
    "15400": 15400,
    "15410": 15410,
    "15420": 15420,
}
movement_id = {
    "elbow_flexion": int("0x600", 16),
    "elbow_extension": int("0x601", 16),
    "wrist_supination": int("0x602", 16),
    "wrist_pronation": int("0x603", 16),
    "hand_closing": int("0x604", 16),
    "hand_opening": int("0x605", 16),
    "active_rest": int("0x606", 16),
    "elbow_flexion_onset": 15360,
    "elbow_extension_onset": 15370,
    "wrist_supination_onset": 15380,
    "wrist_pronation_onset": 15390,
    "hand_closing_onset": 15400,
    "hand_opening_onset": 15410,
    "active_rest_onset": 15420,
}
ch_names_eeg = [
    "F3",
    "F1",
    "Fz",
    "F2",
    "F4",
    "FFC5h",
    "FFC3h",
    "FFC1h",
    "FFC2h",
    "FFC4h",
    "FFC6h",
    "FC5",
    "FC3",
    "FC1",
    "FCz",
    "FC2",
    "FC4",
    "FC6",
    "FTT7h",
    "FCC5h",
    "FCC3h",
    "FCC1h",
    "FCC2h",
    "FCC4h",
    "FCC6h",
    "FTT8h",
    "C5",
    "C3",
    "C1",
    "Cz",
    "C2",
    "C4",
    "C6",
    "TTP7h",
    "CCP5h",
    "CCP3h",
    "CCP1h",
    "CCP2h",
    "CCP4h",
    "CCP6h",
    "TTP8h",
    "CP5",
    "CP3",
    "CP1",
    "CPz",
    "CP2",
    "CP4",
    "CP6",
    "CPP5h",
    "CPP3h",
    "CPP1h",
    "CPP2h",
    "CPP4h",
    "CPP6h",
    "P3",
    "P1",
    "Pz",
    "P2",
    "P4",
    "PPO1h",
    "PPO2h",
]
raws, processed_raws = ([], {})
for r in runs:
    name = f"run_{r}"
    path = str(run_paths[r])
    print(f"Starting A processing for {sub_id}, run {r}: {path}")
    raw_data = mne.io.read_raw_gdf(path, preload=True)
    raw_data._data = biosig.data(path).T
    raw = PreprocessedData(
        raw_data,
        experiment=experiment_id,
        subject=sub_id,
        session=1,
        run=r,
        event_id=event_id,
        movement_id=movement_id,
        ch_names_eeg=ch_names_eeg,
    )
    eog_inds = np.arange(61, 64)
    other_inds = np.arange(64, 96)
    raw.correct_chan_names_types(eog_inds, other_inds)
    nan_chs = raw.crop_nan()
    scaling = 1e-06
    raw.scale_data(scaling)
    notch_freqs = [50, 100]
    bp_low = 0.5
    bp_high = 90
    raw.filter_data(notch_freqs, bp_low, bp_high)
    k = 3.5
    interpolated_chans = raw.interpolate_bad_chans(
        bp_low, bp_high, k, plot_psd=show_plots, plot_timeseries=show_plots
    )
    raw.resample_causal(fs_new)
    elbow_chan = 92
    prosup_chan = 93
    index_chan = 68
    rest_range = 0.02
    k = 1 / 10
    excluded_annots, excluded_times, excluded_descs = raw.remove_bad_annots_A(
        elbow_chan, prosup_chan, index_chan, k, rest_range, plot_moves=show_plots
    )
    print(f"\n\nexcluded annotations: {excluded_descs}")
    print(f"excluded times: {excluded_times}")
    print("Check movement onset annotations. Close plot to continue...\n\n")
    raw.annotate_move_onsets_A(elbow_chan, prosup_chan, index_chan, k=k, plot_moves=show_plots)
    if show_plots:
        plt.show(block=True)
    rest_seed = 42
    random_state = random.getstate()
    try:
        random.seed(rest_seed)
        raw.annotate_rest_onset_A()
    finally:
        random.setstate(random_state)
    raw.processing_details["new_virtual_rest_seed"] = rest_seed
    raw.perform_ica(plot_raw=show_plots)
    scaling = 1000000.0
    raw.scale_data(scaling)

    raw.create_epochs(before, after)
    processed_raws[name] = raw
    while True:
        answer = (
            "y"
            if pilot
            else input(f"Use and save {sub_id} run {r} for the dataset? (y/n): ").strip().lower()
        )
        if answer in ("y", "n"):
            break
        print("Invalid input, please enter 'y' or 'n'.")
    if answer == "y":
        raws.append(raw)
if not raws or not any((len(raw.epochs) for raw in raws)):
    print("No accepted epochs; no dataset was exported.")
else:
    epochs_all = []
    for r in raws:
        epochs_all.append(r.epochs)
    epochs_all = np.concatenate(epochs_all, axis=0)
    stds_chan = np.std(epochs_all, axis=(0, 2))
    thresh_std = 5
    thresh_amp = 8
    for r in raws:
        r.reject_trials(stds_chan, thresh_std, thresh_amp, plot_bad_trials=show_plots)
        r.expand_channel_layout(all_chans)
    rest_moves = ["active_rest"]
    grasp_moves = ["hand_closing", "hand_opening"]
    reach_moves = ["wrist_pronation", "wrist_supination", "elbow_flexion", "elbow_extension"]
    move_names_rest = []
    move_names_grasp = []
    move_names_reach = []
    epochs_rest = []
    epochs_grasp = []
    epochs_reach = []
    events_rest = []
    events_grasp = []
    events_reach = []
    interpolated_rest, interpolated_grasp, interpolated_reach = ([], [], [])
    for r in raws:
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
            elif move in reach_moves:
                epochs_reach.append(r.epochs[i, :, :])
                events_reach.append(r.events[i, :])
                move_names_reach.append(move)
                interpolated_reach.append(json.dumps(r.trial_interpolated_channels[i]))
            else:
                raise Exception("Trial does not belong to any of the movement classes")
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
    events_grasp = (
        np.stack(events_grasp, axis=0)
        if events_grasp
        else np.empty((0, trial_len_samples), dtype=np.int16)
    )
    events_reach = (
        np.stack(events_reach, axis=0)
        if events_reach
        else np.empty((0, trial_len_samples), dtype=np.int16)
    )
    epochs_rest = epochs_rest.astype(np.float32)
    epochs_reach = epochs_reach.astype(np.float32)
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
    attribute_reach = {
        "Participant ID": sub_id,
        "Movement Group": "Arm Movement",
        "Movement Details": np.array(move_names_reach, dtype=str_dtype),
        "Interpolated Channels": np.array(interpolated_reach, dtype=str_dtype),
    }
    if not any((len(raw.epochs) for raw in raws)):
        print("Artifact rejection left no trials; no dataset was exported.")
    else:
        with hdf.File(output_file, "a") as file:
            attribute_file = {
                "Experiment ID": "A",
                "Reference": "Right Mastoid",
                "GND": "AFz",
                "Channel Names (standard_1005)": np.array(all_chans, dtype=str_dtype),
                "Sampling Frequency (Hz)": fs_new,
                "Event Codes": [0, 1],
                "Event Codes Meanings": np.array(["None", "Movement onset"], dtype=str_dtype),
                "Notch Filter Frequencies (Hz)": np.array(notch_freqs),
                "Bandpass Filter Frequencies (Hz)": np.array([bp_low, bp_high]),
            }
            for key, value in attribute_file.items():
                if key in file.attrs and (not np.array_equal(file.attrs[key], value)):
                    raise ValueError(f"Existing A metadata mismatch: {key}")
            for key, value in attribute_file.items():
                file.attrs[key] = value
            participant_name, staging_name = (f"Participant_{sub_id}", f"_pending_{sub_id}")
            if participant_name in file or staging_name in file:
                raise ValueError("A participant or unfinished write already exists")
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
                        raise ValueError("A trial metadata alignment failure")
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
                if len(epochs_grasp):
                    write_movement(
                        grp_part.create_group("Hand Movement"),
                        epochs_grasp,
                        events_grasp,
                        attribute_grasp,
                    )
                if len(epochs_reach):
                    write_movement(
                        grp_part.create_group("Arm Movement"),
                        epochs_reach,
                        events_reach,
                        attribute_reach,
                    )
                file.move(staging_name, participant_name)
            except Exception:
                if staging_name in file:
                    del file[staging_name]
                raise
        print(
            f"Trials rest: {len(epochs_rest)}; grasp: {len(epochs_grasp)}; reach: {len(epochs_reach)}"
        )
