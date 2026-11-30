# Process original recordings and export EEG epochs.
# Edit participant, source/output paths and recording selections below.

import mne
import sys
import pyxdf
import json
from pathlib import Path
import h5py as hdf
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_processing import PreprocessedData

# TODO: Set the output participant number; input filenames are configured independently.
sub_nr = 34
show_plots = False
pilot = False  # True automatically accepts runs/participants.
# TODO: Set the folder and map original run numbers to .xdf filenames relative to it.
# Expected XDF streams: BrainVision RDA (EEG/EOG plus trailing marker channel),
# SNAP-Markers (grasp codes 1000-1032 and cue 10), Myo_Accelerometer,
# Myo_Gyroscope and Myo_Orientation, with timestamps and channel metadata.
# Preserve original participant/run numbers: they select the detector threshold below.
input_dir = ""
run_files = {1: ""}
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
experiment_id = "F"
sub_id = f"F{sub_nr:02d}"
source_root = Path(input_dir).expanduser()
runs = sorted(run_files)
output_root = Path(output_dir).expanduser()
output_root.mkdir(parents=True, exist_ok=True)
output_file = output_root / output_filename
all_chans = np.loadtxt(Path(channel_names_path).expanduser(), dtype=str).tolist()
notch_freqs, bp_low, bp_high = ([50, 100], 0.5, 90)
grasp_cues = np.arange(1000, 1033)
movement_id = {"move_cue": 10}
event_id = {"10": 10}
movement_id["grasp"] = 1000
movement_id["grasp_onset"] = 10000
event_id["1000"] = 1000
event_id["10000"] = 10000
raws = []
for run_nr in runs:
    name = f"run_{run_nr}"
    path = str(source_root / run_files[run_nr])
    print(f"Starting F processing for {sub_id}, run {run_nr}: {path}", flush=True)
    streams, _ = pyxdf.load_xdf(path)
    streamnames = []
    for i in range(len(streams)):
        stream_name = streams[i]["info"]["name"][0]
        streamnames.append(stream_name)
    eeg_data = streams[streamnames.index("BrainVision RDA")]["time_series"].T[:-1, :]
    eeg_time = streams[streamnames.index("BrainVision RDA")]["time_stamps"]
    marker_data_orig = streams[streamnames.index("SNAP-Markers")]["time_series"]
    marker_data = [int(m[0]) for m in marker_data_orig]
    marker_time = streams[streamnames.index("SNAP-Markers")]["time_stamps"]
    accel_data = streams[streamnames.index("Myo_Accelerometer")]["time_series"].T
    accel_time = streams[streamnames.index("Myo_Accelerometer")]["time_stamps"]
    gyro_data = streams[streamnames.index("Myo_Gyroscope")]["time_series"].T
    gyro_time = streams[streamnames.index("Myo_Gyroscope")]["time_stamps"]
    orient_data = streams[streamnames.index("Myo_Orientation")]["time_series"].T
    orient_time = streams[streamnames.index("Myo_Orientation")]["time_stamps"]
    fs = round(streams[streamnames.index("BrainVision RDA")]["info"]["effective_srate"])
    fs_accel = round(streams[streamnames.index("Myo_Accelerometer")]["info"]["effective_srate"])
    fs_gyro = round(streams[streamnames.index("Myo_Gyroscope")]["info"]["effective_srate"])
    fs_orient = round(streams[streamnames.index("Myo_Orientation")]["info"]["effective_srate"])
    for i, m in enumerate(marker_data):
        if m in grasp_cues:
            marker_data[i] = 1000
    t0 = min(eeg_time[0], marker_time[0], accel_time[0], gyro_time[0], orient_time[0])
    eeg_time = eeg_time - t0
    marker_time = marker_time - t0
    accel_time = accel_time - t0
    gyro_time = gyro_time - t0
    orient_time = orient_time - t0
    ch_location = streams[streamnames.index("BrainVision RDA")]["info"]["desc"][0]["channels"][0][
        "channel"
    ]
    ch_names = [i["label"][0] for i in ch_location][:-1]
    eog_inds = [i for i, name in enumerate(ch_names) if "eog" in name.lower()]
    ch_types = ["eog" if i in eog_inds else "eeg" for i in range(len(ch_names))]
    ch_names_eeg = [n for n, t in zip(ch_names, ch_types) if t == "eeg"]
    info = mne.create_info(ch_names=ch_names, sfreq=fs, ch_types=ch_types)
    raw_mne = mne.io.RawArray(data=eeg_data, info=info)
    raw = PreprocessedData(
        raw_mne,
        experiment=experiment_id,
        subject=sub_id,
        session=1,
        run=run_nr,
        event_id=event_id,
        movement_id=movement_id,
        ch_names_eeg=ch_names_eeg,
        eeg_times=eeg_time,
        mocap_data=accel_data,
        mocap_times=accel_time,
        fs_mocap=fs_accel,
    )
    raw.set_montage("standard_1005")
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
    if (sub_nr, run_nr) in [(2, 1), (13, 3), (15, 1), (15, 3), (33, 3)]:
        k = 1 / 20
    elif sub_nr == 30 or sub_nr == 31:
        k = 1 / 5
    else:
        k = 1 / 7
    raw.annotate_move_onset_G(marker_data, marker_time, k=k, plot_moves=show_plots)
    if show_plots:
        plt.show(block=True)
    raw.perform_ica(plot_raw=show_plots)
    raw.processing_details["source"] = {"path": path, "run": run_nr}
    raw.scale_data(1000000.0)
    raw.processing_details["final_output_scaling"] = {
        "multiplier": 1000000.0,
        "applied_once_after_ica": True,
    }
    raw.create_epochs(before, after)
    while True:
        answer = (
            "y"
            if pilot
            else input(f"Use and save {sub_id} run {run_nr} for the dataset? (y/n): ")
            .strip()
            .lower()
        )
        if answer in ("y", "n"):
            break
        print("Invalid input, please enter 'y' or 'n'.")
    if answer == "y":
        raws.append(raw)
if not raws or not any((len(raw.epochs) for raw in raws)):
    print("No accepted epochs; no dataset was exported.")
else:
    epochs_move_all = []
    for r in raws:
        epochs_move_all.append(r.epochs)
    epochs_move_all = np.concatenate(epochs_move_all, axis=0)
    stds_chan_move = np.std(epochs_move_all, axis=(0, 2))
    thresh_std = 5
    thresh_amp = 8
    for r in raws:
        r.reject_trials(stds_chan_move, thresh_std, thresh_amp, plot_bad_trials=show_plots)
        r.expand_channel_layout(all_chans)
    reach_grasp_moves = [k for k in movement_id.keys() if "grasp" in k and "onset" not in k]
    move_names_reach_grasp = []
    epochs_reach_grasp = []
    events_reach_grasp = []
    interpolated_reach_grasp = []
    for r in raws:
        for i, move in enumerate(r.move_types):
            move = str(move)
            if move in reach_grasp_moves:
                epochs_reach_grasp.append(r.epochs[i, :, :])
                events_reach_grasp.append(r.events[i, :])
                move_names_reach_grasp.append("grasp_reaching")
                interpolated_reach_grasp.append(json.dumps(r.trial_interpolated_channels[i]))
            else:
                raise Exception("Trials does not belong to any of the movement classes")
    epochs_reach_grasp = (
        np.stack(epochs_reach_grasp, axis=0)
        if epochs_reach_grasp
        else np.empty((0, len(all_chans), trial_len_samples))
    )
    events_reach_grasp = (
        np.stack(events_reach_grasp, axis=0)
        if events_reach_grasp
        else np.empty((0, trial_len_samples), dtype=np.int16)
    )
    epochs_reach_grasp = epochs_reach_grasp.astype(np.float32)
    str_dtype = hdf.string_dtype(encoding="utf-8")
    attribute_reach_grasp = {
        "Participant ID": sub_id,
        "Movement Group": "Arm and Hand Movement",
        "Movement Details": np.array(move_names_reach_grasp, dtype=str_dtype),
        "Interpolated Channels": np.array(interpolated_reach_grasp, dtype=str_dtype),
    }
    if not len(epochs_reach_grasp):
        print("No trials survived artifact rejection; no dataset exported.")
    else:
        with hdf.File(output_file, "a") as file:
            attribute_file = {
                "Experiment ID": "F",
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
                    raise ValueError(f"Existing F metadata mismatch: {key}")
            for key, value in attribute_file.items():
                file.attrs[key] = value
            participant_name, staging_name = (f"Participant_{sub_id}", f"_pending_{sub_id}")
            if participant_name in file or staging_name in file:
                raise ValueError("F participant or unfinished write already exists")
            group = file.create_group(staging_name, track_order=True)
            try:
                group.attrs["Acceptance Status"] = "pending_pilot" if pilot else "accepted"
                movement = group.create_group("Arm and Hand Movement")
                assert (
                    len(epochs_reach_grasp)
                    == len(events_reach_grasp)
                    == len(move_names_reach_grasp)
                    == len(interpolated_reach_grasp)
                )
                movement.create_dataset(
                    "eeg_data",
                    data=epochs_reach_grasp,
                    compression="gzip",
                    compression_opts=5,
                    shuffle=True,
                    dtype=np.float32,
                )
                movement.create_dataset(
                    "events",
                    data=events_reach_grasp.astype(np.int16),
                    compression="gzip",
                    compression_opts=5,
                    shuffle=True,
                )
                for key, value in attribute_reach_grasp.items():
                    movement.attrs[key] = value
                file.move(staging_name, participant_name)
            except Exception:
                if staging_name in file:
                    del file[staging_name]
                raise
        print(f"Trials reach and grasp: {len(epochs_reach_grasp)}")
