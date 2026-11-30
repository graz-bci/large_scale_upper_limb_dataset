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
sub_nr = 22
show_plots = False
pilot = False  # True automatically accepts runs/participants.
# TODO: Set the input folder and one filename mapping per selected zero-based session index.
# Filenames are relative to input_dir and may include arbitrary session subfolders.
# Each session requires paradigm, eye/rest, passive-rest-before and passive-rest-after XDFs.
# All require BrainVision RDA with channel metadata, four leading EOG channels,
# a trailing marker channel and timestamps. Paradigm additionally requires
# ParadigmMarkersDNS* (cue 4, conditions 6-9) and MoCap* (x/y/validity);
# eye/rest requires an eyeblock-marker* stream with active-rest code 1.
input_dir = ""
session_files = {
    0: {"paradigm": "", "sgeyesub": "", "rest_prior": "", "rest_after": ""},
}
# TODO: Optionally list zero-based session indices whose active-rest recording to omit.
excluded_active_rest_sessions = []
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
experiment_id = "I"
sub_id = f"I{sub_nr:02d}"
source_root = Path(input_dir).expanduser()
sessions = sorted(session_files)
output_root = Path(output_dir).expanduser()
output_root.mkdir(parents=True, exist_ok=True)
output_file = output_root / output_filename
all_chans = np.loadtxt(Path(channel_names_path).expanduser(), dtype=str).tolist()
notch_freqs, bp_low, bp_high = ([50, 100], 0.5, 90)
rest_id = {"active_rest_onset": 1, "passive_rest_onset": 3}
event_id_rest = {"1": 1, "3": 3}
movement_id = {
    "move_cue": 4,
    "hand_closing": 6,
    "pistol_gesture": 7,
    "y_gesture": 8,
    "pincer_grasp": 9,
    "hand_closing_onset": 60,
    "pistol_gesture_onset": 70,
    "y_gesture_onset": 80,
    "pincer_grasp_onset": 90,
}
event_id_move = {"4": 4, "6": 6, "7": 7, "8": 8, "9": 9, "60": 60, "70": 70, "80": 80, "90": 90}
num_rest_all = 0
num_grasp_all = 0
for s in sessions:
    sources = {kind: str(source_root / filename) for kind, filename in session_files[s].items()}
    path_paradigm, path_sgeyesub = (sources["paradigm"], sources["sgeyesub"])
    path_rest_prior, path_rest_after = (sources["rest_prior"], sources["rest_after"])
    include_active_rest = s not in excluded_active_rest_sessions
    loaded = {}
    streams_paradigm, _ = pyxdf.load_xdf(path_paradigm)
    streams_sgeyesub, _ = pyxdf.load_xdf(path_sgeyesub)
    streams_rest_prior, _ = pyxdf.load_xdf(path_rest_prior)
    streams_rest_after, _ = pyxdf.load_xdf(path_rest_after)
    streamnames_paradigm = []
    for i in range(len(streams_paradigm)):
        name = streams_paradigm[i]["info"]["name"][0]
        streamnames_paradigm.append(name)
    streamnames_sgeyesub = []
    for i in range(len(streams_sgeyesub)):
        name = streams_sgeyesub[i]["info"]["name"][0]
        streamnames_sgeyesub.append(name)
    streamnames_rest_prior = []
    for i in range(len(streams_rest_prior)):
        name = streams_rest_prior[i]["info"]["name"][0]
        streamnames_rest_prior.append(name)
    streamnames_rest_after = []
    for i in range(len(streams_rest_after)):
        name = streams_rest_after[i]["info"]["name"][0]
        streamnames_rest_after.append(name)
    eeg_data_sgeyesub = streams_sgeyesub[streamnames_sgeyesub.index("BrainVision RDA")][
        "time_series"
    ].T
    eeg_time_sgeyesub = streams_sgeyesub[streamnames_sgeyesub.index("BrainVision RDA")][
        "time_stamps"
    ]
    eeg_data_sgeyesub = eeg_data_sgeyesub[:-1, :]
    idx_eyeblock_marker = next(
        (i for i, n in enumerate(streamnames_sgeyesub) if "eyeblock-marker" in n)
    )
    marker_sgeyesub = np.squeeze(streams_sgeyesub[idx_eyeblock_marker]["time_series"].T)
    marker_time_sgeyesub = streams_sgeyesub[idx_eyeblock_marker]["time_stamps"]
    fs = round(
        streams_sgeyesub[streamnames_sgeyesub.index("BrainVision RDA")]["info"]["effective_srate"]
    )
    ch_location_sgeyesub = streams_sgeyesub[streamnames_sgeyesub.index("BrainVision RDA")]["info"][
        "desc"
    ][0]["channels"][0]["channel"]
    ch_names_sgeyesub = [i["label"][0] for i in ch_location_sgeyesub][:-1]
    ch_types_sgeyesub = ["eog"] * 4 + ["eeg"] * (len(ch_names_sgeyesub) - 4)
    ch_names_eeg_sgeyesub = [n for n, t in zip(ch_names_sgeyesub, ch_types_sgeyesub) if t == "eeg"]
    t0_sgeyesub = min(eeg_time_sgeyesub[0], marker_time_sgeyesub[0])
    eeg_time_sgeyesub = eeg_time_sgeyesub - t0_sgeyesub
    marker_time_sgeyesub = marker_time_sgeyesub - t0_sgeyesub
    info_sgeyesub = mne.create_info(
        ch_names=ch_names_sgeyesub, sfreq=fs, ch_types=ch_types_sgeyesub
    )
    raw_mne_sgeyesub = mne.io.RawArray(data=eeg_data_sgeyesub, info=info_sgeyesub)
    raw_sgeyesub = PreprocessedData(
        raw_mne_sgeyesub,
        experiment=experiment_id,
        subject=sub_id,
        session=s + 1,
        event_id=event_id_rest,
        movement_id=rest_id,
        ch_names_eeg=ch_names_eeg_sgeyesub,
        eeg_times=eeg_time_sgeyesub,
    )
    raw_sgeyesub.set_montage("standard_1005")
    eeg_data_rest_prior = streams_rest_prior[streamnames_rest_prior.index("BrainVision RDA")][
        "time_series"
    ].T
    eeg_time_rest_prior = streams_rest_prior[streamnames_rest_prior.index("BrainVision RDA")][
        "time_stamps"
    ]
    eeg_time_rest_prior = eeg_time_rest_prior - eeg_time_rest_prior[0]
    eeg_data_rest_prior = eeg_data_rest_prior[:-1, :]
    eeg_data_rest_after = streams_rest_after[streamnames_rest_after.index("BrainVision RDA")][
        "time_series"
    ].T
    eeg_time_rest_after = streams_rest_after[streamnames_rest_after.index("BrainVision RDA")][
        "time_stamps"
    ]
    eeg_time_rest_after = eeg_time_rest_after - eeg_time_rest_after[0]
    eeg_data_rest_after = eeg_data_rest_after[:-1, :]
    fs_rest = round(
        streams_rest_prior[streamnames_rest_prior.index("BrainVision RDA")]["info"][
            "effective_srate"
        ]
    )
    ch_location_rest = streams_rest_prior[streamnames_rest_prior.index("BrainVision RDA")]["info"][
        "desc"
    ][0]["channels"][0]["channel"]
    ch_names_rest = [i["label"][0] for i in ch_location_rest][:-1]
    ch_types_rest = ["eog"] * 4 + ["eeg"] * (len(ch_names_rest) - 4)
    ch_names_eeg_rest = [n for n, t in zip(ch_names_rest, ch_types_rest) if t == "eeg"]
    info_rest = mne.create_info(ch_names=ch_names_rest, sfreq=fs_rest, ch_types=ch_types_rest)
    raw_mne_rest_prior = mne.io.RawArray(data=eeg_data_rest_prior, info=info_rest)
    raw_mne_rest_after = mne.io.RawArray(data=eeg_data_rest_after, info=info_rest)
    raw_rest_prior = PreprocessedData(
        raw_mne_rest_prior,
        experiment=experiment_id,
        subject=sub_id,
        session=s + 1,
        event_id=event_id_rest,
        movement_id=rest_id,
        ch_names_eeg=ch_names_eeg_rest,
        eeg_times=eeg_time_rest_prior,
    )
    raw_rest_after = PreprocessedData(
        raw_mne_rest_after,
        experiment=experiment_id,
        subject=sub_id,
        session=s + 1,
        event_id=event_id_rest,
        movement_id=rest_id,
        ch_names_eeg=ch_names_eeg_rest,
        eeg_times=eeg_time_rest_after,
    )
    raw_rest_prior.set_montage("standard_1005")
    raw_rest_after.set_montage("standard_1005")
    eeg_data_paradigm = streams_paradigm[streamnames_paradigm.index("BrainVision RDA")][
        "time_series"
    ].T
    eeg_time_paradigm = streams_paradigm[streamnames_paradigm.index("BrainVision RDA")][
        "time_stamps"
    ]
    eeg_data_paradigm = eeg_data_paradigm[:-1, :]
    idx_markers_dns = next(
        (i for i, name in enumerate(streamnames_paradigm) if name.startswith("ParadigmMarkersDNS"))
    )
    marker_data_paradigm = np.squeeze(streams_paradigm[idx_markers_dns]["time_series"].T)
    marker_time_paradigm = streams_paradigm[idx_markers_dns]["time_stamps"]
    idx_mocap = next((i for i, name in enumerate(streamnames_paradigm) if name.startswith("MoCap")))
    mocap_data_paradigm = streams_paradigm[idx_mocap]["time_series"].T
    mocap_time_paradigm = streams_paradigm[idx_mocap]["time_stamps"]
    fs = round(
        streams_paradigm[streamnames_paradigm.index("BrainVision RDA")]["info"]["effective_srate"]
    )
    fs_mocap = round(streams_paradigm[idx_mocap]["info"]["effective_srate"])
    ch_location_paradigm = streams_paradigm[streamnames_paradigm.index("BrainVision RDA")]["info"][
        "desc"
    ][0]["channels"][0]["channel"]
    ch_names_paradigm = [i["label"][0] for i in ch_location_paradigm][:-1]
    ch_types_paradigm = ["eog"] * 4 + ["eeg"] * (len(ch_names_paradigm) - 4)
    ch_names_eeg_paradigm = [n for n, t in zip(ch_names_paradigm, ch_types_paradigm) if t == "eeg"]
    ch_location_mocap_paradigm = streams_paradigm[idx_mocap]["info"]["desc"][0]["channels"][0][
        "channel"
    ]
    ch_names_mocap_paradigm = [i["label"][0] for i in ch_location_mocap_paradigm]
    t0_paradigm = min(eeg_time_paradigm[0], marker_time_paradigm[0], mocap_time_paradigm[0])
    eeg_time_paradigm = eeg_time_paradigm - t0_paradigm
    marker_time_paradigm = marker_time_paradigm - t0_paradigm
    mocap_time_paradigm = mocap_time_paradigm - t0_paradigm
    info_paradigm = mne.create_info(
        ch_names=ch_names_paradigm, sfreq=fs, ch_types=ch_types_paradigm
    )
    raw_mne_paradigm = mne.io.RawArray(data=eeg_data_paradigm, info=info_paradigm)
    raw_paradigm = PreprocessedData(
        raw_mne_paradigm,
        experiment=experiment_id,
        subject=sub_id,
        session=s + 1,
        event_id=event_id_move,
        movement_id=movement_id,
        ch_names_eeg=ch_names_eeg_paradigm,
        eeg_times=eeg_time_paradigm,
        mocap_data=mocap_data_paradigm,
        mocap_times=mocap_time_paradigm,
        ch_names_mocap=ch_names_mocap_paradigm,
        fs_mocap=fs_mocap,
    )
    raw_paradigm.set_montage("standard_1005")
    raws = ([raw_sgeyesub] if include_active_rest else []) + [
        raw_rest_prior,
        raw_rest_after,
        raw_paradigm,
    ]
    scaling = 1e-06
    for r in raws:
        r.scale_data(scaling)
    notch_freqs = [50, 100]
    bp_low = 0.5
    bp_high = 90
    for r in raws:
        r.filter_data(notch_freqs, bp_low, bp_high)
    k = 3.5
    for r in raws:
        r.interpolate_bad_chans(bp_low, bp_high, k, plot_psd=show_plots, plot_timeseries=show_plots)
    for r in raws:
        r.resample_causal(fs_new)
    if include_active_rest:
        raw_sgeyesub.annotate_rest_onset_HIJ(marker_sgeyesub, marker_time_sgeyesub)
    raw_rest_prior.annotate_rest_onset_J(before, after)
    raw_rest_after.annotate_rest_onset_J(before, after)
    raw_paradigm.annotate_move_onset_J(
        marker_data_paradigm, marker_time_paradigm, k=1 / 25, plot_moves=show_plots
    )
    if show_plots:
        plt.show(block=True)
    for r in raws:
        r.perform_ica(plot_raw=show_plots)
    scaling = 1000000.0
    for r in raws:
        r.scale_data(scaling)
    originals = {
        "sgeyesub": raw_sgeyesub,
        "rest_prior": raw_rest_prior,
        "rest_after": raw_rest_after,
        "paradigm": raw_paradigm,
    }
    for kind, obj in originals.items():
        if kind == "sgeyesub" and (not include_active_rest):
            loaded[kind] = None
            continue
        loaded[kind] = obj
        obj.processing_details["source"] = {"path": sources[kind], "kind": kind}
    raw_sgeyesub, raw_rest_prior, raw_rest_after, raw_paradigm = [
        loaded[kind] for kind in ("sgeyesub", "rest_prior", "rest_after", "paradigm")
    ]
    raws = [
        obj
        for obj in (raw_sgeyesub, raw_rest_prior, raw_rest_after, raw_paradigm)
        if obj is not None
    ]
    rest_raws = [obj for obj in (raw_sgeyesub, raw_rest_prior, raw_rest_after) if obj is not None]
    epochs_rest = []
    for obj in rest_raws:
        epochs, events, moves = obj.create_epochs(before, after)
        epochs_rest.extend(epochs)
    epochs_rest = (
        np.stack(epochs_rest, axis=0)
        if epochs_rest
        else np.empty((0, len(raw_paradigm.ch_names_eeg), trial_len_samples))
    )
    epochs_move, events_move, move_types_move = raw_paradigm.create_epochs(before, after)
    if not len(epochs_move):
        raise ValueError("No I movement epochs for the supplied session rejection reference")
    stds_chan_rest = np.std(epochs_rest, axis=(0, 2)) if len(epochs_rest) else None
    stds_chan_move = np.std(epochs_move, axis=(0, 2))
    thresh_std, thresh_amp = (5, 8)
    for obj in rest_raws:
        if len(obj.epochs):
            obj.reject_trials(stds_chan_rest, thresh_std, thresh_amp, plot_bad_trials=show_plots)
    raw_paradigm.reject_trials(stds_chan_move, thresh_std, thresh_amp, plot_bad_trials=show_plots)
    for obj in raws:
        obj.expand_channel_layout(all_chans)
    rest_moves = ["active_rest", "passive_rest"]
    grasp_moves = ["hand_closing", "pistol_gesture", "y_gesture", "pincer_grasp"]
    move_names_rest = []
    move_names_grasp = []
    epochs_rest = []
    epochs_grasp = []
    events_rest = []
    events_grasp = []
    interpolated_rest, interpolated_grasp = ([], [])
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
    while True:
        answer = (
            "y"
            if pilot
            else input(f"Use and save {sub_id} Session_{s} for the dataset? (y/n): ")
            .strip()
            .lower()
        )
        if answer in ("y", "n"):
            break
        print("Invalid input, please enter 'y' or 'n'.")
    if answer == "y" and (len(epochs_rest) or len(epochs_grasp)):
        str_dtype = hdf.string_dtype(encoding="utf-8")
        with hdf.File(output_file, "a") as file:
            attributes = {
                "Experiment ID": "I",
                "Reference": "Right Mastoid",
                "GND": "FPz",
                "Channel Names (standard_1005)": np.array(all_chans, dtype=str_dtype),
                "Sampling Frequency (Hz)": fs_new,
                "Event Codes": [0, 1],
                "Event Codes Meanings": np.array(["None", "Movement onset"], dtype=str_dtype),
                "Notch Filter Frequencies (Hz)": np.array(notch_freqs),
                "Bandpass Filter Frequencies (Hz)": np.array([bp_low, bp_high]),
            }
            for key, value in attributes.items():
                if key in file.attrs and (not np.array_equal(file.attrs[key], value)):
                    raise ValueError(f"I file metadata mismatch: {key}")
            for key, value in attributes.items():
                file.attrs[key] = value
            part = file.require_group(f"Participant_{sub_id}")
            session_name, staging_name = (f"Session_{s}", f"_pending_Session_{s}")
            if session_name in part or staging_name in part:
                raise ValueError("I session or unfinished write already exists")
            group = part.create_group(staging_name, track_order=True)
            try:
                group.attrs["Acceptance Status"] = "pending_pilot" if pilot else "accepted"

                def write_movement(name, epochs, events, labels, interpolation):
                    assert len(epochs) == len(events) == len(labels) == len(interpolation)
                    movement = group.create_group(name)
                    movement.create_dataset(
                        "eeg_data",
                        data=epochs,
                        compression="gzip",
                        compression_opts=5,
                        shuffle=True,
                        dtype=np.float32,
                    )
                    movement.create_dataset(
                        "events",
                        data=events.astype(np.int16),
                        compression="gzip",
                        compression_opts=5,
                        shuffle=True,
                    )
                    for key, value in {
                        "Participant ID": sub_id,
                        "Movement Group": name,
                        "Movement Details": np.array(labels, dtype=str_dtype),
                        "Interpolated Channels": np.array(interpolation, dtype=str_dtype),
                    }.items():
                        movement.attrs[key] = value

                if len(epochs_rest):
                    write_movement(
                        "Rest", epochs_rest, events_rest, move_names_rest, interpolated_rest
                    )
                if len(epochs_grasp):
                    write_movement(
                        "Hand Movement",
                        epochs_grasp,
                        events_grasp,
                        move_names_grasp,
                        interpolated_grasp,
                    )
                part.move(staging_name, session_name)
            except Exception:
                if staging_name in part:
                    del part[staging_name]
                raise
        num_rest_all += len(epochs_rest)
        num_grasp_all += len(epochs_grasp)
    for obj in loaded.values():
        if obj is None:
            continue
        obj.raw.close()
