# Process original recordings and export EEG epochs.
# Edit participant, source/output paths and recording selections below.

import mne
import pyxdf
import h5py as hdf
import numpy as np
import matplotlib.pyplot as plt
from data_processing import PreprocessedData
from pathlib import Path
from datetime import datetime
import json
import random

# TODO: Set the output participant number and random seed for virtual-rest timing.
sub_nr = 1
seed = 42
# TODO: Set the folder, eye/rest .xdf filename, and movement run-label/filename mapping.
# Eye/rest streams: BrainVision RDA and eyeblock-marker (names may have a suffix).
# Movement streams: BrainVision RDA, ParadigmMarkersCBSP and MoCap (x/y/validity).
# EEG streams retain channel metadata, four leading EOG channels and a trailing marker channel.
# Movement markers use cue 2 and conditions 21-25; rest markers use active-rest code 1.
# Use the original run labels for metadata.
input_dir = ""
rest_filename = ""
run_files = {"run1": ""}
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
source_root = Path(input_dir).expanduser()
output_root = Path(output_dir).expanduser()
output_root.mkdir(parents=True, exist_ok=True)
output_file = output_root / output_filename
processing_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def ask_acceptance(prompt):
    while True:
        answer = input(prompt).strip().lower()
        if answer in ("y", "n"):
            return answer
        print("Invalid input, please enter 'y' or 'n'.")


mne.set_log_level("WARNING")
experiment_id = "H"
all_chans = np.loadtxt(Path(channel_names_path).expanduser(), dtype=str).tolist()
sub_id = experiment_id + str(sub_nr).zfill(2)
rest_id = {"active_rest_onset": 1}
event_id_rest = {"1": 1}
movement_id = {
    "move_cue": 2,
    "hand_closing": 21,
    "pincer_grasp": 22,
    "pistol_gesture": 23,
    "y_gesture": 25,
    "active_rest": 24,
    "hand_closing_onset": 210,
    "pincer_grasp_onset": 220,
    "pistol_gesture_onset": 230,
    "y_gesture_onset": 250,
    "active_rest_onset": 240,
}
event_id_move = {
    "2": 2,
    "21": 21,
    "22": 22,
    "23": 23,
    "24": 24,
    "25": 25,
    "210": 210,
    "220": 220,
    "230": 230,
    "250": 250,
    "240": 240,
}
print("\n\n#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#")
print(f"Starting processing for subject {sub_nr} SGEYESUB")
print("#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#\n\n")
path_sgeyesub = str(source_root / rest_filename)
streams_sgeyesub, _ = pyxdf.load_xdf(path_sgeyesub)
streamnames_sgeyesub = []
for i in range(len(streams_sgeyesub)):
    name = streams_sgeyesub[i]["info"]["name"][0]
    streamnames_sgeyesub.append(name)
eeg_data_sgeyesub = streams_sgeyesub[streamnames_sgeyesub.index("BrainVision RDA")][
    "time_series"
].T[:-1, :]
eeg_time_sgeyesub = streams_sgeyesub[streamnames_sgeyesub.index("BrainVision RDA")]["time_stamps"]
idx_eye = next(
    (i for i, name in enumerate(streamnames_sgeyesub) if name.startswith("eyeblock-marker"))
)
marker_sgeyesub = np.squeeze(streams_sgeyesub[idx_eye]["time_series"].T)
marker_time_sgeyesub = streams_sgeyesub[idx_eye]["time_stamps"]
fs = round(
    streams_sgeyesub[streamnames_sgeyesub.index("BrainVision RDA")]["info"]["effective_srate"]
)
ch_location_sgeyesub = streams_sgeyesub[streamnames_sgeyesub.index("BrainVision RDA")]["info"][
    "desc"
][0]["channels"][0]["channel"]
ch_names_sgeyesub = [i["label"][0] for i in ch_location_sgeyesub][:-1]
ch_types = ["eog"] * 4 + ["eeg"] * (len(ch_names_sgeyesub) - 4)
ch_names_eeg_sgeyesub = [n for n, t in zip(ch_names_sgeyesub, ch_types) if t == "eeg"]
t0_sgeyesub = min(eeg_time_sgeyesub[0], marker_time_sgeyesub[0])
eeg_time_sgeyesub = eeg_time_sgeyesub - t0_sgeyesub
marker_time_sgeyesub = marker_time_sgeyesub - t0_sgeyesub
info_sgeyesub = mne.create_info(ch_names=ch_names_sgeyesub, sfreq=fs, ch_types=ch_types)
raw_mne_rest = mne.io.RawArray(data=eeg_data_sgeyesub, info=info_sgeyesub)
raw_rest = PreprocessedData(
    raw_mne_rest,
    experiment=experiment_id,
    subject=sub_id,
    session=1,
    event_id=event_id_rest,
    movement_id=rest_id,
    ch_names_eeg=ch_names_eeg_sgeyesub,
    eeg_times=eeg_time_sgeyesub,
)
raw_rest.set_montage("standard_1005")
notch_freqs, bp_low, bp_high = ([50, 100], 0.5, 90)
scaling = 1e-06
raw_rest.scale_data(scaling)
notch_freqs = [50, 100]
bp_low = 0.5
bp_high = 90
raw_rest.filter_data(notch_freqs, bp_low, bp_high)
k = 3.5
interpolated_chans_rest = raw_rest.interpolate_bad_chans(
    bp_low, bp_high, k, plot_psd=True, plot_timeseries=True
)
raw_rest.resample_causal(fs_new)
raw_rest.annotate_rest_onset_HIJ(marker_sgeyesub, marker_time_sgeyesub)
raw_rest.perform_ica(plot_raw=True)
scaling = 1000000.0
raw_rest.scale_data(scaling)
epochs_rest, events_rest, move_types_rest = raw_rest.create_epochs(before, after)
stds_chan_rest = (
    np.std(epochs_rest, axis=(0, 2)) if len(epochs_rest) else np.ones(len(raw_rest.ch_names_eeg))
)
if not len(epochs_rest):
    print("No SGEYESUB epochs survive; continuing with paradigm runs.")
thresh_std = 5
thresh_amp = 8
raw_rest.reject_trials(stds_chan_rest, thresh_std, thresh_amp, plot_bad_trials=False)
raw_rest.expand_channel_layout(all_chans)
runs = sorted(run_files)
raws = []
for run_index, r in enumerate(runs):
    print("\n\n#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#")
    print(f"Starting processing for subject {sub_nr} run {r}")
    print("#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#\n\n")
    path_paradigm = str(source_root / run_files[r])
    streams_paradigm, _ = pyxdf.load_xdf(path_paradigm)
    streamnames_paradigm = []
    for i in range(len(streams_paradigm)):
        name = streams_paradigm[i]["info"]["name"][0]
        streamnames_paradigm.append(name)
    eeg_data_paradigm = streams_paradigm[streamnames_paradigm.index("BrainVision RDA")][
        "time_series"
    ].T[:-1, :]
    eeg_time_paradigm = streams_paradigm[streamnames_paradigm.index("BrainVision RDA")][
        "time_stamps"
    ]
    marker_paradigm = np.squeeze(
        streams_paradigm[streamnames_paradigm.index("ParadigmMarkersCBSP")]["time_series"]
    ).T
    if len(marker_paradigm.shape) == 0:
        marker_paradigm = np.array([marker_paradigm])
    marker_time_paradigm = streams_paradigm[streamnames_paradigm.index("ParadigmMarkersCBSP")][
        "time_stamps"
    ]
    mocap_data_paradigm = streams_paradigm[streamnames_paradigm.index("MoCap")]["time_series"].T
    mocap_time_paradigm = streams_paradigm[streamnames_paradigm.index("MoCap")]["time_stamps"]
    fs_mocap = round(
        streams_paradigm[streamnames_paradigm.index("MoCap")]["info"]["effective_srate"]
    )
    fs = round(
        streams_paradigm[streamnames_paradigm.index("BrainVision RDA")]["info"]["effective_srate"]
    )
    num_move_marker = 0
    move_id_short = movement_id.copy()
    move_id_short.pop("move_cue")
    for m in marker_paradigm:
        if m in move_id_short.values():
            num_move_marker += 1
    if num_move_marker < len(move_id_short):
        print("\n\n--------------------------------------")
        print("Self-paced round detected --> Skipping\n\n")
        trial_codes = {
            v
            for name, v in movement_id.items()
            if name != "move_cue" and (not name.endswith("_onset"))
        }
        n_labels = sum((m in trial_codes for m in marker_paradigm))
        continue
    ch_location_paradigm = streams_paradigm[streamnames_paradigm.index("BrainVision RDA")]["info"][
        "desc"
    ][0]["channels"][0]["channel"]
    ch_names_paradigm = [i["label"][0] for i in ch_location_paradigm][:-1]
    ch_types = ["eog"] * 4 + ["eeg"] * (len(ch_names_paradigm) - 4)
    ch_names_eeg_paradigm = [n for n, t in zip(ch_names_paradigm, ch_types) if t == "eeg"]
    ch_location_mocap = streams_paradigm[streamnames_paradigm.index("MoCap")]["info"]["desc"][0][
        "channels"
    ][0]["channel"]
    ch_names_mocap = [i["label"][0] for i in ch_location_mocap]
    t0_paradigm = min(eeg_time_paradigm[0], marker_time_paradigm[0], mocap_time_paradigm[0])
    eeg_time_paradigm = eeg_time_paradigm - t0_paradigm
    marker_time_paradigm = marker_time_paradigm - t0_paradigm
    mocap_time_paradigm = mocap_time_paradigm - t0_paradigm
    info_paradigm = mne.create_info(ch_names=ch_names_paradigm, sfreq=fs, ch_types=ch_types)
    raw_mne_move = mne.io.RawArray(data=eeg_data_paradigm, info=info_paradigm)
    raw_move = PreprocessedData(
        raw_mne_move,
        experiment=experiment_id,
        subject=sub_id,
        session=1,
        run=Path(r).stem,
        event_id=event_id_move,
        movement_id=movement_id,
        ch_names_eeg=ch_names_eeg_paradigm,
        eeg_times=eeg_time_paradigm,
        mocap_data=mocap_data_paradigm,
        mocap_times=mocap_time_paradigm,
        ch_names_mocap=ch_names_mocap,
        fs_mocap=fs_mocap,
    )
    raw_move.set_montage("standard_1005")
    scaling = 1e-06
    raw_move.scale_data(scaling)
    notch_freqs = [50, 100]
    bp_low = 0.5
    bp_high = 90
    raw_move.filter_data(notch_freqs, bp_low, bp_high)
    k = 3.5
    interpolated_chans_move = raw_move.interpolate_bad_chans(
        bp_low, bp_high, k, plot_psd=True, plot_timeseries=True
    )
    raw_move.resample_causal(fs_new)
    run_seed = seed
    random.seed(run_seed)
    raw_move.processing_details["rest_onset_seed"] = run_seed
    raw_move.annotate_move_onset_I(
        marker_paradigm, marker_time_paradigm, k=1 / 20, plot_moves=False
    )
    plt.show(block=True)
    raw_move.perform_ica(plot_raw=True)
    scaling = 1000000.0
    raw_move.scale_data(scaling)
    epochs_move, events_move, move_types_move = raw_move.create_epochs(before, after)
    answer = ask_acceptance(
        "\n\n++++++++++ Use and save this run for the dataset? ++++++++++ \n(y/n): "
    )
    if answer.lower() == "n":
        print("Skipping this run...\n")
        continue
    print("Saving and proceeding...\n")
    raws.append(raw_move)
epochs_move_all = []
for r in raws:
    epochs_move_all.append(r.epochs)
epochs_move_all = np.concatenate(epochs_move_all, axis=0) if epochs_move_all else None
stds_chan_move = (
    np.std(epochs_move_all, axis=(0, 2))
    if epochs_move_all is not None and len(epochs_move_all)
    else None
)
thresh_std = 5
thresh_amp = 8
for r in raws:
    r.reject_trials(
        stds_chan_move if stds_chan_move is not None else np.ones(len(r.ch_names_eeg)),
        thresh_std,
        thresh_amp,
        plot_bad_trials=False,
    )
    r.expand_channel_layout(all_chans)
raws.append(raw_rest)
rest_moves = ["active_rest"]
grasp_moves = ["hand_closing", "pincer_grasp", "pistol_gesture", "y_gesture"]
move_names_rest = []
move_names_grasp = []
interpolated_rest = []
interpolated_grasp = []
epochs_rest = []
epochs_grasp = []
events_rest = []
events_grasp = []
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
    answer = ask_acceptance(
        "\n++++++++++ Use and save this participant for the dataset? ++++++++++\n(y/n): "
    )
    if answer == "y" and (not len(epochs_rest) + len(epochs_grasp)):
        print("No trials remain; this participant cannot be exported.")
        answer = "n"
    if answer.lower() == "y":
        print("Saving and proceeding...\n")
        with hdf.File(output_file, "a") as file:
            if f"Participant_{sub_id}" in file:
                raise ValueError("Participant already exists; refusing duplicate export")
            attribute_file = {
                "Experiment ID": experiment_id,
                "Reference": "FCz",
                "GND": "Right Mastoid",
                "Channel Names (standard_1005)": np.array(all_chans, dtype=str_dtype),
                "Sampling Frequency (Hz)": fs_new,
                "Event Codes": [0, 1],
                "Event Codes Meanings": np.array(["None", "Movement onset"], dtype=str_dtype),
                "Notch Filter Frequencies (Hz)": np.array(notch_freqs),
                "Bandpass Filter Frequencies (Hz)": np.array([bp_low, bp_high]),
            }
            for key, val in attribute_file.items():
                file.attrs[key] = val
            staging_name = f"_processing_{sub_id}_{processing_id}"
            grp_part = file.create_group(staging_name, track_order=True)

            def write_movement(group, epochs, events, attrs):
                if (
                    not len(epochs)
                    == len(events)
                    == len(attrs["Movement Details"])
                    == len(attrs["Interpolated Channels"])
                ):
                    raise ValueError("Trial metadata alignment failure")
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

            try:
                write_movement(
                    grp_part.create_group("Rest", track_order=True),
                    epochs_rest,
                    events_rest,
                    attribute_rest,
                )
                write_movement(
                    grp_part.create_group("Hand Movement", track_order=True),
                    epochs_grasp,
                    events_grasp,
                    attribute_grasp,
                )
                file.move(staging_name, f"Participant_{sub_id}")
            except BaseException:
                del file[staging_name]
                raise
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
