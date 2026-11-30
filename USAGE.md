# Usage

The `process_A.py` through `process_I.py` scripts convert original recordings into processed EEG epochs in HDF5. The dataset linked in [README.md](README.md) is the published output. To run these scripts, obtain the original recordings for the experiment you want to process.

## Set up Python

Create a Python 3.11 environment with an interactive Matplotlib backend so you can review ICA components and bad channels. Install the shared dependencies from the repository directory. [requirements.txt](requirements.txt) records the core versions from the code checks and includes ONNX Runtime for ICLabel.

```sh
python -m pip install -r requirements.txt
```

Install the additional package for your input format.

- **A and E (GDF)** use the BioSig Python bindings (`Biosig==3.9.1` in the checked environment).
- **F–I (XDF)** use `python -m pip install pyxdf==1.16.8`.

## Configure the inputs

Open the script for your experiment and set `sub_nr`, `input_dir`, `output_dir`, `output_filename` (ending in `.hdf5` or `.h5`), and `channel_names_path` (the supplied `all_channels.txt`). Set the recording filenames in the same script. Filenames can be changed freely as long as the recordings retain the internal fields, channels, streams and markers described in the script comments.

| Experiment | Recording settings |
| --- | --- |
| A | `run_files` maps original run numbers to GDF files. |
| B | `input_filename` points to the participant's MATLAB file with signal, header and events. |
| C | `input_filename` points to the MATLAB file with the paradigm and eye/rest recordings. Set `runs` and, if needed, `excluded_rest_runs`. |
| D | `paradigm_filename` and `rest_filename` point to the EEGLAB `.set` files. Keep any associated `.fdt` files with them. |
| E | `movement_filenames` and `rest_filenames` list the selected GDF files. Use `rest_filenames = []` to omit passive rest. |
| F | `run_files` maps original run numbers to XDF files. Preserve the original participant and run numbers so the appropriate detector thresholds are used. |
| G | `paradigm_filename` and `rest_filename` point to XDF files. Set `paradigm_run` and `rest_run` for their run identifiers. |
| H | `rest_filename` points to the eye/rest XDF. `run_files` maps movement run labels to XDF files. |
| I | `session_files` maps zero-based session indices to four XDF filenames under `paradigm`, `sgeyesub`, `rest_prior` and `rest_after`. `excluded_active_rest_sessions` controls whether the eye/rest recording contributes trials for a given session. |

Here is an example configuration for `process_A.py`.

```python
sub_nr = 1
input_dir = "raw/participant_01"
run_files = {1: "recording_one.gdf", 3: "recording_three.gdf"}
output_dir = "processed"
output_filename = "experiment_A.hdf5"
channel_names_path = "all_channels.txt"
```

## Run and review

Run the configured script from the repository directory.

```sh
python process_A.py
```

Review the ICA plots and confirm which components to remove. Enable `show_plots` where available to inspect the signal and review bad channels. Answer the acceptance prompts for runs, participants or sessions as they appear. Keep `pilot = False` where available to review acceptance interactively.

The HDF5 output contains trial EEG, event arrays, movement labels and per-trial interpolation metadata. The default epoch window runs from 3 seconds before onset to 5 seconds after onset, giving 2,048 samples at 256 Hz. To add another participant to the same experiment, change the participant and input settings and keep the same output file and channel list.

Regenerated datasets may differ from the published dataset because run and session inclusion, ICA component selection, and channel interpolation involve manual decisions.
