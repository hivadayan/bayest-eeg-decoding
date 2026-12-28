# Step 5 — EEG preprocessing and quality control

## Results

All 35 included recordings and all 39 verified EEG processing segments were processed. The final input comprised 69,333 synchronized trials, including 7,402 incorrect decisions.

| Output | Retained trials | Correct | Incorrect | Retention of all input trials | Retention of input errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stimulus-locked | 57,026 | 51,234 | 5,792 | 82.25% | 78.25% |
| Response-locked | 63,809 | 57,083 | 6,726 | 92.03% | 90.87% |
| Present in both | 54,181 | 48,668 | 5,513 | 78.15% | 74.48% |

Every included participant retained epochs of both types. The counts measure eligibility after synchronization, window constraints and automated artifact checks. Step 6 will determine the final incorrect-trial inclusion criteria and compare class balance, retention differences and feasible cross-validation folds. Some participants have relatively few incorrect trials, despite the large aggregate sample.

![Participant-level retention](results/preprocessing/retention_by_participant.png)

## Preprocessing method

### Input, channels and filtering

- Read the original BDF voltage data at 1,024 Hz using MNE-Python. The 64 scalp channel names match the standard BioSemi64 montage. The external electrodes LH, RH, LV and UV were interpreted from their labels as horizontal and vertical eye electrodes. Form bipolar HEOG (LH minus RH) and VEOG (UV minus LV). The other external channels and BDF status channel are excluded from the decoder features.
- Use the independently verified half-open sample spans in results/verification/recording_segments.csv. Reset all causal filter states at the start of each span and carry state between consecutive chunks inside it. The first 12 seconds of each span are reserved for filter settling.
- Apply a causal second-order Butterworth high-pass filter at 0.1 Hz, a 50 Hz notch with Q = 30, and a sixth-order Butterworth low-pass filter at 40 Hz, in that order. The combined filter attenuates the 128 Hz Nyquist frequency of the output grid by approximately 63 dB. The causal impulse-response and chunk-continuity checks passed.
- Extract samples on event-centered 256 Hz grids by taking every fourth original sample from the filtered signal. Preserve the exact observed onset or estimated response sample as the event anchor. The grid interval is 3.90625 ms.

The causal filter limits backward temporal smearing of motor and feedback signals. Its phase response introduces frequency-dependent delay. The later temporal inference must account for this when interpreting absolute neural latencies. The same filtering procedure applies to both decoder targets. [MNE filtering and resampling guidance](https://mne.tools/stable/auto_tutorials/preprocessing/30_filtering_resampling.html).

### Channel quality, reference and eye artifacts

Screen each continuous segment using one-second peak-to-peak windows, neighboring-channel correlations, and clipping counts. Mark a scalp channel as bad if any of the following hold.

| Check | Threshold |
| --- | --- |
| Persistent flat signal | More than 20% of windows below 0.5 µV, or median peak-to-peak below 20% of the typical channel |
| Persistent high-amplitude noise | More than 20% of windows above 300 µV, or median peak-to-peak above four times the typical channel |
| Spatially isolated signal | Maximum correlation with the four nearest montage neighbors below 0.20 |
| Individual clipping | More than 0.1% of samples outside shared saturation events at absolute amplitude of at least 250,000 µV |

Use the average of the good scalp channels as reference. Estimate bipolar EOG regression coefficients from non-task intervals, with alternating one-second groups for fitting and held-out ocular-correlation assessment. Require at least 64 calibration samples above the artifact-strength threshold for each regressor. The strength threshold is the greater of 50 µV and three robust standard deviations. Apply the estimated slopes to the scalp data. The coefficient fit uses signal quality and EOG only, without trial class labels. Corrected epochs receive spherical-spline interpolation at persistent bad-channel locations using the standard BioSemi64 montage, followed by final 64-channel average referencing.

The 51 segment-specific bad-channel flags occurred in 17 segments. The maximum in any segment was eight, below the predetermined maximum of 12. The bad-channel masks and quality metrics are recorded per channel and segment. All 39 segments were retained.

Horizontal EOG regression was fitted in all 39 segments and vertical EOG regression in 37. The first s31 segment and s33 had insufficient vertical artifact calibration samples, so VEOG regression was omitted for those segments. Vertical EOG amplitude rejection still applies to them.

In the 39 held-out calibration checks, the median absolute frontal EEG–EOG correlation decreased in every segment, from a cohort median of 0.473 before correction to 0.083 afterward. The remaining correlation reflects residual ocular activity and other possible shared signals. [MNE artifact regression guidance](https://mne.tools/stable/auto_tutorials/preprocessing/35_artifact_correction_regression.html).

![Held-out EOG correlation](results/preprocessing/ocular_correction_qc.png)

### Localized clipping and muscle artifacts

The cohort inspection discovered a shared clipping burst in s06. At least 16 scalp channels simultaneously reached the clipping threshold for 13,878 samples. The acquisition failure occupies original sample indices 452,516 through 466,532. The exclusion interval, [451,492, 497,253), includes one second before the burst and 30 seconds after it for causal filter recovery, totaling 44.69 seconds. Exclude this interval from quality estimation, EOG calibration, and candidate epochs. Individual channel clipping is assessed outside shared bursts. The same rule is applied to every recording.

This refinement allowed s06 to retain three persistently bad channels and 1,445 stimulus and 1,691 response epochs. The first-pass data for unclipped recordings were reused only after checking zero clipped scalp samples. Reprocessing the unclipped s01 pilot with the revised implementation reproduced its epoch files and trial/channel quality tables byte for byte.

Estimate high-frequency muscle contamination separately using a causal 70–90 Hz band-pass and 62.5 ms RMS bins on the original EEG. Within each segment, set the channel-specific threshold to the maximum of 20 µV, six times median RMS, and median RMS plus eight robust standard deviations. Inspect only full RMS bins inside each epoch on good channels.

### Epochs and rejection

The initial extraction grids below are available for the Step 6 analysis-window specification. Use a minimum 40 ms decision guard before the earlier of recorded feedback and estimated keypress. A response-locked window must also lie entirely after motion onset. No analysis window may extend outside its verified segment or into the initial filter settling interval.

| Alignment | Event anchor | Extracted interval | Time points |
| --- | --- | --- | ---: |
| Stimulus | Observed code 100 motion onset | -250 to +343.75 ms | 153 |
| Response | Motion onset plus logged RT | -296.875 to -50.78125 ms | 64 |

After reference and ocular correction, reject a candidate epoch if measured good-channel EEG exceeds 150 µV peak-to-peak or absolute amplitude, any measured good channel has peak-to-peak below 0.2 µV, bipolar HEOG exceeds 100 µV peak-to-peak, bipolar VEOG exceeds 200 µV peak-to-peak, or the muscle RMS criterion is exceeded. Shared clipping and window-boundary constraints are checked separately. Amplitude checks precede interpolation of persistent bad channels. These are automated signal-quality heuristics and the resulting epochs can contain residual artifacts.

No separate per-epoch baseline subtraction was applied. The pre-motion reference cue can already be visible during the earlier stimulus-locked samples, and the same continuous filtering and reference apply to both alignments. Step 6 can specify any baseline treatment appropriate for the final model. Short response times exclude some trials from the fixed predecision windows. Because reaction time and artifact rejection can affect stimulus–choice class balance, the later analysis must examine the retained groups.

![Reasons for rejection](results/preprocessing/artifact_rejection_causes.png)

The rejection-reason counts in the figure can overlap because an epoch can fail multiple artifact checks. The trial-level QC table records the reasons individually, alongside timing and amplitude measurements.

## Verification and output format

The full validation independently checked all 70 epoch archives for the expected dimensions, finite voltage values, average reference, unique trial keys, class labels and reaction times matching the synchronization selection, original event anchors, span boundaries, filter settling, shared clipping exclusion and decision-phase constraints. The final counts agree with the participant-level reconciliation table.

Each per-participant archive in results/preprocessing is a NumPy .npz file with:

- data, shaped as trials × 64 channels × time points, stored as float32 in µV.
- times_s, channels, sampling_hz, units and recording_id.
- source_row, eeg_segment_id, blockNo, trialNo and runningTrialNo.
- stimulus_label, choice_label, error, RT, diffOri, tarDir and critDir.
- onset_sample, feedback_sample, estimated_response_sample and anchor_sample, in original BDF samples.

Use recording_id and source_row as the exact trial key for matching across alignments. The stimulus and response archives have different accepted trial sets. Use their intersection for analyses that require the same trials.

| Output in this project | Purpose |
| --- | --- |
| [retention_summary.csv](results/preprocessing/retention_summary.csv) | Per-participant trial and incorrect-trial retention for both alignments and their intersection |
| [retained_joint_counts.csv](results/preprocessing/retained_joint_counts.csv) | Retained joint stimulus–choice counts by alignment and recording |
| [trial_qc.csv](results/preprocessing/trial_qc.csv) | Every input trial evaluated for each alignment, with rejection reasons |
| [segment_qc.csv](results/preprocessing/segment_qc.csv) | Segment quality, bad-channel counts, regression flags and validation |
| [clipping_intervals.csv](results/preprocessing/clipping_intervals.csv) | Verified saturation and guarded exclusion intervals |
| [archive_validation.csv](results/preprocessing/archive_validation.csv) | Independent epoch-file validation |
| [qc_summary.json](results/preprocessing/qc_summary.json) | Aggregated QC results |

The individual channel and trial QC tables are also available for each recording. The data archives total approximately 3.07 GiB. Raw BDF files retain their original location.

## Reproduce

From the project directory, with the verified Step 4 outputs in place, run:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -B src\preprocess_eeg.py --data "C:\Users\Acer\Dropbox\PC\Downloads\2b9cbd24e50fad50_BayEst-Q7362_Q7362\2b9cbd24e50fad50_BayEst-Q7362_Q7362\data" --resume
$env:MPLCONFIGDIR = Join-Path $env:TEMP 'codex-eeg-matplotlib'
.\.venv\Scripts\python.exe -B src\validate_preprocessing.py
```

The resume marker binds each completed recording to the verified input files and processing script fingerprint. For a fresh reproduction, omit --resume. No model fitting is part of this step.
