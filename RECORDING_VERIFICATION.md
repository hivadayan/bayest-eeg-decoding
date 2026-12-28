# Verification of Steps 3 and 4

## Results

| Recording | Behavior rows | Log-checked eligible | Eligible errors |
| --- | ---: | ---: | ---: |
| s17 | 2,048 | 2,015 | 217 |
| s30 | 2,048 | 1,519 | 382 |
| s31 | 2,048 | 1,886 | 131 |

The final preprocessing selection contains **69,333 behaviorally eligible trials from 35 recordings**, including 61,931 correct and 7,402 incorrect trials. The full-cohort audit checked the retained events against the BDF status channels and experiment logs. Two timing outliers were excluded after the initial selection of 69,335 trials. EEG artifact rejection remains pending.

## s17

The raw log contains two START_EXP sessions. The raw behavioral file splits into 1,920 rows matching s02 and 2,048 matching s17. Block, trial, running trial, deviation, response and RT comparisons found zero disagreements with equal missing values and 10 ns RT tolerance. The s17 BDF events match the second session's log timestamps.

An exact duplicate screen compared each one-second first-channel segment of s17 against the raw first-channel stream of s02. It found zero matches. This screen cannot rule out altered or partial-channel duplication.

## s30

The log and EEG each contain 1,527 motion onsets. Of the 521 rows without a verified onset, 518 have a matched feedback and three lack a matched feedback. The missing log onset timestamps prevent independent recovery of those times. No reconstructed onset enters the primary selection. Logged feedback and onset matches preserve trial order after gaps.

## s31

Two clock offsets are needed across a discontinuity in the EEG recording. The raw log and EEG support separate clock mappings. Of 2,048 behavioral rows, 1,938 have a log-matched onset, and 1,886 pass the joint onset, feedback and behavioral checks. The remaining 110 lack a unique log-matched onset. Some of these may reflect timing uncertainty beyond the matching window.

All 1,886 retained trials also match the expected trial-number pulse sequence after collapsing consecutive repeated codes. The 52 observed onsets without an eligible joint match are excluded. This conservative selection avoids relying on the earlier gap alignment alone.

## Timing checks

The initial focused verification used a 20 ms matching window and separate clock fits for s31. The final audit extended these checks to all 35 included recordings. Within each verified clock segment, fit the EEG clock to feedback timestamps using alternating blocks and evaluate onset and feedback residuals on held-out blocks in both directions. The retained trials have median onset and feedback residuals of 0.246 ms, with 99th percentiles of 0.651 ms and 0.666 ms respectively. All retained stimulus and feedback samples correspond to actual BDF status transitions. These checks establish log-to-EEG timing agreement. Physical display latency remains unmeasured.

The two largest held-out timing discrepancies were excluded from primary eligibility while preserving their original metadata and event times.

| Recording | Zero-based source row | Maximum absolute residual | Event |
| --- | ---: | ---: | --- |
| s10 | 443 | 23.169 ms | Feedback |
| s21 | 670 | 16.333 ms | Motion onset |

Both exclusions are incorrect decisions and have verification status timing_outlier.

The fixation warnings in s03 and s04 concern their first rows, where no matching fixation trigger was found. The s11 warning has a matching logged fixation within 0.13 ms. The three warnings remain documented for fixation-relative analyses. Stimulus-locked eligibility depends on the motion onset.

## Recording discontinuities and filtering intervals

The full-cohort audit identified four abrupt changes in the EEG-to-log clock offset. Each lies between the verified trials shown below. The exact acquisition splice is bounded by the last observed feedback of the earlier segment and the first verified fixation of the following segment.

| Recording | Last preceding source row | First following source row | Clock offset jump (s) | Earlier segment stops before sample | Following segment starts at sample |
| --- | ---: | ---: | ---: | ---: | ---: |
| s18 | 895 | 896 | -46.996 | 1,777,746 | 1,817,369 |
| s25 | 1023 | 1024 | -92.050 | 1,582,084 | 1,599,590 |
| s31 | 191 | 256 | -226.035 | 282,951 | 287,937 |
| s32 | 511 | 512 | -108.995 | 777,543 | 799,902 |

Use the 39 spans in recording_segments.csv as the continuous processing intervals for the 35 included recordings. Samples in each intervening boundary interval are outside every span, since the exact splice location is uncertain. Filtering and resampling must operate independently on each span. Epoch extraction and padding must remain within its span.

## Outputs and reproduction

The results/verification directory contains trial_selection.csv, selection_summary.csv, joint_counts.csv, status_counts.csv, clock_validation.csv, recording_segments.csv, recording_discontinuities.csv, timing_outliers.csv, the s17 session comparison, s31 pulse checks and fixation warnings. The trial selection contains all 72,576 behavioral rows. Use primary_eligible to select preprocessing input, onset_sample for observed onsets, and the pair of recording_id and eeg_segment_id to look up original-sample filtering bounds.

Run src/verify_recordings.py and src/finalize_verification.py with the same --data argument as Step 3 after generating the earlier synchronization outputs. Run src/check_duplicate_eeg.py with that argument for the exact duplicate screen.

Integrity checks confirmed unique trial and onset assignments, matching stimulus and choice correctness labels, actual BDF triggers, valid span coverage for every eligible trial, and matching reconciliation totals. Five grouped folds containing all four joint-label cells are feasible for each of the 35 recordings at this stage. Five recordings have fewer than five examples in at least one test-fold cell, so Step 6 will reassess fold size, precision and incorrect-trial feasibility after artifact rejection.

Step 5 is ready for approval using this documented selection and filtering manifest.
