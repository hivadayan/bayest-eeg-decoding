# BayEst-01 data dictionary

For the finalized preprocessing selection and verification fields, see [Recording verification](RECORDING_VERIFICATION.md). Use results/verification/trial_selection.csv and its primary_eligible flag together with results/verification/recording_segments.csv.

## Trial metadata

The generated results/metadata/trials.csv retains the original behavioral columns and adds the following fields.

| Field | Meaning |
| --- | --- |
| recording_id | BDF and behavioral filename prefix |
| source_row | Zero-based row within the behavioral file |
| blockNo, trialNo | Block and trial numbers within the behavioral file |
| runningTrialNo | Recorded running trial index |
| tarDir | Target motion direction in degrees |
| critDir | Reference direction in degrees |
| diffOri | Signed target deviation relative to the reference, in degrees |
| dotCoh | Motion coherence |
| response | Reported left or right key |
| error | 1 for incorrect, 0 for correct |
| RT | Response time in seconds relative to motion onset |
| goodTrials | Existing behavioral quality flag |
| dropdFrames | Recorded count of dropped display frames |
| stimulus_label | Left for negative diffOri, right for positive diffOri |
| choice_label | Recorded left or right response |
| label_valid | Both binary labels are available |
| error_agrees | Labels agree with the recorded correctness flag |
| behavior_eligible | Preliminary behavioral eligibility, including goodTrials, valid labels, RT in (0, 2] and exclusion of s09 |

## Final synchronization and preprocessing fields

| Field | Meaning |
| --- | --- |
| primary_eligible | Passed behavioral, timing and final outlier checks before EEG artifact rejection |
| verification_status | log_checked, excluded, unresolved or timing_outlier |
| onset_sample, feedback_sample | Original zero-based BDF sample indices for the observed motion and feedback triggers |
| estimated_response_sample | Estimated keypress time based on motion onset and logged RT |
| eeg_segment_id | Zero-based continuous span identifier within a recording |
| onset_log_abs_residual_ms | Absolute motion-onset timing residual against a held-out experiment-log clock fit |
| feedback_log_abs_residual_ms | Absolute feedback timing residual against a held-out experiment-log clock fit |
| largest_log_residual_ms | Maximum of the onset and feedback residuals |

In recording_segments.csv, recording_id and eeg_segment_id identify the continuous span. The start_sample is inclusive and stop_sample_exclusive is exclusive, in original 1,024 Hz BDF samples. The manifest contains 39 spans covering the 35 retained recordings. Filter and resample within these spans, and translate event indices into the span's coordinates before epoching.

## Generated files

- inventory.csv lists EEG file presence, size, behavioral row counts and label checks per recording.
- joint_counts.csv counts eligible trials by recording and stimulus–choice combination.
- trials.csv contains all behavioral rows, including ineligible rows for auditing.

## Recording issues

The dataset notes flag missing triggers in early s04 blocks, dropped frames in s09, two behavioral sessions in the raw s17 log, a restart in s20, incomplete blocks in s22, missing onset triggers in s30 and battery loss in s33. Step 4 verified the s02 and s17 session mapping, excluded s09, reconciled s30 and s31, and audited retained trial events against their logs. Recording discontinuities in s18, s25, s31 and s32 are recorded in recording_discontinuities.csv. See the verification report for the documented exclusions and timing limitations.

## Reproduce

From the project directory, run the following command using the inner data folder in the downloaded dataset.

    .\.venv\Scripts\python.exe src\inspect_metadata.py --data "C:\Users\Acer\Dropbox\PC\Downloads\2b9cbd24e50fad50_BayEst-Q7362_Q7362\2b9cbd24e50fad50_BayEst-Q7362_Q7362\data"

The Step 3 behavior_eligible flag covers behavioral checks. The final primary_eligible flag incorporates Step 4 synchronization and timing exclusions. EEG artifact rejection remains pending.
