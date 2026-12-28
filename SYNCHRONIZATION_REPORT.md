# EEG synchronization report

## Method

Read the low eight bits of the BDF Status channel and extract changes to nonzero codes. Code 99 indicates fixation, 100 motion onset and 101 feedback. Match ordered behavioral rows to feedback events and the single preceding onset since the previous feedback. Check the onset-to-feedback duration against the recorded RT with a 35 ms tolerance.

For unequal feedback and behavioral counts, use order-preserving alignment with gaps and RT timing costs. This alignment is provisional because similar reaction times can produce ambiguous matches. Trial-number pulses contain irregular codes and have not yet been independently decoded.

## Initial synchronization results

- 71,470 rows matched the timing criterion across all recordings.
- 69,432 matched rows passed the preliminary behavioral eligibility rules, including 7,407 errors.
- Median onset-to-feedback minus RT was approximately 0.13 ms. The 99th percentile was 9.14 ms.
- 32 recording IDs had at least 30 eligible errors in each stimulus category.
- s09 was excluded. s30 initially had 1,527 observed onsets and 1,519 matched rows. s31 initially had 1,984 feedback events and 1,983 matched rows. The focused verification subsequently resolved its discontinuity and retained 1,886 trials.
- Fixation interval checks flagged 509 matched rows, 506 in excluded s09. The remaining three warnings in s03, s04 and s11 were investigated during the focused verification.
- The raw s17 behavioral log contains 1,920 preceding rows and 2,048 subsequent rows. Its suffix matches the s17 behavioral sequence on trial indices and stimulus deviations. The s17 BDF timing matches the s17 table for 2,015 rows. The earlier session is not added as a new participant.

## Final synchronization closeout

The final selection includes 69,333 eligible trials, comprising 61,931 correct and 7,402 incorrect decisions across 35 recordings. Held-out experiment-log clock checks covered every initially retained trial, and each eligible motion-onset and feedback trigger was checked directly against its raw BDF status channel.

The two greatest absolute timing residuals were s10 source row 443 (feedback, 23.169 ms) and s21 source row 670 (motion onset, 16.333 ms). Both trials were excluded from primary analysis. The 99th-percentile residuals of the remaining trials are 0.651 ms at motion onset and 0.666 ms at feedback.

Clock discontinuities were verified in s18, s25, s31 and s32. The final processing manifest defines 39 continuous spans. Each span uses zero-based original BDF sample coordinates with an exclusive stop. The interval between the previous segment's last verified feedback and the next segment's first verified fixation is excluded from continuous filtering because the exact splice sample is uncertain.

The detailed boundaries, outlier checks and revised reconciliation are documented in [Recording verification](RECORDING_VERIFICATION.md).

## Outputs

The results/synchronization folder contains the initial event inventories, matched sample indices, timing checks, reconciliation counts and synchronized_trials.csv. The authoritative preprocessing input is results/verification/trial_selection.csv, using primary_eligible and the recording and segment IDs to join results/verification/recording_segments.csv. The estimated response sample is onset plus recorded RT. It carries timing uncertainty and can fall a few samples after the feedback trigger due to timing differences.

Every retained trial falls within its assigned processing span. Step 5 must filter and resample each span independently, and reject epochs whose required samples or padding cross its boundaries. EEG artifacts and usable error counts after rejection remain to be assessed.

## Reproduce

After generating results/metadata with the Step 3 script, run src/sync_events.py with the dataset's data directory, then run src/match_trials.py and src/check_synchronization.py using the project Python environment. Run src/verify_recordings.py and src/finalize_verification.py with the same dataset argument to regenerate the final selection, filtering manifest, timing outlier table and reconciliation reports.
