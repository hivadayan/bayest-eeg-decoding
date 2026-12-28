# Step 6 — Behavioral analysis and neural decoding feasibility

## Behavioral findings

The behavioral analysis was performed using synchronized trial metadata and the verified preprocessing acceptance flags. The two neural alignment samples were intersected on recording_id and source_row so the early stimulus and late response comparisons can use identical decisions.

| Cohort | Participants | Trials | Incorrect | Pooled accuracy |
| --- | ---: | ---: | ---: | ---: |
| Synchronized input | 35 | 69,333 | 7,402 | 89.32% |
| Stimulus-locked | 35 | 57,026 | 5,792 | 89.84% |
| Response-locked | 35 | 63,809 | 6,726 | 89.46% |
| Both alignments | 35 | 54,181 | 5,513 | 89.82% |
| Primary neural cohort | 33 | 50,389 | 5,446 | 89.19% |

### Difficulty, reaction time and response balance

| Measure | Synchronized input | Both alignments |
| --- | ---: | ---: |
| Accuracy at 15° deviation | 87.88% | 88.46% |
| Accuracy at 30° deviation | 90.76% | 91.19% |
| Median RT, correct trials | 621 ms | 611 ms |
| Median RT, incorrect trials | 661 ms | 671 ms |
| Right responses | 49.77% | 49.76% |

The 30° deviation condition was easier. Averaging the paired accuracy difference equally across participants gave a 2.93 percentage-point advantage in the synchronized data (participant-bootstrap 95% CI 2.03 to 3.91 points) and 2.87 points in the common alignment sample (2.03 to 3.79 points).

Across participants in the common sample, the mean of their paired incorrect-minus-correct median RT differences was 22.7 ms (95% CI 4.1 to 42.7 ms). The corresponding difference before preprocessing was 19.4 ms (95% CI -0.8 to 40.6 ms). This is a behavioral association, with substantial individual variation.

![Behavioral accuracy and psychometric response](results/behavior/behavioral_performance.png)

![Participant reaction times](results/behavior/reaction_times.png)

### Reference orientation and preprocessing retention

The recorded reference directions are 0°, 45°, 90°, 135°, 180°, 225°, 270° and 315°. Their visible line axes, obtained modulo 180°, are 0°, 45°, 90° and 135°. Each block uses one reference axis. Motion coherence is fixed at 0.8 in the eligible data.

| Reference axis | Common trials | Incorrect | Pooled accuracy |
| --- | ---: | ---: | ---: |
| 0° | 13,593 | 1,310 | 90.36% |
| 45° | 13,542 | 1,516 | 88.81% |
| 90° | 13,484 | 1,260 | 90.66% |
| 135° | 13,562 | 1,427 | 89.48% |

The common alignment sample retained 78.58% of correct trials and 74.48% of incorrect trials. The participant-averaged paired retention difference (incorrect minus correct) was -2.53 percentage points (95% CI -4.24 to -0.92). The common sample has a minimum RT of approximately 391 ms due to the predecision window constraints. Results therefore apply to the retained decisions, with difficulty, reference orientation and RT treated as potential covariates or matching variables.

Participant accuracy in the common sample ranged from 58.47% to 98.31%. The behavioral tables preserve this individual variation.

## Final primary cohort and incorrect-trial feasibility

The four objective stimulus–subjective choice combinations in the common sample are:

| Objective stimulus | Subjective choice | All 35 participants | Primary 33 participants |
| --- | --- | ---: | ---: |
| Left | Left | 24,357 | 22,504 |
| Left | Right | 2,648 | 2,609 |
| Right | Left | 2,865 | 2,837 |
| Right | Right | 24,311 | 22,439 |

Require at least 20 trials in each joint category per participant to support independent stimulus and choice estimation and reduce extremely small error-validation samples. Also require sufficient training and test counts for all four categories across disjoint block-grouped folds.

Two participants fall below the joint-category criterion. Their trials remain available in preprocessing and behavioral results.

| Participant | Objective left, choice right | Objective right, choice left | Primary neural status |
| --- | ---: | ---: | --- |
| s15 | 18 | 15 | Excluded (rare error category) |
| s27 | 21 | 13 | Excluded (rare error category) |

This leaves **33 participants, 50,389 trials and 5,446 incorrect trials** in the primary cohort for all three research questions. The inclusion rule uses behavioral counts and fold feasibility. The public history does not independently date this decision relative to neural decoding.

![Incorrect-trial class counts](results/behavior/incorrect_trial_balance.png)

### Validation folds

Keep complete behavioral blocks together within each participant. The locked fold assignments satisfy all of the following.

- A minimum of 5 held-out and 10 training trials in each of the four joint categories.
- All eight reference directions and both difficulty levels represented in each training set, with both difficulty levels also in each test set.
- Every primary trial tested once, with identical folds for stimulus and choice models, both alignments, and all time points.

| Number of folds | Participants |
| --- | ---: |
| 5 | 24 |
| 4 | 7 |
| 3 | 2 |

The 154 frozen folds were independently checked for block overlap, trial identity, class counts, reference and difficulty coverage, and metadata correspondence in the two epoch archives.

### Incorrect-trial precision and matching

To evaluate sensitivity to nuisance information, count incorrect-trial cross-class pairs within each held-out fold after matching difficulty and reference information. Both independent decoders will use the identical error pairs.

| Pair definition | Participants with valid pairs | Median contributing-error fraction | Minimum pairs per participant | Median idealized AUC 95% half-width |
| --- | ---: | ---: | ---: | ---: |
| Within fold | 33 | 100% | 192 | 0.096 |
| Within fold, reference axis and difficulty | 33 | 92.5% | 32 | 0.118 |
| Within fold, full reference direction and difficulty | 33 | 75.8% | 14 | 0.139 |
| Within fold, full direction, difficulty and RT group | 33 | 52.5% | 3 | 0.165 |

The primary error comparison matches reference axis and difficulty. It supplies **15,115 opposing-label pairs from 5,108 contributing incorrect trials**, with at least 35 contributing errors per participant and valid comparisons for all 33 primary participants. Matching the full reference direction and training-defined RT group provides stricter sensitivity analyses.

The precision estimates are idealized null AUC half-widths calculated from the variance of rank-based cross-class pair comparisons, aggregating disjoint held-out strata. They describe counting precision. Shared training samples, actual EEG discriminability and participant differences can alter the uncertainty. The primary matched half-width ranges from 0.056 to 0.254 across participants, so individual error decoding is interpreted cautiously and the inferential unit is the participant.

**RQ3 is feasible as a participant-level comparison of independently decoded stimulus and choice information on held-out incorrect trials.** Whether the predicted temporal shift occurs remains an empirical question.

## Outputs

- [behavior_summary.json](results/behavior/behavior_summary.json) records the primary sample and frozen fold hash.
- [participant_feasibility.csv](results/behavior/participant_feasibility.csv) records the inclusion decision and trial counts per participant.
- [fold_assignments.csv](results/behavior/fold_assignments.csv) supplies the frozen trial-level fold and RT group identifiers for Steps 7–10.
- [fold_summary.csv](results/behavior/fold_summary.csv) documents block assignments and joint counts for every test and training set.
- [matched_pair_support.csv](results/behavior/matched_pair_support.csv) documents the evaluation support and precision for the primary and sensitivity strata.
- Participant, difficulty, reference-direction, response, correctness and RT-stratified behavioral tables are in results/behavior.
- [Analysis specification](ANALYSIS_SPECIFICATION.md) records the hypotheses, model configuration, matched ROC-AUC metric and statistical tests.

Reproduce the behavioral analysis by running src/analyze_behavior.py from the project directory using the project Python environment. The frozen fold manifest has SHA-256 333769d6c763ac9656a61366d478a6554d080a3534dc6c7f834de7e2cde5cc14.
