# Step 7 — Time-resolved stimulus decoding

## Result

The objective left-versus-right motion decoder was evaluated on 50,389 held-out trials from 33 participants, including 5,446 incorrect decisions. The same trial identities were used for stimulus-locked and response-locked EEG. Each participant contributed equally to the reported cohort means.

| Prespecified window | Mean matched conditional AUC | Descriptive 95% participant-bootstrap interval |
| --- | ---: | ---: |
| 100–200 ms after motion onset | 0.5012 | 0.4914–0.5111 |
| 150–50 ms before the estimated response | 0.5112 | 0.4999–0.5215 |

An AUC of 0.5 corresponds to chance ordering of left and right trials. Early stimulus decoding was close to chance, and the late window estimate was slightly higher. Both descriptive intervals include 0.5. This step estimates stimulus decodability. The planned stimulus-versus-choice comparison requires the independently trained choice decoder, and formal inference is scheduled for Step 11.

![Held-out stimulus decoding curves](results/stimulus_decoding/stimulus_decoding_curves.png)

The curves cover the complete 153-point stimulus grid and 64-point response grid. The shaded uncertainty bands are pointwise participant-bootstrap intervals. They provide descriptive uncertainty across participants and have no across-time correction. The shaded time windows indicate the prespecified early and late summaries.

## Training and scoring

For each participant and alignment, fit a separate L2 logistic regression model at each time point. The inputs were the 64 preprocessed scalp voltages. All 154 block-grouped folds came from the frozen Step 6 manifest. For each fit, the scaler learned its mean and variance from training trials. The four joint stimulus–choice cells each received one quarter of the total training loss weight. The solver and regularization followed [the analysis specification](ANALYSIS_SPECIFICATION.md).

For the primary score, compare opposing stimulus labels within the same test fold, reported choice, reference line axis and absolute motion deviation. Assign half credit to ties. Pool pair credits and counts across folds within each reported choice, then give left and right choices equal weight. This controls the reported choice and the matched nuisance variables in the evaluation. All scores come from held-out trials. A comparison between scores from different fitted folds never enters AUC.

The same held-out scores supplied three prespecified sensitivity analyses.

| Evaluation strata in addition to fold and reported choice | Early AUC | Late AUC |
| --- | ---: | ---: |
| Reference axis and difficulty (primary) | 0.5012 | 0.5112 |
| Full reference direction and difficulty | 0.5019 | 0.5132 |
| Full reference direction, difficulty and training-defined RT group | 0.5033 | 0.5144 |
| No further strata | 0.5022 | 0.5133 |

The same small early-to-late difference in stimulus AUC appears in these descriptive summaries. The comparisons use different subsets of eligible pairs, so their small numerical differences should be interpreted with the corresponding pair counts.

## Restricted label-shuffle diagnostic

Run 20 shuffles at each of five configured anchors. Each repetition shuffled stimulus labels within participant, block, reported choice, full reference direction and difficulty. It preserved the original folds and stratum counts, and fitted the decoder with weights computed from the shuffled training labels. The held-out scores were evaluated against the shuffled stimulus labels.

| Requested diagnostic anchor | Mean of the 20 cohort AUCs |
| --- | ---: |
| Stimulus -100 ms | 0.4976 |
| Stimulus +150 ms | 0.4951 |
| Stimulus +300 ms | 0.4993 |
| Response -200 ms | 0.5010 |
| Response -100 ms | 0.5009 |

The control means span 0.4951–0.5010, close to the 0.5 chance reference. This is a pipeline diagnostic. It does not provide the primary hypothesis tests. The plot displays the 20 participant-averaged values per anchor.

![Restricted shuffle AUCs](results/stimulus_decoding/stimulus_shuffle_diagnostic.png)

## Verification and outputs

- Validated 33,418 regular fits and 15,400 shuffle fits. All converged on the first attempt, and all training-score standard deviations were usable.
- Verified 66 score archives covering each approved trial once per alignment and time point. Raw scores are right-oriented logistic decision margins. Standardized scores use the mean and standard deviation of each training model's training scores.
- Recomputed all 28,644 participant-level AUC rows from the saved scores. The matched pair counts and contributing-trial counts agreed with Step 6 in all four scoring modes.
- Verified all 3,300 participant-level shuffle AUC rows and confirmed that the shuffles preserved the primary matched-pair support.
- Checked the scorer on known examples for ties, single-class strata and score pooling across folds. It also agreed with scikit-learn ROC-AUC in 60 independent synthetic pair-count comparisons with ties.

| Output | Contents |
| --- | --- |
| [participant_auc.csv](results/stimulus_decoding/participant_auc.csv) | Participant curves in all four scoring modes, with conditional AUCs and pair counts |
| [cohort_auc.csv](results/stimulus_decoding/cohort_auc.csv) | Equal-participant primary curves and pointwise bootstrap intervals |
| [window_summary.csv](results/stimulus_decoding/window_summary.csv) | Early and late window means and descriptive intervals |
| [shuffle_auc.csv](results/stimulus_decoding/shuffle_auc.csv) and [shuffle_summary.csv](results/stimulus_decoding/shuffle_summary.csv) | Individual and cohort diagnostic results |
| [fit_audit.csv](results/stimulus_decoding/fit_audit.csv) | Fit identity, time, fold, shuffle repetition, retries and flags |
| [validation.json](results/stimulus_decoding/validation.json) | Completion counts |

The two score archives inside each participant directory contain the original source row keys and fold IDs, time grid, labels, raw margins and training-standardized margins. Use recording ID and source row to join against the frozen manifest.

## Reproduce

Run the following from the project directory with the Step 5 epoch archives and Step 6 fold manifest available.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MPLCONFIGDIR = Join-Path $env:TEMP 'codex-eeg-matplotlib'
.\.venv\Scripts\python.exe -B src\decode_stimulus.py --resume
```

Use the same command with `--aggregate-only` in place of `--resume` to validate and regenerate the cohort summaries from the participant checkpoints. Step 8 can use the same frozen inputs and folds to fit the independent choice decoder.
