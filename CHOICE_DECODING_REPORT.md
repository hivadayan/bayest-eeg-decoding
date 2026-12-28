# Step 8 — Time-resolved choice decoding

## Result

The reported left-versus-right choice decoder used the same held-out trials as the objective stimulus decoder. Both analyses cover 50,389 trials from 33 participants, including 5,446 incorrect decisions, with the same 154 block-grouped folds.

| Prespecified window | Stimulus AUC | Choice AUC | Choice minus stimulus AUC (descriptive 95% interval) |
| --- | ---: | ---: | ---: |
| 100–200 ms after motion onset | 0.5012 | 0.4955 | −0.0057 (−0.0161 to +0.0044) |
| 150–50 ms before the estimated response | 0.5112 | 0.5480 | +0.0368 (+0.0179 to +0.0604) |

The relative choice advantage increased by **0.0424 AUC units** from the early to the late window, with a descriptive paired participant-bootstrap 95% interval of +0.0231 to +0.0656. The early difference interval includes zero, so the results support describing an increase in relative choice decodability as a descriptive pattern. A clear early stimulus advantage remains uncertain. The prespecified hypothesis tests and multiplicity correction are scheduled for Step 11.

The late choice AUC interval was 0.5302–0.5693. EEG close to the keypress can contain response preparation activity under the fixed key mapping. The decoder measures information about the reported response, which may reflect both decision and motor activity.

![Paired stimulus and choice decoding curves](results/choice_decoding/paired_decoding_curves.png)

The upper panels show participant-average matched AUCs and the lower panels show paired choice-minus-stimulus differences. The pale rectangular regions mark the frozen windows. The bands are descriptive pointwise participant-bootstrap intervals. The same participant resamples were used for both targets and both alignments in this comparison. The AUC means match the Step 7 stimulus analysis. The shared resampling can give slightly different interval endpoints.

## Training and evaluation

At each time point and for each participant, alignment and fold, independently fit an L2 logistic regression model to the 64 EEG channels with the participant's reported choice as the target. Reuse the identical frozen optimizer settings, training-only scaler and equal weighting of the four stimulus–choice cells from the stimulus analysis. Each score is a held-out margin oriented toward right choice. The saved standardized margin uses the mean and standard deviation of that model's training scores.

Evaluate choice using matched conditional ROC-AUC. Compare opposing choice labels within the same test fold, objective stimulus label, reference axis and difficulty. Pool pair credits and counts within each objective stimulus label, then average the two conditional AUCs with equal weight. The stimulus and choice metrics therefore answer complementary questions on the same underlying trial sets. Their matching rules can select different trial pairs.

The three prespecified sensitivity scorings used the same model fits and saved scores.

| Matching variables in addition to fold and conditioning label | Early choice AUC | Late choice AUC | Early-to-late change in choice advantage |
| --- | ---: | ---: | ---: |
| Reference axis and difficulty (primary) | 0.4955 | 0.5480 | +0.0424 |
| Full reference direction and difficulty | 0.4942 | 0.5470 | +0.0415 |
| Full reference direction, difficulty and training-defined RT group | 0.4959 | 0.5462 | +0.0391 |
| No further matching variables | 0.4962 | 0.5472 | +0.0399 |

All four choices of matching strata show the same descriptive direction. Pair counts differ across strata and are saved with the participant curves.

## Chance diagnostic and verification

Twenty restricted choice-label shuffles were evaluated at each of the five frozen anchors. Each shuffle stayed within participant, block, objective stimulus, full reference direction and difficulty. Shuffled evaluation preserved the primary matched-pair counts. Mean shuffled AUCs across the five anchors ranged from **0.5013 to 0.5037**, close to the 0.5 chance reference. These diagnostic fits are separate from hypothesis testing.

![Choice label-shuffle diagnostic](results/choice_decoding/choice_shuffle_diagnostic.png)

- Validated 33,418 regular fits and 15,400 shuffle fits. All converged on the first attempt, with usable training-score standard deviations.
- Confirmed 66 choice score archives with exactly the same trial IDs, labels, folds and time grids as their Step 7 counterparts.
- Recomputed every participant curve from the archived margins, and verified its paired comparison keys and pair counts against the frozen inputs.
- Validated 28,644 paired curve rows and 3,300 shuffle AUCs. A synthetic test confirmed the sign and size of the early, late and late-minus-early paired contrasts.

## Outputs and reproduction

| Output | Contents |
| --- | --- |
| [Participant choice curves](results/choice_decoding/participant_auc.csv) | Choice AUCs for all four matching modes |
| [Paired cohort curves](results/choice_decoding/paired_cohort_auc.csv) | Both decoders and paired uncertainty at every time point |
| [Paired participant windows](results/choice_decoding/paired_participant_windows.csv) | Individual early and late summaries and the primary RQ1 contrast |
| [Paired window summary](results/choice_decoding/paired_window_summary.csv) | Cohort means and descriptive paired bootstrap intervals |
| [Shuffle summary](results/choice_decoding/shuffle_summary.csv) and [validation](results/choice_decoding/validation.json) | Diagnostic statistics and completion counts |

The participant subdirectories under results/choice_decoding contain the two held-out score archives per person. Both archives identify the actual stimulus and choice labels and mark choice as the prediction target. The aggregate fit audit and shuffle AUC table are saved in the same results directory as the paired summaries.

From the project directory, with Step 5–7 outputs available, run:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MPLCONFIGDIR = Join-Path $env:TEMP 'codex-eeg-matplotlib'
.\.venv\Scripts\python.exe -B src\decode_choice.py --resume
```

Use `--aggregate-only` to validate and rebuild the paired reports from the completed participant checkpoints. Step 9 uses same-target temporal generalization to assess whether the patterns persist across time.
