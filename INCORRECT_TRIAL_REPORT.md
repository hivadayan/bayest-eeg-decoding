# Step 10 — Incorrect-trial analysis

## What we did

We asked whether the EEG on incorrect trials contained more information about the objective motion or the participant’s reported choice, and whether that balance changed before the keypress. We reused the held-out scores from the two independent L2 logistic regression decoders trained in Steps 7 and 8. Training had included both correct and incorrect trials, with whole blocks held out together. We selected incorrect trials only for evaluation and reused the same 154 folds and 33 participants.

On an incorrect trial, the objective motion label and reported choice are opposite. We compared incorrect trials with opposite stimuli within the same test fold, reference axis and difficulty. Each decoder was evaluated against its own label on the same pair of trials. A pair earned one point for a correct ranking and half a point for a tie. We divided the total points by the total number of pairs within each participant. An AUC of 0.5 is the chance reference.

Of the 5,446 available incorrect trials, 5,108 contributed at least one comparison under the primary matching rule. The other 338 had no opposite-label partner in their matching group. The resulting 15,115 pairs reproduce the support established in Step 6. Every participant contributed, with at least 35 matched incorrect trials each. Cohort results weight participants equally, and the 95% descriptive intervals use 10,000 paired participant bootstrap resamples.

## What we found

Each prespecified window contains 26 samples on the 256 Hz grid. The early window is aligned to motion onset. The late window is aligned to the estimated keypress.

| Window | Objective motion AUC | Reported choice AUC | Choice minus stimulus AUC |
| --- | ---: | ---: | ---: |
| Early, 100–200 ms after motion onset | 0.4935 [0.4710, 0.5159] | 0.4928 [0.4690, 0.5156] | −0.0008 [−0.0147, 0.0138] |
| Late, 150–50 ms before the keypress | 0.5137 [0.4913, 0.5343] | 0.5587 [0.5320, 0.5861] | +0.0450 [0.0208, 0.0730] |

The prespecified H3 contrast, the late choice advantage minus the early choice advantage, was **+0.0457 AUC** (descriptive 95% interval **+0.0184 to +0.0761**). The pattern is consistent with increasing relative choice decodability as the response approaches. Both early target intervals include chance, and the early choice-minus-stimulus interval includes zero. A crossover would require clear early stimulus dominance as well as late choice dominance. The late choice interval is above 0.5, while the late stimulus interval includes 0.5.

The all-trial conditional comparison in Step 8 showed a similar descriptive increase of +0.0424 AUC. This comparison is descriptive because the two analyses use different scoring rules and overlapping trials. The error-only result compares predictive information from two different models. Choice-related decoding close to the keypress may also include motor preparation because the response keys were fixed. Formal hypothesis tests, multiple-comparison correction and cluster tests are scheduled for Step 11.

![Incorrect-trial decoding in stimulus- and response-locked EEG](results/incorrect_decoding/incorrect_decoding_curves.png)

The shaded vertical regions mark the frozen windows. The bands are pointwise 95% participant-bootstrap intervals. The lower panels show the paired difference at each time point. The entire response-locked grid precedes the keypress.

## Sensitivity checks

All 33 participants had valid comparisons under every matching rule. Reaction-time groups use the training-fold median recorded in the frozen manifest. Pair counts describe scoring support, and individual trials can contribute to more than one pair.

| Pair definition within each fold | Contributing errors | Matched pairs | Late-minus-early choice advantage [95% interval] |
| --- | ---: | ---: | ---: |
| Reference axis and difficulty, primary | 5,108 | 15,115 | +0.0457 [0.0184, 0.0761] |
| Full reference direction and difficulty | 4,432 | 7,740 | +0.0529 [0.0237, 0.0849] |
| Full reference direction, difficulty and reaction-time group | 3,552 | 4,066 | +0.0559 [0.0241, 0.0898] |
| Fold only | 5,446 | 64,529 | +0.0433 [0.0215, 0.0697] |

The estimated increase stayed positive in all four comparisons. The tightest matching rule left as few as six contributing errors for one participant, so individual scores under that rule have limited precision.

## Verification and outputs

All 132 input score archives matched the frozen recording IDs, trial keys, stimulus and choice labels, fold assignments and time grids. The block split was disjoint and every training fold contained all four stimulus–choice categories. We checked ties and single-class strata with known examples. An independent calculation enumerated held-out pairs for every participant and reproduced the complete curves, window averages and bootstrap summaries.

- [Paired participant curves](results/incorrect_decoding/paired_participant_auc.csv) and [cohort curves](results/incorrect_decoding/paired_cohort_auc.csv)
- [Participant window contrasts for Step 11](results/incorrect_decoding/paired_participant_windows.csv) and [cohort interval summary](results/incorrect_decoding/paired_window_summary.csv)
- [Matched pair and trial counts](results/incorrect_decoding/pair_support.csv) and [validation summary](results/incorrect_decoding/validation.json)

Run the analysis from the project root using the existing Python environment.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
& '.\.venv\Scripts\python.exe' -B src\decode_incorrect.py
```
