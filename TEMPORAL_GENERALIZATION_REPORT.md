# Step 9 — Temporal generalization

## What we measured

Temporal generalization asks whether an EEG pattern learned at one moment can decode the same label at a different moment. Each matrix row gives the training time and each column gives the testing time. The diagonal is ordinary same-time decoding. An off-diagonal cell shows how well the original decoder worked after moving to a different moment in the held-out EEG. A matched AUC of 0.5 is the chance reference.

We used 50,389 approved trials from 33 participants and kept the 154 frozen block-grouped folds. For each participant, we fit separate L2 logistic regression decoders for objective motion and reported choice. We fit both models at every training time and applied each fitted model to every held-out test time in the same alignment. We repeated this for stimulus-locked and response-locked EEG, yielding matrices on native grids of 153 × 153 and 64 × 64 points, respectively.

At every test time, the EEG channels were standardized using the same training-fold means and scales learned at the model's training time. The implementation incorporated this transformation into the fitted coefficients and intercept before evaluating held-out EEG. The four combinations of objective motion and reported choice received equal total weight during model fitting.

For the primary score, objective-motion trials were compared within the same held-out fold, reported choice, reference axis and difficulty. For choice decoding, the comparison held objective motion fixed instead of choice. We pooled comparable pairs across folds within each conditioning label, then gave the two conditioning labels equal weight. The cohort heatmaps give each participant equal weight.

## How we compared stability

The prespecified response-locked window from −250 to −50 ms contained 52 samples. The analysis compared all 1,020 ordered train–test pairs separated by 40 to 100 ms within that window. For each pair, we subtracted the average of its two same-time AUCs from its across-time AUC. The average of those differences is `G`. A less negative `G` means a smaller loss in decoding performance when moving between times. The participant-level choice stability contrast is `G_choice − G_stimulus`.

The 95% descriptive intervals resample participants 10,000 times and preserve the stimulus–choice pairing. The frozen interpretation rule requires the lower interval bounds for both same-time AUC means and the across-time choice AUC mean to exceed 0.5 before interpreting a positive contrast as greater choice stability. A decoder starting near chance has little performance available to lose across time. The project schedules formal tests and multiple-comparison correction in Step 11.

## What we found

| Response-locked measure | Objective motion, mean [95% interval] | Reported choice, mean [95% interval] |
| --- | ---: | ---: |
| Same-time AUC across the full window | 0.5079 [0.4984, 0.5164] | 0.5323 [0.5187, 0.5484] |
| Same-time AUC reweighted to the endpoints of the selected pairs | 0.5077 [0.4980, 0.5163] | 0.5317 [0.5179, 0.5480] |
| Across-time AUC at 40–100 ms lags | 0.5059 [0.4968, 0.5138] | 0.5258 [0.5126, 0.5411] |
| Change from the pair-matched same-time baseline (`G`) | −0.0018 [−0.0045, 0.0009] | −0.0059 [−0.0101, −0.0019] |

The paired stability contrast was **−0.0041 AUC** (descriptive 95% interval **−0.0073 to −0.0010**). Choice was more decodable across time in absolute terms. It also showed a larger drop from its own same-time baseline, so the prespecified estimate points in the opposite direction from H2. The same-time objective-motion interval includes 0.5, which limits what its smaller drop tells us about the stability of a stimulus representation. The fixed key mapping also means that pre-response choice decoding may include motor preparation.

The estimated contrast was negative when matching on full reference direction and difficulty (−0.0042), when additionally matching on reaction-time group (−0.0040), and when conditioning only on the other label (−0.0043). Each descriptive interval remained below zero. The stimulus-locked cohort maps were mostly near 0.5, while the response-locked choice map showed a broader region of higher AUC near the response. The maps are descriptive. Their cluster-level tests are part of Step 11.

![Temporal generalization for objective motion and reported choice](results/temporal_generalization/temporal_generalization.png)

## Verification

All 66 participant-by-alignment archives passed validation, covering 132 primary matrices and 528 matrices across all scoring modes. Same-time held-out margins and AUCs exactly reproduced the saved Step 7 and Step 8 values. Matched-pair and contributing-trial counts also matched the frozen Step 6 support tables. All 66,836 logistic regression fits converged without retries. We confirmed that each held-out trial was visited once per alignment and that training and test blocks were disjoint. An independent spot check recomputed off-diagonal scores with the direct training-time scaler and explicit held-out pair comparisons. A second check recomputed the cohort means and all participant stability metrics from the saved matrices.

## Outputs and reproduction

- [Cohort heatmaps](results/temporal_generalization/temporal_generalization.png) show both targets and the paired choice-minus-stimulus AUC map for each alignment. The response-locked boxes show the stability window. The numerical contrast uses only the 40–100 ms lags inside each box.
- [Participant stability measures](results/temporal_generalization/participant_stability.csv) and [cohort interval summary](results/temporal_generalization/stability_summary.csv) contain the primary and sensitivity results.
- [Cohort matrix archive](results/temporal_generalization/cohort_matrices.npz) contains mean matrices and their time coordinates. Each participant directory contains separate stimulus-locked and response-locked archives. Their `auc` arrays are indexed by target, scoring mode, training time and testing time. `conditional_auc` adds the left/right conditioning-label dimension before the two time axes.
- [Fit audit](results/temporal_generalization/fit_audit.csv) and [validation summary](results/temporal_generalization/validation.json) record the coverage and checks.

Run the analysis from the project root using the existing Python environment. The `--resume` flag reuses participant checkpoints with matching input and script fingerprints. Use `--aggregate-only` to revalidate and regenerate cohort outputs after all participants have finished.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
& '.\.venv\Scripts\python.exe' -B src\temporal_generalization.py --resume
```
