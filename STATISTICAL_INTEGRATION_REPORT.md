# Step 11 — Statistical tests and neural–behavioral integration

## Primary hypothesis tests

All three tests used the same 33 participants. Each participant contributed one paired contrast and received equal weight. We tested the prespecified positive direction with 100,000 participant sign flips, adjusted the three p-values using Holm’s procedure at family-wise α = 0.05, and computed descriptive 95% intervals using 10,000 paired participant bootstrap resamples. Cohen’s `d_z` is the mean participant contrast divided by its sample standard deviation.

| Hypothesis and prespecified contrast | Mean AUC contrast [95% interval] | Cohen’s `d_z` | One-sided p | Holm p | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| H1 — Increase in choice minus stimulus AUC, all trials | +0.0424 [0.0231, 0.0656] | +0.670 | 0.000030 | 0.000090 | Supported |
| H2 — Choice minus stimulus stability after accounting for same-time AUC | −0.0041 [−0.0073, −0.0010] | −0.438 | 0.99117 | 0.99117 | Predicted increase unsupported |
| H3 — Increase in choice minus stimulus AUC, incorrect trials | +0.0457 [0.0184, 0.0761] | +0.530 | 0.00137 | 0.00274 | Supported |

For **H1**, the mean choice-minus-stimulus difference changed from −0.0057 early (95% interval −0.0161 to +0.0044) to +0.0368 late (+0.0179 to +0.0604). For **H3**, it changed from −0.0008 early (−0.0147 to +0.0138) to +0.0450 late (+0.0208 to +0.0730). In both analyses the early interval includes zero, so the evidence supports an increasing relative choice advantage. A stimulus-to-choice crossover would also require early stimulus dominance.

For **H2**, choice had higher absolute across-time AUC (0.5258 vs 0.5059) and the larger decline from its own same-time baseline. The objective-motion same-time interval (0.4984 to 0.5164) included the 0.5 chance reference. This weak same-time signal limits what its smaller decline can tell us about the stability of stimulus information. The negative estimate is reported with the prespecified positive-direction p-value.

For sensitivity to the pair definition, all three alternate matching rules retained the direction of each primary estimate. The ranges across alternate rules were +0.0391 to +0.0415 for H1, −0.0043 to −0.0040 for H2 and +0.0433 to +0.0559 for H3. The sensitivity estimates are descriptive.

## Cluster tests across time

Each research question had six prespecified maps, covering the stimulus, choice and paired choice-minus-stimulus results in both alignments. We shared 5,000 participant sign patterns across the maps and took the maximum cluster mass across all six maps for each permutation. Clusters used neighboring time points for curves and horizontal or vertical neighbors for matrices. The pointwise threshold was the two-sided 0.05 t cutoff with 32 degrees of freedom. Above-chance maps used positive clusters, and paired maps used clusters of either sign. Within-family p-values were compared with 0.05/3 to account for the three families.

| Trial set | Response-locked map | Observed cluster span | P adjusted across maps and families |
| --- | --- | --- | ---: |
| All trials | Choice above chance | 156 to 51 ms before keypress | 0.0030 |
| All trials | Choice above stimulus | 152 to 51 ms before keypress | 0.0072 |
| Incorrect trials | Choice above chance | 133 to 51 ms before keypress | 0.0018 |
| Incorrect trials | Choice above stimulus | 133 to 51 ms before keypress | 0.0042 |

Four response-locked clusters survived correction. The stimulus-locked curves, stimulus-only response curves and RQ2 temporal generalization maps yielded zero corrected clusters. The cluster spans describe the observed samples contributing to each effect. Their edges give uncertain onset information, and each cluster extends to the last available response-locked sample.

![Time-resolved cluster results for all trials and incorrect trials](results/statistical_integration/time_resolved_cluster_results.png)

[View the temporal generalization t maps](results/statistical_integration/temporal_cluster_results.png).

## Neural–behavioral models

For each trial, we averaged the standardized, held-out objective-motion score across the early stimulus window and the standardized, held-out choice score across the late response window. We validated the recording IDs, trial keys, folds, labels and time grids in the 66 score archives used. Each score had already been standardized using its own training fold. We then centered and scaled the continuous model predictors across the eligible analysis trials, separately for each score orientation. A one-unit change in a neural predictor represents one standard deviation of that oriented, trial-level score.

Each model included a participant random intercept, full reference direction as a categorical fixed effect, and globally centered and scaled block number. The binary models additionally included standardized log reaction time. The choice model used signed stimulus deviation in 15° units, then centered and scaled it. The incorrect-decision and log reaction time models used a 30° versus 15° absolute-deviation indicator. The reaction time model additionally included correctness.

The two binary models used the specified binomial mixed models with variational Bayes, a fixed-effect Gaussian prior SD of 2 and a random-intercept log-SD prior of 0.5. Their intervals are approximate 95% credible intervals. The log reaction time model used a Gaussian mixed model fitted by maximum likelihood with 95% Wald confidence intervals. The fixed key mapping makes the late choice score compatible with both decision-related signals and motor preparation. Its association with reported choice reflects held-out predictive information from a decoder trained to predict that same outcome.

All 50,389 approved trials, including 5,446 errors, had usable scores in both windows. The planned random-intercept models estimated a common neural slope across participants. This assumption gave tighter intervals than the follow-up analysis below, particularly for the late choice score. The planned fits are retained as a record of the original specification.

### Participant-varying neural effects

For the follow-up, we fit each outcome separately for each participant using the same two neural predictors and behavioral covariates as above. This allowed both neural slopes and the nuisance coefficients to vary. We then pooled each neural slope on its coefficient scale using a random-effects model that accounts for within-participant estimation error and between-participant variation. We used the Paule–Mandel variance estimator and modified Hartung–Knapp 95% confidence intervals with 32 degrees of freedom. All 33 participants contributed to each estimate. Odds ratios apply per standard deviation of the corresponding trial-level predictor. [Röver, Knapp and Friede, 2015](https://link.springer.com/article/10.1186/s12874-015-0091-1)

| Outcome | Early objective-motion score [95% CI] | Late reported-choice score [95% CI] |
| --- | ---: | ---: |
| Right choice, odds ratio with right-oriented scores | 1.036 [0.991, 1.082] | 1.278 [1.127, 1.449] |
| Incorrect decision, odds ratio with both scores aligned to objective motion | 0.960 [0.912, 1.010] | 0.765 [0.671, 0.872] |
| Log reaction time, coefficient with scores aligned to their respective labels | +0.00105 [−0.00179, +0.00389] | +0.00166 [−0.00130, +0.00463] |

For reporting right, the late choice interval widened from 1.218–1.286 in the planned model to 1.127–1.449. The estimated between-participant standard deviation was 0.340 on the log-odds scale. The late choice score remained associated with reported choice and with fewer errors when oriented to objective motion. Both early stimulus odds-ratio intervals now include 1, and both reaction-time intervals include zero. These follow-up intervals guide the interpretation of the secondary outcomes. The choice score was trained to predict choice, and orienting it toward objective motion reverses the sign of a score favoring an incorrect report. Its relationship with errors therefore describes predictive information in the decoded choice.

## Verification

We recomputed each primary contrast from the saved curves or matrices and checked the participant values against Steps 8–10. An independent calculation reproduced the primary null means, Holm p-values, paired effect sizes, bootstrap intervals, all 18 observed t maps and their cluster masses and p-values. We recomputed sampled permutation maxima directly from participant data for all three families. We also independently checked all trial predictors and verified the accepted reaction-time solution using a separate optimizer.

For the follow-up, all 99 participant-specific outcome models passed the design and coefficient checks. An independent root solver reproduced all six pooled estimates, variance components and confidence intervals.

## Outputs and reproduction

- [Primary tests](results/statistical_integration/primary_tests.csv), [participant contrasts](results/statistical_integration/primary_participant_contrasts.csv), [component and sensitivity estimates](results/statistical_integration/component_estimates.csv) and [primary null distributions](results/statistical_integration/primary_null.npz)
- [Cluster table](results/statistical_integration/clusters.csv), [cluster null maxima](results/statistical_integration/cluster_null_maxima.npz) and [inference audit](results/statistical_integration/inference_audit.json)
- [Cluster maps for RQ1](results/statistical_integration/rq1_cluster_maps.npz), [RQ2](results/statistical_integration/rq2_cluster_maps.npz) and [RQ3](results/statistical_integration/rq3_cluster_maps.npz), including the exact masks for corrected clusters
- [Participant-varying neural estimates](results/statistical_integration/neural_behavior_random_slopes.csv) and [participant coefficients](results/statistical_integration/neural_behavior_participant_slopes.csv)
- [Planned random-intercept estimates](results/statistical_integration/neural_behavior_effects.csv), [original model audit](results/statistical_integration/neural_behavior_audit.json), [model trial table](results/statistical_integration/neural_behavior_trials.csv) and [predictor scaling](results/statistical_integration/predictor_scaling.csv)

Run the two scripts from the project root using the existing Python environment.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
& '.\.venv\Scripts\python.exe' -B src\infer_decoding.py
& '.\.venv\Scripts\python.exe' -B src\fit_neural_behavior.py
& '.\.venv\Scripts\python.exe' -B src\fit_neural_behavior_random_slopes.py
```
