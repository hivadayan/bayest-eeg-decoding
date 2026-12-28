# Stimulus and choice decoding during visual-motion decisions

## Abstract

We reanalyzed BayEst-01 scalp EEG to compare the time courses and temporal stability of information about objective motion and reported choice. Independent, L2-regularized logistic regressions were evaluated on held-out blocks from 33 participants and 50,389 trials. Relative choice decodability increased from 100–200 ms after motion onset to 150–50 ms before the keypress on all trials (+0.0424 AUC, Holm-adjusted p = 0.000090) and on incorrect trials (+0.0457 AUC, adjusted p = 0.00274). The early intervals were compatible with equal stimulus and choice decodability. Choice had higher across-time AUC before the response, but the stability contrast accounting for same-time performance pointed opposite to the predicted choice advantage (−0.0041 AUC, adjusted one-sided p = 0.99117). These results identify a growing pre-response advantage for decoding the reported choice, with decision-related processing and motor preparation both plausible contributors.

## Research questions

1. **Sensory-to-decision dynamics.** Does choice become relatively more decodable than objective motion as the response approaches?
2. **Temporal stability.** Does choice decoding lose less accuracy than stimulus decoding when the training and test times differ?
3. **Incorrect decisions.** When objective motion and reported choice disagree, how does their relative decodability change over time?

Evidence-accumulation models provide a framework for understanding how sensory information informs choices. Scalp EEG can contain overlapping sensory, decision and motor signals. Comparing held-out stimulus and choice decoding quantifies how much information is available to the two classifiers at specific times. The analysis tests relative decodability, while a mechanistic claim would require evidence that separates those underlying processes. [Heekeren et al., 2008](https://www.nature.com/articles/nrn2374) · [O’Connell et al., 2018](https://pubmed.ncbi.nlm.nih.gov/30007746/)

## Methods

### Data and sample selection

BayEst-01 recorded EEG and behavior from 36 adults making visual-motion judgments. Participants reported whether dot motion deviated clockwise or counterclockwise from a line criterion. We encoded objective direction from the sign of the experimental deviation and reported choice from the response, using left and right as the two class labels. [Rangelov, Mattingley and Lloyd, 2024, BayEst-01](https://doi.org/10.48610/1519e3c) · [UQ dataset description and reuse acknowledgement](https://rdm.uq.edu.au/files/c083a24d-77f9-4c42-832c-37538a6f2dc8)

**What the stimulus label measures.** It is the experimenter-assigned side of the motion deviation relative to the trial’s reference line. The sign of `diffOri` puts −30° and −15° in one class and +15° and +30° in the other. The label collapses the magnitude and reference direction into a binary category. It therefore captures relative direction, with magnitude and reference handled separately in matching. It is not a measure of absolute screen motion, trial-by-trial evidence strength, what the participant perceived, or whether the participant was correct. Weak stimulus decoding leaves open whether the EEG encoded those other aspects of the stimulus.

| Selection stage | Recordings | Trials | Incorrect trials |
| --- | ---: | ---: | ---: |
| Verified synchronization and behavioral eligibility | 35 | 69,333 | 7,402 |
| Valid stimulus-locked epochs | 35 | 57,026 | 5,792 |
| Valid response-locked epochs | 35 | 63,809 | 6,726 |
| Valid in both alignments | 35 | 54,181 | 5,513 |
| Frozen primary neural cohort | 33 | 50,389 | 5,446 |

The source notes excluded `s09`. Verification separated the two sessions in the `s17` log, required observed onsets for `s30`, and verified trial assignments on either side of the `s31` discontinuity. Four recording discontinuities were handled with separate processing spans. Two timing outliers and unresolved trial assignments were excluded from primary eligibility. After preprocessing, `s15` and `s27` lacked enough trials in one error category for the frozen neural validation criteria. The other 33 participants used the same trials for both alignments. [Recording verification](RECORDING_VERIFICATION.md) · [Behavioral feasibility](BEHAVIORAL_ANALYSIS_REPORT.md)

### EEG processing and decoder validation

The original EEG was sampled at 1,024 Hz. Each verified continuous span was filtered independently with a causal 0.1 Hz high-pass, 50 Hz notch and 40 Hz low-pass. Processing included channel screening, bipolar EOG regression where calibration allowed, interpolation of persistently bad channels, average referencing, and artifact and boundary checks. EEG epochs used 64 scalp channels and event-centered 256 Hz sampling. The stimulus-locked grid used observed motion onsets. The response-locked grid used onset plus recorded reaction time as the keypress estimate. Available grids contained 153 stimulus-locked and 64 pre-response samples. [Preprocessing and retention checks](PREPROCESSING_REPORT.md)

The two independent logistic regressions used fixed L2 regularization (`alpha = 1`, equivalent to `C = 1`) and LBFGS. Each model was fitted separately for each participant, alignment and time point, with standardization learned from training trials only. The 154 shared folds held out whole blocks. Training weights gave the four joint stimulus–choice categories equal total weight. Within each test fold, the primary AUC compared opposite target labels within the same other-label, reference-axis and difficulty group. Pair credit was pooled within each conditioning label, with equal weight given to the two conditioning labels. Temporal generalization used the same target, participant and alignment at all train–test time pairs, with scaling learned at the training time. [Frozen specification](ANALYSIS_SPECIFICATION.md) · [Time-series decoding tutorial by Grootswagers et al., 2017](https://pubmed.ncbi.nlm.nih.gov/27779910/)

For incorrect-only evaluation, the two decoders used the same held-out pairs, matched by fold, reference axis and difficulty. Each decoder was scored against its own label. The labels are opposite on every error, so the other label is redundant for matching. All 33 participants supplied valid comparisons. Of the 5,446 available errors, 5,108 contributed to 15,115 matched pairs. The remaining errors lacked an opposite-label partner within their primary matching group. The decoders were trained on both correct and incorrect trials. [Incorrect-trial methods and sensitivity checks](INCORRECT_TRIAL_REPORT.md)

### Statistical analysis

The analysis specification documents the windows and contrast directions used here. The specification and outputs were imported into the public repository together, so the public Git dates do not show whether the specification preceded the original decoder fits. The fold-file checksum verifies the analysis input. It cannot date the analysis decisions. H1 and H3 compare the early-to-late change in choice minus stimulus AUC. H2 compares the two targets’ across-time AUC loss relative to their same-time endpoints, using 1,020 ordered pairs with 40–100 ms lags inside the −250 to −50 ms response window. We weighted participants equally, computed 95% percentile bootstrap intervals from 10,000 resamples, and tested each positive-direction contrast with 100,000 participant sign flips. Holm correction covered all three primary tests. Secondary cluster tests used 5,000 sign patterns, maximum cluster mass across six maps within each research question, and a 0.05/3 threshold across families. [Analysis specification](ANALYSIS_SPECIFICATION.md) · [Detailed inference methods](STATISTICAL_INTEGRATION_REPORT.md) · [Maris and Oostenveld, 2007](https://www.sciencedirect.com/science/article/abs/pii/S0165027007001707)

## Results

### Behavior and data retention

Primary-cohort pooled accuracy was 89.19%. In the 35-recording common-epoch sample, pooled accuracy was 88.46% for 15° deviations and 91.19% for 30° deviations. The equal-participant advantage for the larger deviation was 2.87 percentage points (95% interval 2.03–3.79). Incorrect trials were slower by 22.7 ms on average when comparing participant-specific median reaction times (95% interval 4.1–42.7 ms). Preprocessing retained 78.58% of correct and 74.48% of incorrect synchronized trials in both alignments. [Behavioral analysis](BEHAVIORAL_ANALYSIS_REPORT.md)

![Behavioral accuracy and psychometric response](results/behavior/behavioral_performance.png)

*Figure 1. Behavioral performance before and after the common-epoch selection.*

### Primary tests

| Test | Mean AUC contrast [95% interval] | Cohen’s `d_z` | One-sided p | Holm p |
| --- | ---: | ---: | ---: | ---: |
| H1 — Early-to-late increase in choice minus stimulus AUC, all trials | +0.0424 [0.0231, 0.0656] | +0.670 | 0.000030 | 0.000090 |
| H2 — Choice minus stimulus temporal stability | −0.0041 [−0.0073, −0.0010] | −0.438 | 0.99117 | 0.99117 |
| H3 — Early-to-late increase in choice minus stimulus AUC, incorrect trials | +0.0457 [0.0184, 0.0761] | +0.530 | 0.00137 | 0.00274 |

**RQ1.** Mean matched AUCs for objective motion and choice were 0.5012 and 0.4955 early, and 0.5112 and 0.5480 late. The early choice-minus-stimulus interval ranged from −0.0161 to +0.0044. The late interval ranged from +0.0179 to +0.0604. H1 was supported. The early interval allows for equal decodability, so the evidence establishes a relative increase without establishing a crossover. The restricted label-shuffle diagnostics yielded means close to the 0.5 chance reference for both targets. [Stimulus decoding](STIMULUS_DECODING_REPORT.md) · [Choice decoding](CHOICE_DECODING_REPORT.md)

![Paired time-resolved stimulus and choice decoding for all trials](results/choice_decoding/paired_decoding_curves.png)

*Figure 2. Matched AUC curves and paired choice-minus-stimulus differences on all trials. Intervals are participant-bootstrap summaries.*

**RQ2.** Across selected time pairs, choice AUC averaged 0.5258 [0.5126, 0.5411] and stimulus AUC averaged 0.5059 [0.4968, 0.5138]. Relative to the pair-matched same-time baseline, choice dropped 0.0059 AUC and stimulus dropped 0.0018. The contrast therefore favored a smaller drop for the stimulus decoder, opposite to H2. The stimulus same-time interval included chance, which limits what its smaller drop says about the stability of stimulus information. The two targets’ same-time matrix scores reproduced the preceding time-resolved results. [Temporal generalization report](TEMPORAL_GENERALIZATION_REPORT.md)

![Stimulus and choice temporal generalization matrices](results/temporal_generalization/temporal_generalization.png)

*Figure 3. Participant-mean AUC at each combination of training and test time. The diagonal is same-time decoding. The bottom-row boxes mark the response window used for H2, which evaluates only pairs within the specified lag range.*

**RQ3.** On matched errors, objective-motion and choice AUCs averaged 0.4935 and 0.4928 early, and 0.5137 and 0.5587 late. The early choice-minus-stimulus interval included zero [−0.0147, +0.0138]. The late difference was +0.0450 AUC [+0.0208, +0.0730]. The result supports H3 and shows higher late decodability of the chosen response even when the response was wrong. The early window leaves stimulus dominance unresolved. All three alternative matching rules gave positive early-to-late changes, including the comparison that additionally matched the training-defined reaction-time group. [Incorrect-trial report](INCORRECT_TRIAL_REPORT.md)

![Stimulus and choice decoding on held-out incorrect trials](results/incorrect_decoding/incorrect_decoding_curves.png)

*Figure 4. Matched AUC and paired differences on incorrect trials. Vertical shading identifies the early and late analysis windows.*

Four response-locked clusters survived correction, two on all trials and two on incorrect trials. In each trial set, one cluster showed choice above chance and one showed choice above stimulus. Their descriptive spans began 133–156 ms before the keypress and extended to the final available sample, approximately 51 ms before the keypress. The stimulus-locked curves and the temporal generalization matrices yielded zero corrected clusters. [Corrected time-resolved results](results/statistical_integration/time_resolved_cluster_results.png) · [Temporal generalization t maps](results/statistical_integration/temporal_cluster_results.png) · [Cluster table](results/statistical_integration/clusters.csv)

### Secondary neural–behavioral associations

The planned models used a common neural slope across participants. A follow-up analysis fit separate slopes for each of the 33 participants across the same 50,389 trials and pooled them with a random-effects model. Per standard deviation, the late right-oriented choice score was associated with higher odds of reporting right (odds ratio 1.278, 95% confidence interval 1.127–1.449). When aligned to objective motion, the late score was associated with lower odds of error (0.765, 0.671–0.872). Early stimulus intervals included 1 for both binary outcomes, and both neural intervals for log reaction time included zero. These secondary results use the participant-varying intervals. [Models, covariates and intervals](STATISTICAL_INTEGRATION_REPORT.md)

### Exploratory eye-movement and motor-preparation controls

On the same trials and held-out folds, the two bipolar eye signals yielded late choice AUC of 0.5086 [0.4933, 0.5236], versus scalp EEG AUC of 0.5480 [0.5302, 0.5693]. The paired difference was 0.0394 [0.0156, 0.0673]. The measured eye channels did not reproduce the late choice advantage, although residual ocular contributions remain possible. The late choice map shows a negative left-central region alongside broader asymmetries. The central C3–C4 contrast was −0.635 µV per score SD [−0.927, −0.370]. This shape is compatible with a contribution from motor preparation under the fixed arrow-key mapping. The maps cannot separate choice from motor preparation or establish where the signal originated. These controls are exploratory. [Full control analysis and eye-only curves](CONTROL_ANALYSES_REPORT.md)

![Early and late choice-decoder scalp activation patterns](results/control_analyses/choice_scalp_maps.png)

*Figure 5. Forward patterns for the right-oriented choice decoder. White circles mark C3 and C4. Both maps use the same voltage scale.*

## Discussion

The results support a growing pre-response choice advantage in both trial sets. This fits an account in which choice-related signals become more discriminable as a decision is reported. The strength of stimulus evidence early in the trial remains uncertain, and the task’s fixed key mapping allows late choice decoding to reflect motor preparation alongside decision-related activity. The analysis used EEG amplitudes across the scalp and predictive labels, so it leaves the anatomical origin and causal role of the signals unresolved. [O’Connell et al., 2018](https://pubmed.ncbi.nlm.nih.gov/30007746/)

Temporal generalization measures whether a discriminative pattern learned at one moment can be reused at another. Here, higher absolute choice AUC coexisted with a larger loss relative to the choice decoder’s same-time performance. The weak stimulus baseline and lack of corrected temporal-matrix clusters limit a physiological interpretation of the apparent difference in stability. [King and Dehaene, 2014](https://pubmed.ncbi.nlm.nih.gov/24593982/)

The error-only analysis shows that the reported choice remained informative when it contradicted objective motion. Because the labels are binary complements on errors, the comparison reflects the relative predictive power of two separately trained models on the same mistakes. The all-trial and error-only analyses use different matching definitions and overlap in their trials. Their effect sizes describe the two analyses individually. The neural–behavioral findings are conditional associations, including an association between choice and a score trained to predict choice.

Timing is limited by the causal filter’s frequency-dependent phase delay and the behavior-derived response marker. Log-to-EEG clock agreement supports trial alignment, while physical display latency is unmeasured. Cluster boundaries describe the extent of the observed clusters and have uncertain latency. The common sample excluded very fast responses and retained incorrect trials at a lower rate than correct trials, so the conclusions apply to the retained decisions. The decoders were validated within participants and entirely held-out blocks. [Synchronization audit](RECORDING_VERIFICATION.md) · [Sassenhagen and Draschkow, 2019](https://pubmed.ncbi.nlm.nih.gov/30657176/)

## Conclusion and reproducibility

Reported-choice information gained a relative decoding advantage as participants approached the keypress, on all trials and on incorrect trials. The early comparisons were inconclusive for stimulus dominance. Under the documented stability measure, the analysis did not support more temporally stable choice decoding. The combined evidence is strongest for increasing choice decodability before the response.

- [Reproduction guide and verification record](REPRODUCIBILITY.md)
- [Primary numerical results](results/statistical_integration/primary_tests.csv)
- [Component estimates and matching sensitivities](results/statistical_integration/component_estimates.csv)
- [Participant-level contrasts](results/statistical_integration/primary_participant_contrasts.csv)
- [Participant-varying neural–behavioral estimates](results/statistical_integration/neural_behavior_random_slopes.csv)
- [Project tracker and supporting reports](PROJECT_PLAN.md)
