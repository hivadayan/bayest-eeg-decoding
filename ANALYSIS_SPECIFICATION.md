# Final research and statistical analysis specification

This specification records the analysis settings used for the 33 participants and 50,389 matched stimulus- and response-locked trials, including 5,446 errors. The behavioral analysis report records the inclusion decisions and expected precision. The specification and outputs entered the public repository together. The public history therefore does not independently establish a pre-decoding timestamp, and this document is presented as an analysis specification rather than a public preregistration.

## 1. Research hypotheses and primary contrasts

The stimulus target S is the objective negative or positive deviation relative to the reference. The choice target C is the participant's reported left or right response. Both use left = 0 and right = 1. Stimulus and choice representations are estimated with independent binary models trained on the same within-participant folds.

Define A_S and A_C as the corresponding conditional matched ROC-AUC scores. For each participant, D = A_C - A_S, so positive D indicates a relative advantage for choice decoding.

### H1 — Sensory-to-decision transformation (RQ1)

The relative decodability of choice information will increase from early stimulus processing to the period preceding the reported decision.

- Early sensory window E covers 100–200 ms following the observed motion onset. On the available 256 Hz grid it contains 26 samples, from 101.5625 to 199.21875 ms.
- Late decision window L covers -150 to -50 ms relative to the estimated keypress. It contains 26 samples, from -148.4375 to -50.78125 ms.
- Primary participant contrast is mean D in L minus mean D in E, predicted to be positive.

Inspect the stimulus and choice curves and their simple effects to determine whether the pattern supports the anticipated transition. Report bootstrap intervals for D in E and L and for each target's AUC in those windows. A crossover interpretation requires the early D interval to lie below zero and the late D interval above zero. A significant positive paired change alone supports an increase in relative choice decodability. Establishing causal transformation or exact differences in neural onset would require additional evidence. [Heekeren et al., 2008](https://doi.org/10.1038/nrn2374) and [O'Connell et al., 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6215147/).

### H2 — Temporal generalization (RQ2)

Choice-related discriminative patterns will be more temporally stable than stimulus-related patterns in the period approaching the reported decision.

Produce separate same-target time-by-time matrices for each alignment and participant. Use the same conditional matched AUC at every training and testing time. For the primary contrast, take all ordered off-diagonal pairs (i, j) in the response window -250 to -50 ms with absolute time lag between 40 and 100 ms.

For each target X, compute:

    G_X = mean over selected pairs [A_X(i,j) - (A_X(i,i) + A_X(j,j))/2]

The primary participant contrast is G_C - G_S, predicted to be positive. Larger G means less loss of decodability across time relative to its diagonal performance. Also estimate each target's average diagonal and off-diagonal AUC with participant-bootstrap 95% intervals. Interpret a positive primary contrast as greater choice stability only if both target diagonal means and the choice off-diagonal mean have lower interval bounds above 0.5. A weak diagonal can otherwise produce a small decline mechanically.

The same-target stimulus-locked matrices are included to characterize early temporal dynamics. Generalization is performed across time within each alignment and target. [King and Dehaene, 2014](https://doi.org/10.1016/j.tics.2014.01.002).

### H3 — Incorrect perceptual decisions (RQ3)

On incorrect trials, neural patterns are expected to shift toward greater relative decodability of the participant's reported choice as the response approaches.

Use the independently trained mixed-correctness models to evaluate identical held-out error-trial pairs. Define D_error = A_C,error - A_S,error, where each decoder is scored against its own actual label. The primary participant contrast is mean D_error in L minus mean D_error in E, predicted to be positive. Report bootstrap intervals for both time-window differences and target AUCs. A crossover interpretation requires the early D_error interval to lie below zero and the late D_error interval above zero, alongside the primary contrast.

Errors make the two actual labels opposite. The result concerns comparative predictive information in the two separately trained models. Use the all-trial conditional decoding results alongside the error contrast for interpretation. The primary matched error sample provides valid comparisons for all 33 primary participants.

## 2. Frozen sample and model

- Primary input is results/behavior/fold_assignments.csv. Its SHA-256 is 333769d6c763ac9656a61366d478a6554d080a3534dc6c7f834de7e2cde5cc14. Join both EEG archives by recording_id and source_row, verifying all labels and block IDs. Use only these listed trials for confirmatory decoding.
- Stimulus- and response-locked arrays contain 153 and 64 time points respectively, with 64 scalp channels and a 256 Hz grid. Train an independent logistic regression at each time point for each target, participant, fold and alignment.
- Use training-fold StandardScaler (mean and variance across training trials, independently at each train time), followed by L2 logistic regression with fixed alpha=1.0, l1_ratio=0.0, solver="lbfgs", fit_intercept=True, max_iter=1000, tol=1e-4. The installed scikit-learn 1.10 API defines alpha as the inverse of the previously specified C, so this preserves the agreed C=1 regularization. If an optimizer fails to converge, increase only its iteration limit to 5,000 and record the retry.
- Weight the logistic training loss by the joint stimulus–choice cells. If cell j has n_j training trials and the total training count is n, each trial in that cell has weight n/(4*n_j). This gives equal total weight to each of the four cells while retaining every training trial. Use class_weight=None and no resampling. Fit scaler and model on training trials alone.
- Retain right-oriented decision_function scores for held-out trials at each diagonal time point. For neural-behavioral integration, also store a version centered and scaled using the mean and standard deviation of that model's training scores. Flag degenerate training-score variance instead of dividing by zero.
- For temporal generalization, transform test-time samples with the scaler learned at the corresponding training time. Use the fitted same-target model to generate held-out scores for every testing time in that alignment.
- No baseline subtraction was applied in preprocessing. Preserve this configuration. The pre-stimulus part of the stimulus-locked curve is a diagnostic of preparatory or reference-related decoding, as the reference may already be visible. Causal filter phase delay and fixed response-key mapping constrain the interpretation of timing and choice-related activity.

The primary folds hold out entire behavioral blocks within each participant, with 24 participants using five folds, seven using four and two using three. Fold selection used only behavioral cell counts, block membership, difficulty and reference coverage. The complete held-out partitions are identical for the two targets and both alignments. Every training partition includes all reference directions and both difficulty levels.

## 3. Primary performance and statistical controls

### Conditional matched ROC-AUC

For a given participant, target, time and test fold, stratify by:

1. The other binary label (conditioning variable).
2. The reference line axis (critDir modulo 180°).
3. Absolute stimulus deviation (15° or 30°).

Within each stratum with both target classes, compare the right-class score against the left-class score for every opposing-label pair. Assign one for a correctly ordered pair, 0.5 to tied scores, and zero otherwise. For each value of the conditioning label, sum the correctly ordered pair credits across all eligible strata and held-out folds, then divide by the number of opposing pairs. Average the two conditioning-label AUCs equally. This is the participant's primary conditional matched AUC. It estimates target-related information conditional on the other label and matched reference axis and difficulty.

The calculation compares only scores from the same held-out model and stratum. Pool pair credits and pair counts across folds without comparing raw scores from separately fitted folds. Strata lacking one target class contribute zero pairs. The behavioral feasibility table confirms positive support for both conditioning labels for every primary participant.

For the incorrect-only metric, use the same within-fold reference-axis and difficulty strata but drop conditioning on the other label, since it is determined by the target on errors. Compute pair-credit totals divided by pair counts across held-out folds. Both targets have identical matched error pairs. Use no correctness-based refitting or error-specific model selection. With all participants, the hypothetical null test-sampling precision is documented in the behavioral report.

### Prespecified sensitivity analyses

For all three research questions, repeat the scoring with the following held-out pair definitions using the same fitted scores and folds.

- Full reference direction and difficulty, with the other label conditioned for all-trial AUC.
- Full reference direction, difficulty and short/long RT group, with conditioning as above. The RT division for each held-out fold is based on the training trials' median RT and is frozen in the manifest.
- Within fold without nuisance matching, retaining the other-label conditioning for all-trial AUC. The error-only result uses all held-out incorrect trials.

Report participating trial and pair counts alongside these scores. The matched reference-axis and difficulty definition is primary because it provides greater common support. The narrower strata examine robustness to directed reference and RT differences. Use the same models and trial sets throughout. Difficulty and reference are pooled in model training and are conditional evaluation variables.

### Leakage and chance diagnostics

Before full decoding, validate epoch keys and metadata, fold membership, joint weights, time grids, model convergence and training/test separation. Check that the diagonal of each generalization matrix reproduces the corresponding time-resolved AUC within numerical tolerance.

For each target, run 20 restricted label-shuffle diagnostic repetitions at fixed anchor times nearest -100, 150 and 300 ms stimulus-locked and -200 and -100 ms response-locked. Shuffle the selected target within participant, block, other-label, full-reference-direction and difficulty strata. Keep the saved folds and recalculate joint-cell weights on the shuffled labels. Evaluate against the shuffled held-out target labels. The shuffle preserves the behavioral stratification and provides a chance-level diagnostic. Report the resulting AUC distribution and investigate unexpected implementation patterns.

## 4. Group-level inference

Participants are the independent statistical unit. Give each of the 33 primary participants equal weight regardless of their number of trials.

- Three primary one-sided tests correspond to the participant-level H1, H2 and H3 contrasts. Test the positive-direction mean contrast using 100,000 participant sign flips, fixed random seed 260601, with p = (1 + the count of null means at least as large as observed)/(100,001). This assumes exchangeability of paired difference signs under the null. Apply Holm correction across the three primary p-values at family-wise alpha = 0.05.
- Report each mean contrast in AUC units, its 95% participant-bootstrap percentile interval (10,000 resamples, seed 260602), uncorrected and Holm-adjusted p-values, and paired standardized effect size where defined. Report simple effects and the supporting diagonal or off-diagonal results for interpretation. A directional finding requires evidence consistent with the relevant contrast and its component estimates.
- For secondary time-resolved curves and matrices, use participant-level sign-flip maximum cluster-mass tests with 5,000 random signs, seed 260603. Form clusters with adjacent samples (one dimension) or four-neighbor pixels (two dimensions) at the two-sided pointwise t threshold for p = 0.05. Above-chance maps use positive clusters of AUC minus 0.5. Paired target difference maps use both signs and absolute cluster mass. Take the maximum mass across the maps in each research-question family on each permutation, and use alpha = 0.05/3 for each of the three secondary families. The families comprise four all-trial diagonal curves and two paired differences (RQ1), four same-target matrices and two paired differences (RQ2), and four error-only diagonal curves and two paired differences (RQ3). Use identical participant signs across maps within a family.
- The secondary clusters support effects across contiguous regions. Their edges provide descriptive timing information with uncertain onset and offset. [Maris and Oostenveld, 2007](https://doi.org/10.1016/j.jneumeth.2007.03.024) and [Sassenhagen and Draschkow, 2019](https://doi.org/10.1111/psyp.13335).

The primary scalar tests use the documented time windows, direction and procedures in this specification. Their chronology relative to the original decoding fits is independently unverified.

## 5. Statistical neural-behavioral integration

Use the same primary participants and held-out trial keys. Average the standardized right-oriented stimulus score in E and choice score in L for each trial, using training-score scaling as defined above. These out-of-fold scores form neural predictors for the trial-level analysis.

Fit three secondary models with a participant random intercept and fixed full reference direction and centered block order. Use signed motion deviation in 15° units for the choice model and absolute deviation (15° versus 30°) for accuracy and RT. Analyze associations within the retained, window-eligible sample.

| Outcome | Model | Neural predictors |
| --- | --- | --- |
| Right choice | Binomial logistic mixed model | Early stimulus score and late choice score, both right-oriented |
| Incorrect decision | Binomial logistic mixed model | Early stimulus score and late choice score, each multiplied by the objective stimulus sign (left -1, right +1) |
| Log reaction time | Gaussian linear mixed model | Early stimulus score aligned to objective direction, late choice score aligned to reported choice, with correctness as an additional covariate |

Use log RT as a covariate in the two binary models for descriptive conditional association. Fit the binomial mixed models with statsmodels BinomialBayesMixedGLM (participant random intercept, Gaussian fixed-effect prior SD 2 and random-intercept log-SD prior 0.5, variational Bayes), and report posterior means and approximate 95% credible intervals. Use statsmodels MixedLM for log RT with a participant random intercept, maximum likelihood and Wald confidence intervals. Center and scale continuous behavioral predictors and the final two held-out neural covariates before fitting, and report effect estimates and intervals. If a mixed model is numerically unidentifiable, report the failure and use a participant-clustered GEE with the same fixed effects and exchangeable working correlation as a documented sensitivity estimate.

The neural-behavioral integration is a secondary predictive-association analysis. Right-choice scores are trained to discriminate reported choices, so their held-out association with choice reflects predictive information. Response mapping, reference processing and selection by predecision window remain relevant to interpretation.

## 6. Deliverables and scope

Steps 7–10 will produce the independent time-resolved scores, same-target temporal matrices, matched error decoding, participant-level summaries and quality checks. Step 11 will execute the frozen statistical tests and neural-behavioral models. The scope of generalization is temporal within each participant, alignment and target.

The machine-readable settings are saved in [ANALYSIS_CONFIG.json](ANALYSIS_CONFIG.json). The fold-file checksum lets readers verify the fixed input used by the code. Later exploratory controls and their interpretation are documented separately.
