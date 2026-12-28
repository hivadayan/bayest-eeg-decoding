# Literature review — Temporal dynamics of perceptual decisions

The provisional hypotheses and methodological considerations in this review informed the [analysis specification](ANALYSIS_SPECIFICATION.md). The publicly available history does not independently date the specification relative to neural decoding.

## Research context

Perceptual decisions connect sensory evidence to a reported choice. Evidence accumulation provides a framework for studying how information influences decisions over time. Sensory encoding, decision formation and response preparation can overlap. EEG decoding measures information available in scalp activity, and alone cannot establish a causal transformation. [Heekeren, Marrett and Ungerleider, 2008](https://doi.org/10.1038/nrn2374) · [O'Connell et al., 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6215147/)

## Dataset and research questions

BayEst-01 contains EEG and behavioral data from a visual motion discrimination task. The local experiment script defines the response relative to a reference direction. Use the sign of diffOri for the objective category and the recorded response for the reported choice. Retain the reference direction and absolute deviation as covariates. [UQ BayEst-01](https://doi.org/10.48610/1519e3c)

### RQ1 — Sensory-to-decision transformation

Estimate independent time-resolved stimulus and choice decoding curves. A possible hypothesis is that stimulus information becomes detectable earlier than choice information. Test a prespecified paired temporal contrast, accounting for differing signal strength and uncertainty. Onset of significance alone does not establish a difference in onset. Choice and stimulus are strongly correlated, so use joint-label balancing and conditional evaluation where counts permit. Choice decoding may include motor preparation with the fixed key mapping. [O'Connell et al., 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6215147/) · [Grootswagers, Wardle and Carlson, 2017](https://doi.org/10.1162/jocn_a_01068)

### RQ2 — Temporal generalization

Train each decoder at one time and test its predictions at other times on held-out trials. A broad region of above-chance off-diagonal performance can indicate a reusable discriminative pattern. A narrow diagonal can indicate changing patterns, with sensitivity also affected by signal strength and noise. Compare prespecified off-diagonal summaries alongside diagonal performance. The prediction of more sustained choice patterns is provisional. [King and Dehaene, 2014](https://doi.org/10.1016/j.tics.2014.01.002)

### RQ3 — Incorrect decisions

Incorrect trials separate the objective category from the reported choice. In this binary task their labels are opposites on errors, so stimulus and choice scores can be related mechanically. Train independent decoders using both correct and incorrect training trials, balance the joint labels where feasible, and assess held-out errors with identical splits and label orientation. Report uncertainty and evaluate conditional contrasts across the full set of four stimulus–choice cells. Interpret differences between decoders cautiously because error selection and score calibration can affect them. Finalize directional hypotheses only after checking retained error counts and timing. [Grootswagers et al., 2017](https://doi.org/10.1162/jocn_a_01068)

## Model and validation

Use L2-regularized logistic regression on EEG channel amplitudes at each time point. Begin with C = 1 and a training-fold StandardScaler. Regularization controls coefficient magnitude, and the linear decision function provides a signed score for held-out analyses. Use the same model settings and trial splits for both targets. Any tuning must use training data alone through nested validation. MNE SlidingEstimator and GeneralizingEstimator support the planned time-resolved analyses. [Scikit-learn pipeline guidance](https://scikit-learn.org/stable/common_pitfalls.html) · [MNE decoding tutorial](https://mne.tools/stable/auto_tutorials/machine-learning/50_decoding.html)

Use within-participant validation, preferably with blocks kept together when enough examples of each class remain. Evaluate with ROC-AUC and report participant-level uncertainty. Check cell counts and class balance in every fold. Restrict scaling, feature selection and model tuning to training data. Preserve held-out trial identity for behavioral analyses.

## Statistical inference

Use participant-level paired contrasts and appropriately restricted permutations that respect the null hypothesis and block structure. Refit the decoding pipeline when permuting training labels. For time series and temporal matrices, prespecify a multiple-comparison procedure such as cluster permutation testing. Cluster significance supports an effect at the cluster level and does not establish precise onset. Use held-out scores in mixed-effects behavioral models with participant effects and relevant covariates. [Maris and Oostenveld, 2007](https://doi.org/10.1016/j.jneumeth.2007.03.024)

## Scope and next decisions

The primary generalization analysis is across time within each participant and target. The study excludes cross-subject, cross-difficulty, cross-reference and stimulus-to-choice generalization. Finalize analysis windows, artifact rules, error-trial inclusion and statistical contrasts after synchronization and quality assessment. Record these choices before inspecting confirmatory decoding results.

## Reading order

1. Heekeren et al. for perceptual decision-making.
2. Grootswagers et al. for time-resolved decoding and validation.
3. King and Dehaene for temporal generalization.
4. Maris and Oostenveld for EEG statistical inference.
