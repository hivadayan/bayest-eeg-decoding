# EEG research project plan

## Research objective

Investigate the temporal relationship between objective sensory information and subjective perceptual decisions using the BayEst-01 EEG dataset. Examine temporal stability and how neural representations evolve during incorrect decisions.

| Research question | Primary analysis |
| --- | --- |
| RQ1. Sensory-to-decision transformation | Independent time-resolved stimulus and choice decoding |
| RQ2. Temporal generalization | Within-participant, same-target temporal generalization and comparison of temporal stability |
| RQ3. Incorrect perceptual decisions | Comparison of independently decoded stimulus and choice information on held-out incorrect trials |

Temporal generalization is the sole generalization methodology in the primary research scope. Statistical comparisons use participant-level results and trial-level neural and behavioral measures.

## Selected model

Use **L2-regularized logistic regression** throughout the primary analyses. Train two independent binary decoders with the same model configuration.

| Component | Selection |
| --- | --- |
| Stimulus decoder | Predict the sign of `diffOri`, the objective stimulus deviation relative to the reference |
| Choice decoder | Predict the participant's reported left or right `response` |
| Input | Preprocessed EEG channel amplitudes at each time point |
| Scaling | Standardization fitted on training data within each fold |
| Regularization | L2, fixed `alpha=1.0` (equivalent to `C=1`) |
| Validation | Frozen within-participant, block-grouped 3–5 folds with joint-category count requirements |
| Primary metric | Conditional matched ROC-AUC, with a chance level of 0.5 |
| Implementation | Scikit-learn and MNE-Python |

Use identical trial splits for both decoders and all time points. Joint stimulus–choice balancing and conditional evaluation will help estimate stimulus-related and choice-related information despite their correlation. Test data remain independent of model fitting, feature scaling and any tuning. Use predictions on held-out trials for incorrect-trial and neural-behavioral analyses.

## Progress and approval

| Step | Status |
| --- | --- |
| Preliminary dataset inventory and behavioral feasibility screen | Completed |
| 1. Development environment | Completed |
| 2. Literature review | Completed |
| 3. Data understanding and label definition | Completed |
| 4. EEG and behavioral synchronization | Completed — verified preprocessing selection |
| 5. EEG preprocessing | Completed — epochs validated |
| 6. Behavioral analysis, feasibility and hypothesis finalization | Completed — primary sample and analysis specification frozen |
| 7. Stimulus decoding | Completed — held-out curves and scores validated |
| 8. Choice decoding | Completed — paired stimulus and choice curves validated |
| 9. Temporal generalization | Completed — same-time matrix scores and paired stability contrast verified |
| 10. Incorrect-trial analysis | Completed — shared held-out error pairs and contrasts verified |
| 11. Statistical neural-behavioral integration | Completed — hypothesis tests, clusters and mixed models verified |
| 12. Final interpretation and documentation | Completed — final report, figures and reproducibility checks |

Before each numbered step, obtain the user's approval for that step. After completion, update this plan and explain the purpose, work performed, results, verification, limitations, and deliverables. Explain the next step and request approval before beginning it.

## Preliminary dataset findings

Set `BAYEST_DATA` to the extracted dataset folder containing `Data` and `EEG`. See the [reproduction guide](REPRODUCIBILITY.md).

- 36 BDF EEG recordings, 64 scalp EEG channels and eight additional recorded channels, plus the status channel.
- Sampling rate of 1,024 Hz, matching behavioral TXT files and experimental source code.
- Following the dataset's existing `goodTrials` flag, valid response and reaction time checks, and the original notes' exclusion of participant `s09`, 35 behavioral files contain 69,496 eligible trials, including 7,409 incorrect trials (10.66%).
- 33 participants have at least 20 eligible incorrect trials in each objective stimulus class. This count provides a preliminary feasibility screen. Final inclusion criteria will be determined before confirmatory decoding using post-preprocessing counts and precision requirements.
- Preliminary checks of several BDF status channels identified the expected motion-onset triggers and examples of missing or irregular event codes. Full synchronization and artifact checks are required.

## Step-by-step plan

### Step 1 — Development environment

Completed using Python 3.12.10 and a project-local `.venv`. The required libraries import successfully and `pip check` reports no broken requirements. `requirements-lock.txt` records the installed package versions. Launch JupyterLab with `.\.venv\Scripts\python.exe -m jupyterlab` from the project folder. Matplotlib's font-cache warning during sandbox verification affected cache saving only.

- Confirm the available Python installation and set up a project-specific environment.
- Install Jupyter, MNE-Python, NumPy, Pandas, SciPy, scikit-learn, Matplotlib, Seaborn and Statsmodels in that environment.
- Verify imports, check package versions and document how to launch the notebooks.
- Establish a project structure for notebooks, reusable code and results, with the original dataset referenced in its downloaded location.

Deliverable — a reproducible environment and a verified working project structure. The Python launcher previously reported no installed Python version, so installation may be necessary.

### Step 2 — Literature review

Completed. See [Literature review](LITERATURE_REVIEW.md) for references, methodological rationale and provisional hypotheses. The final hypotheses were fixed in Step 6 after the EEG quality assessment.

- Review perceptual decision-making, visual motion processing, EEG multivariate decoding, temporal generalization and incorrect decisions.
- Document scientific definitions, related findings and methodological choices, including the rationale for linear logistic regression.
- Record references and distinguish hypotheses from existing findings.

Deliverable — a targeted literature review and documented methodology rationale.

### Step 3 — Data understanding and label definition

Completed. See [Data dictionary](DATA_DICTIONARY.md) and the generated files in results/metadata. All 36 recording files are present. The 72,576 behavioral rows contain 69,496 provisionally eligible trials, including 7,409 errors. Label checks found zero disagreements and zero duplicate block/trial keys within files. Step 4 verified the session mapping and produced the final preprocessing selection.

- Inspect the BDF recordings, channel montage, behavioral tables, experiment code and collection notes.
- Create a trial identifier and retain relevant fields including participant, block, trial number, `tarDir`, `critDir`, `diffOri`, `response`, `error`, `RT` and `goodTrials`.
- Encode stimulus and choice separately and verify that the recorded error flag agrees with their relationship.
- Document missing responses, difficulty, reference orientation and any participant-specific data issues.

Deliverable — validated behavioral trial metadata, a recording inventory and a data dictionary.

### Step 4 — EEG and behavioral synchronization

Completed. Follow-up verification and the full-cohort audit are documented in [Recording verification](RECORDING_VERIFICATION.md) and [Synchronization report](SYNCHRONIZATION_REPORT.md). The final preprocessing selection contains **69,333 eligible trials and 7,402 errors** from 35 recordings. The two largest timing discrepancies were excluded, and 39 independent filtering spans were documented across four verified recording discontinuities.

- Read and validate fixation (99), motion onset (100) and feedback (101) triggers, accounting for irregular trial-ID codes and recording issues documented by the dataset authors.
- Match EEG events with behavioral rows, verify trial identifiers and check event intervals against the experiment logs.
- Derive response timing from stimulus onset plus recorded reaction time, checking its relationship to the feedback trigger.
- Document unmatched or ambiguous events and exclude affected trials using consistent criteria.

Deliverable — synchronized EEG event and behavioral trial metadata, with a participant-level reconciliation report.

### Step 5 — EEG preprocessing

Completed. See [Preprocessing report](PREPROCESSING_REPORT.md). All 35 included recordings and 39 verified continuous segments were processed using causal 0.1–40 Hz filtering, a 50 Hz notch, channel and ocular artifact management, and event-centered 256 Hz epoch extraction. The validated outputs contain **57,026 stimulus-locked epochs (5,792 errors)** and **63,809 response-locked epochs (6,726 errors)**. Both alignments are available for 54,181 trials, including 5,513 errors. The shared s06 saturation interval was guarded and the remaining segment retained. See results/preprocessing for the per-participant archives and quality-control tables.

- Use results/verification/trial_selection.csv (primary_eligible) and results/verification/recording_segments.csv as inputs. Process each span independently using its original-sample, half-open interval [start_sample, stop_sample_exclusive). Preserve recording_id, eeg_segment_id and source_row in the epoch metadata and convert original event samples to span-local coordinates before any resampling. Reject epochs that require samples or padding across a span boundary.
- Inspect continuous data, identify bad channels, verify channel types and apply appropriate referencing and filtering.
- Detect and manage ocular, muscle and other artifacts. Document quality-control criteria and rejected data.
- Downsample as appropriate and create stimulus-locked and response-locked epochs with predecision analysis windows. Account for variable reaction times, reference presentation and filter-related temporal smearing.
- Validate signal quality, time alignment, metadata correspondence and trial retention.

Deliverable — cleaned, epoched EEG data and a quality-control report.

### Step 6 — Behavioral analysis, feasibility and hypothesis finalization

Completed. See [Behavioral analysis report](BEHAVIORAL_ANALYSIS_REPORT.md), [Analysis specification](ANALYSIS_SPECIFICATION.md) and [Analysis configuration](ANALYSIS_CONFIG.json). The fixed primary cohort contains 33 participants, 50,389 common stimulus- and response-locked trials, and 5,446 errors, with 5,108 errors contributing to matched incorrect-trial evaluation. Participants s15 and s27 have insufficient trials in one error category for the primary neural analysis and remain in the behavioral results. All 154 within-participant block-grouped folds passed validation. The public history records the analysis specification and outputs together, which leaves their original chronology independently unverified.

- Analyze accuracy, reaction times, difficulty, reference orientation, response balance and participant-level variation.
- Count usable trials in each of the four stimulus–choice combinations after synchronization and preprocessing. Assess feasible folds, effective trial counts and expected statistical precision for incorrect trials.
- Specify inclusion criteria, time windows, model settings, controls, temporal stability measures, statistical tests and multiple-comparison corrections before inspecting confirmatory neural decoding results.
- Finalize RQ1 and RQ2 hypotheses and finalize RQ3 only if the retained data support its proposed analysis. Document any necessary revision based on feasibility.

Deliverable — behavioral results, feasibility assessment and a finalized research and statistical analysis specification.

### Step 7 — Time-resolved stimulus decoding (RQ1)

Completed. See the [Stimulus decoding report](STIMULUS_DECODING_REPORT.md). The frozen stimulus decoder used 50,389 trials from 33 participants. The mean matched conditional AUC was 0.5012 in the early stimulus window and 0.5112 in the late response window. Both descriptive 95% intervals include chance. All 66 score archives and 3,300 shuffle AUCs were validated. The participant curves, saved held-out scores and diagnostics are in results/stimulus_decoding.

- Use the frozen fold manifest and `ANALYSIS_CONFIG.json` with the detailed [analysis specification](ANALYSIS_SPECIFICATION.md) for all modeling and statistical work.
- Fit L2-regularized logistic regression to predict objective stimulus labels independently at each time point for each participant.
- Use fixed within-participant folds, training-only scaling, joint-label balancing and conditional evaluation that accounts for the choice label.
- Produce participant-level ROC-AUC curves and held-out stimulus decoder scores. Verify chance-level controls and absence of trial leakage.

Deliverable — stimulus decoding curves, saved held-out predictions and evaluation results.

### Step 8 — Time-resolved choice decoding (RQ1)

Completed. See the [Choice decoding report](CHOICE_DECODING_REPORT.md). On the same frozen trials and folds, mean choice AUC was 0.4955 early and 0.5480 before the response. The relative choice advantage increased by 0.0424 AUC units, with a descriptive paired 95% bootstrap interval of 0.0231 to 0.0656. The early choice-minus-stimulus interval includes zero. All 66 score archives and 3,300 shuffle AUCs passed validation. Paired results and saved margins are in results/choice_decoding. Formal hypothesis testing remains scheduled for Step 11.

- Fit independent L2-regularized logistic regression models to predict reported choices using the same methodology and trial folds as Step 7.
- Control for the objective stimulus label through joint-label balancing and conditional evaluation.
- Compare paired stimulus and choice decoding time courses using the planned statistical analysis.

Deliverable — choice decoding curves, saved held-out predictions and the RQ1 comparison.

### Step 9 — Temporal generalization (RQ2)

Completed. See the [Temporal generalization report](TEMPORAL_GENERALIZATION_REPORT.md). All 132 primary matrices for 33 participants passed validation and reproduced the Step 7 and Step 8 same-time AUCs exactly. The paired response-locked stability contrast was −0.0041 AUC, with a descriptive 95% interval of −0.0073 to −0.0010. Choice decoding had higher across-time AUC and a larger drop from its own same-time baseline. The objective stimulus same-time interval included chance. Formal hypothesis testing is scheduled for Step 11.

- Train logistic regression models at each time point and test each on other time points using held-out trials from the same participant and decoding target.
- Compute separate stimulus and choice training-time by testing-time ROC-AUC matrices. Apply training-time preprocessing to the corresponding test data consistently.
- Compare temporal stability using predefined off-diagonal measures and account for differences in diagonal decoding strength.

Deliverable — two temporal generalization matrices and statistical comparison of their stability.

### Step 10 — Incorrect-trial analysis (RQ3)

Completed. See the [Incorrect-trial report](INCORRECT_TRIAL_REPORT.md). The independently trained decoders were evaluated on the same 15,115 matched pairs from 5,108 held-out incorrect trials across all 33 participants. The relative choice advantage increased by 0.0457 AUC from the early motion window to the late pre-response window (descriptive 95% interval 0.0184 to 0.0761). The early difference interval included zero. All three sensitivity checks yielded positive increases. Formal hypothesis testing is scheduled for Step 11.

- Apply the independently trained decoders to held-out incorrect trials from the same validation folds, with both correct and incorrect trials represented during training where feasible.
- Compare the decodability of the actual stimulus and reported choice using the same incorrect trials and a common evaluation metric.
- Estimate time-dependent differences with paired participant summaries and bootstrap intervals. Account for class imbalance, difficulty, reaction time and unequal trial counts.

Deliverable — incorrect-trial stimulus and choice decoding curves, uncertainty estimates and participant-level RQ3 contrasts for Step 11.

### Step 11 — Statistical neural-behavioral integration

Completed. See the [Statistical integration report](STATISTICAL_INTEGRATION_REPORT.md). The prespecified positive-direction tests supported H1 and H3 after Holm correction (adjusted p = 0.000090 and 0.00274), while H2’s estimate pointed opposite to the prediction (adjusted p = 0.99117). Four pre-response choice-related clusters survived correction. All three trial-level models converged on 50,389 trials from 33 participants. Both neural reaction-time intervals included zero.

A follow-up analysis allowed the neural slopes to vary across participants. The late choice association with reporting right remained clear (odds ratio 1.278, 95% confidence interval 1.127–1.449). The early stimulus interval included 1. The final interpretation uses the follow-up intervals for the neural–behavioral associations.

- Relate held-out neural decoder scores to reaction time, decision correctness and choice using appropriate regression models with participant effects and experimental covariates.
- Perform the predefined permutation tests, confidence intervals, effect sizes and multiple-comparison corrections for decoding curves, temporal generalization and incorrect-trial contrasts.
- Discuss the role of response preparation in interpreting choice-related decoding, given the fixed key response mapping.

Deliverable — statistical results and interpretable effect estimates addressing the research questions.

### Step 12 — Final interpretation and documentation

Completed. The [final research report](FINAL_RESEARCH_REPORT.md) consolidates the methods, figures, results and interpretation. The [reproduction guide](REPRODUCIBILITY.md) records the verified environment, run order and comparison criteria. The closeout reproduced the exact fold checksum, regenerated the full-cohort downstream results, and verified a representative raw-to-decoding run for `s01`. The [verification record](results/verification/step12_reproduction.json) documents all 48 passing comparisons.

Exploratory [EOG-only decoding and choice scalp maps](CONTROL_ANALYSES_REPORT.md) were added after the main analysis. The [data reuse notice](DATA_REUSE.md) separates the MIT code licence from the UQ data terms, and the [automated workflow](.github/workflows/tests.yml) runs the analysis tests without EEG archives.

- Interpret the results in relation to the hypotheses and literature, distinguishing decodability from evidence of causal transformation.
- Consolidate behavioral figures, decoding curves, temporal generalization matrices and incorrect-trial plots.
- Document sample selection, preprocessing, logistic regression configuration, validation, statistical results and limitations.
- Verify the project can be reproduced and prepare the final research report.

Deliverable — a reproducible EEG analysis project and final research report.

## Core methodology references

- [BayEst-01 dataset, University of Queensland](https://rdm.uq.edu.au/files/c083a24d-77f9-4c42-832c-37538a6f2dc8)
- [King and Dehaene (2014), Characterizing the dynamics of mental representations](https://doi.org/10.1016/j.tics.2014.01.002)
- [Grootswagers, Wardle and Carlson (2017), Decoding dynamic brain patterns from evoked responses](https://doi.org/10.1162/jocn_a_01068)
- [MNE-Python temporal generalization example](https://mne.tools/stable/auto_examples/decoding/decoding_time_generalization_conditions.html)
