# Exploratory eye-electrode and scalp-pattern controls

These analyses were added after the main decoding results. Both use the same 33 participants, 50,389 approved trials and 154 block-held-out folds. Intervals are descriptive 95% participant-bootstrap intervals. Pointwise bands and scalp electrode contrasts have no multiplicity correction.

## Eye-electrode-only decoding

We extracted two bipolar electrooculogram (EOG) signals from the original external electrodes, horizontal `LH − RH` and vertical `UV − LV`. We filtered each verified continuous recording span separately and used the same causal filters, 256 Hz grid and event anchors as the scalp analysis. The inputs were the two EOG amplitudes with neither scalp channels nor fitted ocular regression effects. Separate stimulus and choice classifiers used the same logistic regression, training-only scaling, joint-label weights and held-out matching strata as the original decoders. Pair counts matched the original calculations at each alignment and target. The analysis tests what the measured eye channels decode on the retained trials after the project’s trial selection.

| Window | Target | EOG AUC [95% interval] | Scalp EEG AUC [95% interval] |
| --- | --- | ---: | ---: |
| 100–200 ms after motion onset | Stimulus | 0.4917 [0.4778, 0.5055] | 0.5012 [0.4914, 0.5111] |
| 100–200 ms after motion onset | Choice | 0.5025 [0.4890, 0.5154] | 0.4955 [0.4849, 0.5059] |
| 150–50 ms before keypress | Stimulus | 0.4989 [0.4846, 0.5138] | 0.5112 [0.4993, 0.5215] |
| 150–50 ms before keypress | Choice | 0.5086 [0.4933, 0.5236] | 0.5480 [0.5302, 0.5693] |

All four EOG-only window intervals include the 0.5 chance reference. Late choice AUC was 0.0394 higher for scalp EEG than EOG on the same trials (paired descriptive 95% interval 0.0156 to 0.0673). The measured EOG channels did not reproduce the late scalp choice advantage. Residual ocular contributions to scalp EEG remain possible. Two bipolar signals can miss eye behavior detectable with eye tracking or a different feature set, and EOG itself can contain other electrical signals.

![Eye-electrode-only matched AUC across both alignments](results/control_analyses/eog_decoding.png)

## Scalp patterns and motor preparation

We refit the choice decoder at every sample in the two analysis windows and reproduced its saved held-out scores within `1e-10`. For each fit we calculated how training-fold scalp voltages covaried with the standardized, right-oriented choice score. This forward transformation produces a scalp activation pattern in µV per training-score standard deviation. We averaged across fits within participant and then across participants with equal weight. The resulting map shows scalp associations and does not localize sources. [Haufe et al., 2014](https://pubmed.ncbi.nlm.nih.gov/24239590/)

![Choice-decoder scalp activation patterns in the early and late windows](results/control_analyses/choice_scalp_maps.png)

The late pattern has a left-central negative region and a broader right-anterior positive region. The marked central electrodes, C3 and C4, show a late left-minus-right difference of −0.635 µV per score SD (95% interval −0.927 to −0.370), compared with −0.031 early (−0.214 to +0.164). Frontal asymmetry is also present, and the late P3–P4 interval spans zero. Lateralized central activity before a button press is compatible with motor preparation. The task used a fixed left/right arrow-key mapping, and the analysis has key labels rather than verified hand or finger use on each trial. The maps cannot separate preparing that response from making the perceptual decision or quantify their relative contributions. [Böcker et al., 1994](https://pubmed.ncbi.nlm.nih.gov/7523077/)

## Outputs and reproduction

- [Exploratory window estimates](results/control_analyses/control_windows.csv) and [time-resolved EOG results](results/control_analyses/eog_cohort_auc.csv)
- [Cohort scalp channel values](results/control_analyses/choice_cohort_patterns.csv) and [lateralization estimates](results/control_analyses/choice_lateralization.csv)
- [Cohort coverage and validation](results/control_analyses/validation.json)

Run `python -B src/control_analyses.py --data <BayEst-data-folder>` from the project root using the existing EEG epochs and choice scores. The public outputs are cohort summaries and figures. The script also writes participant-level intermediate tables locally.

A fresh clone needs the full `--data` run first. After it generates the participant-level tables for all 33 recordings, `--aggregate-only` can rebuild the cohort summaries and figures from that output directory.
