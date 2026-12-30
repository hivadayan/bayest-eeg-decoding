# Reproducing the BayEst-01 analysis

## Inputs and environment

Run the scripts from the project root. The PowerShell examples below use the original Windows setup with Python 3.12.10, MNE 1.13.2, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1, scikit-learn 1.10.0, statsmodels 0.15.0 and Matplotlib 3.11.2. Create a fresh Python 3.12 environment and run `python -m pip install -r requirements-lock.txt` inside it. The [lockfile](requirements-lock.txt) selects the terminal packages for the host operating system. On Linux, activate the environment with `source .venv/bin/activate` and invoke the scripts with `python -B`.

The original dataset is read in place. Set `BAYEST_DATA` to the extracted `data` directory containing both `Data` and `EEG/raw`. The [data dictionary](DATA_DICTIONARY.md) describes the source and derived fields. Preserve [ANALYSIS_CONFIG.json](ANALYSIS_CONFIG.json) and the [analysis specification](ANALYSIS_SPECIFICATION.md) alongside the code.

```powershell
$BayEstPython = '.\.venv\Scripts\python.exe'
$BayEstData = $env:BAYEST_DATA
if (-not $BayEstData) { throw 'Set BAYEST_DATA to the extracted BayEst data folder.' }
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'

function Invoke-BayEst {
    & $BayEstPython -B @args
    if ($LASTEXITCODE -ne 0) { throw "BayEst command failed: $args" }
}
```

## Rebuild from the extracted dataset

Use a fresh project copy with `src`, both analysis specification files and the requirements lockfile. The stages below write to relative paths under `results`. Run them in order. The existing outputs are useful as a reference for comparing a new run.

```powershell
Invoke-BayEst src\inspect_metadata.py --data $BayEstData
Invoke-BayEst src\sync_events.py --data $BayEstData
Invoke-BayEst src\match_trials.py
Invoke-BayEst src\check_synchronization.py
Invoke-BayEst src\verify_recordings.py --data $BayEstData
Invoke-BayEst src\check_duplicate_eeg.py --data $BayEstData
Invoke-BayEst src\finalize_verification.py --data $BayEstData
Invoke-BayEst src\preprocess_eeg.py --data $BayEstData
Invoke-BayEst src\validate_preprocessing.py
Invoke-BayEst src\analyze_behavior.py
```

Check the fold file against the SHA-256 recorded in the configuration before running model training. The expected hash is `333769d6c763ac9656a61366d478a6554d080a3534dc6c7f834de7e2cde5cc14`. The expected cohort is 33 participants, 50,389 trials, 5,446 errors and 154 validation folds. A mismatch should be investigated at the input or environment level before using the newly generated assignments for the frozen analysis.

```powershell
$BayEstSettings = Get-Content ANALYSIS_CONFIG.json -Raw | ConvertFrom-Json
$BayEstHash = (Get-FileHash $BayEstSettings.fold_manifest -Algorithm SHA256).Hash.ToLowerInvariant()
if ($BayEstHash -ne $BayEstSettings.fold_manifest_sha256) { throw 'Fold manifest does not match the frozen configuration.' }

Invoke-BayEst src\decode_stimulus.py
Invoke-BayEst src\decode_choice.py
Invoke-BayEst src\temporal_generalization.py
Invoke-BayEst src\decode_incorrect.py
Invoke-BayEst src\infer_decoding.py
Invoke-BayEst src\fit_neural_behavior.py
Invoke-BayEst src\fit_neural_behavior_random_slopes.py
Invoke-BayEst src\control_analyses.py --data $BayEstData
```

Preprocessing and the stimulus, choice and temporal-generalization scripts accept `--resume` to reuse completed, verified participant checkpoints. The three decoder scripts also accept `--aggregate-only` when every participant checkpoint is available. Decoder checkpoints use file contents to verify their inputs across checkouts. The default commands above create fresh fits.

Temporal generalization and choice scalp-pattern refits compare held-out margins against archived scores with an absolute tolerance of `1e-3` for platform differences in the optimizer. Temporal generalization uses the validated archived margins on the same-time diagonal to preserve rankings and ties. The affine projection check within each fit uses `1e-8` in score units. Checks of the archived diagonal AUC use `1e-12` in AUC units.

## Regenerate final results from saved decoder outputs

With the existing Steps 7–9 results and frozen manifest in place, the following commands recreate the incorrect-trial results and both Step 11 analyses in a separate directory. This uses the approved score and matrix archives as analysis inputs.

```powershell
$BayEstCheck = 'results\verification\reproduction_check'
$BayEstErrors = Join-Path $BayEstCheck 'incorrect'
$BayEstInference = Join-Path $BayEstCheck 'inference'
$BayEstModels = Join-Path $BayEstCheck 'models'

Invoke-BayEst src\decode_incorrect.py --output $BayEstErrors
Invoke-BayEst src\infer_decoding.py --incorrect-output $BayEstErrors --output $BayEstInference
Invoke-BayEst src\fit_neural_behavior.py --output $BayEstModels
Invoke-BayEst src\fit_neural_behavior_random_slopes.py --trials (Join-Path $BayEstModels 'neural_behavior_trials.csv') --output $BayEstModels
```

| Checkpoint | Expected result |
| --- | --- |
| `results/verification/trial_selection.csv` and `recording_segments.csv` | 69,333 eligible trials, 39 continuous processing spans |
| `results/preprocessing/archive_validation.csv` | 70 validated epoch archives across 35 recordings |
| `results/behavior/fold_assignments.csv` | Frozen SHA-256 above and 154 unique recording–fold combinations |
| `results/stimulus_decoding` and `results/choice_decoding` | 66 held-out score archives and 3,300 restricted-shuffle AUCs per target |
| `results/temporal_generalization` | 132 primary participant matrices, with same-time AUCs matching the two decoder curves |
| `results/incorrect_decoding/pair_support.csv` | 15,115 primary pairs from 5,108 contributing held-out incorrect trials |
| `results/statistical_integration/primary_tests.csv` | H1 +0.04243327, H2 −0.00410795 and H3 +0.04574954 AUC |
| `results/statistical_integration/inference_audit.json` | Corrected cluster counts 2, 0 and 2 for RQ1, RQ2 and RQ3 |
| `results/statistical_integration/neural_behavior_audit.json` | Three original random-intercept models using all 50,389 trials |
| `results/statistical_integration/neural_behavior_random_slopes.csv` | Six follow-up estimates pooling slopes from all 33 participants. For right choice, the late score’s odds-ratio interval is 1.127–1.449 and the early score’s interval includes 1 |

To move the final report with its figures, keep `FINAL_RESEARCH_REPORT.md`, this guide, supporting reports and the linked files at their existing relative paths. Git LFS stores the generated NumPy archives. Run `git lfs pull` after cloning if the archives were not downloaded during checkout.

## Automated checks

Run `python -B -m unittest discover -s tests -v` from the project root. [GitHub Actions](.github/workflows/tests.yml) runs the same suite on push and pull request. The suite uses synthetic inputs and the fold CSV to check labels, holdout blocks, matched AUC, incorrect-only scoring, temporal generalization, permutation inference, EOG boundaries and the scalp-pattern transform. CI uses no raw dataset or LFS archives. The full-cohort exploratory controls are documented separately. [Control analysis report](CONTROL_ANALYSES_REPORT.md)

## Final verification

The closeout produced 48 passing comparisons against the saved analysis. A fresh behavioral run regenerated the exact fold checksum. Cohort reruns reproduced the incorrect-trial curves, hypothesis tests, permutation null distributions, cluster masks and mixed-model estimates within the recorded tolerances. We also verified the metadata and trial keys in all 70 saved epoch archives and checked all six linked report figures.

At the raw-data level, we regenerated the behavioral inventory, reproduced BDF status-event tables for `s01`, `s17`, `s30` and `s31`, and reproduced the experiment-log tables for the three recordings that needed focused verification. Fresh `s01` preprocessing reproduced both EEG epoch arrays exactly. The `s01` stimulus, choice and temporal-generalization refits matched the saved score and matrix outputs. The individual-recording checks cover raw preprocessing and refitting. Full-cohort statistical reproducibility was verified from the saved epochs and decoder outputs.

See the [verification record](results/verification/step12_reproduction.json) for the comparison criteria and files checked during closeout. The [final research report](FINAL_RESEARCH_REPORT.md) consolidates the figures and interpretation.
