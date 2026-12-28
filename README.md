# BayEst-01 EEG decoding

This project compares how well scalp EEG decodes objective motion and reported choice during visual-motion decisions. It uses independent L2 logistic regression decoders, held-out blocks and matched AUC. The primary cohort contains 33 participants and 50,389 trials.

The relative choice-decoding advantage increased as the response approached, both across all trials and on incorrect trials. The planned comparison did not support greater temporal stability for choice decoding.

- [Final research report](FINAL_RESEARCH_REPORT.md)
- [Reproduction guide](REPRODUCIBILITY.md)
- [Frozen analysis specification](ANALYSIS_SPECIFICATION.md)
- [Exploratory eye-electrode and scalp-pattern controls](CONTROL_ANALYSES_REPORT.md)
- [Project tracker and supporting analyses](PROJECT_PLAN.md)

The repository includes analysis code, reports, tables, figures, processed EEG epochs, held-out scores and temporal-generalization matrices. NumPy archives are stored with [Git LFS](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-git-large-file-storage). Install Git LFS before cloning, or run `git lfs pull` from an existing clone to retrieve the archives. The [reproduction guide](REPRODUCIBILITY.md) describes the Python environment and the steps for rebuilding the analysis from the original dataset.

The project code uses the [MIT License](LICENSE). The source dataset is BayEst-01 by Dragan Rangelov, Jason Mattingley and David Lloyd (2024), The University of Queensland. See the [data reuse notice](DATA_REUSE.md) for what the UQ record verifies and the unresolved terms for republishing participant-level EEG. [Dataset citation](https://doi.org/10.48610/1519e3c)

The [analysis tests](.github/workflows/tests.yml) run on GitHub Actions without downloading the EEG archives. To run them locally, use `python -B -m unittest discover -s tests -v` from the project root.
