"""Estimate population neural associations while allowing participant-specific slopes."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import t
from statsmodels.stats.meta_analysis import combine_effects

from decode_stimulus import KEY, load_manifest, require
from fit_neural_behavior import FORMULAS, effect_rows


NEURAL_TERMS = {
    "right_choice": ("stim_right_z", "choice_right_z"),
    "incorrect": ("stim_objective_z", "choice_objective_z"),
    "log_rt": ("stim_objective_z", "choice_reported_z"),
}


def load_trials(path, config):
    manifest = load_manifest(config).set_index(KEY)
    trials = pd.read_csv(path).set_index(KEY)
    pd.testing.assert_frame_equal(trials[manifest.columns].sort_index(), manifest.sort_index(),
                                  check_exact=False, atol=1e-12, rtol=0)
    require(len(trials) == config["primary_trials"] and trials.index.is_unique,
            "Trial table differs from the frozen cohort")
    objective = np.where(trials.stimulus_label.eq("right"), 1, -1)
    reported = np.where(trials.choice_label.eq("right"), 1, -1)
    for column, expected in (
        ("right_choice", reported == 1), ("incorrect", objective != reported), ("correct", objective == reported),
        ("deviation_30", trials.difficulty.eq(30)), ("log_rt", np.log(trials.RT)),
        ("signed_motion_z", standardize(trials.diffOri / 15)), ("log_rt_z", standardize(np.log(trials.RT))),
        ("block_z", standardize(trials.blockNo)), ("stim_right_z", standardize(trials.stim_right)),
        ("choice_right_z", standardize(trials.choice_right)),
        ("stim_objective_z", standardize(trials.stim_right * objective)),
        ("choice_objective_z", standardize(trials.choice_right * objective)),
        ("choice_reported_z", standardize(trials.choice_right * reported)),
    ):
        np.testing.assert_allclose(trials[column], expected, atol=1e-12, rtol=0, err_msg=column)
    return trials.reset_index()


def standardize(values):
    return (values - values.mean()) / values.std(ddof=0)


def fit_participants(trials):
    rows = []
    for recording, part in trials.groupby("recording_id", sort=True):
        for outcome, terms in NEURAL_TERMS.items():
            formula = FORMULAS[outcome]
            if outcome == "log_rt":
                model = sm.OLS.from_formula(formula, data=part, missing="raise")
                fit = model.fit()
            else:
                require(part[outcome].nunique() == 2, f"{recording}/{outcome}: constant outcome")
                model = sm.GLM.from_formula(formula, data=part, family=sm.families.Binomial(), missing="raise")
                fit = model.fit()
                require(fit.converged, f"{recording}/{outcome}: logistic model did not converge")
            require(fit.nobs == len(part) and np.linalg.matrix_rank(model.exog) == model.exog.shape[1],
                    f"{recording}/{outcome}: incomplete or rank-deficient participant design")
            for term in terms:
                estimate, se = float(fit.params[term]), float(fit.bse[term])
                require(np.isfinite(estimate) and np.isfinite(se) and se > 0,
                        f"{recording}/{outcome}/{term}: invalid participant slope")
                rows.append((recording, outcome, term, len(part), estimate, se))
    return pd.DataFrame(rows, columns=["recording_id", "outcome", "term", "trials", "estimate", "standard_error"])


def pool_slopes(effects, participants):
    tables = []
    for (outcome, term), part in effects.groupby(["outcome", "term"], sort=False):
        require(len(part) == participants and part.recording_id.nunique() == participants,
                f"{outcome}/{term}: missing or duplicate participant estimates")
        estimates = part.estimate.to_numpy()
        variances = part.standard_error.to_numpy() ** 2
        fit = combine_effects(estimates, variances, method_re="iterated")
        require(np.isfinite(fit.tau2) and fit.tau2 >= 0, f"{outcome}/{term}: invalid between-participant variance")
        weights = 1 / (variances + fit.tau2)
        mean = float(fit.mean_effect_re)
        df = participants - 1
        scale = np.sum(weights * (estimates - mean) ** 2) / df
        require(scale <= 1 + 1e-6 and (fit.tau2 == 0 or np.isclose(scale, 1, atol=1e-6, rtol=0)),
                f"{outcome}/{term}: Paule–Mandel variance estimate did not converge")
        # The modified Hartung–Knapp interval caps the scale from below at one.
        margin = t.ppf(.975, df) * np.sqrt(max(1, scale) / weights.sum())
        table = effect_rows(outcome, "two_stage_random_participant_slopes", "modified_hartung_knapp_95",
                            [term], [mean], [mean - margin], [mean + margin], exponentiate=outcome != "log_rt")
        table["participants"] = participants
        table["between_participant_sd"] = np.sqrt(fit.tau2)
        table["hk_scale"] = scale
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("ANALYSIS_CONFIG.json"))
    parser.add_argument("--trials", type=Path, default=Path("results/statistical_integration/neural_behavior_trials.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/statistical_integration"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    trials = load_trials(args.trials, config)
    participant = fit_participants(trials)
    summary = pool_slopes(participant, config["primary_participants"])
    args.output.mkdir(parents=True, exist_ok=True)
    participant.to_csv(args.output / "neural_behavior_participant_slopes.csv", index=False, lineterminator="\n")
    summary.to_csv(args.output / "neural_behavior_random_slopes.csv", index=False, lineterminator="\n")
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
