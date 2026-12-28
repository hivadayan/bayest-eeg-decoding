"""Fit the frozen trial-level neural–behavioral association models."""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

import decode_choice as choice
import decode_stimulus as decoder


COMMON = " + C(reference_direction) + block_z"
FORMULAS = {
    "right_choice": "right_choice ~ stim_right_z + choice_right_z + signed_motion_z + log_rt_z" + COMMON,
    "incorrect": "incorrect ~ stim_objective_z + choice_objective_z + deviation_30 + log_rt_z" + COMMON,
    "log_rt": "log_rt ~ stim_objective_z + choice_reported_z + deviation_30 + correct" + COMMON,
}


def window_scores(path, target, recording, window, rows):
    alignment = window["alignment"]
    times = decoder.ALIGNMENTS[alignment]
    mask = (times >= window["min"]) & (times <= window["max"])
    decoder.require(mask.sum() == 26, "Unexpected frozen integration window size")
    with np.load(path / recording / f"{alignment}_scores.npz", allow_pickle=False) as archive:
        for field, expected in {
            "recording_id": recording, "alignment": alignment, "source_row": rows.source_row.to_numpy(),
            "fold": rows.fold.to_numpy(), "times_s": times, **choice.labels(rows),
        }.items():
            np.testing.assert_array_equal(archive[field], expected, err_msg=f"{recording}/{alignment}/{target}: {field}")
        if target == "choice":
            decoder.require(archive["target"].item() == "choice_label", "Wrong choice score target")
        scores = archive["standardized_scores"]
        decoder.require(scores.shape == (len(rows), len(times)) and not np.isinf(scores).any(),
                        f"{recording}/{alignment}/{target}: invalid standardized scores")
        return scores[:, mask].mean(axis=1)


def make_model_data(args, config, config_bytes):
    manifest = decoder.load_manifest(config)
    windows = config["windows_seconds"]
    data = []
    for recording, part in manifest.groupby("recording_id"):
        rows = part.sort_values("source_row").copy()
        paths = choice.epoch_paths(config, recording)
        for directory, expected in ((args.stimulus_output, decoder.input_signature(config_bytes, paths)),
                                    (args.choice_output, choice.choice_signature(config_bytes, paths))):
            marker = json.loads((directory / recording / "complete.json").read_text(encoding="utf-8"))
            decoder.require(marker["signature"] == expected, f"{directory}/{recording}: stale score checkpoint")
        rows["stim_right"] = window_scores(args.stimulus_output, "stimulus", recording, windows["early"], rows)
        rows["choice_right"] = window_scores(args.choice_output, "choice", recording, windows["late"], rows)
        data.append(rows)
    trials = pd.concat(data, ignore_index=True)
    decoder.require(trials.RT.gt(0).all() and trials.difficulty.isin([15, 30]).all(), "Invalid behavioral covariate")
    usable = trials[["stim_right", "choice_right"]].notna().all(axis=1)
    trials = trials.assign(usable=usable)
    frame = trials.loc[usable].copy()
    decoder.require(frame.recording_id.nunique() == config["primary_participants"], "A participant has no usable scores")
    objective = np.where(frame.stimulus_label.eq("right"), 1, -1)
    reported = np.where(frame.choice_label.eq("right"), 1, -1)
    frame = frame.assign(
        right_choice=(reported == 1).astype(int), incorrect=frame.error.astype(int), correct=1-frame.error.astype(int),
        log_rt=np.log(frame.RT), signed_motion=frame.diffOri / 15, deviation_30=frame.difficulty.eq(30).astype(int),
        stim_objective=frame.stim_right * objective, choice_objective=frame.choice_right * objective,
        choice_reported=frame.choice_right * reported,
    )
    scaling = []
    for field in ("stim_right", "choice_right", "stim_objective", "choice_objective", "choice_reported",
                  "log_rt", "signed_motion", "blockNo"):
        name = f"{field}_z" if field != "blockNo" else "block_z"
        values = frame[field].to_numpy(dtype=float)
        center, scale = values.mean(), values.std()
        decoder.require(np.isfinite(scale) and scale > 0, f"Degenerate predictor {field}")
        frame[name] = (values - center) / scale
        scaling.append((name, field, center, scale))
    return frame, trials, pd.DataFrame(scaling, columns=["model_term", "source", "mean", "population_sd"])


def fit_binary(outcome, frame, attempt_log):
    model = BinomialBayesMixedGLM.from_formula(
        FORMULAS[outcome], {"participant": "0 + C(recording_id)"}, frame, fe_p=2, vcp_p=.5,
    )
    decoder.require(len(model.endog) == len(frame) and np.linalg.matrix_rank(model.exog) == model.k_fep
                    and model.k_vc == frame.recording_id.nunique(), f"{outcome}: invalid design")
    # A deterministic initialization controls the variational approximation's optimizer start.
    for method, options in (("BFGS", {"maxiter": 2000, "gtol": 1e-4}),
                            ("L-BFGS-B", {"maxiter": 3000, "gtol": 1e-5, "ftol": 1e-14})):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = model.fit_vb(fit_method=method, minim_opts=options, rng=260604)
        result = fit.optim_retvals
        grad = float(np.max(np.abs(result.jac)))
        usable = bool(result.success and np.isfinite(result.fun) and np.isfinite(grad) and grad < .01
                      and np.isfinite(fit.params).all() and np.isfinite(fit.fe_sd).all() and (fit.fe_sd > 0).all())
        attempt_log.append({"optimizer": method, "converged": bool(result.success), "accepted": usable,
                            "message": str(result.message), "iterations": int(result.nit), "gradient_inf_norm": grad,
                            "warnings": sorted({str(w.message) for w in caught})})
        if usable:
            estimates = fit.fe_mean
            width = norm.ppf(.975) * fit.fe_sd
            rows = effect_rows(outcome, "binomial_vb", "approximate_credible", model.fep_names,
                               estimates, estimates - width, estimates + width, exponentiate=True)
            return rows, {"participant_intercept_sd": float(np.exp(fit.vcp_mean[0])),
                          "participant_log_sd": float(fit.vcp_mean[0]), "participant_log_sd_approx_sd": float(fit.vcp_sd[0])}
    return None, {}


def fit_rt(frame, attempt_log):
    model = sm.MixedLM.from_formula(FORMULAS["log_rt"], groups="recording_id", data=frame)
    decoder.require(model.nobs == len(frame) and np.linalg.matrix_rank(model.exog) == model.k_fe,
                    "Log RT model has an invalid design")
    for method in ("lbfgs", "bfgs", "powell"):
        options = {"gtol": 1e-8} if method == "bfgs" else {}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                fit = model.fit(reml=False, method=method, maxiter=1000, **options)
            except np.linalg.LinAlgError as error:
                attempt_log.append({"optimizer": method, "accepted": False, "message": str(error),
                                    "warnings": sorted({str(w.message) for w in caught})})
                continue
        names = fit.fe_params.index
        intervals = fit.conf_int().loc[names].to_numpy()
        random_variance = float(fit.cov_re.iloc[0, 0])
        usable = bool(fit.converged and np.isfinite(fit.llf) and np.isfinite(fit.fe_params).all()
                      and np.isfinite(intervals).all() and (intervals[:, 1] > intervals[:, 0]).all()
                      and random_variance > 1e-8 and fit.scale > 0)
        attempt_log.append({"optimizer": method, "converged": bool(fit.converged), "accepted": usable,
                            "participant_intercept_variance": random_variance,
                            "warnings": sorted({str(w.message) for w in caught})})
        if usable:
            rows = effect_rows("log_rt", "gaussian_mixed_ml", "wald_confidence", names, fit.fe_params,
                               intervals[:, 0], intervals[:, 1], exponentiate=False)
            return rows, {"participant_intercept_sd": float(np.sqrt(random_variance)),
                          "residual_sd": float(np.sqrt(fit.scale)), "log_likelihood": float(fit.llf)}
    return None, {}


def effect_rows(outcome, method, interval, names, estimates, low, high, exponentiate):
    columns = {"outcome": outcome, "model": method, "interval": interval, "term": names,
               "estimate": estimates, "ci_low": low, "ci_high": high}
    if exponentiate:
        columns.update(odds_ratio=np.exp(estimates), or_low=np.exp(low), or_high=np.exp(high))
    return pd.DataFrame(columns)


def fit_gee(outcome, frame):
    binary = outcome != "log_rt"
    family = sm.families.Binomial() if binary else sm.families.Gaussian()
    model = sm.GEE.from_formula(FORMULAS[outcome], groups="recording_id", data=frame, family=family,
                                cov_struct=sm.cov_struct.Exchangeable())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = model.fit(maxiter=200)
    intervals = fit.conf_int().to_numpy()
    decoder.require(fit.converged and np.isfinite(intervals).all(), f"{outcome}: GEE fallback did not converge")
    rows = effect_rows(outcome, "exchangeable_gee_fallback", "robust_wald_confidence", fit.params.index, fit.params,
                       intervals[:, 0], intervals[:, 1], exponentiate=binary)
    return rows, {"exchangeable_correlation": float(fit.cov_struct.dep_params),
                  "warnings": sorted({str(w.message) for w in caught})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("ANALYSIS_CONFIG.json"))
    parser.add_argument("--stimulus-output", type=Path, default=Path("results/stimulus_decoding"))
    parser.add_argument("--choice-output", type=Path, default=Path("results/choice_decoding"))
    parser.add_argument("--output", type=Path, default=Path("results/statistical_integration"))
    parser.add_argument("--outcome", choices=list(FORMULAS), action="append")
    args = parser.parse_args()
    config_bytes = args.config.read_bytes()
    config = json.loads(config_bytes)
    frame, trials, scaling = make_model_data(args, config, config_bytes)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.outcome is None:
        frame.to_csv(args.output / "neural_behavior_trials.csv", index=False)
        scaling.to_csv(args.output / "predictor_scaling.csv", index=False)
        trials.loc[~trials.usable, decoder.KEY + ["fold", "stim_right", "choice_right"]].to_csv(
            args.output / "neural_behavior_excluded_trials.csv", index=False,
        )
    tables, audit = [], {}
    for outcome in args.outcome or FORMULAS:
        print(f"Fitting {outcome} on {len(frame)} trials", flush=True)
        attempts = []
        table, details = fit_rt(frame, attempts) if outcome == "log_rt" else fit_binary(outcome, frame, attempts)
        if table is None:
            table, details = fit_gee(outcome, frame)
        tables.append(table)
        audit[outcome] = {"formula": FORMULAS[outcome], "method": table.model.iloc[0],
                          "attempts": attempts, **details}
        print(f"{outcome}: {table.model.iloc[0]}", flush=True)
    suffix = "" if args.outcome is None else "_" + "_".join(args.outcome)
    pd.concat(tables, ignore_index=True).to_csv(args.output / f"neural_behavior_effects{suffix}.csv", index=False)
    metadata = {"participants": int(frame.recording_id.nunique()), "trials": len(frame),
                "incorrect_trials": int(frame.incorrect.sum()), "excluded_trials": len(trials) - len(frame),
                "score_archives_checked": 2 * int(frame.recording_id.nunique()), "models": audit}
    (args.output / f"neural_behavior_audit{suffix}.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
