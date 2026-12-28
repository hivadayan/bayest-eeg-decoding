"""Fit the frozen choice decoder and compare it with held-out stimulus scores."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import decode_stimulus as decoder


ALIGNMENTS = decoder.ALIGNMENTS
CONDITION_COLUMNS = {
    f"choice_{side}_{metric}": f"stimulus_{side}_{metric}"
    for side in ("left", "right") for metric in ("auc", "pairs")
}
SHUFFLE_FIELDS = [CONDITION_COLUMNS.get(field, field) for field in decoder.SHUFFLE_FIELDS]


def choice_roles(rows):
    """Map choice to the shared fitter's target and stimulus to its conditioner."""
    return rows.rename(columns={"choice_label": "stimulus_label", "stimulus_label": "choice_label"})


def choice_signature(config_bytes, files):
    shared = decoder.input_signature(config_bytes, files)
    return hashlib.sha256(Path(__file__).read_bytes() + shared.encode()).hexdigest()


def epoch_paths(config, recording):
    return [Path(config["epoch_directory"]) / f"{recording}_{alignment}.npz" for alignment in ALIGNMENTS]


def labels(rows):
    return {f"{target}_label": rows[f"{target}_label"].eq("right").to_numpy(dtype=np.int64)
            for target in ("stimulus", "choice")}


def process_recording(recording, rows, config, config_bytes, output, resume):
    output.mkdir(parents=True, exist_ok=True)
    files = epoch_paths(config, recording)
    signature = choice_signature(config_bytes, files)
    marker = output / "complete.json"
    expected = ["stimulus_scores.npz", "response_scores.npz", "auc.csv", "shuffle.csv", "fit_audit.csv"]
    if resume and marker.is_file() and all((output / name).is_file() for name in expected):
        if json.loads(marker.read_text(encoding="utf-8"))["signature"] == signature:
            print(f"{recording} resumed", flush=True)
            return
    if marker.is_file():
        marker.unlink()
    roles = choice_roles(rows)
    actual_labels = labels(rows)
    inf = config["inference"]
    shuffled = decoder.shuffled_labels(
        roles, actual_labels["choice_label"], inf["shuffle_repetitions"], inf["shuffle_seed"], recording,
    )
    curves, shuffles, fits = [], [], []
    channels = None
    # Keep the shared fitter's role-named archives private to staging. Published
    # archives use the actual experimental label names and identify the target.
    with TemporaryDirectory(prefix="choice-stage-", dir=output) as temp:
        staging = Path(temp)
        for alignment, path in zip(ALIGNMENTS, files):
            data, channels = decoder.load_epochs(path, recording, alignment, rows, channels)
            curve, diagnostic, audit = decoder.decode_alignment(
                recording, alignment, roles, data, channels, shuffled, config, staging,
            )
            curves.append(curve.rename(columns=CONDITION_COLUMNS))
            shuffles.extend(diagnostic)
            fits.extend(audit)
            with np.load(staging / f"{alignment}_scores.npz", allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["stimulus_label"], actual_labels["choice_label"])
                np.testing.assert_array_equal(archive["choice_label"], actual_labels["stimulus_label"])
                payload = {field: archive[field] for field in archive.files if field not in actual_labels}
            np.savez(output / f"{alignment}_scores.npz", **payload, **actual_labels, target="choice_label")
            del data, payload
    pd.concat(curves, ignore_index=True).to_csv(output / "auc.csv", index=False)
    pd.DataFrame(shuffles, columns=SHUFFLE_FIELDS).to_csv(output / "shuffle.csv", index=False)
    pd.DataFrame(fits, columns=decoder.AUDIT_FIELDS).to_csv(output / "fit_audit.csv", index=False)
    marker.write_text(json.dumps({"signature": signature}), encoding="utf-8")
    print(f"{recording} complete, {len(rows)} trials and {len(fits)} fits", flush=True)


def validate_recording(recording, rows, config, output, config_bytes, support, stimulus_output):
    paths = epoch_paths(config, recording)
    marker = json.loads((output / "complete.json").read_text(encoding="utf-8"))
    decoder.require(marker["signature"] == choice_signature(config_bytes, paths), f"{recording}: stale choice result")
    prior = json.loads((stimulus_output / "complete.json").read_text(encoding="utf-8"))
    decoder.require(prior["signature"] == decoder.input_signature(config_bytes, paths),
                    f"{recording}: Step 7 checkpoint differs from the frozen inputs")
    curves = pd.read_csv(output / "auc.csv")
    shuffles = pd.read_csv(output / "shuffle.csv")
    audit = pd.read_csv(output / "fit_audit.csv")
    actual = labels(rows)
    roles = choice_roles(rows)
    folds = rows.fold.to_numpy()
    rep_count = config["inference"]["shuffle_repetitions"]
    decoder.require(not audit.duplicated(["alignment", "fold", "time_index", "shuffle_repetition"]).any(),
                    f"{recording}: duplicate fit")
    decoder.require(not shuffles.duplicated(["alignment", "repetition", "anchor_requested_s"]).any(),
                    f"{recording}: duplicate shuffle")
    for alignment, times in ALIGNMENTS.items():
        real = audit.loc[audit.alignment.eq(alignment) & audit.shuffle_repetition.eq(-1)]
        diagnostic = audit.loc[audit.alignment.eq(alignment) & audit.shuffle_repetition.ge(0)]
        anchors = config["diagnostic_anchor_times_seconds"][alignment]
        indices = [int(np.abs(times - value).argmin()) for value in anchors]
        decoder.require(set(zip(real.fold, real.time_index)) ==
                        {(fold, t) for fold in np.unique(folds) for t in range(len(times))},
                        f"{recording}: incomplete real fits")
        decoder.require(set(zip(diagnostic.fold, diagnostic.time_index, diagnostic.shuffle_repetition)) ==
                        {(fold, t, rep) for fold in np.unique(folds) for t in indices for rep in range(rep_count)},
                        f"{recording}: incomplete shuffle fits")
        name = f"{alignment}_scores.npz"
        with (np.load(output / name, allow_pickle=False) as scores,
              np.load(stimulus_output / name, allow_pickle=False) as prior_scores):
            decoder.require(scores["target"].item() == "choice_label", "Incorrect named target")
            for field, expected in {
                "source_row": rows.source_row.to_numpy(), "fold": folds, "times_s": times, **actual,
            }.items():
                np.testing.assert_array_equal(scores[field], expected)
                np.testing.assert_array_equal(scores[field], prior_scores[field])
            raw, standardized = scores["raw_scores"], scores["standardized_scores"]
            decoder.require(raw.shape == standardized.shape == (len(rows), len(times))
                            and np.isfinite(raw).all() and not np.isinf(standardized).any(),
                            f"{recording}: invalid score arrays")
            flagged = real.loc[real.degenerate_training_score]
            expected_nan = np.zeros_like(standardized, dtype=bool)
            for fit in flagged.itertuples():
                expected_nan[folds == fit.fold, fit.time_index] = True
            np.testing.assert_array_equal(np.isnan(standardized), expected_nan)
            recomputed = decoder.score_table(
                recording, alignment, roles, actual["choice_label"], raw, times, config,
            ).rename(columns=CONDITION_COLUMNS)
        local = curves.loc[curves.alignment.eq(alignment)].reset_index(drop=True)
        pd.testing.assert_frame_equal(recomputed, local, check_exact=False, atol=1e-12, rtol=0)
        for mode, values in local.groupby("mode"):
            expected = support.loc[(recording, mode)]
            decoder.require(values.stimulus_left_pairs.eq(expected.condition_left_pairs).all()
                            and values.stimulus_right_pairs.eq(expected.condition_right_pairs).all()
                            and values.contributing_trials.eq(expected.contributing_trials).all(),
                            f"{recording}: matched pair support differs from Step 6")
        perm = shuffles.loc[shuffles.alignment.eq(alignment)]
        decoder.require(set(zip(perm.repetition, perm.anchor_requested_s)) ==
                        {(rep, anchor) for rep in range(rep_count) for anchor in anchors}
                        and perm.auc.between(0, 1).all(), f"{recording}: invalid shuffle AUCs")
        expected = support.loc[(recording, "axis_difficulty")]
        decoder.require(perm.stimulus_left_pairs.eq(expected.condition_left_pairs).all()
                        and perm.stimulus_right_pairs.eq(expected.condition_right_pairs).all()
                        and perm.contributing_trials.eq(expected.contributing_trials).all(),
                        f"{recording}: shuffle changed matched pair support")
        np.testing.assert_allclose(perm.time_s, [times[indices[anchors.index(a)]]
                                                for a in perm.anchor_requested_s], rtol=0, atol=1e-12)
    return curves, shuffles, audit


def bootstrap_weights(participants, config):
    inf = config["inference"]
    rng = np.random.default_rng(inf["participant_bootstrap_seed"])
    draws = rng.integers(participants, size=(inf["participant_bootstrap_repetitions"], participants))
    counts = np.zeros((len(draws), participants), dtype=int)
    np.add.at(counts, (np.arange(len(draws))[:, None], draws), 1)
    return counts / participants


def intervals(matrix, weights):
    mean = matrix.mean(axis=0)
    low, high = np.quantile(weights @ matrix, [.025, .975], axis=0)
    return mean, low, high


def paired_results(output, stimulus_output, choice, config):
    keys = ["recording_id", "alignment", "mode", "time_s"]
    stimulus = pd.read_csv(stimulus_output / "participant_auc.csv")[keys + ["auc"]]
    paired = stimulus.merge(choice[keys + ["auc"]], on=keys, suffixes=("_stimulus", "_choice"), validate="one_to_one")
    decoder.require(len(paired) == len(stimulus) == len(choice), "Stimulus and choice curve keys differ")
    paired["choice_minus_stimulus"] = paired.auc_choice - paired.auc_stimulus
    paired.to_csv(output / "paired_participant_auc.csv", index=False)
    people = sorted(paired.recording_id.unique())
    weights = bootstrap_weights(len(people), config)
    modes = list(decoder.scoring_modes(config))
    metrics = ["auc_stimulus", "auc_choice", "choice_minus_stimulus"]
    curve_parts, window_parts, window_summaries = [], [], []
    for mode in modes:
        saved = {}
        for alignment, times in ALIGNMENTS.items():
            subset = paired.loc[paired.alignment.eq(alignment) & paired["mode"].eq(mode)]
            name = "early" if alignment == "stimulus" else "late"
            window = config["windows_seconds"][name]
            mask = (times >= window["min"]) & (times <= window["max"])
            curves = pd.DataFrame({"alignment": alignment, "mode": mode, "time_s": times})
            saved[name] = {}
            for metric in metrics:
                matrix = subset.pivot(index="recording_id", columns="time_s", values=metric).loc[people].to_numpy()
                decoder.require(matrix.shape == (len(people), len(times)) and np.isfinite(matrix).all(),
                                "Incomplete paired score grid")
                mean, low, high = intervals(matrix, weights)
                curves[f"{metric}_mean"] = mean
                curves[f"{metric}_ci_low"] = low
                curves[f"{metric}_ci_high"] = high
                person_means = matrix[:, mask].mean(axis=1)
                saved[name][metric] = person_means
                mean, low, high = intervals(person_means, weights)
                window_summaries.append((mode, name, metric, mean, low, high))
            curve_parts.append(curves)
        delta = saved["late"]["choice_minus_stimulus"] - saved["early"]["choice_minus_stimulus"]
        window_parts.append(pd.DataFrame({
            "recording_id": people, "mode": mode,
            **{f"{name}_{metric}": values for name, metrics_at_time in saved.items()
               for metric, values in metrics_at_time.items()},
            "late_minus_early_choice_advantage": delta,
        }))
        mean, low, high = intervals(delta, weights)
        window_summaries.append((mode, "late_minus_early", "choice_minus_stimulus", mean, low, high))
    curves = pd.concat(curve_parts, ignore_index=True)
    curves.to_csv(output / "paired_cohort_auc.csv", index=False)
    pd.concat(window_parts, ignore_index=True).to_csv(output / "paired_participant_windows.csv", index=False)
    pd.DataFrame(window_summaries, columns=["mode", "window", "measure", "mean", "ci_low", "ci_high"]).to_csv(
        output / "paired_window_summary.csv", index=False,
    )
    return curves.loc[curves["mode"].eq("axis_difficulty")]


def figures(output, curves, shuffles, config):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.8), sharex="col", sharey="row", constrained_layout=True)
    for index, alignment in enumerate(ALIGNMENTS):
        top, bottom = axes[:, index]
        data = curves.loc[curves.alignment.eq(alignment)]
        x = data.time_s * 1000
        window = config["windows_seconds"]["early" if alignment == "stimulus" else "late"]
        for axis, value in ((top, .5), (bottom, 0)):
            axis.axhline(value, color="#666666", linestyle="--", linewidth=1)
            axis.axvspan(1000 * window["min"], 1000 * window["max"], color="#dbe9f5", alpha=.55)
            if alignment == "stimulus":
                axis.axvline(0, color="#888888", linewidth=.8)
            axis.spines[["top", "right"]].set_visible(False)
        for metric, color, label in (("auc_stimulus", "#2467a0", "Objective motion"),
                                     ("auc_choice", "#a14b30", "Reported choice")):
            top.plot(x, data[f"{metric}_mean"], color=color, linewidth=1.6, label=label)
            top.fill_between(x, data[f"{metric}_ci_low"], data[f"{metric}_ci_high"], color=color, alpha=.13)
        bottom.plot(x, data.choice_minus_stimulus_mean, color="#514677", linewidth=1.6)
        bottom.fill_between(x, data.choice_minus_stimulus_ci_low, data.choice_minus_stimulus_ci_high,
                            color="#514677", alpha=.17)
        top.set_title(f"{alignment.capitalize()}-locked")
        bottom.set_xlabel("Time relative to event (ms)")
    axes[0, 0].set_ylabel("Matched conditional ROC-AUC")
    axes[1, 0].set_ylabel("Choice minus stimulus AUC")
    axes[0, 0].legend(frameon=False, loc="best", fontsize=8)
    fig.suptitle("Stimulus and choice decoding on the same held-out trials")
    fig.savefig(output / "paired_decoding_curves.png", dpi=180)
    plt.close(fig)

    means = shuffles.groupby(["alignment", "anchor_requested_s", "repetition"]).auc.mean().reset_index()
    summary = means.groupby(["alignment", "anchor_requested_s"]).auc.agg(
        mean="mean", sd="std", minimum="min", maximum="max",
        percentile_2_5=lambda x: x.quantile(.025), percentile_97_5=lambda x: x.quantile(.975),
    ).reset_index()
    summary.to_csv(output / "shuffle_summary.csv", index=False)
    grouped = list(means.groupby(["alignment", "anchor_requested_s"], sort=False))
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    for position, ((_, _), values) in enumerate(grouped):
        ax.scatter(values.auc, position + np.linspace(-.19, .19, len(values)),
                   s=17, alpha=.7, color="#a14b30")
    ax.axvline(.5, color="#777777", linestyle="--", linewidth=1)
    ax.set_yticks(range(len(grouped)), [f"{align.capitalize()} {anchor * 1000:+.0f} ms"
                                       for (align, anchor), _ in grouped])
    ax.set(xlabel="Participant-mean AUC per repetition", title="Choice label-shuffle diagnostic")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "choice_shuffle_diagnostic.png", dpi=180)
    plt.close(fig)


def aggregate(args, grouped, rows, config, config_bytes):
    support = pd.read_csv("results/behavior/matched_pair_support.csv")
    support = support.loc[support.target.eq("choice_label") & support.subset.eq("all_conditional")]
    support = support.set_index(["recording_id", "mode"])
    decoder.require(support.index.is_unique, "Duplicate Step 6 support rows")
    results = [
        validate_recording(r, part, config, args.output / r, config_bytes, support, args.stimulus_output / r)
        for r, part in grouped.items()
    ]
    curves, shuffles, audit = [pd.concat(frames, ignore_index=True) for frames in zip(*results)]
    curves.to_csv(args.output / "participant_auc.csv", index=False)
    shuffles.to_csv(args.output / "shuffle_auc.csv", index=False)
    audit.to_csv(args.output / "fit_audit.csv", index=False)
    cohort = paired_results(args.output, args.stimulus_output, curves, config)
    figures(args.output, cohort, shuffles, config)
    real = audit.shuffle_repetition.eq(-1)
    validation = {
        "participants": len(grouped), "trials": len(rows), "errors": int(rows.error.sum()),
        "real_fits": int(real.sum()), "shuffle_fits": int((~real).sum()), "shuffle_auc_rows": len(shuffles),
        "retries_real": int(audit.loc[real, "retried"].sum()),
        "retries_shuffle": int(audit.loc[~real, "retried"].sum()),
        "degenerate_training_score_fits": int(audit.degenerate_training_score.sum()),
        "paired_curve_rows": len(curves),
    }
    (args.output / "validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    print(json.dumps(validation, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("ANALYSIS_CONFIG.json"))
    parser.add_argument("--output", type=Path, default=Path("results/choice_decoding"))
    parser.add_argument("--stimulus-output", type=Path, default=Path("results/stimulus_decoding"))
    parser.add_argument("--recording", action="append", help="Run selected participant checkpoints")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()
    decoder.require(not (args.aggregate_only and args.recording), "Aggregate mode needs the complete cohort")
    decoder.require(args.output.resolve() != args.stimulus_output.resolve(), "Use a separate choice output directory")
    config_bytes = args.config.read_bytes()
    config = json.loads(config_bytes)
    rows = decoder.load_manifest(config)
    decoder.check_scoring()
    print("Pair scoring checks passed", flush=True)
    grouped = {r: part.sort_values("source_row").reset_index(drop=True) for r, part in rows.groupby("recording_id")}
    selected = args.recording or list(grouped)
    decoder.require(set(selected).issubset(grouped), "Requested recording is outside the frozen cohort")
    if not args.aggregate_only:
        for recording in selected:
            process_recording(recording, grouped[recording], config, config_bytes, args.output / recording, args.resume)
    if not args.recording:
        aggregate(args, grouped, rows, config, config_bytes)


if __name__ == "__main__":
    main()
