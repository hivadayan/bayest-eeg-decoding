"""Score the frozen independent decoders on matched held-out incorrect trials."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import decode_choice as choice
import decode_stimulus as decoder


METRICS = ("auc_stimulus", "auc_choice", "choice_minus_stimulus")
WINDOW_NAMES = {"stimulus": "early", "response": "late"}


def matched_error_groups(rows, stimulus_labels, strata):
    """Find shared trial pairs, keeping all comparisons within a held-out fold."""
    groups = []
    for positions in rows.groupby(["fold", *strata], sort=False).indices.values():
        left = positions[stimulus_labels[positions] == 0]
        right = positions[stimulus_labels[positions] == 1]
        if len(left) and len(right):
            groups.append((left, right))
    return groups


def error_auc(groups, pairs, stimulus_scores, choice_scores):
    stimulus_credits = np.zeros(stimulus_scores.shape[1])
    choice_credits = np.zeros(choice_scores.shape[1])
    for left, right in groups:
        stimulus_credits += decoder.pair_credits(stimulus_scores[left], stimulus_scores[right])
        # A left stimulus is a right choice on every incorrect trial.
        choice_credits += decoder.pair_credits(choice_scores[right], choice_scores[left])
    return stimulus_credits / pairs, choice_credits / pairs


def check_scoring():
    rows = pd.DataFrame({"fold": [0, 0, 0, 1, 1, 1], "difficulty": [15, 15, 15, 15, 15, 30]})
    labels = np.array([0, 0, 1, 0, 1, 1])
    scores = np.array([[0], [1], [1], [100], [100], [200]])
    groups = matched_error_groups(rows, labels, ["difficulty"])
    pairs = sum(len(left) * len(right) for left, right in groups)
    decoder.require(pairs == 3 and sum(len(left) + len(right) for left, right in groups) == 5,
                    "Matched scoring included a single-class stratum or cross-fold pair")
    stimulus, reported = error_auc(groups, pairs, scores, scores)
    np.testing.assert_array_equal(stimulus, [2 / 3])
    np.testing.assert_array_equal(reported, [1 / 3])
    stimulus, reported = error_auc(groups, pairs, np.zeros_like(scores), np.zeros_like(scores))
    np.testing.assert_array_equal([stimulus, reported], [[.5], [.5]])


def load_scores(output, target, recording, alignment, rows, error_mask):
    path = output / recording / f"{alignment}_scores.npz"
    times = decoder.ALIGNMENTS[alignment]
    with np.load(path, allow_pickle=False) as archive:
        for field, expected in {
            "recording_id": recording, "alignment": alignment, "source_row": rows.source_row.to_numpy(),
            "fold": rows.fold.to_numpy(), "times_s": times, **choice.labels(rows),
        }.items():
            np.testing.assert_array_equal(archive[field], expected, err_msg=f"{path}: {field}")
        if target == "choice":
            decoder.require(archive["target"].item() == "choice_label", f"{path}: wrong target")
        raw = archive["raw_scores"]
        decoder.require(raw.shape == (len(rows), len(times)) and np.isfinite(raw).all(),
                        f"{path}: incomplete or invalid held-out scores")
    return raw[error_mask]


def participant_results(args, config, config_bytes, rows, modes):
    support = pd.read_csv(args.step6_support)
    support = support.loc[support.subset.eq("incorrect") & support.target.eq("both")].set_index(
        ["recording_id", "mode"],
    )
    decoder.require(support.index.is_unique, "Duplicate Step 6 incorrect-trial support rows")
    curves, counts = [], []
    for recording, part in rows.groupby("recording_id"):
        part = part.sort_values("source_row").reset_index(drop=True)
        paths = choice.epoch_paths(config, recording)
        for directory, signature in ((args.stimulus_output, decoder.input_signature(config_bytes, paths)),
                                     (args.choice_output, choice.choice_signature(config_bytes, paths))):
            marker = json.loads((directory / recording / "complete.json").read_text(encoding="utf-8"))
            decoder.require(marker["signature"] == signature, f"{directory}/{recording}: stale decoder outputs")
        for fold in part.fold.unique():
            train = part.loc[part.fold.ne(fold)]
            test = part.loc[part.fold.eq(fold)]
            decoder.require(set(train.blockNo).isdisjoint(test.blockNo) and train.joint.nunique() == 4,
                            f"{recording}/{fold}: fold leakage or incomplete training categories")
        error_mask = part.error.eq(1).to_numpy()
        errors = part.loc[error_mask]
        labels = choice.labels(errors)
        np.testing.assert_array_equal(labels["stimulus_label"], 1 - labels["choice_label"])
        groups_by_mode = {}
        for mode, strata in modes.items():
            groups = matched_error_groups(errors, labels["stimulus_label"], strata)
            pairs = sum(len(left) * len(right) for left, right in groups)
            used = sum(len(left) + len(right) for left, right in groups)
            expected = support.loc[(recording, mode)]
            decoder.require(pairs > 0 and (pairs, used, len(errors)) ==
                            (expected.pairs, expected.contributing_trials, expected.available_trials),
                            f"{recording}/{mode}: incorrect-trial pair support differs from Step 6")
            groups_by_mode[mode] = groups, pairs
            counts.append((recording, mode, len(errors), used, pairs, len(groups)))
        for alignment, times in decoder.ALIGNMENTS.items():
            stimulus = load_scores(args.stimulus_output, "stimulus", recording, alignment, part, error_mask)
            reported = load_scores(args.choice_output, "choice", recording, alignment, part, error_mask)
            for mode, (groups, pairs) in groups_by_mode.items():
                auc_stimulus, auc_choice = error_auc(groups, pairs, stimulus, reported)
                aucs = np.stack((auc_stimulus, auc_choice))
                decoder.require(np.all((aucs >= 0) & (aucs <= 1)), f"{recording}/{alignment}/{mode}: invalid AUC")
                curves.append(pd.DataFrame({
                    "recording_id": recording, "alignment": alignment, "mode": mode, "time_s": times,
                    "auc_stimulus": auc_stimulus, "auc_choice": auc_choice,
                    "choice_minus_stimulus": auc_choice - auc_stimulus,
                }))
    counts = pd.DataFrame(counts, columns=["recording_id", "mode", "available_errors", "contributing_errors",
                                          "matched_pairs", "contributing_strata"])
    decoder.require(len(counts) == len(support), "Unexpected Step 6 support rows")
    return pd.concat(curves, ignore_index=True), counts


def summarize(curves, people, modes, config):
    weights = choice.bootstrap_weights(len(people), config)
    cohort, windows, summaries = [], [], []
    for mode in modes:
        window_values = {}
        for alignment, times in decoder.ALIGNMENTS.items():
            subset = curves.loc[curves.alignment.eq(alignment) & curves["mode"].eq(mode)]
            name = WINDOW_NAMES[alignment]
            w = config["windows_seconds"][name]
            mask = (times >= w["min"]) & (times <= w["max"])
            decoder.require(w["alignment"] == alignment and mask.sum() == 26, "Frozen time window differs")
            time_table = pd.DataFrame({"alignment": alignment, "mode": mode, "time_s": times})
            for metric in METRICS:
                matrix = subset.pivot(index="recording_id", columns="time_s", values=metric).loc[people]
                np.testing.assert_array_equal(matrix.columns.to_numpy(), times)
                values = matrix.to_numpy()
                decoder.require(np.isfinite(values).all() and (np.abs(values) <= 1).all(), "Invalid AUC grid")
                mean, low, high = choice.intervals(values, weights)
                time_table[f"{metric}_mean"] = mean
                time_table[f"{metric}_ci_low"] = low
                time_table[f"{metric}_ci_high"] = high
                window_values[f"{name}_{metric}"] = values[:, mask].mean(axis=1)
                summaries.append((mode, name, metric, *choice.intervals(window_values[f"{name}_{metric}"], weights)))
            cohort.append(time_table)
        delta = window_values["late_choice_minus_stimulus"] - window_values["early_choice_minus_stimulus"]
        summaries.append((mode, "late_minus_early", "choice_minus_stimulus", *choice.intervals(delta, weights)))
        windows.append(pd.DataFrame({"recording_id": people, "mode": mode, **window_values,
                                     "late_minus_early_choice_advantage": delta}))
    return (pd.concat(cohort, ignore_index=True), pd.concat(windows, ignore_index=True),
            pd.DataFrame(summaries, columns=["mode", "window", "measure", "mean", "ci_low", "ci_high"]))


def plot_curves(cohort, config, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex="col", sharey="row", constrained_layout=True)
    for col, alignment in enumerate(decoder.ALIGNMENTS):
        rows = cohort.loc[cohort.alignment.eq(alignment) & cohort["mode"].eq("axis_difficulty")]
        times = 1000 * rows.time_s.to_numpy()
        window = config["windows_seconds"][WINDOW_NAMES[alignment]]
        for row, metric, label, color in ((0, "auc_stimulus", "Objective motion", "#2467a0"),
                                          (0, "auc_choice", "Reported choice", "#b74529"),
                                          (1, "choice_minus_stimulus", "Choice minus stimulus", "#633785")):
            ax = axes[row, col]
            ax.plot(times, rows[f"{metric}_mean"], color=color, label=label)
            ax.fill_between(times, rows[f"{metric}_ci_low"], rows[f"{metric}_ci_high"], color=color, alpha=.16)
        for row, baseline in enumerate((.5, 0)):
            ax = axes[row, col]
            ax.axhline(baseline, color="#565656", linewidth=.8, linestyle="--")
            if alignment == "stimulus":
                ax.axvline(0, color="#565656", linewidth=.8, linestyle=":")
            ax.axvspan(1000 * window["min"], 1000 * window["max"], color="#777777", alpha=.10, zorder=0)
            ax.set_xlim(times[0], times[-1])
        axes[0, col].set_title(f"{alignment.capitalize()}-locked")
        axes[1, col].set_xlabel("Time from motion onset (ms)" if alignment == "stimulus"
                                else "Time from keypress (ms)")
    axes[0, 0].set_ylabel("Matched AUC")
    axes[1, 0].set_ylabel("Choice minus stimulus AUC")
    axes[0, 0].legend(frameon=False, loc="upper left")
    fig.suptitle("Stimulus and choice decoding on held-out incorrect trials")
    fig.savefig(output / "incorrect_decoding_curves.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("ANALYSIS_CONFIG.json"))
    parser.add_argument("--stimulus-output", type=Path, default=Path("results/stimulus_decoding"))
    parser.add_argument("--choice-output", type=Path, default=Path("results/choice_decoding"))
    parser.add_argument("--step6-support", type=Path, default=Path("results/behavior/matched_pair_support.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/incorrect_decoding"))
    args = parser.parse_args()
    decoder.require(args.output.resolve() not in {args.stimulus_output.resolve(), args.choice_output.resolve()},
                    "Use a separate incorrect-decoding output directory")
    check_scoring()
    config_bytes = args.config.read_bytes()
    config = json.loads(config_bytes)
    decoder.require(config["error_auc_condition_other_label"] is False, "Unexpected error conditioning setting")
    rows = decoder.load_manifest(config)
    people = sorted(rows.recording_id.unique())
    modes = decoder.scoring_modes(config)
    curves, counts = participant_results(args, config, config_bytes, rows, modes)
    cohort, windows, summary = summarize(curves, people, modes, config)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, table in (("paired_participant_auc", curves), ("pair_support", counts), ("paired_cohort_auc", cohort),
                        ("paired_participant_windows", windows), ("paired_window_summary", summary)):
        table.to_csv(args.output / f"{name}.csv", index=False)
    plot_curves(cohort, config, args.output)
    primary = counts.loc[counts["mode"].eq("axis_difficulty")]
    validation = {
        "participants": len(people), "frozen_trials": len(rows), "held_out_incorrect_trials": int(rows.error.sum()),
        "folds": len(rows[["recording_id", "fold"]].drop_duplicates()),
        "validated_score_archives": 2 * len(people) * len(decoder.ALIGNMENTS),
        "primary_matched_pairs": int(primary.matched_pairs.sum()),
        "primary_contributing_errors": int(primary.contributing_errors.sum()),
        "primary_minimum_contributing_errors": int(primary.contributing_errors.min()),
        "scoring_modes": list(modes), "refits": 0,
    }
    payload = json.dumps(validation, indent=2)
    (args.output / "validation.json").write_text(payload + "\n", encoding="utf-8")
    print(payload, flush=True)


if __name__ == "__main__":
    main()
