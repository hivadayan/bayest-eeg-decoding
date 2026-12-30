"""Behavior-only analysis and frozen within-participant validation folds."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


KEY = ["recording_id", "source_row"]
CELLS = ["left_left", "left_right", "right_left", "right_right"]
MIN_PARTICIPANT_CELL = 20
MIN_TRAIN_CELL = 10
MIN_TEST_CELL = 5
FOLD_SEEDS = range(16)
BOOTSTRAP_SEED = 2606


def load_trials():
    selection = pd.read_csv("results/verification/trial_selection.csv", low_memory=False)
    trials = selection.loc[selection.primary_eligible].copy()
    qc = pd.read_csv("results/preprocessing/trial_qc.csv")
    if qc.duplicated(KEY + ["lock"]).any() or len(qc) != 2 * len(trials):
        raise ValueError("Invalid trial QC table")
    membership = qc.assign(accepted=qc.status.eq("accepted")).pivot(
        index=KEY, columns="lock", values="accepted"
    ).reset_index().rename(columns={"stimulus": "stimulus_retained", "response": "response_retained"})
    trials = trials.merge(membership, on=KEY, validate="one_to_one")
    if len(trials) != int(selection.primary_eligible.sum()):
        raise ValueError("Incomplete preprocessing membership")
    trials["both"] = trials.stimulus_retained & trials.response_retained
    trials["difficulty"] = trials.diffOri.abs().astype(int)
    trials["reference_axis"] = (trials.critDir % 180).astype(int)
    trials["reference_direction"] = (trials.critDir % 360).astype(int)
    trials["joint"] = trials.stimulus_label + "_" + trials.choice_label
    trials["rt_bin"] = pd.cut(trials.RT, bins=[0, .4, .6, .8, 1, 2],
                              labels=["0–0.4", "0.4–0.6", "0.6–0.8", "0.8–1.0", "1.0–2.0"],
                              include_lowest=True)
    return trials


def descriptive_table(trials, group):
    rows = []
    for (cohort, subset) in (("synchronized", trials), ("stimulus", trials.loc[trials.stimulus_retained]),
                             ("response", trials.loc[trials.response_retained]), ("both", trials.loc[trials.both])):
        stats = subset.groupby(group, observed=True).agg(
            trials=("error", "size"), errors=("error", "sum"),
            error_rate=("error", "mean"), mean_rt_s=("RT", "mean"),
            median_rt_s=("RT", "median"), right_fraction=("choice_label", lambda x: x.eq("right").mean()),
        ).reset_index()
        stats["accuracy"] = 1 - stats.error_rate
        stats.insert(0, "cohort", cohort)
        rows.append(stats)
    return pd.concat(rows, ignore_index=True)


def participant_contrasts(trials):
    """Subject-weighted behavioral estimates and descriptive bootstrap CIs."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    records = []
    for cohort, subset in (("synchronized", trials), ("both", trials.loc[trials.both])):
        difficulty = subset.groupby(["recording_id", "difficulty"]).error.mean().unstack()
        rt = subset.groupby(["recording_id", "error"]).RT.median().unstack()
        for label, series in (
            ("accuracy_30_minus_15", difficulty[15] - difficulty[30]),
            ("median_rt_error_minus_correct_s", rt[1] - rt[0]),
        ):
            vals = series.dropna().to_numpy()
            bootstrap = rng.choice(vals, (10_000, len(vals)), replace=True).mean(axis=1)
            records.append({
                "cohort": cohort, "contrast": label, "participants": len(vals),
                "mean_paired_difference": vals.mean(), "ci_low": np.quantile(bootstrap, .025),
                "ci_high": np.quantile(bootstrap, .975),
            })
    retention = trials.groupby(["recording_id", "error"]).both.mean().unstack()
    vals = (retention[1] - retention[0]).dropna().to_numpy()
    bootstrap = rng.choice(vals, (10_000, len(vals)), replace=True).mean(axis=1)
    records.append({
        "cohort": "synchronized", "contrast": "joint_retention_error_minus_correct",
        "participants": len(vals), "mean_paired_difference": vals.mean(),
        "ci_low": np.quantile(bootstrap, .025), "ci_high": np.quantile(bootstrap, .975),
    })
    return pd.DataFrame(records)


def choose_folds(rows):
    """Maximize feasible block-grouped folds using behavioral labels only."""
    labels = pd.Categorical(rows.joint, categories=CELLS).codes
    blocks = rows.blockNo.to_numpy()
    reference = rows.reference_direction.to_numpy()
    difficulty = rows.difficulty.to_numpy()
    counts = np.bincount(labels, minlength=4)
    if counts.min() < MIN_PARTICIPANT_CELL:
        return None, "fewer_than_20_in_a_joint_cell"
    for k in (5, 4, 3, 2):
        best = None
        for seed in FOLD_SEEDS:
            splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
            splits = list(splitter.split(np.zeros(len(labels)), labels, blocks))
            train = np.array([np.bincount(labels[a], minlength=4) for a, _ in splits])
            test = np.array([np.bincount(labels[b], minlength=4) for _, b in splits])
            if train.min() < MIN_TRAIN_CELL or test.min() < MIN_TEST_CELL:
                continue
            # Every model sees all reference directions and both difficulty levels.
            if any(set(reference[a]) != set(reference) or set(difficulty[a]) != set(difficulty)
                   or set(difficulty[b]) != set(difficulty) for a, b in splits):
                continue
            score = (int(test.min()), -float(np.std(test.sum(axis=1))), -seed)
            if best is None or score > best["score"]:
                best = {"score": score, "k": k, "seed": seed, "splits": splits,
                        "train_counts": train, "test_counts": test}
        if best:
            return best, "included"
    return None, "no_valid_grouped_fold_assignment"


def matched_pairs(rows, group_columns, target):
    """Count eligible same-stratum cross-label pairs and idealized null variance."""
    groups = rows.groupby(group_columns, observed=True, dropna=False) if group_columns else [(None, rows)]
    pairs = trials = 0
    variance_numerator = 0.0
    for _, values in groups:
        counts = values[target].value_counts()
        left, right = int(counts.get("left", 0)), int(counts.get("right", 0))
        if left and right:
            product = left * right
            pairs += product
            trials += left + right
            variance_numerator += product * (left + right + 1) / 12
    return pairs, trials, variance_numerator


def assess_matched_support(assigned):
    """Quantify common-support pairs, including incorrect-only comparisons."""
    supports = []
    for recording, rows in assigned.groupby("recording_id"):
        for mode, strata in (
            ("unmatched", []),
            ("axis_difficulty", ["reference_axis", "difficulty"]),
            ("direction_difficulty", ["reference_direction", "difficulty"]),
            ("direction_difficulty_rt", ["reference_direction", "difficulty", "rt_group"]),
        ):
            for target, other in (("stimulus_label", "choice_label"), ("choice_label", "stimulus_label")):
                total_pairs = 0
                used = 0
                by_condition = []
                for condition in ("left", "right"):
                    subset = rows.loc[rows[other].eq(condition)]
                    pairs, count, _ = matched_pairs(subset, ["fold", *strata], target)
                    by_condition.append(pairs)
                    total_pairs += pairs
                    used += count
                supports.append({
                    "recording_id": recording, "mode": mode, "target": target,
                    "subset": "all_conditional", "pairs": total_pairs, "contributing_trials": used,
                    "available_trials": len(rows), "condition_left_pairs": by_condition[0],
                    "condition_right_pairs": by_condition[1],
                    "approx_null_auc_halfwidth95": np.nan,
                })
            incorrect = rows.loc[rows.error.eq(1)]
            pairs, used, variance = matched_pairs(incorrect, ["fold", *strata], "stimulus_label")
            halfwidth = 1.96 * np.sqrt(variance) / pairs if pairs else np.nan
            supports.append({
                "recording_id": recording, "mode": mode, "target": "both",
                "subset": "incorrect", "pairs": pairs, "contributing_trials": used,
                "available_trials": len(incorrect), "condition_left_pairs": np.nan,
                "condition_right_pairs": np.nan, "approx_null_auc_halfwidth95": halfwidth,
            })
    return pd.DataFrame(supports)


def make_figures(trials, feasibility, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    for label, subset, color in (("Synchronized", trials, "#2467a0"),
                                  ("Both alignments", trials.loc[trials.both], "#278375")):
        acc = subset.groupby(["recording_id", "difficulty"]).error.mean().unstack()
        axes[0].plot([15, 30], 100 * (1 - acc).mean(), "o-", color=color, label=label)
        sem = 100 * (1 - acc).sem()
        axes[0].errorbar([15, 30], 100 * (1 - acc).mean(), yerr=1.96 * sem, color=color, capsize=3)
        choice = subset.assign(right=subset.choice_label.eq("right")).groupby(
            ["recording_id", "diffOri"]).right.mean().unstack().sort_index(axis=1)
        axes[1].errorbar(choice.columns, 100 * choice.mean(), yerr=1.96 * 100 * choice.sem(),
                         color=color, marker="o", capsize=3, label=label)
    axes[0].set(xlabel="Absolute motion deviation (°)", ylabel="Accuracy (%)",
                xticks=[15, 30], title="Difficulty and accuracy")
    axes[1].set(xlabel="Signed motion deviation (°)", ylabel="Right choices (%)",
                xticks=[-30, -15, 15, 30], title="Psychometric response")
    axes[1].axhline(50, color="#888888", linewidth=1, linestyle="--")
    for ax in axes:
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=.2)
        ax.legend(frameon=False, loc="best")
    fig.suptitle("Participant-averaged behavioral performance", fontsize=14)
    fig.savefig(output / "behavioral_performance.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    for ax, (label, subset) in zip(axes, (("Synchronized", trials), ("Both alignments", trials.loc[trials.both]))):
        rt = subset.groupby(["recording_id", "error"]).RT.median().unstack()
        for _, row in rt.iterrows():
            ax.plot([0, 1], 1000 * row, color="#75879a", alpha=.30, linewidth=1)
        ax.plot([0, 1], 1000 * rt.mean(), color="#174a7a", marker="o", linewidth=2.5)
        ax.set(xticks=[0, 1], xticklabels=["Correct", "Incorrect"], ylabel="Median reaction time (ms)",
               title=label)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Participant reaction times by correctness", fontsize=14)
    fig.savefig(output / "reaction_times.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 5), constrained_layout=True)
    x = np.arange(len(feasibility))
    for index, (cell, label, color) in enumerate((
        ("left_right", "Objective left / choice right", "#2369a1"),
        ("right_left", "Objective right / choice left", "#cf7730"),
    )):
        ax.bar(x + (index - .5) * .38, feasibility[cell], .35, color=color, label=label)
    ax.axhline(MIN_PARTICIPANT_CELL, color="#555555", linestyle="--", linewidth=1, label="20-trial minimum")
    ax.set_xticks(x, feasibility.recording_id, rotation=45, ha="right")
    ax.set(ylabel="Incorrect trials", title="Incorrect trials in the common alignment sample")
    ax.set_yscale("log")
    ax.set_ylim(8, max(feasibility.left_right.max(), feasibility.right_left.max()) * 1.3)
    ax.legend(frameon=False, ncol=3, fontsize=9)
    ax.grid(axis="y", alpha=.2)
    fig.savefig(output / "incorrect_trial_balance.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/behavior"))
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    trials = load_trials()
    common = trials.loc[trials.both].copy()

    for name, group in (
        ("participant_behavior", ["recording_id"]),
        ("difficulty_behavior", ["difficulty"]),
        ("reference_behavior", ["reference_direction"]),
        ("reference_axis_behavior", ["reference_axis"]),
        ("response_behavior", ["diffOri"]),
        ("correctness_behavior", ["error"]),
        ("rt_retention", ["rt_bin", "error"]),
    ):
        descriptive_table(trials, group).to_csv(output / f"{name}.csv", index=False)
    participant_contrasts(trials).to_csv(output / "participant_contrasts.csv", index=False)

    feasibility = []
    fold_tables = []
    fold_summary = []
    columns = KEY + ["eeg_segment_id", "blockNo", "trialNo", "runningTrialNo", "stimulus_label",
                     "choice_label", "error", "RT", "diffOri", "difficulty",
                     "tarDir", "critDir", "reference_axis", "reference_direction", "joint"]
    for recording, rows in common.groupby("recording_id"):
        rows = rows.sort_values("source_row").reset_index(drop=True)
        counts = rows.joint.value_counts().reindex(CELLS, fill_value=0)
        best, reason = choose_folds(rows)
        info = {"recording_id": recording, "trials": len(rows), "errors": int(rows.error.sum()),
                **{cell: int(counts[cell]) for cell in CELLS}, "min_cell": int(counts.min()),
                "primary_included": best is not None, "reason": reason}
        if best:
            assigned = rows[columns].copy()
            assigned["fold"] = -1
            assigned["rt_group"] = ""
            for fold, (train, test) in enumerate(best["splits"]):
                threshold = rows.iloc[train].RT.median()
                assigned.loc[test, "fold"] = fold
                assigned.loc[test, "rt_group"] = np.where(rows.iloc[test].RT.le(threshold), "short", "long")
                fold_summary.append({
                    "recording_id": recording, "fold": fold, "n_folds": best["k"],
                    "seed": best["seed"], "train_trials": len(train), "test_trials": len(test),
                    "rt_training_median_s": threshold,
                    "test_blocks": "|".join(map(str, sorted(rows.iloc[test].blockNo.unique()))),
                    **{f"train_{cell}": int(best["train_counts"][fold, i]) for i, cell in enumerate(CELLS)},
                    **{f"test_{cell}": int(best["test_counts"][fold, i]) for i, cell in enumerate(CELLS)},
                })
            if assigned.fold.lt(0).any() or assigned.duplicated(KEY).any() or assigned.groupby("blockNo").fold.nunique().gt(1).any():
                raise ValueError(f"{recording}: invalid fold assignment")
            fold_tables.append(assigned)
            info.update(n_folds=best["k"], seed=best["seed"],
                        min_train_cell=int(best["train_counts"].min()),
                        min_test_cell=int(best["test_counts"].min()))
        else:
            info.update(n_folds=0, seed=None, min_train_cell=None, min_test_cell=None)
        feasibility.append(info)
        print(f"{recording}: {reason}, folds={info['n_folds']}", flush=True)

    feasibility = pd.DataFrame(feasibility)
    assigned = pd.concat(fold_tables, ignore_index=True)
    feasibility.to_csv(output / "participant_feasibility.csv", index=False)
    # Preserve the checksummed manifest's line endings on every platform.
    assigned.to_csv(output / "fold_assignments.csv", index=False, lineterminator="\r\n")
    pd.DataFrame(fold_summary).to_csv(output / "fold_summary.csv", index=False)
    common[columns].to_csv(output / "common_trials.csv", index=False)
    supports = assess_matched_support(assigned)
    supports.to_csv(output / "matched_pair_support.csv", index=False)
    details = {
        "synchronized_trials": len(trials), "synchronized_errors": int(trials.error.sum()),
        "common_trials": len(common), "common_errors": int(common.error.sum()),
        "primary_participants": int(feasibility.primary_included.sum()),
        "primary_trials": len(assigned), "primary_errors": int(assigned.error.sum()),
        "fold_counts": feasibility.loc[feasibility.primary_included, "n_folds"].value_counts().sort_index().to_dict(),
        "excluded_participants": feasibility.loc[~feasibility.primary_included, "recording_id"].tolist(),
        "fold_manifest_sha256": hashlib.sha256((output / "fold_assignments.csv").read_bytes()).hexdigest(),
    }
    (output / "behavior_summary.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    make_figures(trials, feasibility, output)
    print(json.dumps(details, indent=2), flush=True)


if __name__ == "__main__":
    main()
