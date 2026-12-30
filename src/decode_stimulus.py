"""Fit and validate the frozen time-resolved stimulus decoder."""

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


ALIGNMENTS = {"stimulus": np.arange(-64, 89) / 256, "response": np.arange(-76, -12) / 256}
KEY = ["recording_id", "source_row"]
DIAGNOSTIC_STRATA = ["blockNo", "choice_label", "reference_direction", "difficulty"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pair_credits(left, right):
    """Return Mann–Whitney credits, including half credit for each tie."""
    ranks = rankdata(np.concatenate([left, right], axis=0), axis=0, method="average")
    return ranks[len(left):].sum(axis=0) - len(right) * (len(right) + 1) / 2


def matched_auc(rows, labels, scores, strata):
    credits = np.zeros((2, scores.shape[1]))
    pairs = np.zeros(2, dtype=np.int64)
    contributors = 0
    require(len(rows) == len(labels) == len(scores) and np.isfinite(scores).all(),
            "Invalid inputs to matched AUC")
    group_columns = ["fold", "choice_label", *strata]
    for key, positions in rows.groupby(group_columns, sort=False).indices.items():
        left = positions[labels[positions] == 0]
        right = positions[labels[positions] == 1]
        if not len(left) or not len(right):
            continue
        choice = int(key[1] == "right")
        credits[choice] += pair_credits(scores[left], scores[right])
        pairs[choice] += len(left) * len(right)
        contributors += len(left) + len(right)
    require(np.all(pairs > 0), "A conditioning label has no comparable pairs")
    conditional = credits / pairs[:, None]
    return conditional.mean(axis=0), conditional, pairs, contributors


def check_scoring():
    left = np.array([[0, 0, 0], [1, 0, 0]])
    right = np.array([[1, 1, 0], [2, 1, 0]])
    np.testing.assert_array_equal(pair_credits(left, right), [3.5, 4, 2])
    # Fold ranges deliberately differ to catch accidental cross-fold comparisons.
    rows = pd.DataFrame({
        "fold": [0, 0, 1, 1, 0, 0, 1],
        "choice_label": ["left"] * 4 + ["right"] * 3,
        "difficulty": [15, 15, 15, 15, 15, 15, 30],
    })
    labels = np.array([0, 1, 0, 1, 0, 1, 0])
    scores = np.array([[0], [1], [100], [101], [5], [5], [200]])
    auc, conditional, pairs, contributors = matched_auc(rows, labels, scores, ["difficulty"])
    np.testing.assert_array_equal(pairs, [2, 1])
    np.testing.assert_array_equal(conditional[:, 0], [1, .5])
    np.testing.assert_array_equal(auc, [.75])
    require(contributors == 6, "Single-class stratum should contribute no pairs")


def load_manifest(config):
    path = Path(config["fold_manifest"])
    require(hashlib.sha256(path.read_bytes()).hexdigest() == config["fold_manifest_sha256"],
            "Frozen trial manifest checksum differs")
    rows = pd.read_csv(path)
    require(len(rows) == config["primary_trials"] and rows.recording_id.nunique() == config["primary_participants"]
            and rows.error.sum() == config["primary_errors"] and not rows.duplicated(KEY).any(),
            "Trial manifest counts or keys differ")
    require(not rows.isna().any().any(), "Frozen trial manifest contains missing data")
    require(rows.stimulus_label.isin(["left", "right"]).all()
            and rows.choice_label.isin(["left", "right"]).all()
            and rows.error.eq(rows.stimulus_label.ne(rows.choice_label)).all()
            and rows.stimulus_label.eq(np.where(rows.diffOri.gt(0), "right", "left")).all(),
            "Frozen labels disagree with behavior")
    require(not rows.groupby(["recording_id", "blockNo"]).fold.nunique().gt(1).any(),
            "A behavioral block crosses folds")
    require(len(rows[["recording_id", "fold"]].drop_duplicates()) == 154, "Expected 154 frozen folds")
    return rows


def load_epochs(path, recording, alignment, rows, expected_channels):
    with np.load(path, allow_pickle=False) as archive:
        ids = pd.Index(archive["source_row"])
        require(ids.is_unique, f"{path}: duplicate epoch keys")
        positions = ids.get_indexer(rows.source_row)
        require(np.all(positions >= 0), f"{path}: missing frozen trial")
        require(archive["recording_id"].item() == recording and archive["sampling_hz"].item() == 256
                and archive["units"].item() == "uV", f"{path}: epoch header mismatch")
        times = archive["times_s"]
        np.testing.assert_array_equal(times, ALIGNMENTS[alignment])
        channels = archive["channels"]
        require(len(channels) == len(set(channels)) == 64, f"{path}: invalid channels")
        if expected_channels is not None:
            np.testing.assert_array_equal(channels, expected_channels)
        for field in ("eeg_segment_id", "blockNo", "trialNo", "runningTrialNo",
                      "stimulus_label", "choice_label", "error", "diffOri", "tarDir", "critDir"):
            np.testing.assert_array_equal(archive[field][positions], rows[field].to_numpy(),
                                          err_msg=f"{path}: {field}")
        np.testing.assert_allclose(archive["RT"][positions], rows.RT.to_numpy(), rtol=0, atol=1e-9)
        anchor = "onset_sample" if alignment == "stimulus" else "estimated_response_sample"
        np.testing.assert_array_equal(archive["anchor_sample"], archive[anchor])
        data = archive["data"]
        require(data.shape == (len(ids), 64, len(times)) and data.dtype == np.float32,
                f"{path}: unexpected epoch shape or type")
        selected = data[positions]
        require(np.isfinite(selected).all(), f"{path}: nonfinite epoch")
    return selected, channels


def joint_weights(target, other):
    cells = 2 * target + other
    counts = np.bincount(cells, minlength=4)
    require(np.all(counts > 0), "Training fold has an empty joint cell")
    weights = len(cells) / (4 * counts[cells])
    np.testing.assert_allclose(np.bincount(cells, weights=weights, minlength=4), len(cells) / 4)
    return weights


def fit_scores(train, test, labels, weights, settings):
    options = {k: settings[k] for k in ("alpha", "l1_ratio", "solver", "fit_intercept", "tol", "class_weight")}
    for attempt, limit in enumerate((settings["max_iter"], settings["retry_max_iter"])):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model = LogisticRegression(**options, max_iter=limit).fit(train, labels, sample_weight=weights)
        for warning in caught:
            if not issubclass(warning.category, ConvergenceWarning):
                warnings.warn(warning.message, warning.category)
        if not any(issubclass(w.category, ConvergenceWarning) for w in caught):
            scores = model.decision_function(test)
            require(np.isfinite(scores).all() and model.classes_.tolist() == [0, 1],
                    "Invalid right-oriented decision scores")
            return scores, model, attempt
    raise RuntimeError("LBFGS failed to converge after the frozen retry")


def shuffled_labels(rows, labels, repetitions, seed, recording):
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(recording[1:])]))
    groups = list(rows.groupby(DIAGNOSTIC_STRATA, sort=False).indices.values())
    shuffled = np.tile(labels, (repetitions, 1))
    for replicate in shuffled:
        for indices in groups:
            replicate[indices] = rng.permutation(labels[indices])
            require(replicate[indices].sum() == labels[indices].sum(), "Shuffle changed stratum counts")
    return shuffled


def scoring_modes(config):
    return dict(zip(
        ["axis_difficulty", "direction_difficulty", "direction_difficulty_rt", "unmatched"],
        [config["primary_strata"], *config["sensitivity_strata"]],
    ))


def score_table(recording, alignment, rows, labels, scores, times, config):
    tables = []
    for mode, strata in scoring_modes(config).items():
        auc, cond, pairs, contributing = matched_auc(rows, labels, scores, strata)
        tables.append(pd.DataFrame({
            "recording_id": recording, "alignment": alignment, "mode": mode,
            "time_s": times, "auc": auc, "choice_left_auc": cond[0], "choice_right_auc": cond[1],
            "choice_left_pairs": pairs[0], "choice_right_pairs": pairs[1],
            "contributing_trials": contributing,
        }))
    return pd.concat(tables, ignore_index=True)


def decode_alignment(recording, alignment, rows, data, channels, shuffled, config, output):
    labels = rows.stimulus_label.eq("right").to_numpy(dtype=np.int64)
    other = rows.choice_label.eq("right").to_numpy(dtype=np.int64)
    times = ALIGNMENTS[alignment]
    anchors = config["diagnostic_anchor_times_seconds"][alignment]
    anchor_indices = [int(np.abs(times - value).argmin()) for value in anchors]
    anchor_lookup = {sample: index for index, sample in enumerate(anchor_indices)}
    raw = np.full((len(rows), len(times)), np.nan)
    standardized = np.full_like(raw, np.nan)
    diagnostic = np.full((len(shuffled), len(rows), len(anchors)), np.nan)
    visits = np.zeros(len(rows), dtype=int)
    audit = []
    for fold in sorted(rows.fold.unique()):
        test = np.flatnonzero(rows.fold.to_numpy() == fold)
        train = np.flatnonzero(rows.fold.to_numpy() != fold)
        visits[test] += 1
        require(set(rows.blockNo.iloc[train]).isdisjoint(rows.blockNo.iloc[test]), "Block leakage")
        require(np.bincount(2 * labels[train] + other[train], minlength=4).min() >= 10
                and np.bincount(2 * labels[test] + other[test], minlength=4).min() >= 5,
                "Frozen fold has too few joint cell trials")
        require(set(rows.reference_direction.iloc[train]) == set(rows.reference_direction)
                and set(rows.difficulty.iloc[train]) == set(rows.difficulty.iloc[test]) == {15, 30},
                "Frozen fold lacks reference or difficulty coverage")
        weights = joint_weights(labels[train], other[train])
        perm_weights = [joint_weights(y[train], other[train]) for y in shuffled]
        for t, time_s in enumerate(times):
            train_x = np.ascontiguousarray(data[train, :, t], dtype=np.float64)
            test_x = np.ascontiguousarray(data[test, :, t], dtype=np.float64)
            scaler = StandardScaler(copy=False)
            train_x = scaler.fit_transform(train_x)
            test_x = scaler.transform(test_x)
            try:
                scores, fitted, retry = fit_scores(train_x, test_x, labels[train], weights, config["model"])
                raw[test, t] = scores
                train_scores = fitted.decision_function(train_x)
                spread = train_scores.std(ddof=0)
                degenerate = not np.isfinite(spread) or spread <= np.finfo(float).eps
                if not degenerate:
                    standardized[test, t] = (scores - train_scores.mean()) / spread
                audit.append((recording, alignment, fold, t, time_s, -1, retry, degenerate))
                if t in anchor_lookup:
                    for rep, y in enumerate(shuffled):
                        scores, _, retry = fit_scores(train_x, test_x, y[train], perm_weights[rep], config["model"])
                        diagnostic[rep, test, anchor_lookup[t]] = scores
                        audit.append((recording, alignment, fold, t, time_s, rep, retry, False))
            except RuntimeError as err:
                raise RuntimeError(f"{recording} {alignment} fold {fold} at {time_s:g} s: {err}") from err
    require(np.all(visits == 1) and np.isfinite(raw).all() and np.isfinite(diagnostic).all(),
            f"{recording}: incomplete score coverage")
    curves = score_table(recording, alignment, rows, labels, raw, times, config)
    shuffle_rows = []
    for rep, y in enumerate(shuffled):
        auc, _, pairs, contributors = matched_auc(rows, y, diagnostic[rep], config["primary_strata"])
        for anchor, index, value in zip(anchors, anchor_indices, auc):
            shuffle_rows.append((recording, alignment, rep, anchor, times[index], value,
                                 pairs[0], pairs[1], contributors))
    np.savez(
        output / f"{alignment}_scores.npz",
        recording_id=recording, alignment=alignment, source_row=rows.source_row.to_numpy(),
        fold=rows.fold.to_numpy(), times_s=times, raw_scores=raw,
        standardized_scores=standardized, stimulus_label=labels, choice_label=other,
    )
    return curves, shuffle_rows, audit


SHUFFLE_FIELDS = ["recording_id", "alignment", "repetition", "anchor_requested_s",
                  "time_s", "auc", "choice_left_pairs", "choice_right_pairs", "contributing_trials"]
AUDIT_FIELDS = ["recording_id", "alignment", "fold", "time_index", "time_s",
                "shuffle_repetition", "retried", "degenerate_training_score"]


def input_signature(config_bytes, paths):
    digest = hashlib.sha256(Path(__file__).read_bytes() + config_bytes)
    for path in paths:
        digest.update(path.name.encode("utf-8") + b"\0")
        with path.open("rb") as source:
            digest.update(hashlib.file_digest(source, "sha256").digest())
    return digest.hexdigest()


def process_recording(recording, rows, config, config_bytes, output, resume):
    output.mkdir(parents=True, exist_ok=True)
    files = [Path(config["epoch_directory"]) / f"{recording}_{alignment}.npz" for alignment in ALIGNMENTS]
    signature = input_signature(config_bytes, files)
    marker = output / "complete.json"
    expected = ["stimulus_scores.npz", "response_scores.npz", "auc.csv", "shuffle.csv", "fit_audit.csv"]
    if resume and marker.exists() and json.loads(marker.read_text(encoding="utf-8"))["signature"] == signature:
        if all((output / name).is_file() for name in expected):
            print(f"{recording} resumed", flush=True)
            return
    if marker.exists():
        marker.unlink()
    inf = config["inference"]
    labels = rows.stimulus_label.eq("right").to_numpy(dtype=np.int64)
    shuffled = shuffled_labels(rows, labels, inf["shuffle_repetitions"], inf["shuffle_seed"], recording)
    curves, shuffles, fits = [], [], []
    channels = None
    for alignment, path in zip(ALIGNMENTS, files):
        data, channels = load_epochs(path, recording, alignment, rows, channels)
        curve, diagnostic, audit = decode_alignment(recording, alignment, rows, data, channels, shuffled, config, output)
        curves.append(curve)
        shuffles.extend(diagnostic)
        fits.extend(audit)
        del data
    pd.concat(curves, ignore_index=True).to_csv(output / "auc.csv", index=False)
    pd.DataFrame(shuffles, columns=SHUFFLE_FIELDS).to_csv(output / "shuffle.csv", index=False)
    pd.DataFrame(fits, columns=AUDIT_FIELDS).to_csv(output / "fit_audit.csv", index=False)
    marker.write_text(json.dumps({"signature": signature}), encoding="utf-8")
    print(f"{recording} complete, {len(rows)} trials and {len(fits)} fits", flush=True)


def check_recording_output(recording, rows, config, output, config_bytes, support):
    files = [Path(config["epoch_directory"]) / f"{recording}_{alignment}.npz" for alignment in ALIGNMENTS]
    marker = json.loads((output / "complete.json").read_text(encoding="utf-8"))
    require(marker["signature"] == input_signature(config_bytes, files), f"{recording}: stale output")
    curves = pd.read_csv(output / "auc.csv")
    shuffles = pd.read_csv(output / "shuffle.csv")
    audit = pd.read_csv(output / "fit_audit.csv")
    labels = rows.stimulus_label.eq("right").to_numpy(dtype=np.int64)
    other = rows.choice_label.eq("right").to_numpy(dtype=np.int64)
    repetitions = config["inference"]["shuffle_repetitions"]
    require(not audit.duplicated(["alignment", "fold", "time_index", "shuffle_repetition"]).any(),
            f"{recording}: duplicate fit")
    require(not shuffles.duplicated(["alignment", "repetition", "anchor_requested_s"]).any(),
            f"{recording}: duplicate shuffle")
    for alignment, times in ALIGNMENTS.items():
        with np.load(output / f"{alignment}_scores.npz", allow_pickle=False) as archive:
            for key, expected in (("source_row", rows.source_row), ("fold", rows.fold), ("times_s", times),
                                  ("stimulus_label", labels), ("choice_label", other)):
                np.testing.assert_array_equal(archive[key], np.asarray(expected))
            require(archive["recording_id"].item() == recording and archive["alignment"].item() == alignment,
                    f"{recording}: score archive header mismatch")
            raw, standardized = archive["raw_scores"], archive["standardized_scores"]
            require(raw.shape == standardized.shape == (len(rows), len(times))
                    and np.isfinite(raw).all() and not np.isinf(standardized).any(), "Invalid saved scores")
            rescored = score_table(recording, alignment, rows, labels, raw, times, config)
            local = curves.loc[curves.alignment.eq(alignment)].reset_index(drop=True)
            pd.testing.assert_frame_equal(rescored, local, check_exact=False, atol=1e-12, rtol=0)
            for mode, values in local.groupby("mode"):
                expected = support.loc[(recording, mode)]
                require(values.choice_left_pairs.eq(expected.condition_left_pairs).all()
                        and values.choice_right_pairs.eq(expected.condition_right_pairs).all()
                        and values.contributing_trials.eq(expected.contributing_trials).all(),
                        f"{recording}: AUC support differs from Step 6")
            fits = audit.loc[audit.alignment.eq(alignment)]
            anchors = config["diagnostic_anchor_times_seconds"][alignment]
            anchor_indices = {int(np.abs(times - value).argmin()) for value in anchors}
            real = fits.loc[fits.shuffle_repetition.eq(-1)]
            diagnostic = fits.loc[fits.shuffle_repetition.ge(0)]
            require(set(zip(real.fold, real.time_index)) ==
                    {(fold, t) for fold in rows.fold.unique() for t in range(len(times))},
                    f"{recording}: missing real fits")
            require(set(zip(diagnostic.fold, diagnostic.time_index, diagnostic.shuffle_repetition)) ==
                    {(fold, t, rep) for fold in rows.fold.unique() for t in anchor_indices
                     for rep in range(repetitions)}, f"{recording}: missing diagnostic fits")
            flagged = real.loc[real.degenerate_training_score]
            expected_nan = np.zeros_like(standardized, dtype=bool)
            for fit in flagged.itertuples():
                expected_nan[rows.fold.to_numpy() == fit.fold, fit.time_index] = True
            np.testing.assert_array_equal(np.isnan(standardized), expected_nan)
            local_shuffles = shuffles.loc[shuffles.alignment.eq(alignment)]
            require(set(zip(local_shuffles.repetition, local_shuffles.anchor_requested_s)) ==
                    {(rep, anchor) for rep in range(repetitions) for anchor in anchors}
                    and local_shuffles.auc.between(0, 1).all(),
                    f"{recording}: missing or invalid diagnostic AUC")
            np.testing.assert_allclose(local_shuffles.time_s, times[
                [int(np.abs(times - anchor).argmin()) for anchor in local_shuffles.anchor_requested_s]
            ], atol=1e-12, rtol=0)
    return curves, shuffles, audit


def cohort_outputs(output, curves, shuffles, audit, config, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curves.to_csv(output / "participant_auc.csv", index=False)
    shuffles.to_csv(output / "shuffle_auc.csv", index=False)
    audit.to_csv(output / "fit_audit.csv", index=False)
    rng = np.random.default_rng(config["inference"]["participant_bootstrap_seed"])
    cohort, windows = [], []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, constrained_layout=True)
    for ax, (alignment, times) in zip(axes, ALIGNMENTS.items()):
        local = curves.loc[curves.alignment.eq(alignment) & curves["mode"].eq("axis_difficulty")]
        matrix = local.pivot(index="recording_id", columns="time_s", values="auc").to_numpy()
        samples = rng.integers(len(matrix), size=(config["inference"]["participant_bootstrap_repetitions"], len(matrix)))
        # Multinomial counts give the mean without expanding the EEG time dimension.
        counts = np.zeros((len(samples), len(matrix)), dtype=int)
        np.add.at(counts, (np.arange(len(samples))[:, None], samples), 1)
        boot = (counts @ matrix) / len(matrix)
        lo, hi = np.quantile(boot, [.025, .975], axis=0)
        mean = matrix.mean(axis=0)
        cohort.append(pd.DataFrame({"alignment": alignment, "time_s": times, "mean_auc": mean,
                                    "pointwise_ci_low": lo, "pointwise_ci_high": hi}))
        ax.axhline(.5, color="#666666", linewidth=1, linestyle="--", label="Chance")
        if alignment == "stimulus":
            ax.axvline(0, color="#888888", linewidth=1)
        window_name = "early" if alignment == "stimulus" else "late"
        window = config["windows_seconds"][window_name]
        ax.axvspan(1000 * window["min"], 1000 * window["max"], color="#dbe9f5", alpha=.55, label="Frozen window")
        ax.fill_between(times * 1000, lo, hi, color="#2467a0", alpha=.2, linewidth=0)
        ax.plot(times * 1000, mean, color="#2467a0", linewidth=1.6, label="Participant mean")
        ax.set(xlabel="Time relative to event (ms)", title=f"{alignment.capitalize()}-locked")
        ax.legend(frameon=False, loc="best", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        mask = (times >= window["min"]) & (times <= window["max"])
        for mode, part in curves.loc[curves.alignment.eq(alignment)].groupby("mode"):
            scores = part.pivot(index="recording_id", columns="time_s", values="auc").to_numpy()
            participant_means = scores[:, mask].mean(axis=1)
            interval = np.quantile(counts @ participant_means / len(scores), [.025, .975])
            windows.append({"window": window_name, "alignment": alignment, "mode": mode,
                            "mean_auc": participant_means.mean(), "ci_low": interval[0], "ci_high": interval[1]})
    axes[0].set_ylabel("Matched conditional ROC-AUC")
    fig.suptitle("Objective motion decoding from held-out EEG")
    fig.savefig(output / "stimulus_decoding_curves.png", dpi=180)
    plt.close(fig)
    pd.concat(cohort, ignore_index=True).to_csv(output / "cohort_auc.csv", index=False)
    pd.DataFrame(windows).to_csv(output / "window_summary.csv", index=False)

    replicate_means = shuffles.groupby(["alignment", "anchor_requested_s", "repetition"]).auc.mean().reset_index()
    shuffle_summary = replicate_means.groupby(["alignment", "anchor_requested_s"]).auc.agg(
        mean="mean", sd="std", minimum="min", maximum="max",
        percentile_2_5=lambda x: x.quantile(.025), percentile_97_5=lambda x: x.quantile(.975),
    ).reset_index()
    shuffle_summary.to_csv(output / "shuffle_summary.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    grouped = list(replicate_means.groupby(["alignment", "anchor_requested_s"], sort=False))
    for index, ((alignment, anchor), values) in enumerate(grouped):
        ax.scatter(values.auc, np.full(len(values), index) + np.linspace(-.19, .19, len(values)),
                   s=17, alpha=.7, color="#2467a0")
    ax.axvline(.5, color="#777777", linestyle="--", linewidth=1)
    ax.set_yticks(range(len(grouped)), [f"{align.capitalize()} {anchor * 1000:+.0f} ms" for (align, anchor), _ in grouped])
    ax.set(xlabel="Participant-mean AUC per repetition", title="Restricted label-shuffle diagnostic")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "stimulus_shuffle_diagnostic.png", dpi=180)
    plt.close(fig)

    real = audit.shuffle_repetition.eq(-1)
    report = {
        "participants": int(rows.recording_id.nunique()), "trials": len(rows),
        "errors": int(rows.error.sum()), "real_fits": int(real.sum()),
        "shuffle_fits": int((~real).sum()), "shuffle_auc_rows": len(shuffles),
        "retries_real": int(audit.loc[real, "retried"].sum()),
        "retries_shuffle": int(audit.loc[~real, "retried"].sum()),
        "degenerate_training_score_fits": int(audit.degenerate_training_score.sum()),
    }
    (output / "validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("ANALYSIS_CONFIG.json"))
    parser.add_argument("--output", type=Path, default=Path("results/stimulus_decoding"))
    parser.add_argument("--recording", action="append", help="Run selected participant checkpoints")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()
    require(not (args.aggregate_only and args.recording), "Aggregate mode needs the complete cohort")
    config_bytes = args.config.read_bytes()
    config = json.loads(config_bytes)
    rows = load_manifest(config)
    check_scoring()
    print("Scoring checks passed", flush=True)
    grouped = {r: part.sort_values("source_row").reset_index(drop=True) for r, part in rows.groupby("recording_id")}
    selected = args.recording or list(grouped)
    require(set(selected).issubset(grouped), "Requested recording is outside the frozen cohort")
    if not args.aggregate_only:
        for recording in selected:
            process_recording(recording, grouped[recording], config, config_bytes,
                              args.output / recording, args.resume)
    if not args.recording:
        support = pd.read_csv("results/behavior/matched_pair_support.csv")
        support = support.loc[support.target.eq("stimulus_label") & support.subset.eq("all_conditional")]
        support = support.set_index(["recording_id", "mode"], verify_integrity=True)
        verified = [
            check_recording_output(r, part, config, args.output / r, config_bytes, support)
            for r, part in grouped.items()
        ]
        cohort_outputs(args.output, *(pd.concat(items, ignore_index=True) for items in zip(*verified)), config, rows)


if __name__ == "__main__":
    main()
