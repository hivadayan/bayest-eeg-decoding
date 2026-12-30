"""Fit same-target temporal generalization and calculate the frozen H2 contrast."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler

import decode_choice as choice
import decode_stimulus as decoder


ALIGNMENTS = decoder.ALIGNMENTS
TARGETS = ("stimulus", "choice")
BATCH = 16
# L-BFGS can stop at slightly different margins across numeric builds.
REFIT_SCORE_ATOL = 1e-3
SCORE_ATOL = 1e-8
AUC_ATOL = 1e-12


def scoring_groups(rows, target_labels, conditioner, modes):
    """Precompute sorted pair strata for one held-out fold."""
    groups, counts, contributors = [], [], []
    for strata in modes.values():
        local_groups = []
        local_counts = np.zeros(2, dtype=np.int64)
        used = 0
        for key, positions in rows.groupby([conditioner, *strata], sort=False).indices.items():
            left = positions[target_labels[positions] == 0]
            right = positions[target_labels[positions] == 1]
            if not len(left) or not len(right):
                continue
            label = key[0] if isinstance(key, tuple) else key
            side = int(label == "right")
            local_groups.append((side, np.r_[left, right], len(right)))
            local_counts[side] += len(left) * len(right)
            used += len(left) + len(right)
        groups.append(local_groups)
        counts.append(local_counts)
        contributors.append(used)
    return groups, np.array(counts), np.array(contributors)


def group_credits(scores, groups):
    """Accumulate correctly ordered pairs for each mode and conditioning label."""
    credits = np.zeros((len(groups), 2, *scores.shape[:2]))
    for mode, strata in enumerate(groups):
        for side, indices, n_right in strata:
            ranks = rankdata(np.take(scores, indices, axis=-1), axis=-1, method="average")
            credits[mode, side] += ranks[..., -n_right:].sum(axis=-1) - n_right * (n_right + 1) / 2
    return credits


def project_scores(test_features, coefficients, intercepts):
    """Evaluate every training-time linear rule on a held-out test-time grid."""
    return (coefficients @ test_features + intercepts[:, None])


def fit_fold(data, rows, train, test, settings):
    """Fit the same models as Steps 7–8, expressing each in raw EEG units."""
    times = data.shape[-1]
    weights = np.empty((2, times, data.shape[1]))
    offsets = np.empty((2, times))
    diagonal = np.empty((2, times, len(test)))
    retries = np.zeros(2, dtype=int)
    label_values = [rows[f"{target}_label"].eq("right").to_numpy(dtype=np.int64) for target in TARGETS]
    loss_weights = [decoder.joint_weights(label_values[i][train], label_values[1-i][train]) for i in range(2)]
    for t in range(times):
        train_x = np.ascontiguousarray(data[train, :, t], dtype=np.float64)
        test_x = np.ascontiguousarray(data[test, :, t], dtype=np.float64)
        scaler = StandardScaler(copy=False)
        train_x = scaler.fit_transform(train_x)
        test_x = scaler.transform(test_x)
        for i in range(2):
            scores, model, retry = decoder.fit_scores(
                train_x, test_x, label_values[i][train], loss_weights[i], settings,
            )
            weights[i, t] = model.coef_[0] / scaler.scale_
            offsets[i, t] = model.intercept_[0] - weights[i, t] @ scaler.mean_
            diagonal[i, t] = scores
            retries[i] += retry
    return weights, offsets, diagonal, retries


def run_alignment(recording, alignment, rows, data, config, reference):
    modes = decoder.scoring_modes(config)
    n_times = data.shape[-1]
    credits = np.zeros((2, len(modes), 2, n_times, n_times))
    counts = np.zeros((2, len(modes), 2), dtype=np.int64)
    contributors = np.zeros((2, len(modes)), dtype=np.int64)
    visits = np.zeros(len(rows), dtype=int)
    audit = []
    for fold in sorted(rows.fold.unique()):
        test = np.flatnonzero(rows.fold.to_numpy() == fold)
        train = np.flatnonzero(rows.fold.to_numpy() != fold)
        visits[test] += 1
        decoder.require(set(rows.blockNo.iloc[train]).isdisjoint(rows.blockNo.iloc[test]), "Block leakage")
        weights, offsets, diagonal, retries = fit_fold(data, rows, train, test, config["model"])
        test_rows = rows.iloc[test]
        # Contiguous held-out trials are the rank axis. Time precedes trials.
        features = np.ascontiguousarray(data[test].transpose(1, 2, 0), dtype=np.float64)
        features = features.reshape(data.shape[1], -1)
        for i, target in enumerate(TARGETS):
            target_labels = test_rows[f"{target}_label"].eq("right").to_numpy(dtype=np.int64)
            conditioner = f"{TARGETS[1-i]}_label"
            strata, support, used = scoring_groups(test_rows, target_labels, conditioner, modes)
            counts[i] += support
            contributors[i] += used
            earlier = reference[target][test].T
            np.testing.assert_allclose(diagonal[i], earlier, atol=REFIT_SCORE_ATOL, rtol=0,
                                       err_msg=f"{recording} {alignment} {target} fold {fold}")
            max_affine_error = 0.0
            for start in range(0, n_times, BATCH):
                stop = min(start + BATCH, n_times)
                scores = project_scores(features, weights[i, start:stop], offsets[i, start:stop])
                scores = scores.reshape(stop - start, n_times, len(test))
                local = np.arange(stop - start)
                same = np.arange(start, stop)
                projected_diagonal = scores[local, same]
                max_affine_error = max(max_affine_error, float(np.max(np.abs(projected_diagonal - diagonal[i, same]))))
                np.testing.assert_allclose(projected_diagonal, diagonal[i, same], atol=SCORE_ATOL, rtol=0)
                # The verified archived scores preserve the original same-time pair rankings and ties.
                scores[local, same] = earlier[same]
                credits[i, :, :, start:stop] += group_credits(scores, strata)
            audit.append({
                "recording_id": recording, "alignment": alignment, "target": target,
                "fold": fold, "fit_count": n_times, "retries": retries[i],
                "held_out_trials": len(test), "max_prior_margin_difference": float(np.max(np.abs(diagonal[i] - earlier))),
                "max_affine_margin_difference": max_affine_error,
            })
    decoder.require(np.all(visits == 1) and np.all(counts > 0),
                    f"{recording} {alignment}: missing held-out coverage or pair support")
    conditional = credits / counts[..., None, None]
    matrices = conditional.mean(axis=2)
    decoder.require(np.isfinite(matrices).all() and (matrices >= 0).all() and (matrices <= 1).all(),
                    "Invalid temporal generalization matrix")
    return matrices, conditional, counts, contributors, audit


def signature(args, recording, config, config_bytes):
    epoch_files = choice.epoch_paths(config, recording)
    earlier_files = [path / recording / f"{alignment}_scores.npz"
                     for path in (args.stimulus_output, args.choice_output) for alignment in ALIGNMENTS]
    seed = choice.choice_signature(config_bytes, epoch_files + earlier_files)
    return hashlib.sha256(Path(__file__).read_bytes() + seed.encode()).hexdigest()


def earlier_scores(args, recording, alignment, rows, times):
    reference = {}
    actual = choice.labels(rows)
    for target, output in zip(TARGETS, (args.stimulus_output, args.choice_output)):
        with np.load(output / recording / f"{alignment}_scores.npz", allow_pickle=False) as archive:
            for field, expected in {
                "source_row": rows.source_row.to_numpy(), "fold": rows.fold.to_numpy(),
                "times_s": times, **actual,
            }.items():
                np.testing.assert_array_equal(archive[field], expected)
            reference[target] = archive["raw_scores"]
            decoder.require(reference[target].shape == (len(rows), len(times))
                            and np.isfinite(reference[target]).all(), "Invalid prior score archive")
    return reference


def run_recording(args, recording, rows, config, config_bytes):
    output = args.output / recording
    output.mkdir(parents=True, exist_ok=True)
    expected = [output / f"{alignment}_matrices.npz" for alignment in ALIGNMENTS] + [output / "fit_audit.csv"]
    marker = output / "complete.json"
    fingerprint = signature(args, recording, config, config_bytes)
    if args.resume and marker.is_file() and all(path.is_file() for path in expected):
        if json.loads(marker.read_text(encoding="utf-8"))["signature"] == fingerprint:
            print(f"{recording} resumed", flush=True)
            return
    if marker.is_file():
        marker.unlink()
    audit_parts = []
    channels = None
    for (alignment, times), path in zip(ALIGNMENTS.items(), choice.epoch_paths(config, recording)):
        data, channels = decoder.load_epochs(path, recording, alignment, rows, channels)
        reference = earlier_scores(args, recording, alignment, rows, times)
        matrix, conditional, pairs, contributing, audit = run_alignment(
            recording, alignment, rows, data, config, reference,
        )
        np.savez(
            output / f"{alignment}_matrices.npz", recording_id=recording, alignment=alignment,
            targets=np.array(TARGETS), modes=np.array(list(decoder.scoring_modes(config))),
            train_times_s=times, test_times_s=times, auc=matrix, conditional_auc=conditional,
            pairs=pairs, contributing_trials=contributing,
        )
        audit_parts.extend(audit)
        del data
    pd.DataFrame(audit_parts).to_csv(output / "fit_audit.csv", index=False)
    marker.write_text(json.dumps({"signature": fingerprint}), encoding="utf-8")
    print(f"{recording} complete, {len(rows)} trials", flush=True)


def stability_metrics(stimulus, choice_auc, times, window_spec):
    """Summarize response-locked diagonal and ordered off-diagonal performance."""
    window = window_spec["stability"]
    in_window = (times >= window["min"]) & (times <= window["max"])
    lags = np.abs(times[:, None] - times[None, :])
    selected = (in_window[:, None] & in_window[None, :]
                & (lags >= window_spec["stability_absolute_lag_min"])
                & (lags <= window_spec["stability_absolute_lag_max"]))
    decoder.require(selected.any() and not np.diag(selected).any(), "Empty or invalid lag mask")
    measures = {}
    for name, matrix in zip(TARGETS, (stimulus, choice_auc)):
        diagonal = np.diagonal(matrix, axis1=-2, axis2=-1)
        matched_diag = (diagonal[..., :, None] + diagonal[..., None, :]) / 2
        measures[f"{name}_diagonal_auc"] = diagonal[..., in_window].mean(axis=-1)
        measures[f"{name}_lag_matched_diagonal_auc"] = matched_diag[..., selected].mean(axis=-1)
        measures[f"{name}_off_diagonal_auc"] = matrix[..., selected].mean(axis=-1)
        measures[f"{name}_G"] = (matrix[..., selected] - matched_diag[..., selected]).mean(axis=-1)
    measures["choice_minus_stimulus_G"] = measures["choice_G"] - measures["stimulus_G"]
    return measures, int(in_window.sum()), int(selected.sum())


def check_methods():
    decoder.check_scoring()
    rng = np.random.default_rng(42)
    x = rng.normal(size=(11, 5))
    scaler = StandardScaler().fit(x)
    beta = rng.normal(size=(2, 5))
    test = rng.normal(size=(5, 23))
    coef = beta / scaler.scale_
    np.testing.assert_allclose(project_scores(test, coef, -coef @ scaler.mean_),
                               beta @ scaler.transform(test.T).T, rtol=0, atol=1e-12)
    scores = rng.integers(-2, 3, size=(3, 4, 9)).astype(float)
    groups = [[(0, np.array([0, 1, 2, 3, 4]), 2), (1, np.array([5, 6, 7, 8]), 2)]]
    results = group_credits(scores, groups)
    for side, indices, n_right in groups[0]:
        values = scores[..., indices].transpose(2, 0, 1)
        np.testing.assert_array_equal(results[0, side], decoder.pair_credits(values[:-n_right], values[-n_right:]))
    rows = pd.DataFrame({"choice_label": ["left", "left", "right", "right"], "difficulty": [15] * 4})
    _, pairs_by_side, _ = scoring_groups(rows, np.array([0, 1, 0, 1]), "choice_label",
                                       {"matched": ["difficulty"], "unmatched": []})
    np.testing.assert_array_equal(pairs_by_side, [[1, 1], [1, 1]])
    stimulus = np.full((3, 3), .55)
    choice_auc = np.full((3, 3), .65)
    np.fill_diagonal(stimulus, .7)
    np.fill_diagonal(choice_auc, .7)
    spec = {"stability": {"min": -.25, "max": -.05},
            "stability_absolute_lag_min": .04, "stability_absolute_lag_max": .1}
    out, time_points, pairs = stability_metrics(stimulus, choice_auc, np.array([-.235, -.16, -.085]), spec)
    np.testing.assert_allclose(out["choice_minus_stimulus_G"], .1, rtol=0, atol=1e-12)
    decoder.require(time_points == 3 and pairs == 4, "Stability test included wrong time pairs")


def validate_matrix(path, recording, alignment, modes, diagonal, support):
    times = ALIGNMENTS[alignment]
    with np.load(path, allow_pickle=False) as archive:
        require = decoder.require
        require(archive["recording_id"].item() == recording and archive["alignment"].item() == alignment,
                f"{path}: wrong matrix identity")
        for key, expected in (("targets", TARGETS), ("modes", modes), ("train_times_s", times), ("test_times_s", times)):
            np.testing.assert_array_equal(archive[key], expected)
        matrix = archive["auc"]
        conditional = archive["conditional_auc"]
        counts, contributing = archive["pairs"], archive["contributing_trials"]
    require(matrix.shape == (2, len(modes), len(times), len(times)) and
            conditional.shape == (2, len(modes), 2, len(times), len(times)) and
            np.isfinite(conditional).all() and (conditional >= 0).all() and (conditional <= 1).all(),
            f"{path}: invalid matrix")
    np.testing.assert_allclose(matrix, conditional.mean(axis=2), atol=AUC_ATOL, rtol=0)
    maximum = 0.0
    for i, target in enumerate(TARGETS):
        other = TARGETS[1-i]
        for j, mode in enumerate(modes):
            saved = diagonal[target].loc[(recording, alignment, mode)].sort_values("time_s")
            np.testing.assert_allclose(saved.time_s, times, atol=AUC_ATOL, rtol=0)
            np.testing.assert_allclose(np.diag(matrix[i, j]), saved.auc, atol=AUC_ATOL, rtol=0)
            maximum = max(maximum, float(np.max(np.abs(np.diag(matrix[i, j]) - saved.auc))))
            both = support.loc[(recording, mode, f"{target}_label")]
            np.testing.assert_array_equal(counts[i, j], [both.condition_left_pairs, both.condition_right_pairs])
            require(contributing[i, j] == both.contributing_trials, f"{path}: trial support differs")
            for side, label in enumerate(("left", "right")):
                np.testing.assert_allclose(np.diag(conditional[i, j, side]),
                                           saved[f"{other}_{label}_auc"], atol=AUC_ATOL, rtol=0)
    return matrix, maximum


def heatmaps(output, means, modes, config):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(2, 3, figsize=(12, 8.2), constrained_layout=True)
    mode = modes.index("axis_difficulty")
    scale = max(.01, max(float(np.max(np.abs(matrix[:, mode] - .5))) for matrix in means.values()))
    diff_scale = max(.01, max(float(np.max(np.abs(matrix[1, mode] - matrix[0, mode]))) for matrix in means.values()))
    for row, (alignment, times) in enumerate(ALIGNMENTS.items()):
        start, stop = 1000 * (times[0] - 1 / 512), 1000 * (times[-1] + 1 / 512)
        stimulus, choice_auc = means[alignment][:, mode]
        for col, values in enumerate((stimulus, choice_auc, choice_auc - stimulus)):
            ax = axes[row, col]
            center = 0 if col == 2 else .5
            span = diff_scale if col == 2 else scale
            img = ax.imshow(values, origin="lower", extent=[start, stop, start, stop],
                            cmap="RdBu_r", norm=TwoSlopeNorm(center, center - span, center + span),
                            interpolation="nearest", aspect="equal")
            ax.plot([start, stop], [start, stop], color="black", linewidth=.65, alpha=.55, linestyle="--")
            if alignment == "response":
                w = config["windows_seconds"]["stability"]
                edge, width = 1000 * w["min"], 1000 * (w["max"] - w["min"])
                ax.add_patch(Rectangle((edge, edge), width, width, fill=False, edgecolor="#555555", linewidth=.7))
            ax.set_xlabel("Test time (ms)")
            if row == 0:
                ax.set_title(("Objective motion", "Reported choice", "Choice minus stimulus")[col])
            if col == 0:
                ax.set_ylabel(f"{alignment.capitalize()}-locked\nTrain time (ms)")
            fig.colorbar(img, ax=ax, shrink=.8, label="AUC difference" if col == 2 else "Matched AUC")
    fig.suptitle("Same-target temporal generalization on held-out EEG")
    fig.savefig(output / "temporal_generalization.png", dpi=180)
    plt.close(fig)


def aggregate(args, grouped, config, config_bytes):
    modes = list(decoder.scoring_modes(config))
    names = list(grouped)
    prior = {target: pd.read_csv(output / "participant_auc.csv").set_index(["recording_id", "alignment", "mode"])
             for target, output in zip(TARGETS, (args.stimulus_output, args.choice_output))}
    support = pd.read_csv("results/behavior/matched_pair_support.csv")
    support = support.loc[support.subset.eq("all_conditional")].set_index(["recording_id", "mode", "target"])
    decoder.require(support.index.is_unique, "Duplicate Step 6 support rows")
    all_matrices = {alignment: [] for alignment in ALIGNMENTS}
    audits = []
    max_diag = 0.0
    for recording, rows in grouped.items():
        output = args.output / recording
        marker = json.loads((output / "complete.json").read_text(encoding="utf-8"))
        decoder.require(marker["signature"] == signature(args, recording, config, config_bytes),
                        f"{recording}: stale matrix")
        audit = pd.read_csv(output / "fit_audit.csv")
        expected = {(alignment, target, fold) for alignment in ALIGNMENTS
                    for target in TARGETS for fold in rows.fold.unique()}
        key = ["alignment", "target", "fold"]
        decoder.require(set(audit[key].itertuples(index=False, name=None)) == expected and not audit.duplicated(key).any()
                        and audit.fit_count.eq(audit.alignment.map({k: len(v) for k, v in ALIGNMENTS.items()})).all()
                        and audit.held_out_trials.eq(audit.fold.map(rows.fold.value_counts())).all(),
                        f"{recording}: fit audit mismatch")
        audits.append(audit)
        for alignment in ALIGNMENTS:
            matrix, difference = validate_matrix(output / f"{alignment}_matrices.npz", recording,
                                                 alignment, modes, prior, support)
            all_matrices[alignment].append(matrix)
            max_diag = max(max_diag, difference)

    response = np.stack(all_matrices["response"])
    values, time_points, lag_pairs = stability_metrics(
        response[:, 0], response[:, 1], ALIGNMENTS["response"], config["windows_seconds"]
    )
    decoder.require((time_points, lag_pairs) == (52, 1020), "Frozen H2 time mask differs")
    person = pd.DataFrame({
        "recording_id": np.repeat(names, len(modes)), "mode": np.tile(modes, len(names)),
        **{key: matrix.ravel() for key, matrix in values.items()},
    })
    person.to_csv(args.output / "participant_stability.csv", index=False)
    weights = choice.bootstrap_weights(len(names), config)
    summary = []
    for name, values_by_mode in values.items():
        mean, low, high = choice.intervals(values_by_mode, weights)
        summary.extend((mode, name, avg, a, b) for mode, avg, a, b in zip(modes, mean, low, high))
    pd.DataFrame(summary, columns=["mode", "measure", "mean", "ci_low", "ci_high"]).to_csv(
        args.output / "stability_summary.csv", index=False,
    )
    means = {alignment: np.mean(matrices, axis=0) for alignment, matrices in all_matrices.items()}
    np.savez(
        args.output / "cohort_matrices.npz", targets=np.array(TARGETS), modes=np.array(modes),
        **{f"{a}_times_s": times for a, times in ALIGNMENTS.items()},
        **{f"{a}_auc": matrix for a, matrix in means.items()},
        **{f"{a}_choice_minus_stimulus": matrix[1] - matrix[0] for a, matrix in means.items()},
    )
    audit = pd.concat(audits, ignore_index=True)
    audit.to_csv(args.output / "fit_audit.csv", index=False)
    validation = {
        "participants": len(names), "primary_trials": sum(map(len, grouped.values())),
        "fits": int(audit.fit_count.sum()), "retries": int(audit.retries.sum()),
        "primary_participant_matrices": len(names) * len(ALIGNMENTS) * len(TARGETS),
        "participant_matrices_including_sensitivity": len(names) * len(ALIGNMENTS) * len(TARGETS) * len(modes),
        "maximum_diagonal_auc_difference": max_diag,
        "maximum_prior_margin_difference": float(audit.max_prior_margin_difference.max()),
        "maximum_affine_margin_difference": float(audit.max_affine_margin_difference.max()),
        "response_window_time_points": time_points, "ordered_lag_pairs": lag_pairs,
    }
    (args.output / "validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    heatmaps(args.output, means, modes, config)
    print(json.dumps(validation, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("ANALYSIS_CONFIG.json"))
    parser.add_argument("--output", type=Path, default=Path("results/temporal_generalization"))
    parser.add_argument("--stimulus-output", type=Path, default=Path("results/stimulus_decoding"))
    parser.add_argument("--choice-output", type=Path, default=Path("results/choice_decoding"))
    parser.add_argument("--recording", action="append")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()
    decoder.require(not (args.aggregate_only and args.recording), "Aggregate mode needs the complete cohort")
    decoder.require(args.output.resolve() not in {args.stimulus_output.resolve(), args.choice_output.resolve()},
                    "Use a separate temporal generalization output directory")
    check_methods()
    print("Affine projection, matched pair credits and H2 lag-mask checks passed", flush=True)
    config_bytes = args.config.read_bytes()
    config = json.loads(config_bytes)
    rows = decoder.load_manifest(config)
    grouped = {r: part.sort_values("source_row").reset_index(drop=True) for r, part in rows.groupby("recording_id")}
    selected = args.recording or list(grouped)
    decoder.require(set(selected).issubset(grouped), "Requested recording is outside the frozen cohort")
    if not args.aggregate_only:
        for recording in selected:
            run_recording(args, recording, grouped[recording], config, config_bytes)
    if not args.recording:
        aggregate(args, grouped, config, config_bytes)


if __name__ == "__main__":
    main()
