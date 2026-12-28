"""Run the frozen primary and cluster-level EEG decoding inference."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage, stats
from statsmodels.stats.multitest import multipletests

import decode_choice as choice
import decode_stimulus as decoder
from temporal_generalization import stability_metrics


PRIMARY = "axis_difficulty"
ALIGNMENTS = decoder.ALIGNMENTS
TARGETS = ("stimulus", "choice", "choice_minus_stimulus")
FAMILIES = ("RQ1", "RQ2", "RQ3")


def load_curves(path, people, modes):
    table = pd.read_csv(path / "paired_participant_auc.csv")
    key = ["recording_id", "alignment", "mode", "time_s"]
    decoder.require(not table.duplicated(key).any() and set(table.recording_id) == set(people)
                    and set(table.alignment) == set(ALIGNMENTS) and set(table["mode"]) == set(modes)
                    and len(table) == len(people) * len(modes) * sum(map(len, ALIGNMENTS.values())),
                    f"{path}: incomplete or duplicate curve keys")
    results = {}
    for alignment, times in ALIGNMENTS.items():
        part = table.loc[table.alignment.eq(alignment)].sort_values(["recording_id", "mode", "time_s"])
        index = pd.MultiIndex.from_product([people, sorted(modes), times], names=["recording_id", "mode", "time_s"])
        pd.testing.assert_index_equal(part.set_index(list(index.names)).index, index)
        ordered = part.set_index(list(index.names)).reindex(
            pd.MultiIndex.from_product([people, modes, times], names=index.names),
        )
        auc = ordered[["auc_stimulus", "auc_choice"]].to_numpy().reshape(len(people), len(modes), len(times), 2)
        results[alignment] = auc.transpose(0, 3, 1, 2)
        decoder.require(np.all((auc >= 0) & (auc <= 1)), f"{path}: invalid AUC")
        np.testing.assert_allclose(auc[..., 1] - auc[..., 0], ordered.choice_minus_stimulus.to_numpy().reshape(auc.shape[:-1]),
                                   atol=1e-12, rtol=0)
    return results


def load_temporal(path, people, modes, diagonals):
    results = {}
    for alignment, times in ALIGNMENTS.items():
        matrices = []
        for recording in people:
            with np.load(path / recording / f"{alignment}_matrices.npz", allow_pickle=False) as archive:
                for field, value in (("recording_id", recording), ("alignment", alignment), ("targets", TARGETS[:2]),
                                     ("modes", modes), ("train_times_s", times), ("test_times_s", times)):
                    np.testing.assert_array_equal(archive[field], value)
                matrices.append(archive["auc"])
        arrays = np.stack(matrices)
        decoder.require(arrays.shape == (len(people), 2, len(modes), len(times), len(times))
                        and np.all((arrays >= 0) & (arrays <= 1)), f"{alignment}: invalid matrix grid")
        np.testing.assert_allclose(np.diagonal(arrays, axis1=-2, axis2=-1), diagonals[alignment], atol=1e-12, rtol=0)
        results[alignment] = arrays
    return results


def window_measures(curves, config):
    values = {}
    for name in ("early", "late"):
        window = config["windows_seconds"][name]
        alignment = window["alignment"]
        times = ALIGNMENTS[alignment]
        mask = (times >= window["min"]) & (times <= window["max"])
        decoder.require(mask.sum() == 26, "Frozen RQ1/RQ3 window size differs")
        stimulus, reported = curves[alignment][..., mask].mean(axis=-1).transpose(1, 0, 2)
        values[f"{name}_auc_stimulus"] = stimulus
        values[f"{name}_auc_choice"] = reported
        values[f"{name}_choice_minus_stimulus"] = reported - stimulus
    values["late_minus_early_choice_advantage"] = values["late_choice_minus_stimulus"] - values["early_choice_minus_stimulus"]
    return values


def validate_measures(file, measures, people, modes):
    saved = pd.read_csv(file).set_index(["recording_id", "mode"])
    expected = pd.MultiIndex.from_product([people, modes], names=saved.index.names)
    decoder.require(saved.index.is_unique and len(saved) == len(expected), f"{file}: bad participant measure keys")
    for name, array in measures.items():
        np.testing.assert_allclose(saved.loc[expected, name], array.ravel(), atol=1e-12, rtol=0, err_msg=name)


def signs(repetitions, people, seed):
    rng = np.random.default_rng(seed)
    return rng.choice([-1.0, 1.0], size=(repetitions, people))


def upper_tail(null, statistic):
    return (1 + np.count_nonzero(null >= statistic)) / (len(null) + 1)


def scalar_inference(output, all_measures, people, modes, config):
    keys = ("late_minus_early_choice_advantage", "choice_minus_stimulus_G", "late_minus_early_choice_advantage")
    weights = choice.bootstrap_weights(len(people), config)
    inf = config["inference"]
    simple = []
    for rq, measures in zip(FAMILIES, all_measures):
        for key, values in measures.items():
            mean, low, high = choice.intervals(values, weights)
            simple.extend((rq, mode, key, m, l, h) for mode, m, l, h in zip(modes, mean, low, high))
    pd.DataFrame(simple, columns=["family", "mode", "measure", "mean", "ci_low", "ci_high"]).to_csv(
        output / "component_estimates.csv", index=False,
    )
    index = modes.index(PRIMARY)
    values = np.column_stack([measures[key][:, index] for measures, key in zip(all_measures, keys)])
    mean, low, high = choice.intervals(values, weights)
    sd = values.std(axis=0, ddof=1)
    dz = np.divide(mean, sd, out=np.full_like(mean, np.nan), where=sd > 0)
    null = signs(inf["primary_sign_flips"], len(people), inf["primary_seed"]) @ values / len(people)
    raw = np.array([upper_tail(null[:, i], mean[i]) for i in range(len(FAMILIES))])
    reject, adjusted, _, _ = multipletests(raw, alpha=inf["family_alpha"], method="holm")
    tests = pd.DataFrame({"hypothesis": ["H1", "H2", "H3"], "family": FAMILIES, "n": len(people),
                          "estimate_auc": mean, "ci_low": low, "ci_high": high, "cohens_dz": dz,
                          "p_one_sided": raw, "p_holm": adjusted, "reject_holm": reject})
    tests.to_csv(output / "primary_tests.csv", index=False)
    pd.DataFrame(values, index=pd.Index(people, name="recording_id"), columns=tests.hypothesis).to_csv(
        output / "primary_participant_contrasts.csv",
    )
    np.savez_compressed(output / "primary_null.npz", hypotheses=tests.hypothesis.to_numpy(dtype=str), null_means=null)
    print(tests.to_string(index=False), flush=True)


def t_from_sums(sums, sum_squares, n):
    centered = np.maximum(sum_squares - sums**2 / n, 0)
    numerator = sums * np.sqrt((n - 1) / n)
    # A perfectly constant, nonzero signed sample has an infinite t statistic.
    fill = np.where(numerator == 0, 0, np.copysign(np.inf, numerator))
    return np.divide(numerator, np.sqrt(centered), out=fill, where=centered > 0)


def labeled_clusters(t_map, threshold, direction):
    oriented = direction * t_map
    labels, count = ndimage.label(oriented >= threshold)
    selected = labels > 0
    masses = np.bincount(labels[selected], weights=oriented[selected], minlength=count + 1)[1:]
    return labels, masses


def check_methods():
    rng = np.random.default_rng(42)
    sample = rng.normal(size=(8, 3, 5))
    flips = signs(7, len(sample), 23)
    for flip in flips:
        signed = sample * flip[:, None, None]
        np.testing.assert_allclose(t_from_sums(signed.sum(axis=0), (sample**2).sum(axis=0), len(sample)),
                                   stats.ttest_1samp(signed, 0, axis=0).statistic, atol=1e-12, rtol=0)
    test = np.array([[3., 4, 0, -3], [0, -4, 8, -4], [3, 0, 0, 0]])
    _, pos = labeled_clusters(test, 2, 1)
    _, neg = labeled_clusters(test, 2, -1)
    np.testing.assert_array_equal(np.sort(pos), [3, 7, 8])
    np.testing.assert_array_equal(np.sort(neg), [4, 7])
    _, pos = labeled_clusters(np.array([2., 3., -4., -5., 1., 3.]), 2, 1)
    np.testing.assert_array_equal(pos, [5, 3])
    np.testing.assert_equal(upper_tail(np.array([1., 2., 2., 3.]), 2), 4/5)


def family_maps(arrays, primary_index):
    for alignment in ALIGNMENTS:
        stimulus, reported = np.moveaxis(arrays[alignment][:, :, primary_index], 1, 0)
        yield alignment, "stimulus", stimulus - .5, (1,)
        yield alignment, "choice", reported - .5, (1,)
        yield alignment, "choice_minus_stimulus", reported - stimulus, (1, -1)


def cluster_null_and_observed(values, flips, threshold, directions):
    n, *shape = values.shape
    flat = np.ascontiguousarray(values.reshape(n, -1))
    ss = (flat**2).sum(axis=0)
    observed = t_from_sums(flat.sum(axis=0), ss, n).reshape(shape)
    maxima = np.zeros(len(flips))
    for start in range(0, len(flips), 24):
        stop = min(start + 24, len(flips))
        maps = t_from_sums(flips[start:stop] @ flat, ss, n).reshape(-1, *shape)
        for i, t_map in enumerate(maps, start):
            maxima[i] = max(labeled_clusters(t_map, threshold, direction)[1].max(initial=0) for direction in directions)
    clusters = [(direction, *labeled_clusters(observed, threshold, direction)) for direction in directions]
    return maxima, observed, clusters


def cluster_inference(output, families, people, modes, config):
    inf = config["inference"]
    flips = signs(inf["secondary_cluster_sign_flips"], len(people), inf["secondary_cluster_seed"])
    threshold = stats.t.ppf(1 - inf["cluster_forming_two_sided_p"] / 2, len(people) - 1)
    alpha = inf["secondary_family_alpha"]
    cluster_rows, nulls, figure_maps = [], {}, {}
    for rq, values in zip(FAMILIES, families):
        family_max = np.zeros(len(flips))
        observed_maps = []
        for alignment, metric, samples, directions in family_maps(values, modes.index(PRIMARY)):
            maxima, observed, clusters = cluster_null_and_observed(samples, flips, threshold, directions)
            family_max = np.maximum(family_max, maxima)
            observed_maps.append((alignment, metric, observed, clusters))
            print(f"{rq} {alignment} {metric}: {len(maxima)} permutations", flush=True)
        nulls[rq] = family_max
        archive = {}
        for alignment, metric, observed, clusters in observed_maps:
            times = ALIGNMENTS[alignment]
            key = f"{alignment}_{metric}"
            archive[f"{alignment}_times_s"] = times
            archive[f"{key}_t"] = observed
            significant = np.zeros(observed.shape, dtype=np.int32)
            for direction, labels, masses in clusters:
                archive[f"{key}_{'positive' if direction == 1 else 'negative'}_labels"] = labels
                sizes = np.bincount(labels.ravel())
                for index, bounds in enumerate(ndimage.find_objects(labels), 1):
                    mass = masses[index - 1]
                    p = upper_tail(family_max, mass)
                    if p <= alpha:
                        significant[labels == index] = direction * index
                    training = bounds[0] if observed.ndim == 2 else None
                    test = bounds[-1]
                    cluster_rows.append({"family": rq, "alignment": alignment, "map": metric, "direction": direction,
                                         "cluster_id": index, "size": sizes[index], "mass": mass,
                                         "p_within_family": p, "p_across_families": min(1., p * len(FAMILIES)),
                                         "significant": p <= alpha,
                                         "train_start_ms": 1000 * times[training.start] if training else np.nan,
                                         "train_end_ms": 1000 * times[training.stop - 1] if training else np.nan,
                                         "test_start_ms": 1000 * times[test.start], "test_end_ms": 1000 * times[test.stop - 1]})
            archive[f"{key}_significant"] = significant
            figure_maps[(rq, alignment, metric)] = (observed, significant)
        np.savez_compressed(output / f"{rq.lower()}_cluster_maps.npz", **archive)
    np.savez_compressed(output / "cluster_null_maxima.npz", **nulls)
    table = pd.DataFrame(cluster_rows)
    table.to_csv(output / "clusters.csv", index=False)
    return figure_maps, table, float(threshold)


def plot_clusters(output, figure_maps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    titles = ("Objective motion vs chance", "Reported choice vs chance", "Choice minus stimulus")
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.6), constrained_layout=True)
    span = max(np.max(np.abs(t)) for (rq, _, _), (t, _) in figure_maps.items() if rq == "RQ2")
    for row, (alignment, times) in enumerate(ALIGNMENTS.items()):
        ms = 1000 * times
        start, stop = ms[0] - 1000 / 512, ms[-1] + 1000 / 512
        for col, target in enumerate(TARGETS):
            ax = axes[row, col]
            t, significant = figure_maps[("RQ2", alignment, target)]
            im = ax.imshow(t, extent=(start, stop, start, stop), origin="lower", cmap="RdBu_r",
                           vmin=-span, vmax=span, interpolation="nearest")
            if np.any(significant) and np.any(significant == 0):
                ax.contour(ms, ms, significant != 0, levels=[.5], colors="#161616", linewidths=1)
            ax.set_xlabel("Test time (ms)")
            if row == 0:
                ax.set_title(titles[col])
            if col == 0:
                ax.set_ylabel(f"{alignment.capitalize()}-locked\nTrain time (ms)")
    fig.colorbar(im, ax=axes, shrink=.68, label="Participant t statistic")
    has_temporal_cluster = any(np.any(mask) for (rq, _, _), (_, mask) in figure_maps.items() if rq == "RQ2")
    fig.suptitle("Temporal generalization t maps" + (" with corrected clusters outlined" if has_temporal_cluster else ""))
    fig.savefig(output / "temporal_cluster_results.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex="col", sharey=True, constrained_layout=True)
    colors = ("#2467a0", "#b74529", "#633785")
    for row, rq in enumerate(("RQ1", "RQ3")):
        for col, (alignment, times) in enumerate(ALIGNMENTS.items()):
            ax = axes[row, col]
            ax.axhline(0, color="#565656", linewidth=.8, linestyle="--")
            if alignment == "stimulus":
                ax.axvline(0, color="#565656", linewidth=.8, linestyle=":")
            for target, color, title in zip(TARGETS, colors, titles):
                t, significant = figure_maps[(rq, alignment, target)]
                ax.plot(1000 * times, t, color=color, alpha=.72, linewidth=1, label=title)
                ax.plot(1000 * times, np.where(significant != 0, t, np.nan), color=color,
                        linewidth=2.8, marker=".", markersize=3)
            if row == 0:
                ax.set_title(f"{alignment.capitalize()}-locked")
            else:
                ax.set_xlabel("Time (ms)")
            if col == 0:
                ax.set_ylabel(f"{'All trials' if row == 0 else 'Incorrect trials'}\nParticipant t statistic")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    fig.suptitle("Time-resolved decoding with corrected clusters highlighted")
    fig.savefig(output / "time_resolved_cluster_results.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("ANALYSIS_CONFIG.json"))
    parser.add_argument("--choice-output", type=Path, default=Path("results/choice_decoding"))
    parser.add_argument("--temporal-output", type=Path, default=Path("results/temporal_generalization"))
    parser.add_argument("--incorrect-output", type=Path, default=Path("results/incorrect_decoding"))
    parser.add_argument("--output", type=Path, default=Path("results/statistical_integration"))
    args = parser.parse_args()
    check_methods()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    manifest = decoder.load_manifest(config)
    people = sorted(manifest.recording_id.unique())
    modes = list(decoder.scoring_modes(config))
    all_curves = load_curves(args.choice_output, people, modes)
    matrices = load_temporal(args.temporal_output, people, modes, all_curves)
    error_curves = load_curves(args.incorrect_output, people, modes)
    measures_h1 = window_measures(all_curves, config)
    measures_h3 = window_measures(error_curves, config)
    measures_h2, n_times, n_pairs = stability_metrics(matrices["response"][:, 0], matrices["response"][:, 1],
                                                       ALIGNMENTS["response"], config["windows_seconds"])
    decoder.require((n_times, n_pairs) == (52, 1020), "Frozen H2 mask differs")
    validate_measures(args.choice_output / "paired_participant_windows.csv", measures_h1, people, modes)
    validate_measures(args.temporal_output / "participant_stability.csv", measures_h2, people, modes)
    validate_measures(args.incorrect_output / "paired_participant_windows.csv", measures_h3, people, modes)
    args.output.mkdir(parents=True, exist_ok=True)
    scalar_inference(args.output, (measures_h1, measures_h2, measures_h3), people, modes, config)
    maps, table, threshold = cluster_inference(args.output, (all_curves, matrices, error_curves), people, modes, config)
    plot_clusters(args.output, maps)
    significant = table.loc[table.significant].groupby("family").size()
    inf = config["inference"]
    audit = {"participants": len(people), "folds": len(manifest[["recording_id", "fold"]].drop_duplicates()),
             "primary_sign_flips": inf["primary_sign_flips"], "primary_seed": inf["primary_seed"],
             "participant_bootstrap_repetitions": inf["participant_bootstrap_repetitions"],
             "participant_bootstrap_seed": inf["participant_bootstrap_seed"],
             "cluster_sign_flips": inf["secondary_cluster_sign_flips"], "cluster_seed": inf["secondary_cluster_seed"],
             "cluster_maps_per_family": 6, "cluster_forming_t_threshold": threshold,
             "cluster_within_family_alpha": inf["secondary_family_alpha"],
             "significant_clusters": {rq: int(significant.get(rq, 0)) for rq in FAMILIES},
             "h2_window_time_points": n_times, "h2_ordered_lag_pairs": n_pairs}
    (args.output / "inference_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
