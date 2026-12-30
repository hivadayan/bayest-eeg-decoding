"""Run exploratory EOG-only decoding and choice-decoder scalp patterns."""

import argparse
import json
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy import signal
from sklearn.preprocessing import StandardScaler

import decode_choice as choice
import decode_stimulus as decoder
from preprocess_eeg import EOG_CHANNELS, ORIGINAL_HZ, WARMUP, WINDOWS, build_filters, filter_state
from temporal_generalization import REFIT_SCORE_ATOL


TARGETS = ("stimulus", "choice")
WINDOW_NAMES = {"stimulus": "early", "response": "late"}
ANCHOR_FIELDS = {"stimulus": "onset_sample", "response": "estimated_response_sample"}


def extract_eog(raw, spans, rows):
    """Use the scalp preprocessing's bipolar definitions, filters and epoch anchors."""
    decoder.require(raw.info["sfreq"] == ORIGINAL_HZ and set(EOG_CHANNELS).issubset(raw.ch_names),
                    "Invalid raw EOG electrodes or sample rate")
    epochs = {name: np.full((len(rows), 2, len(offsets)), np.nan, np.float32) for name, offsets in WINDOWS.items()}
    sos, _ = build_filters()
    seen = np.zeros(len(rows), dtype=int)
    for span in spans.itertuples():
        idx = np.flatnonzero(rows.eeg_segment_id.to_numpy() == span.eeg_segment_id)
        if not len(idx):
            continue
        start, stop = int(span.start_sample), int(span.stop_sample_exclusive)
        decoder.require(0 <= start < stop <= raw.n_times, "Invalid EOG filtering segment")
        lh, rh, lv, uv = raw.get_data(picks=EOG_CHANNELS, start=start, stop=stop) * 1e6
        bipolar = np.stack((lh - rh, uv - lv))
        filtered, _ = signal.sosfilt(sos, bipolar, axis=1, zi=filter_state(sos, bipolar[:, 0]))
        for alignment, offsets in WINDOWS.items():
            anchors = rows[ANCHOR_FIELDS[alignment]].to_numpy(dtype=np.int64)[idx]
            samples = anchors[:, None] - start + offsets
            decoder.require((samples >= WARMUP).all() and (samples < stop - start).all(),
                            f"{alignment}: EOG epoch crosses a boundary or warmup")
            epochs[alignment][idx] = filtered[:, samples].transpose(1, 0, 2)
        seen[idx] += 1
    decoder.require((seen == 1).all() and all(np.isfinite(a).all() for a in epochs.values()),
                    "Missing, duplicated or nonfinite EOG epochs")
    return epochs


def split_folds(rows):
    folds = rows.fold.to_numpy()
    for fold in sorted(rows.fold.unique()):
        train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        decoder.require(set(rows.blockNo.iloc[train]).isdisjoint(rows.blockNo.iloc[test]), "Block leakage")
        yield train, test


def features(data, t, train, test):
    raw_train = np.ascontiguousarray(data[train, :, t], dtype=np.float64)
    raw_test = np.ascontiguousarray(data[test, :, t], dtype=np.float64)
    scaler = StandardScaler().fit(raw_train)
    return raw_train, scaler.transform(raw_train), scaler.transform(raw_test)


def eog_curves(recording, alignment, rows, data, config, support):
    labels = choice.labels(rows)
    times = decoder.ALIGNMENTS[alignment]
    held = np.full((len(TARGETS), len(rows), len(times)), np.nan)
    retries = 0
    for train, test in split_folds(rows):
        target_labels = [labels[f"{target}_label"] for target in TARGETS]
        weights = [decoder.joint_weights(target_labels[i][train], target_labels[1-i][train]) for i in range(2)]
        for t in range(len(times)):
            _, train_x, test_x = features(data, t, train, test)
            for i, target_label in enumerate(target_labels):
                scores, _, retry = decoder.fit_scores(train_x, test_x, target_label[train], weights[i], config["model"])
                held[i, test, t] = scores
                retries += retry
    curves = []
    for target, scores in zip(TARGETS, held):
        roles = rows if target == "stimulus" else choice.choice_roles(rows)
        auc, _, pairs, used = decoder.matched_auc(roles, labels[f"{target}_label"], scores, config["primary_strata"])
        expected = support.loc[(recording, f"{target}_label")]
        np.testing.assert_array_equal(pairs, [expected.condition_left_pairs, expected.condition_right_pairs])
        decoder.require(used == expected.contributing_trials, "EOG support differs from the original held-out pairs")
        curves.append(pd.DataFrame({"recording_id": recording, "alignment": alignment, "target": target,
                                    "time_s": times, "eog_auc": auc}))
    return pd.concat(curves, ignore_index=True), retries


def activation_pattern(raw_train, training_scores):
    """Training-only forward pattern, in µV per training-score standard deviation."""
    centered_scores = training_scores - training_scores.mean()
    scale = centered_scores.std()
    decoder.require(np.isfinite(scale) and scale > np.finfo(float).eps, "Degenerate choice score")
    return (raw_train - raw_train.mean(axis=0)).T @ (centered_scores / scale) / len(raw_train)


def window_mask(alignment, config):
    times = decoder.ALIGNMENTS[alignment]
    window = config["windows_seconds"][WINDOW_NAMES[alignment]]
    mask = (times >= window["min"]) & (times <= window["max"])
    decoder.require(window["alignment"] == alignment and mask.sum() == 26, "Analysis window differs")
    return mask


def scalp_pattern(data, rows, alignment, config, saved_scores):
    labels = choice.labels(rows)
    reported, objective = labels["choice_label"], labels["stimulus_label"]
    selected = np.flatnonzero(window_mask(alignment, config))
    patterns = []
    for train, test in split_folds(rows):
        weights = decoder.joint_weights(reported[train], objective[train])
        for t in selected:
            train_raw, train_x, test_x = features(data, t, train, test)
            held, model, _ = decoder.fit_scores(train_x, test_x, reported[train], weights, config["model"])
            np.testing.assert_allclose(held, saved_scores[test, t], atol=REFIT_SCORE_ATOL, rtol=0)
            patterns.append(activation_pattern(train_raw, model.decision_function(train_x)))
    return np.mean(patterns, axis=0)


def original_scores(directory, recording, alignment, rows):
    with np.load(directory / recording / f"{alignment}_scores.npz", allow_pickle=False) as archive:
        for field, expected in {"recording_id": recording, "alignment": alignment, "target": "choice_label",
                                "source_row": rows.source_row.to_numpy(), "fold": rows.fold.to_numpy(),
                                "times_s": decoder.ALIGNMENTS[alignment], **choice.labels(rows)}.items():
            np.testing.assert_array_equal(archive[field], expected, err_msg=field)
        return archive["raw_scores"]


def run_recording(args, config, recording, rows, spans, support):
    path = args.data / "EEG" / "raw" / f"{recording}_eeg.bdf"
    with mne.io.read_raw_bdf(path, include=EOG_CHANNELS, preload=False, verbose="ERROR") as raw:
        ocular = extract_eog(raw, spans, rows)
    channels = None
    curves, patterns = [], []
    retries = 0
    for alignment, path in zip(decoder.ALIGNMENTS, choice.epoch_paths(config, recording)):
        eeg, channels = decoder.load_epochs(path, recording, alignment, rows, channels)
        with np.load(path, allow_pickle=False) as archive:
            order = pd.Index(archive["source_row"]).get_indexer(rows.source_row)
            np.testing.assert_array_equal(archive["anchor_sample"][order], rows[ANCHOR_FIELDS[alignment]].to_numpy())
        scores = original_scores(args.choice_output, recording, alignment, rows)
        pattern = scalp_pattern(eeg, rows, alignment, config, scores)
        patterns.append(pd.DataFrame({"recording_id": recording, "window": WINDOW_NAMES[alignment],
                                      "channel": channels, "choice_pattern_uv": pattern}))
        curve, attempts = eog_curves(recording, alignment, rows, ocular[alignment], config, support)
        curves.append(curve)
        retries += attempts
    folder = args.output / recording
    folder.mkdir(parents=True, exist_ok=True)
    pd.concat(curves, ignore_index=True).to_csv(folder / "eog_auc.csv", index=False, lineterminator="\n")
    pd.concat(patterns, ignore_index=True).to_csv(folder / "choice_patterns.csv", index=False, lineterminator="\n")
    (folder / "audit.json").write_text(json.dumps({"trials": len(rows), "eog_fit_retries": retries}) + "\n",
                                     encoding="utf-8", newline="\n")
    print(f"{recording}: EOG checked on {len(rows)} trials and choice map scores reproduced", flush=True)


def summarize(args, config, grouped):
    names = sorted(grouped)
    weights = choice.bootstrap_weights(len(names), config)
    ocular = pd.concat([pd.read_csv(args.output / n / "eog_auc.csv") for n in names], ignore_index=True)
    scalp = pd.concat([pd.read_csv(args.output / n / "choice_patterns.csv") for n in names], ignore_index=True)
    prior = pd.read_csv(args.choice_output / "paired_participant_auc.csv").query("mode == 'axis_difficulty'")
    cohort, windows, lateralization = [], [], []
    for alignment, times in decoder.ALIGNMENTS.items():
        mask = window_mask(alignment, config)
        window = WINDOW_NAMES[alignment]
        for target in TARGETS:
            curves = ocular.loc[ocular.alignment.eq(alignment) & ocular.target.eq(target)]
            eog_auc = curves.pivot(index="recording_id", columns="time_s", values="eog_auc").loc[names, times].to_numpy()
            eeg_auc = prior.loc[prior.alignment.eq(alignment)].pivot(
                index="recording_id", columns="time_s", values=f"auc_{target}",
            ).loc[names, times].to_numpy()
            mean, low, high = choice.intervals(eog_auc, weights)
            cohort.append(pd.DataFrame({"alignment": alignment, "target": target, "time_s": times,
                                       "mean": mean, "ci_low": low, "ci_high": high}))
            for measure, values in (("EOG", eog_auc), ("scalp_EEG", eeg_auc), ("scalp_EEG_minus_EOG", eeg_auc-eog_auc)):
                windows.append((window, target, measure, *choice.intervals(values[:, mask].mean(axis=1), weights)))
        matrix = scalp.loc[scalp.window.eq(window)].pivot(index="recording_id", columns="channel", values="choice_pattern_uv").loc[names]
        for left, right in (("C3", "C4"), ("Fp1", "Fp2"), ("P3", "P4")):
            lateralization.append((window, f"{left} minus {right}", *choice.intervals((matrix[left]-matrix[right]).to_numpy(), weights)))
    plot_curves = pd.concat(cohort, ignore_index=True)
    cohort_patterns = scalp.groupby(["window", "channel"], as_index=False).choice_pattern_uv.mean()
    window_table = pd.DataFrame(windows, columns=["window", "target", "measure", "mean", "ci_low", "ci_high"])
    lateral = pd.DataFrame(lateralization, columns=["window", "contrast", "mean_uv", "ci_low_uv", "ci_high_uv"])
    for name, table in (("eog_participant_auc", ocular), ("eog_cohort_auc", plot_curves), ("control_windows", window_table),
                        ("choice_scalp_patterns", scalp), ("choice_cohort_patterns", cohort_patterns),
                        ("choice_lateralization", lateral)):
        table.to_csv(args.output / f"{name}.csv", index=False, lineterminator="\n")
    plot(args.output, config, plot_curves, cohort_patterns)
    audits = [json.loads((args.output / name / "audit.json").read_text()) for name in names]
    trials = sum(audit["trials"] for audit in audits)
    decoder.require(trials == config["primary_trials"], "Unexpected exploratory sample size")
    (args.output / "validation.json").write_text(json.dumps({"participants": len(names), "trials": trials,
        "folds": sum(part.fold.nunique() for part in grouped.values()),
        "eog_fit_retries": sum(audit["eog_fit_retries"] for audit in audits),
        "choice_pattern_held_out_score_atol": REFIT_SCORE_ATOL}, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(window_table.to_string(index=False), lateral.to_string(index=False), sep="\n", flush=True)


def plot(output, config, curves, scalp):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, constrained_layout=True)
    for ax, alignment in zip(axes, decoder.ALIGNMENTS):
        w = config["windows_seconds"][WINDOW_NAMES[alignment]]
        ax.axvspan(1000*w["min"], 1000*w["max"], color=".4", alpha=.13)
        ax.axhline(.5, color=".4", linestyle="--")
        for target, color in zip(TARGETS, ("#2467a0", "#b74529")):
            rows = curves.loc[curves.alignment.eq(alignment) & curves.target.eq(target)]
            ax.plot(rows.time_s*1000, rows["mean"], color=color, label=target.capitalize())
            ax.fill_between(rows.time_s*1000, rows.ci_low, rows.ci_high, color=color, alpha=.17)
        ax.set_title(f"{alignment.capitalize()}-locked")
        ax.set_xlabel("Time (ms)")
    axes[0].set_ylabel("Matched AUC")
    axes[0].legend(frameon=False)
    fig.suptitle("Eye-electrode-only decoding")
    fig.savefig(output / "eog_decoding.png", dpi=180)
    plt.close(fig)

    means = scalp.pivot(index="channel", columns="window", values="choice_pattern_uv")
    info = mne.create_info(means.index.tolist(), 256, ch_types="eeg")
    info.set_montage("biosemi64")
    limit = float(np.max(np.abs(means)))
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), constrained_layout=True)
    for ax, window, title in zip(axes, ("early", "late"), ("100–200 ms after motion", "150–50 ms before keypress")):
        im, _ = mne.viz.plot_topomap(means[window].to_numpy(), info, axes=ax, show=False, cmap="RdBu_r",
                                     vlim=(-limit, limit), contours=0, sensors=True,
                                     mask=means.index.isin(["C3", "C4"]),
                                     mask_params={"markersize": 6, "markerfacecolor": "white"})
        ax.set_title(title)
    fig.colorbar(im, ax=axes, shrink=.7, label="Choice activation pattern (µV per score SD)")
    fig.suptitle("Scalp patterns associated with the right-oriented choice score")
    fig.savefig(output / "choice_scalp_maps.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Extracted BayEst-01 data folder containing EEG and Data")
    parser.add_argument("--recording", action="append")
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("results/control_analyses"))
    parser.add_argument("--choice-output", type=Path, default=Path("results/choice_decoding"))
    args = parser.parse_args()
    if (args.aggregate_only and args.recording) or (not args.aggregate_only and args.data is None):
        parser.error("Supply --data for fitting, or --aggregate-only for the complete cohort")
    config = json.loads(Path("ANALYSIS_CONFIG.json").read_text())
    manifest = decoder.load_manifest(config)
    grouped = dict(tuple(manifest.groupby("recording_id")))
    if args.aggregate_only:
        required = ("eog_auc.csv", "choice_patterns.csv", "audit.json")
        missing = [recording for recording in sorted(grouped)
                   if not all((args.output / recording / name).is_file() for name in required)]
        if missing:
            parser.error("--aggregate-only needs results generated locally. First run "
                         "python -B src/control_analyses.py --data <BayEst-data-folder> for the full cohort. "
                         f"Participant-level inputs are missing for {len(missing)} of {len(grouped)} recordings.")
    if not args.aggregate_only:
        selection = pd.read_csv("results/verification/trial_selection.csv", low_memory=False)
        selection = selection.loc[selection.primary_eligible, decoder.KEY + list(ANCHOR_FIELDS.values())]
        spans = pd.read_csv("results/verification/recording_segments.csv")
        support = pd.read_csv("results/behavior/matched_pair_support.csv").query(
            "subset == 'all_conditional' and mode == 'axis_difficulty'",
        ).set_index(["recording_id", "target"])
        for recording in args.recording or sorted(grouped):
            rows = grouped[recording].merge(selection, on=decoder.KEY, validate="one_to_one", how="left")
            rows = rows.sort_values("source_row").reset_index(drop=True)
            decoder.require(not rows.isna().any().any(), f"{recording}: unresolved EEG anchors")
            run_recording(args, config, recording, rows, spans.loc[spans.recording_id.eq(recording)], support)
    if not args.recording:
        summarize(args, config, grouped)


if __name__ == "__main__":
    main()
