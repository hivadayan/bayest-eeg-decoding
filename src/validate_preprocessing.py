"""Verify all preprocessed epoch archives and produce cohort QC summaries."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from preprocess_eeg import (
    DECISION_GUARD, ORIGINAL_HZ, OUTPUT_HZ, WARMUP, WINDOWS,
    fingerprint_inputs,
)


def validate_archive(path, lock, expected, span_table, channel_names):
    with np.load(path, allow_pickle=False) as archive:
        data = archive["data"]
        rows = archive["source_row"]
        assert data.shape == (len(expected), 64, len(WINDOWS[lock])), path
        assert data.dtype == np.float32 and np.isfinite(data).all(), path
        assert np.array_equal(archive["channels"], channel_names), path
        assert np.array_equal(archive["times_s"], WINDOWS[lock] / ORIGINAL_HZ), path
        assert archive["sampling_hz"].item() == OUTPUT_HZ and archive["units"].item() == "uV", path
        assert len(np.unique(rows)) == len(rows), path
        ordered = expected.set_index("source_row").loc[rows]
        for field in ("eeg_segment_id", "blockNo", "trialNo", "runningTrialNo",
                      "stimulus_label", "choice_label", "error", "onset_sample",
                      "feedback_sample", "estimated_response_sample"):
            assert np.array_equal(archive[field], ordered[field].to_numpy()), (path, field)
        for field in ("RT", "diffOri", "tarDir", "critDir"):
            assert np.allclose(archive[field], ordered[field].to_numpy(), atol=1e-9, rtol=0), (path, field)
        anchor = ordered.onset_sample if lock == "stimulus" else ordered.estimated_response_sample
        assert np.array_equal(archive["anchor_sample"], anchor.to_numpy()), path
        spans = ordered.reset_index().merge(span_table, on=["recording_id", "eeg_segment_id"],
                                             validate="many_to_one")
        window_start = archive["anchor_sample"] + WINDOWS[lock][0]
        window_end = archive["anchor_sample"] + WINDOWS[lock][-1]
        assert np.all(window_start >= spans.start_sample.to_numpy() + WARMUP), path
        assert np.all(window_end < spans.stop_sample_exclusive.to_numpy()), path
        cutoff = np.minimum(spans.feedback_sample, spans.estimated_response_sample) - DECISION_GUARD
        assert np.all(window_end <= cutoff), path
        if lock == "response":
            assert np.all(window_start >= spans.onset_sample), path
        max_reference_residual = float(np.abs(data.mean(axis=1)).max()) if data.size else 0.0
        assert max_reference_residual < 1e-3, (path, max_reference_residual)
        return {
            "recording_id": path.name.split("_")[0], "lock": lock, "epochs": len(data),
            "max_abs_uv": float(np.max(np.abs(data))) if data.size else 0.0,
            "max_reference_residual_uv": max_reference_residual,
        }


def figures(output, summary, reasons, segments):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    labels = summary.recording_id
    x = np.arange(len(summary))
    colors = {"stimulus": "#2369a1", "response": "#cf7730", "both": "#278375"}
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True, constrained_layout=True)
    for ax, denominator, suffix, title in (
        (axes[0], "input_trials", "retained", "All eligible trials"),
        (axes[1], "input_errors", "errors", "Incorrect trials"),
    ):
        for index, lock in enumerate(("stimulus", "response", "both")):
            percentage = 100 * summary[f"{lock}_{suffix}"] / summary[denominator]
            ax.bar(x + (index - 1) * .27, percentage, .25, color=colors[lock],
                   label=lock.capitalize())
        ax.set_ylim(0, 105)
        ax.set_ylabel("Retained (%)")
        ax.set_title(title, loc="left")
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(loc="upper right", ncol=3, frameon=False)
    axes[1].set_xticks(x, labels, rotation=45, ha="right")
    fig.suptitle("EEG preprocessing retention by participant", fontsize=16)
    fig.savefig(output / "retention_by_participant.png", dpi=180)
    plt.close(fig)

    pivot = reasons.pivot(index="reason", columns="lock", values="trials").fillna(0)
    pivot = pivot.drop(index="accepted", errors="ignore")
    pivot = pivot.loc[pivot.sum(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    positions = np.arange(len(pivot))
    for index, lock in enumerate(("stimulus", "response")):
        values = pivot[lock] if lock in pivot else np.zeros(len(pivot))
        ax.barh(positions + (index - .5) * .35, values, height=.32, color=colors[lock], label=lock.capitalize())
    ax.set_yticks(positions, [name.replace("_", " ") for name in pivot.index])
    ax.set_xlabel("Candidate epochs flagged (reasons can overlap)")
    ax.set_title("Reasons for epoch rejection", loc="left", fontsize=14)
    ax.legend(frameon=False)
    ax.grid(axis="x", alpha=.2)
    fig.savefig(output / "artifact_rejection_causes.png", dpi=180)
    plt.close(fig)

    valid = segments.dropna(subset=["eog_corr_before", "eog_corr_after"])
    if len(valid):
        fig, ax = plt.subplots(figsize=(6, 6), constrained_layout=True)
        ax.scatter(valid.eog_corr_before, valid.eog_corr_after, color="#2369a1", alpha=.8)
        maximum = max(valid.eog_corr_before.max(), valid.eog_corr_after.max()) * 1.05
        ax.plot([0, maximum], [0, maximum], linestyle="--", color="#777777", linewidth=1)
        ax.set(xlim=(0, maximum), ylim=(0, maximum), xlabel="Before regression",
               ylabel="After regression", title="Held-out median absolute frontal EEG–EOG correlation")
        for row in valid.loc[valid.eog_corr_after.gt(valid.eog_corr_before + .04)].itertuples():
            ax.annotate(f"{row.recording_id}/{row.eeg_segment_id}", (row.eog_corr_before, row.eog_corr_after),
                        xytext=(3, 3), textcoords="offset points", fontsize=8)
        fig.savefig(output / "ocular_correction_qc.png", dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/preprocessing"))
    args = parser.parse_args()
    output = args.output
    selection = Path("results/verification/trial_selection.csv")
    spans_path = Path("results/verification/recording_segments.csv")
    fp = fingerprint_inputs(selection, spans_path)
    trials = pd.read_csv(selection, low_memory=False)
    selected = trials.loc[trials.primary_eligible].copy()
    spans = pd.read_csv(spans_path)
    qc_tables = []
    archive_checks = []
    rows = []
    clipping_tables = []
    names = None
    for recording, expected in selected.groupby("recording_id"):
        marker = json.loads((output / f"{recording}_complete.json").read_text(encoding="utf-8"))
        assert marker["fingerprint"] == fp, recording
        qc = pd.read_csv(output / f"{recording}_trial_qc.csv")
        assert len(qc) == 2 * len(expected) and not qc.duplicated(["source_row", "lock"]).any(), recording
        record_spans = spans.loc[spans.recording_id.eq(recording)]
        clipping = pd.read_csv(output / f"{recording}_clipping_intervals.csv")
        clipping_tables.append(clipping)
        if marker.get("reused_unclipped_fingerprint"):
            assert pd.read_csv(output / f"{recording}_channel_qc.csv").clip_fraction.eq(0).all()
            assert clipping.empty
        for interval in clipping.itertuples():
            span = record_spans.loc[record_spans.eeg_segment_id.eq(interval.eeg_segment_id)].iloc[0]
            assert span.start_sample <= interval.excluded_start_sample <= interval.clip_start_sample
            assert interval.clip_start_sample < interval.clip_stop_sample_exclusive
            assert interval.clip_stop_sample_exclusive <= interval.excluded_stop_sample_exclusive <= span.stop_sample_exclusive
            accepted = qc.loc[qc.status.eq("accepted") & qc.eeg_segment_id.eq(interval.eeg_segment_id)]
            overlaps = accepted.window_start_sample.lt(interval.excluded_stop_sample_exclusive) & accepted.window_end_sample.ge(interval.excluded_start_sample)
            assert not overlaps.any(), (recording, interval.eeg_segment_id)
        counts = {"recording_id": recording, "input_trials": len(expected), "input_errors": int(expected.error.sum())}
        kept_sets = {}
        for lock in WINDOWS:
            local = qc.loc[qc.lock.eq(lock)]
            assert set(local.source_row) == set(expected.source_row), (recording, lock)
            kept = local.loc[local.status.eq("accepted")]
            assert set(kept.source_row).issubset(set(expected.source_row)), recording
            path = output / f"{recording}_{lock}.npz"
            if names is None:
                with np.load(path, allow_pickle=False) as archive:
                    names = archive["channels"].copy()
            retained = expected.loc[expected.source_row.isin(kept.source_row)]
            archive_checks.append(validate_archive(path, lock, retained, record_spans, names))
            counts[f"{lock}_retained"] = len(retained)
            counts[f"{lock}_errors"] = int(retained.error.sum())
            kept_sets[lock] = set(retained.source_row)
        shared = expected.loc[expected.source_row.isin(kept_sets["stimulus"] & kept_sets["response"])]
        counts["both_retained"] = len(shared)
        counts["both_errors"] = int(shared.error.sum())
        rows.append(counts)
        qc_tables.append(qc)
        print(f"Validated {recording}", flush=True)

    summary = pd.DataFrame(rows)
    pipeline_summary = pd.read_csv(output / "retention_summary.csv")
    pd.testing.assert_frame_equal(summary, pipeline_summary, check_dtype=False)
    qc = pd.concat(qc_tables, ignore_index=True)
    segments = pd.read_csv(output / "segment_qc.csv")
    assert len(segments) == len(spans) and segments.input_trials.sum() == len(selected)
    clipping = pd.concat(clipping_tables, ignore_index=True)
    clipping.to_csv(output / "clipping_intervals.csv", index=False)
    reasons = qc.assign(reason=qc.status.str.split("|", regex=False)).explode("reason")
    reasons = reasons.groupby(["lock", "reason"]).size().rename("trials").reset_index()
    accepted = qc.loc[qc.status.eq("accepted")]
    joints = accepted.groupby(["lock", "recording_id", "stimulus_label", "choice_label"]).size()
    joints.rename("trials").reset_index().to_csv(output / "retained_joint_counts.csv", index=False)
    qc.to_csv(output / "trial_qc.csv", index=False)
    reasons.to_csv(output / "rejection_reasons.csv", index=False)
    pd.DataFrame(archive_checks).to_csv(output / "archive_validation.csv", index=False)
    valid_eog = segments.dropna(subset=["eog_corr_before", "eog_corr_after"])
    details = {
        "recordings": len(summary), "segments": len(segments),
        "usable_segments": int(segments.segment_usable.sum()),
        "total_bad_channel_flags": int(segments.bad_channel_count.sum()),
        "segments_with_bad_channels": int(segments.bad_channel_count.gt(0).sum()),
        "max_bad_channels": int(segments.bad_channel_count.max()),
        "shared_clip_bursts": int(segments.shared_clip_bursts.sum()),
        "shared_clip_segments": int(segments.shared_clip_bursts.gt(0).sum()),
        "shared_clip_guarded_seconds": float(segments.shared_clip_guarded_seconds.sum()),
        "heog_regressed_segments": int(segments.heog_regressed.eq(True).sum()),
        "veog_regressed_segments": int(segments.veog_regressed.eq(True).sum()),
        "ocular_validation_segments": len(valid_eog),
        "ocular_improvement_segments": int(valid_eog.eog_corr_after.lt(valid_eog.eog_corr_before).sum()),
        "ocular_median_before": float(valid_eog.eog_corr_before.median()) if len(valid_eog) else None,
        "ocular_median_after": float(valid_eog.eog_corr_after.median()) if len(valid_eog) else None,
        **{field: int(summary[field].sum()) for field in summary if field != "recording_id"},
    }
    (output / "qc_summary.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    figures(output, summary, reasons, segments)
    print(json.dumps(details, indent=2), flush=True)


if __name__ == "__main__":
    main()
