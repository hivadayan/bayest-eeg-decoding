"""Causal segment-wise EEG cleaning and event-centered epoch extraction."""

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy import signal


ORIGINAL_HZ = 1024
OUTPUT_HZ = 256
DECIMATION = ORIGINAL_HZ // OUTPUT_HZ
WARMUP = 12 * ORIGINAL_HZ
DECISION_GUARD = int(np.ceil(.040 * ORIGINAL_HZ))
CHUNK_SAMPLES = 30 * ORIGINAL_HZ
MUSCLE_BIN = 64
MAX_BAD_CHANNELS = 12
SHARED_CLIP_CHANNELS = 16
CLIP_RECOVERY_SAMPLES = 30 * ORIGINAL_HZ
CLIP_PRE_GUARD = ORIGINAL_HZ
EEG_PTP_LIMIT = 150.0
EEG_ABSOLUTE_LIMIT = 150.0
HEOG_PTP_LIMIT = 100.0
VEOG_PTP_LIMIT = 200.0
EOG_CHANNELS = ["LH", "RH", "LV", "UV"]
WINDOWS = {
    "stimulus": np.arange(-64, 89) * DECIMATION,
    "response": np.arange(-76, -12) * DECIMATION,
}
LEGACY_UNCLIPPED_FINGERPRINT = "256de049cadba94e8b3ac16a7792db06800580b9702584689baed6c8b651ee81"
CLIPPING_COLUMNS = [
    "recording_id", "eeg_segment_id", "clip_start_sample", "clip_stop_sample_exclusive",
    "excluded_start_sample", "excluded_stop_sample_exclusive",
]


def build_filters():
    highpass = signal.butter(2, .1, btype="highpass", fs=ORIGINAL_HZ, output="sos")
    notch = signal.tf2sos(*signal.iirnotch(50, 30, fs=ORIGINAL_HZ))
    lowpass = signal.butter(6, 40, btype="lowpass", fs=ORIGINAL_HZ, output="sos")
    muscle = signal.butter(4, [70, 90], btype="bandpass", fs=ORIGINAL_HZ, output="sos")
    return np.vstack([highpass, notch, lowpass]), muscle


def filter_state(sos, initial):
    return signal.sosfilt_zi(sos)[:, None, :] * initial[None, :, None]


def filter_segment(raw, start, stop, scalp_names):
    """Filter one manifest span, carrying causal filter state between chunks."""
    sos, muscle_sos = build_filters()
    length = stop - start
    filtered = np.empty((66, length), dtype=np.float32)
    muscle_rms = np.empty((64, (length + MUSCLE_BIN - 1) // MUSCLE_BIN), dtype=np.float32)
    clipped = np.zeros(64, dtype=np.int64)
    shared = np.zeros(length, dtype=bool)
    state = None
    muscle_state = None
    for local_start in range(0, length, CHUNK_SAMPLES):
        local_stop = min(length, local_start + CHUNK_SAMPLES)
        voltage = raw.get_data(
            picks=scalp_names + EOG_CHANNELS,
            start=start + local_start, stop=start + local_stop,
        ) * 1e6
        if not np.isfinite(voltage).all():
            raise ValueError("Non-finite samples in raw EEG")
        eeg = voltage[:64]
        clip = np.abs(eeg) >= 250_000
        shared_chunk = clip.sum(axis=0) >= SHARED_CLIP_CHANNELS
        shared[local_start:local_stop] = shared_chunk
        clipped += np.count_nonzero(clip & ~shared_chunk, axis=1)
        bipolar = np.vstack((voltage[64] - voltage[65], voltage[67] - voltage[66]))
        data = np.vstack((eeg, bipolar))
        if state is None:
            state = filter_state(sos, data[:, 0])
            muscle_state = filter_state(muscle_sos, eeg[:, 0])
        clean, state = signal.sosfilt(sos, data, axis=1, zi=state)
        hf, muscle_state = signal.sosfilt(muscle_sos, eeg, axis=1, zi=muscle_state)
        filtered[:, local_start:local_stop] = clean
        full_bins = hf.shape[1] // MUSCLE_BIN
        bin_start = local_start // MUSCLE_BIN
        if full_bins:
            samples = hf[:, :full_bins * MUSCLE_BIN].reshape(64, full_bins, MUSCLE_BIN)
            muscle_rms[:, bin_start:bin_start + full_bins] = np.sqrt(np.mean(samples**2, axis=2))
        if hf.shape[1] % MUSCLE_BIN:
            muscle_rms[:, bin_start + full_bins] = np.sqrt(
                np.mean(hf[:, full_bins * MUSCLE_BIN:]**2, axis=1))
    return filtered, muscle_rms, clipped / max(1, length - int(shared.sum())), shared


def shared_clipping_intervals(shared):
    """Group common saturation bursts and guard the causal filter recovery."""
    excluded = np.zeros(len(shared), dtype=bool)
    intervals = []
    samples = np.flatnonzero(shared)
    if len(samples):
        groups = np.split(samples, np.flatnonzero(np.diff(samples) > ORIGINAL_HZ) + 1)
        for group in groups:
            begin, end = int(group[0]), int(group[-1]) + 1
            left = max(0, begin - CLIP_PRE_GUARD)
            right = min(len(shared), end + CLIP_RECOVERY_SAMPLES)
            excluded[left:right] = True
            intervals.append((begin, end, left, right))
    return excluded, intervals


def channel_quality(calibration, scalp_names, montage, clip_fraction, valid_samples):
    """Detect persistent flat, unusually noisy and poorly correlated channels."""
    eeg = calibration[:64]
    samples_per_second = ORIGINAL_HZ // 8
    windows = eeg[:, :eeg.shape[1] // samples_per_second * samples_per_second]
    windows = windows.reshape(64, -1, samples_per_second)
    if not valid_samples.all():
        valid_windows = valid_samples[:windows.shape[1] * samples_per_second].reshape(
            -1, samples_per_second).all(axis=1)
        windows = windows[:, valid_windows]
    if not windows.shape[1]:
        return pd.DataFrame({
            "channel": scalp_names, "median_ptp_uv": np.nan,
            "flat_window_fraction": np.nan, "noisy_window_fraction": np.nan,
            "best_neighbor_correlation": np.nan, "clip_fraction": clip_fraction,
            "bad_reason": "insufficient_clean_calibration", "bad": True,
        })
    ranges = np.ptp(windows, axis=2)
    median_range = np.median(ranges, axis=1)
    typical = np.median(median_range)
    flat = (ranges < .5).mean(axis=1)
    noisy = (ranges > 300).mean(axis=1)
    correlation_data = eeg if valid_samples.all() else eeg[:, valid_samples]
    sample = correlation_data[:, ::max(1, correlation_data.shape[1] // 40_000)].astype(np.float64)
    sample -= np.median(sample, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        correlations = np.nan_to_num(np.corrcoef(sample), nan=0.0)
    positions = montage.get_positions()["ch_pos"]
    coords = np.array([positions[name] for name in scalp_names])
    distances = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    neighbors = np.argsort(distances, axis=1)[:, 1:5]
    best_correlation = np.take_along_axis(correlations, neighbors, axis=1).max(axis=1)
    reasons = []
    for i in range(64):
        flags = []
        if flat[i] > .2 or median_range[i] < .2 * typical:
            flags.append("persistent_flat")
        if noisy[i] > .2 or median_range[i] > 4 * typical:
            flags.append("persistent_noise")
        if best_correlation[i] < .2:
            flags.append("low_neighbor_correlation")
        if clip_fraction[i] > .001:
            flags.append("clipping")
        reasons.append("|".join(flags))
    return pd.DataFrame({
        "channel": scalp_names, "median_ptp_uv": median_range,
        "flat_window_fraction": flat, "noisy_window_fraction": noisy,
        "best_neighbor_correlation": best_correlation, "clip_fraction": clip_fraction,
        "bad_reason": reasons, "bad": [bool(reason) for reason in reasons],
    })


def calibration_mask(samples, events, trials, start, stop):
    """Reserve non-task intervals for estimating ocular artifact coefficients."""
    mask = np.ones(len(samples), dtype=bool)
    fixes = events.loc[events.code.eq(99) & events["sample"].between(start, stop - 1), "sample"].to_numpy()
    feedback = events.loc[events.code.eq(101) & events["sample"].between(start, stop - 1), "sample"].to_numpy()
    previous_feedback = start
    for sample in feedback:
        before = np.searchsorted(fixes, sample, side="left") - 1
        first = fixes[before] if before >= 0 and fixes[before] > previous_feedback else previous_feedback
        left = np.searchsorted(samples, first - int(.05 * ORIGINAL_HZ))
        right = np.searchsorted(samples, sample + int(.1 * ORIGINAL_HZ), side="right")
        mask[left:right] = False
        previous_feedback = sample
    for trial in trials.itertuples():
        left = np.searchsorted(samples, trial.onset_sample - ORIGINAL_HZ // 4)
        right = np.searchsorted(samples, trial.feedback_sample + int(.1 * ORIGINAL_HZ), side="right")
        mask[left:right] = False
    return mask


def ocular_correlation(eeg, eog):
    if eeg.shape[1] < 30:
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        correlations = np.corrcoef(np.vstack((eeg, eog)))[:-2, -2:]
    valid = np.abs(correlations[np.isfinite(correlations)])
    return float(np.median(valid)) if len(valid) else None


def fit_ocular_regression(calibration, samples, task_free, good, scalp_names):
    """Fit bipolar EOG regression on non-task samples from alternating seconds."""
    eeg = calibration[:64][good].astype(np.float64)
    eeg -= eeg.mean(axis=0)
    eog = calibration[64:].astype(np.float64)
    base = task_free & (np.abs(eog).max(axis=0) < 1000) & (np.abs(eeg).max(axis=0) < 500)
    train = base & ((samples // ORIGINAL_HZ) % 2 == 1)
    test = base & ((samples // ORIGINAL_HZ) % 2 == 0)
    coefficients = np.zeros((len(good), 2))
    center = np.median(eog[:, train], axis=1) if train.any() else np.zeros(2)
    centered = eog - center[:, None]
    active = np.zeros(2, dtype=bool)
    strong = np.zeros_like(centered, dtype=bool)
    counts = np.zeros(2, dtype=int)
    if train.sum() >= 128:
        scale = np.median(np.abs(centered[:, train]), axis=1) * 1.4826
        strong = np.abs(centered) >= np.maximum(50, 3 * scale)[:, None]
        counts = strong[:, train].sum(axis=1)
        active = counts >= 64
        use = train & strong[active].any(axis=0) if active.any() else np.zeros(len(train), dtype=bool)
        if use.sum() >= 64:
            x = centered[active][:, use].T
            y = eeg[:, use].T
            x -= x.mean(axis=0)
            y -= y.mean(axis=0)
            # Include only independently supported artifact regressors.
            if np.linalg.matrix_rank(x) == x.shape[1]:
                coefficients[:, active] = np.linalg.lstsq(x, y, rcond=None)[0].T
            else:
                active[:] = False
    frontal = [i for i, index in enumerate(good) if scalp_names[index].startswith(("Fp", "AF", "F"))]
    validation = test & strong.any(axis=0)
    before = after = None
    if frontal and validation.sum() >= 30:
        before_eeg = eeg[:, validation]
        validation_eog = centered[:, validation]
        after_eeg = before_eeg - coefficients @ validation_eog
        before = ocular_correlation(before_eeg[frontal], validation_eog)
        after = ocular_correlation(after_eeg[frontal], validation_eog)
    details = {
        "calibration_train_samples": int(train.sum()),
        "calibration_test_samples": int(test.sum()),
        "heog_artifact_samples": int(counts[0]),
        "veog_artifact_samples": int(counts[1]),
        "heog_regressed": bool(active[0]),
        "veog_regressed": bool(active[1]),
        "eog_corr_before": before, "eog_corr_after": after,
    }
    return coefficients, center, details


def interpolation_weights(scalp_names, montage, good, bad):
    if not len(bad):
        return np.empty((0, len(good)))
    # Interpolate an identity matrix to obtain the fixed spherical-spline weights.
    info = mne.create_info(scalp_names, OUTPUT_HZ, "eeg")
    basis = mne.io.RawArray(np.eye(64), info, verbose="ERROR")
    basis.set_montage(montage, on_missing="raise")
    basis.info["bads"] = [scalp_names[i] for i in bad]
    basis.interpolate_bads(reset_bads=True, verbose="ERROR")
    weights = basis.get_data()[bad][:, good]
    if not np.isfinite(weights).all():
        raise ValueError("Invalid bad-channel interpolation weights")
    return weights


def inspect_epoch(trial, lock, filtered, muscle, muscle_limit, start, stop,
                  good, bad, weights, coefficients, center, clipping_intervals):
    anchor = int(trial.onset_sample if lock == "stimulus" else trial.estimated_response_sample)
    indices = anchor + WINDOWS[lock]
    cutoff = min(trial.feedback_sample, trial.estimated_response_sample) - DECISION_GUARD
    result = {"anchor_sample": anchor, "window_start_sample": int(indices[0]),
              "window_end_sample": int(indices[-1]), "status": "accepted"}
    if indices[0] < start + WARMUP or indices[-1] >= stop:
        result["status"] = "segment_edge_or_warmup"
        return None, result
    if indices[-1] > cutoff:
        result["status"] = "decision_window"
        return None, result
    if lock == "response" and indices[0] < trial.onset_sample:
        result["status"] = "before_stimulus"
        return None, result
    local = indices - start
    if any(local[0] < right and local[-1] >= left for _, _, left, right in clipping_intervals):
        result["status"] = "shared_clipping"
        return None, result
    eeg = filtered[np.ix_(good, local)].astype(np.float64)
    eeg -= eeg.mean(axis=0)
    eog = filtered[64:, local].astype(np.float64)
    eeg -= coefficients @ (eog - center[:, None])
    ranges = np.ptp(eeg, axis=1)
    eog_ranges = np.ptp(eog, axis=1)
    first_bin = int(np.ceil(local[0] / MUSCLE_BIN))
    last_bin = int((local[-1] + 1) // MUSCLE_BIN)
    # Only use full high-frequency bins contained inside the requested epoch.
    ratio = muscle[good, first_bin:last_bin] / muscle_limit[good, None]
    max_muscle = float(ratio.max()) if ratio.size else 0.0
    result.update(eeg_ptp_max_uv=float(ranges.max()), eeg_abs_max_uv=float(np.abs(eeg).max()),
                  heog_ptp_uv=float(eog_ranges[0]), veog_ptp_uv=float(eog_ranges[1]),
                  muscle_max_ratio=max_muscle)
    reasons = []
    if not np.isfinite(eeg).all():
        reasons.append("nonfinite")
    if ranges.min() < .2:
        reasons.append("flat_epoch")
    if ranges.max() > EEG_PTP_LIMIT or np.abs(eeg).max() > EEG_ABSOLUTE_LIMIT:
        reasons.append("eeg_amplitude")
    if eog_ranges[0] > HEOG_PTP_LIMIT or eog_ranges[1] > VEOG_PTP_LIMIT:
        reasons.append("ocular_amplitude")
    if max_muscle > 1:
        reasons.append("muscle")
    if reasons:
        result["status"] = "|".join(reasons)
        return None, result
    epoch = np.empty((64, len(indices)))
    epoch[good] = eeg
    if len(bad):
        epoch[bad] = weights @ eeg
    epoch -= epoch.mean(axis=0)
    return epoch.astype(np.float32), result


def process_recording(recording, trials, segments, data_root, output, fingerprint):
    path = data_root / "EEG" / "raw" / f"{recording}_eeg.bdf"
    raw = mne.io.read_raw_bdf(path, preload=False, verbose="ERROR")
    montage = mne.channels.make_standard_montage("biosemi64")
    scalp_names = [name for name in raw.ch_names if name in montage.ch_names]
    if len(scalp_names) != 64 or set(scalp_names) != set(montage.ch_names):
        raise ValueError(f"{recording}: unexpected scalp channel inventory")
    if raw.info["sfreq"] != ORIGINAL_HZ or not set(EOG_CHANNELS).issubset(raw.ch_names):
        raise ValueError(f"{recording}: unexpected sampling rate or missing EOG electrodes")
    events = pd.read_csv(f"results/synchronization/{recording}_events.csv")
    epochs = {lock: [] for lock in WINDOWS}
    epoch_rows = {lock: [] for lock in WINDOWS}
    trial_qc = []
    segment_qc = []
    channel_qc = []
    clipping_qc = []
    for span in segments.itertuples():
        start, stop = int(span.start_sample), int(span.stop_sample_exclusive)
        if not (0 <= start < stop <= raw.n_times and stop - start > WARMUP + ORIGINAL_HZ):
            raise ValueError(f"{recording}: invalid filtering span")
        rows = trials.loc[trials.eeg_segment_id.eq(span.eeg_segment_id)].sort_values("source_row")
        print(f"  segment {span.eeg_segment_id}: {len(rows)} candidates, {(stop-start)/ORIGINAL_HZ/60:.1f} min", flush=True)
        filtered, muscle, clip_fraction, shared = filter_segment(raw, start, stop, scalp_names)
        clipped_samples, clipping_intervals = shared_clipping_intervals(shared)
        cal_indices = np.arange(WARMUP, stop - start, 8)
        calibration = filtered[:, cal_indices]
        valid_calibration = ~clipped_samples[cal_indices]
        quality = channel_quality(calibration, scalp_names, montage, clip_fraction, valid_calibration)
        quality.insert(0, "eeg_segment_id", span.eeg_segment_id)
        quality.insert(0, "recording_id", recording)
        channel_qc.append(quality)
        good = np.flatnonzero(~quality.bad.to_numpy())
        bad = np.flatnonzero(quality.bad.to_numpy())
        segment_info = {
            "recording_id": recording, "eeg_segment_id": int(span.eeg_segment_id),
            "start_sample": start, "stop_sample_exclusive": stop, "input_trials": len(rows),
            "bad_channel_count": len(bad), "bad_channels": "|".join(quality.loc[quality.bad, "channel"]),
            "segment_usable": len(bad) <= MAX_BAD_CHANNELS,
            "shared_clip_samples": int(shared.sum()),
            "shared_clip_bursts": len(clipping_intervals),
            "shared_clip_guarded_seconds": float(clipped_samples.sum() / ORIGINAL_HZ),
        }
        for begin, end, left, right in clipping_intervals:
            clipping_qc.append(dict(zip(CLIPPING_COLUMNS, [
                recording, int(span.eeg_segment_id), start + begin, start + end,
                start + left, start + right,
            ])))
        if len(bad) <= MAX_BAD_CHANNELS:
            task_free = calibration_mask(start + cal_indices, events, rows, start, stop)
            task_free &= valid_calibration
            coefficients, center, ocular = fit_ocular_regression(
                calibration, start + cal_indices, task_free, good, scalp_names)
            segment_info.update(ocular)
            weights = interpolation_weights(scalp_names, montage, good, bad)
            stable_muscle = muscle[:, WARMUP // MUSCLE_BIN:]
            if clipping_intervals:
                excluded_bins = np.zeros(muscle.shape[1], dtype=bool)
                for _, _, left, right in clipping_intervals:
                    excluded_bins[left // MUSCLE_BIN:int(np.ceil(right / MUSCLE_BIN))] = True
                stable_muscle = stable_muscle[:, ~excluded_bins[WARMUP // MUSCLE_BIN:]]
            typical = np.median(stable_muscle, axis=1)
            spread = np.median(np.abs(stable_muscle - typical[:, None]), axis=1) * 1.4826
            muscle_limit = np.maximum.reduce([np.full(64, 20.0), 6 * typical, typical + 8 * spread])
        print(f"    bad channels: {len(bad)} ({segment_info['bad_channels'] or 'none'})", flush=True)
        del calibration
        for trial in rows.itertuples():
            base = {
                "recording_id": recording, "source_row": int(trial.source_row),
                "eeg_segment_id": int(trial.eeg_segment_id), "blockNo": int(trial.blockNo),
                "trialNo": int(trial.trialNo), "runningTrialNo": int(trial.runningTrialNo),
                "stimulus_label": trial.stimulus_label, "choice_label": trial.choice_label,
                "error": int(trial.error), "RT": float(trial.RT),
                "diffOri": float(trial.diffOri), "tarDir": float(trial.tarDir),
                "critDir": float(trial.critDir), "onset_sample": int(trial.onset_sample),
                "feedback_sample": int(trial.feedback_sample),
                "estimated_response_sample": int(trial.estimated_response_sample),
            }
            for lock in WINDOWS:
                if segment_info["segment_usable"]:
                    epoch, qc = inspect_epoch(trial, lock, filtered, muscle, muscle_limit,
                                              start, stop, good, bad, weights, coefficients, center,
                                              clipping_intervals)
                else:
                    epoch, qc = None, {"status": "too_many_bad_channels"}
                trial_qc.append({**base, "lock": lock, **qc})
                if epoch is not None:
                    epochs[lock].append(epoch)
                    epoch_rows[lock].append({**base, "anchor_sample": qc["anchor_sample"]})
        segment_qc.append(segment_info)
        del filtered, muscle, shared, clipped_samples
        gc.collect()

    raw.close()
    qc = pd.DataFrame(trial_qc)
    if len(qc) != 2 * len(trials) or qc.duplicated(["source_row", "lock"]).any():
        raise ValueError(f"{recording}: incomplete trial QC")
    for lock, offsets in WINDOWS.items():
        data = np.stack(epochs[lock]) if epochs[lock] else np.empty((0, 64, len(offsets)), np.float32)
        metadata = pd.DataFrame(epoch_rows[lock])
        if len(metadata) != len(data) or not np.isfinite(data).all():
            raise ValueError(f"{recording}: invalid {lock} epoch output")
        package = {"data": data, "times_s": offsets / ORIGINAL_HZ,
                   "channels": np.array(scalp_names), "sampling_hz": OUTPUT_HZ,
                   "units": "uV", "recording_id": recording}
        for field in ("source_row", "eeg_segment_id", "blockNo", "trialNo", "runningTrialNo",
                      "stimulus_label", "choice_label", "error", "RT", "diffOri", "tarDir", "critDir",
                      "onset_sample", "feedback_sample", "estimated_response_sample", "anchor_sample"):
            dtype = "U5" if field.endswith("_label") else float if field in ("RT", "diffOri", "tarDir", "critDir") else np.int64
            package[field] = metadata[field].to_numpy(dtype=dtype) if field in metadata else np.array([], dtype=dtype)
        np.savez(output / f"{recording}_{lock}.npz", **package)
        print(f"  {lock}: {len(data)}/{len(trials)} kept, errors={int(package['error'].sum())}", flush=True)
        del data, package
    qc.to_csv(output / f"{recording}_trial_qc.csv", index=False)
    pd.concat(channel_qc, ignore_index=True).to_csv(output / f"{recording}_channel_qc.csv", index=False)
    pd.DataFrame(segment_qc).to_csv(output / f"{recording}_segment_qc.csv", index=False)
    pd.DataFrame(clipping_qc, columns=CLIPPING_COLUMNS).to_csv(
        output / f"{recording}_clipping_intervals.csv", index=False)
    (output / f"{recording}_complete.json").write_text(json.dumps({"fingerprint": fingerprint}), encoding="utf-8")


def fingerprint_inputs(selection, segments):
    digest = hashlib.sha256()
    for path in (selection, segments, Path(__file__)):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def reuse_unclipped_output(recording, output, marker, fingerprint):
    """Reuse the prior run only when its saved QC proves no raw clipping."""
    previous = json.loads(marker.read_text(encoding="utf-8"))
    if previous.get("fingerprint") != LEGACY_UNCLIPPED_FINGERPRINT:
        return False
    quality = pd.read_csv(output / f"{recording}_channel_qc.csv")
    if not quality.clip_fraction.eq(0).all():
        return False
    segments_path = output / f"{recording}_segment_qc.csv"
    segments = pd.read_csv(segments_path)
    segments["shared_clip_samples"] = 0
    segments["shared_clip_bursts"] = 0
    segments["shared_clip_guarded_seconds"] = 0.0
    segments.to_csv(segments_path, index=False)
    pd.DataFrame(columns=CLIPPING_COLUMNS).to_csv(
        output / f"{recording}_clipping_intervals.csv", index=False)
    marker.write_text(json.dumps({
        "fingerprint": fingerprint,
        "reused_unclipped_fingerprint": previous["fingerprint"],
    }), encoding="utf-8")
    return True


def summarize(output, recordings):
    results = []
    quality = []
    for recording in recordings:
        qc = pd.read_csv(output / f"{recording}_trial_qc.csv")
        quality.append(pd.read_csv(output / f"{recording}_segment_qc.csv"))
        row = {"recording_id": recording, "input_trials": qc.source_row.nunique(),
               "input_errors": int(qc.loc[qc.lock.eq("stimulus"), "error"].sum())}
        sets = {}
        for lock in WINDOWS:
            retained = qc.loc[qc.lock.eq(lock) & qc.status.eq("accepted")]
            row[f"{lock}_retained"] = len(retained)
            row[f"{lock}_errors"] = int(retained.error.sum())
            sets[lock] = set(retained.source_row)
        both = qc.loc[qc.lock.eq("stimulus") & qc.source_row.isin(sets["stimulus"] & sets["response"])]
        row["both_retained"] = len(both)
        row["both_errors"] = int(both.error.sum())
        results.append(row)
    pd.DataFrame(results).to_csv(output / "retention_summary.csv", index=False)
    pd.concat(quality, ignore_index=True).to_csv(output / "segment_qc.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/preprocessing"))
    parser.add_argument("--recording", action="append", help="Limit to specific recordings")
    parser.add_argument("--resume", action="store_true", help="Skip verified complete outputs")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    selection = Path("results/verification/trial_selection.csv")
    segments_path = Path("results/verification/recording_segments.csv")
    fingerprint = fingerprint_inputs(selection, segments_path)
    trials = pd.read_csv(selection, low_memory=False)
    trials = trials.loc[trials.primary_eligible].copy()
    spans = pd.read_csv(segments_path)
    recordings = sorted(trials.recording_id.unique())
    chosen = args.recording or recordings
    if set(chosen) - set(recordings):
        raise ValueError("Requested recording is absent from the approved selection")
    for recording in chosen:
        marker = args.output / f"{recording}_complete.json"
        outputs = [args.output / f"{recording}_{suffix}" for suffix in
                   ("stimulus.npz", "response.npz", "trial_qc.csv", "channel_qc.csv", "segment_qc.csv")]
        if args.resume and marker.is_file() and all(path.is_file() for path in outputs):
            if json.loads(marker.read_text(encoding="utf-8"))["fingerprint"] == fingerprint:
                if (args.output / f"{recording}_clipping_intervals.csv").is_file():
                    print(f"{recording} already complete", flush=True)
                    continue
            if reuse_unclipped_output(recording, args.output, marker, fingerprint):
                print(f"{recording} verified no clipping; reused unchanged epochs", flush=True)
                continue
        if marker.is_file():
            marker.unlink()
        start_time = time.monotonic()
        print(f"Processing {recording}", flush=True)
        process_recording(recording, trials.loc[trials.recording_id.eq(recording)],
                          spans.loc[spans.recording_id.eq(recording)], args.data, args.output, fingerprint)
        print(f"Completed {recording} in {time.monotonic()-start_time:.1f} s", flush=True)
        gc.collect()
    completed = [
        recording for recording in recordings
        if (args.output / f"{recording}_complete.json").is_file()
        and json.loads((args.output / f"{recording}_complete.json").read_text(encoding="utf-8"))["fingerprint"] == fingerprint
    ]
    summarize(args.output, completed)


if __name__ == "__main__":
    main()
