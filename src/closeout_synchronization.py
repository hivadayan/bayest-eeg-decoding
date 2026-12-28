"""Audit retained trial assignments and define safe continuous EEG spans."""

import numpy as np
import pandas as pd

from verify_recordings import parse_log


SAMPLING_HZ = 1024
OFFSET_JUMP_SECONDS = 0.05
EXPECTED_DISCONTINUITIES = {
    ("s18", 895, 896),
    ("s25", 1023, 1024),
    ("s31", 191, 256),
    ("s32", 511, 512),
}
TIMING_OUTLIERS = {("s10", 443), ("s21", 670)}


def read_bdf_status(path):
    """Return a read-only BDF data mapping and the status channel geometry."""
    with path.open("rb") as stream:
        header = stream.read(256)
        signals = int(header[252:256])
        header_size = int(header[184:192])
        records = int(header[236:244])
        duration = float(header[244:252])
        signal_header = stream.read(header_size - 256)
    labels = [
        signal_header[i * 16:(i + 1) * 16].decode("ascii").strip()
        for i in range(signals)
    ]
    samples = [
        int(signal_header[216 * signals + 8 * i:216 * signals + 8 * i + 8])
        for i in range(signals)
    ]
    status_index = labels.index("Status")
    samples_per_record = samples[status_index]
    record_bytes = sum(samples) * 3
    if samples_per_record / duration != SAMPLING_HZ:
        raise ValueError(f"{path.name}: unexpected sampling rate")
    if path.stat().st_size != header_size + records * record_bytes:
        raise ValueError(f"{path.name}: inconsistent BDF file length")
    data = np.memmap(
        path, dtype=np.uint8, mode="r", offset=header_size,
        shape=(records, record_bytes),
    )
    return data, samples_per_record, sum(samples[:status_index]) * 3


def verify_raw_events(path, rows):
    data, samples_per_record, channel_offset = read_bdf_status(path)
    sample_count = data.shape[0] * samples_per_record
    for field, code in (("onset_sample", 100), ("feedback_sample", 101)):
        values = rows[field].to_numpy()
        if not np.isfinite(values).all() or (values % 1 != 0).any():
            raise ValueError(f"{path.name}: invalid {field} sample index")
        samples = values.astype(np.int64)
        if (samples < 1).any() or (samples >= sample_count).any():
            raise ValueError(f"{path.name}: {field} outside the BDF")
        previous = samples - 1
        current_code = data[
            samples // samples_per_record,
            channel_offset + 3 * (samples % samples_per_record),
        ]
        previous_code = data[
            previous // samples_per_record,
            channel_offset + 3 * (previous % samples_per_record),
        ]
        if ((current_code != code) | (previous_code == code)).any():
            raise ValueError(f"{path.name}: {field} does not match raw trigger onset")
        if not np.all(np.diff(samples) > 0):
            raise ValueError(f"{path.name}: {field} is not strictly increasing")
    return sample_count


def crossfit_clock(segment):
    """Fit each clock on independent trial groups and check both event times."""
    groups = segment.blockNo
    if groups.mod(2).nunique() != 2:
        groups = segment.source_row
    residuals = pd.DataFrame(index=segment.index)
    for parity in (0, 1):
        train = segment.loc[groups.mod(2).eq(parity)]
        test = segment.loc[groups.mod(2).ne(parity)]
        if len(train) < 2 or test.empty:
            raise ValueError("Insufficient independent clock anchors")
        slope, offset = np.polyfit(train.FEED_ON, train.feedback_sample / SAMPLING_HZ, 1)
        for log_field, sample_field, name in (
            ("SIGNAL_ON", "onset_sample", "onset_log_abs_residual_ms"),
            ("FEED_ON", "feedback_sample", "feedback_log_abs_residual_ms"),
        ):
            residuals.loc[test.index, name] = (
                test[sample_field] / SAMPLING_HZ - (slope * test[log_field] + offset)
            ).abs() * 1000
    if residuals.isna().any().any():
        raise ValueError("Incomplete held-out clock checks")
    return residuals


def first_verified_fixation(segment, events):
    """Find a conservative segment start using the first trial's logged fixation."""
    slope, offset = np.polyfit(segment.FEED_ON, segment.feedback_sample / SAMPLING_HZ, 1)
    first = segment.iloc[0]
    prediction = (slope * first.FIX_ON + offset) * SAMPLING_HZ
    fixes = events.loc[events.code.eq(99), "sample"].to_numpy()
    candidates = fixes[
        (abs(fixes - prediction) <= 0.020 * SAMPLING_HZ)
        & (fixes < first.onset_sample)
    ]
    if len(candidates) != 1:
        raise ValueError(f"{first.recording_id}: ambiguous segment-start fixation")
    return int(candidates[0])


def closeout_selection(combined, data_root, output_folder):
    """Enrich the final selection with segment boundaries and timing exclusions."""
    selected = combined.loc[combined.primary_eligible].copy()
    audited = []
    spans = []
    boundaries = []
    for recording, retained in selected.groupby("recording_id"):
        columns = ["recording_id", "source_row", "blockNo", "trialNo",
                   "onset_sample", "feedback_sample"]
        rows = retained[columns].sort_values("source_row")
        log = parse_log(data_root / "Data" / "raw" / f"{recording}_main_log.txt")
        log = log.loc[log.session.eq(log.session.max())]
        rows = rows.merge(log, on=["blockNo", "trialNo"], validate="one_to_one")
        if len(rows) != len(retained) or rows[["SIGNAL_ON", "FEED_ON"]].isna().any().any():
            raise ValueError(f"{recording}: retained EEG trials lack experiment log timestamps")
        path = data_root / "EEG" / "raw" / f"{recording}_eeg.bdf"
        sample_count = verify_raw_events(path, rows)
        events = pd.read_csv(f"results/synchronization/{recording}_events.csv")
        rows["clock_offset_s"] = rows.feedback_sample / SAMPLING_HZ - rows.FEED_ON
        rows["eeg_segment_id"] = (
            rows.clock_offset_s.diff().abs().gt(OFFSET_JUMP_SECONDS).cumsum()
        )
        segments = list(rows.groupby("eeg_segment_id", sort=True))
        segment_spans = []
        for index, (segment_id, segment) in enumerate(segments):
            residuals = crossfit_clock(segment)
            audited.append(
                segment[["recording_id", "source_row", "eeg_segment_id"]].join(residuals)
            )
            # The exact splice sample is unknown. Use the first verified
            # fixation and the preceding final feedback as safe bounds.
            start = 0 if index == 0 else first_verified_fixation(segment, events)
            stop = sample_count if index == len(segments) - 1 else int(segment.feedback_sample.iloc[-1]) + 1
            if not (0 <= start < stop <= sample_count):
                raise ValueError(f"{recording}: invalid filtering span")
            if (segment.onset_sample.lt(start) | segment.feedback_sample.ge(stop)).any():
                raise ValueError(f"{recording}: retained event outside its filtering span")
            span = {
                "recording_id": recording,
                "eeg_segment_id": int(segment_id),
                "start_sample": start,
                "stop_sample_exclusive": stop,
                "first_source_row": int(segment.source_row.iloc[0]),
                "last_source_row": int(segment.source_row.iloc[-1]),
                "sampling_hz": SAMPLING_HZ,
            }
            spans.append(span)
            segment_spans.append(span)

        for index in range(1, len(segments)):
            previous = segments[index - 1][1].iloc[-1]
            following = segments[index][1].iloc[0]
            previous_stop = segment_spans[index - 1]["stop_sample_exclusive"]
            next_start = segment_spans[index]["start_sample"]
            if previous_stop >= next_start:
                raise ValueError(f"{recording}: overlapping filtering spans")
            boundaries.append({
                "recording_id": recording,
                "previous_segment_id": int(previous.eeg_segment_id),
                "next_segment_id": int(following.eeg_segment_id),
                "previous_source_row": int(previous.source_row),
                "next_source_row": int(following.source_row),
                "clock_offset_jump_s": following.clock_offset_s - previous.clock_offset_s,
                "previous_feedback_sample": int(previous.feedback_sample),
                "next_fixation_sample": next_start,
                "next_onset_sample": int(following.onset_sample),
                "excluded_start_sample": previous_stop,
                "excluded_stop_sample_exclusive": next_start,
            })

    boundary_table = pd.DataFrame(boundaries)
    observed_boundaries = set(
        boundary_table[["recording_id", "previous_source_row", "next_source_row"]]
        .itertuples(index=False, name=None)
    )
    if observed_boundaries != EXPECTED_DISCONTINUITIES:
        raise ValueError(f"Unexpected recording boundaries: {observed_boundaries}")

    audit = pd.concat(audited, ignore_index=True)
    audit["largest_log_residual_ms"] = audit[
        ["onset_log_abs_residual_ms", "feedback_log_abs_residual_ms"]
    ].max(axis=1)
    largest = audit.nlargest(2, "largest_log_residual_ms")
    actual_outliers = set(largest[["recording_id", "source_row"]].itertuples(index=False, name=None))
    if actual_outliers != TIMING_OUTLIERS:
        raise ValueError(f"Unexpected largest timing discrepancies: {actual_outliers}")

    result = combined.merge(audit, on=["recording_id", "source_row"], how="left", validate="one_to_one")
    checked = result.primary_eligible
    if result.loc[checked, "largest_log_residual_ms"].isna().any():
        raise ValueError("Primary trial lacks a log timing check")
    result["verification_status"] = result.verification_status.mask(checked, "log_checked")
    outlier = result.set_index(["recording_id", "source_row"]).index.isin(TIMING_OUTLIERS)
    result.loc[outlier, "primary_eligible"] = False
    result.loc[outlier, "verification_status"] = "timing_outlier"
    result["eeg_segment_id"] = result.eeg_segment_id.astype("Int64")

    filtering = pd.DataFrame(spans)
    retained = result.loc[result.primary_eligible]
    grouped = retained.groupby(["recording_id", "eeg_segment_id"])
    counts = grouped.agg(
        eligible_trials=("source_row", "size"),
        eligible_errors=("error", "sum"),
        onset_log_p99_ms=("onset_log_abs_residual_ms", lambda values: values.quantile(.99)),
        feedback_log_p99_ms=("feedback_log_abs_residual_ms", lambda values: values.quantile(.99)),
    ).reset_index()
    filtering = filtering.merge(counts, on=["recording_id", "eeg_segment_id"], validate="one_to_one")
    filtering["eligible_errors"] = filtering.eligible_errors.astype(int)
    clock_checks = grouped.agg(
        held_out_rows=("source_row", "size"),
        median_abs_ms=("feedback_log_abs_residual_ms", "median"),
        p99_abs_ms=("feedback_log_abs_residual_ms", lambda values: values.quantile(.99)),
        onset_median_abs_ms=("onset_log_abs_residual_ms", "median"),
        onset_p99_abs_ms=("onset_log_abs_residual_ms", lambda values: values.quantile(.99)),
    ).reset_index().rename(columns={"eeg_segment_id": "segment"})
    filtering.to_csv(output_folder / "recording_segments.csv", index=False)
    boundary_table.to_csv(output_folder / "recording_discontinuities.csv", index=False)
    largest.to_csv(output_folder / "timing_outliers.csv", index=False)
    clock_checks.to_csv(output_folder / "clock_validation.csv", index=False)
    return result
