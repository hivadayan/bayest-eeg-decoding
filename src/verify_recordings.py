"""Verify selected recordings against independently timestamped experiment logs."""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


def parse_log(path):
    rows = []
    session = -1
    current = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = re.match(r"\s*([\d.]+)\s+\w+\s+(.*)", line)
        if not match:
            continue
        time, message = float(match[1]), match[2].strip()
        if message == "START_EXP":
            session += 1
            current = None
        trial = re.fullmatch(r"BLOCK_(\d+)_TRIAL_(\d+)", message)
        if trial:
            current = {"session": session, "blockNo": int(trial[1]),
                       "trialNo": int(trial[2]), "trial_log": time}
            rows.append(current)
        elif current is not None and message in ("FIX_ON", "SIGNAL_ON", "FEED_ON"):
            current[message] = time
    return pd.DataFrame(rows)


def nearest_indices(predicted, observed):
    right = np.clip(np.searchsorted(observed, predicted), 0, len(observed) - 1)
    left = np.maximum(right - 1, 0)
    return np.where(abs(observed[left] - predicted) < abs(observed[right] - predicted), left, right)


def fit_clock(log_times, eeg_times, initial_offset):
    """Estimate EEG seconds = slope * log seconds + offset from feedback anchors."""
    offset = initial_offset
    slope = 1.0
    for tolerance in (.06, .04, .025, .015):
        prediction = slope * log_times + offset
        indices = nearest_indices(prediction, eeg_times)
        residual = eeg_times[indices] - prediction
        keep = abs(residual) < tolerance
        if keep.sum() < 30:
            raise ValueError("Insufficient independent feedback anchors")
        slope, offset = np.polyfit(log_times[keep], eeg_times[indices[keep]], 1)
    return slope, offset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    folder = Path("results/verification")
    folder.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv("results/metadata/trials.csv")
    provisional = pd.read_csv("results/synchronization/matched_trials.csv")
    reports = []
    for recording in ("s17", "s30", "s31"):
        log = parse_log(args.data / "Data" / "raw" / f"{recording}_main_log.txt")
        log.to_csv(folder / f"{recording}_log_trials.csv", index=False)
        events = pd.read_csv(f"results/synchronization/{recording}_events.csv")
        trials = metadata.loc[metadata.recording_id.eq(recording)].copy()
        # The final experiment session corresponds to the processed s17 table.
        session = log.loc[log.session.eq(log.session.max())].reset_index(drop=True)
        joined = trials.merge(session, on=["blockNo", "trialNo"], validate="one_to_one")
        feedback = events.loc[events.code.eq(101), "sample"].to_numpy() / 1024
        valid_log = joined.FEED_ON.notna()
        seeds = provisional.loc[provisional.recording_id.eq(recording),
                                ["source_row", "feedback_sample"]].merge(
            joined[["source_row", "FEED_ON"]], on="source_row").dropna()
        initial_offset = (seeds.feedback_sample / 1024 - seeds.FEED_ON).median()
        clocks = [fit_clock(joined.loc[valid_log, "FEED_ON"].to_numpy(), feedback, initial_offset)]
        if recording == "s31":
            # Two distinct offset bands in the provisional feedback/log pairs.
            offsets = seeds.feedback_sample / 1024 - seeds.FEED_ON
            centers = [offsets[offsets > -150].median(), offsets[offsets < -150].median()]
            clocks = []
            for center in centers:
                anchors = seeds.loc[abs(offsets - center) < .15]
                slope, offset = np.polyfit(anchors.FEED_ON, anchors.feedback_sample / 1024, 1)
                clocks.append((slope, offset))
        segment_choices = {}
        for field, code in (("FIX_ON", 99), ("SIGNAL_ON", 100), ("FEED_ON", 101)):
            observed = events.loc[events.code.eq(code), "sample"].to_numpy()
            predictions = np.array([(slope * joined[field].to_numpy() + offset) * 1024
                                    for slope, offset in clocks])
            all_indices = np.array([nearest_indices(np.nan_to_num(p), observed) for p in predictions])
            all_residuals = (observed[all_indices] - predictions) / 1024
            plausible = np.isfinite(predictions) & (abs(all_residuals) <= .020)
            selected = np.argmin(np.nan_to_num(abs(all_residuals), nan=np.inf), axis=0)
            segment_choices[field] = selected
            indices = all_indices[selected, np.arange(len(joined))]
            residual = all_residuals[selected, np.arange(len(joined))]
            close = plausible.sum(axis=0) == 1
            duplicates = pd.Series(indices[close]).duplicated(keep=False).to_numpy()
            accepted = close.copy()
            accepted[close] &= ~duplicates
            joined[f"{field}_sample"] = np.where(accepted, observed[indices], np.nan)
            joined[f"{field}_residual_ms"] = residual * 1000
        joined["onset_status"] = np.where(joined.SIGNAL_ON_sample.notna(), "observed", "unresolved")
        same_segment = segment_choices["SIGNAL_ON"] == segment_choices["FEED_ON"]
        ordered = joined.SIGNAL_ON_sample.lt(joined.FEED_ON_sample)
        joined["primary_eligible"] = (joined.behavior_eligible & joined.SIGNAL_ON_sample.notna()
                                       & joined.FEED_ON_sample.notna() & same_segment & ordered)
        if recording == "s30":
            slope, offset = clocks[0]
            recoverable = (joined.SIGNAL_ON_sample.isna() & joined.SIGNAL_ON.notna()
                           & joined.FEED_ON_sample.notna())
            joined["estimated_onset_sample"] = np.where(
                recoverable, np.round((slope * joined.SIGNAL_ON + offset) * 1024), np.nan)
        joined.to_csv(folder / f"{recording}_verified.csv", index=False)
        reports.append({"recording_id": recording, "log_rows": len(session), "behavior_rows": len(trials),
                        "clock_segments": len(clocks),
                        "observed_onsets": int(joined.SIGNAL_ON_sample.notna().sum()),
                        "unresolved_onsets": int(joined.SIGNAL_ON_sample.isna().sum()),
                        "primary_eligible": int(joined.primary_eligible.sum()),
                        "eligible_errors": int(joined.loc[joined.primary_eligible, "error"].sum())})
    report = pd.DataFrame(reports)
    report.to_csv(folder / "verification_summary.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
