"""Summarize verification and produce the conservative trial selection."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from verify_recordings import fit_clock, parse_log
from closeout_synchronization import closeout_selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    folder = Path("results/verification")
    raw = pd.read_csv(args.data / "Data/raw/s17_main_data.txt", sep="\t")
    comparisons = []
    for recording, section in (("s02", raw.iloc[:1920]), ("s17", raw.iloc[1920:])):
        behavior = pd.read_csv(args.data / "Data" / f"{recording}_bhv_data.txt", sep="\t")
        for field in ("blockNo", "trialNo", "runningTrialNo", "diffOri", "response", "RT"):
            first = section[field].reset_index(drop=True)
            second = behavior[field].reset_index(drop=True)
            if field == "RT":
                equal = np.isclose(first, second, atol=1e-8, rtol=0, equal_nan=True)
            else:
                equal = (first.eq(second) | (first.isna() & second.isna())).to_numpy()
            comparisons.append({"recording": recording, "field": field, "rows": len(second),
                                "disagreements": int((~equal).sum())})
    pd.DataFrame(comparisons).to_csv(folder / "s17_session_comparison.csv", index=False)
    previous = pd.read_csv("results/synchronization/synchronized_trials.csv")
    selected = []
    for recording in ("s17", "s30", "s31"):
        verified = pd.read_csv(folder / f"{recording}_verified.csv")
        verified["onset_sample"] = verified["SIGNAL_ON_sample"]
        verified["feedback_sample"] = verified["FEED_ON_sample"]
        verified["estimated_response_sample"] = verified.onset_sample + (verified.RT * 1024).round()
        verified["verification_status"] = np.select(
            [verified.primary_eligible, verified.estimated_onset_sample.notna()
             if "estimated_onset_sample" in verified else np.zeros(len(verified), dtype=bool),
             verified.SIGNAL_ON_sample.isna()],
            ["log_checked", "estimated_excluded", "unresolved"], default="excluded")
        selected.append(verified)
        if recording == "s31":
            events = pd.read_csv("results/synchronization/s31_events.csv")
            pulse = events.loc[events.code.between(40, 63)]
            pulse_samples = pulse["sample"].to_numpy()
            pulse_codes = pulse.code.to_numpy()
            fixations = events.loc[events.code.eq(99), "sample"].to_numpy()
            checks = []
            for row in verified.loc[verified.primary_eligible].itertuples():
                start = np.searchsorted(pulse_samples, row.feedback_sample, side="right")
                next_fixation = np.searchsorted(fixations, row.feedback_sample, side="right")
                end = fixations[next_fixation] if next_fixation < len(fixations) else row.feedback_sample + 1024
                stop = np.searchsorted(pulse_samples, end)
                actual = pulse_codes[start:stop]
                actual = [value for i, value in enumerate(actual) if i == 0 or value != actual[i-1]]
                expected = [40 + int(digit) for digit in f"{int(row.runningTrialNo):04d}"]
                expected = [value for i, value in enumerate(expected) if i == 0 or value != expected[i-1]]
                checks.append({"source_row": row.source_row, "expected": " ".join(map(str, expected)),
                               "observed": " ".join(map(str, actual)),
                               "exact_match": list(actual) == expected})
            pd.DataFrame(checks).to_csv(folder / "s31_trial_pulses.csv", index=False)
    # Include unmatched behavioral rows in the reconciliation.
    metadata = pd.read_csv("results/metadata/trials.csv")
    other = metadata.loc[~metadata.recording_id.isin(["s17", "s30", "s31"])].merge(
        previous[["recording_id", "source_row", "onset_sample", "feedback_sample", "estimated_response_sample"]],
        on=["recording_id", "source_row"], how="left", validate="one_to_one")
    other["primary_eligible"] = other.behavior_eligible & other.onset_sample.notna()
    other["verification_status"] = np.select(
        [other.primary_eligible, other.onset_sample.isna()],
        ["timing_matched", "unresolved"], default="excluded")
    combined = pd.concat([other, *selected], ignore_index=True)
    combined = closeout_selection(combined, args.data, folder)
    combined.to_csv(folder / "trial_selection.csv", index=False)
    summary = combined.groupby("recording_id").agg(
        rows=("source_row", "size"), eligible=("primary_eligible", "sum"))
    errors = combined.loc[combined.primary_eligible & combined.error.eq(1)]
    summary["eligible_errors"] = errors.groupby("recording_id").size().reindex(summary.index, fill_value=0)
    summary["eligible_correct"] = summary.eligible - summary.eligible_errors
    summary.to_csv(folder / "selection_summary.csv")
    combined.loc[combined.primary_eligible].groupby(
        ["recording_id", "stimulus_label", "choice_label"]
    ).size().rename("trials").reset_index().to_csv(folder / "joint_counts.csv", index=False)
    pd.crosstab(combined.recording_id, combined.verification_status).to_csv(folder / "status_counts.csv")
    warnings = []
    for recording in ("s03", "s04", "s11"):
        rows = previous.loc[previous.recording_id.eq(recording)]
        events = pd.read_csv(f"results/synchronization/{recording}_events.csv")
        fixes = events.loc[events.code.eq(99), "sample"].to_numpy()
        indices = np.searchsorted(fixes, rows.onset_sample) - 1
        interval = np.full(len(rows), np.nan)
        valid = indices >= 0
        interval[valid] = (rows.onset_sample.to_numpy()[valid] - fixes[indices[valid]]) / 1024
        log = parse_log(args.data / "Data/raw" / f"{recording}_main_log.txt")
        log = log.loc[log.session.eq(log.session.max())]
        joined = rows.merge(log, on=["blockNo", "trialNo"], validate="one_to_one")
        seeds = joined.dropna(subset=["FEED_ON"])
        offset = (seeds.feedback_sample / 1024 - seeds.FEED_ON).median()
        feedback = events.loc[events.code.eq(101), "sample"].to_numpy() / 1024
        slope, offset = fit_clock(seeds.FEED_ON.to_numpy(), feedback, offset)
        flagged = rows.loc[~((interval >= .2) & (interval <= .9))].merge(
            log, on=["blockNo", "trialNo"], validate="one_to_one")
        for row in flagged.itertuples():
            predicted_fix = (slope * row.FIX_ON + offset) * 1024
            distance = abs(fixes - predicted_fix).min()
            warnings.append({"recording_id": recording, "source_row": row.source_row,
                             "onset_sample": row.onset_sample,
                             "nearest_fixation_log_difference_ms": distance / 1024 * 1000,
                             "fixation_verified": distance <= .020 * 1024})
    pd.DataFrame(warnings).to_csv(folder / "fixation_warnings.csv", index=False)
    print(summary.to_string())
    print("Eligible total:", int(summary.eligible.sum()), "Errors:", len(errors))


if __name__ == "__main__":
    main()
