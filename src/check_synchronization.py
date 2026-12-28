"""Summarize synchronization quality and assemble trial metadata."""
from pathlib import Path

import pandas as pd
import numpy as np


def main():
    folder = Path("results/synchronization")
    matched = pd.read_csv(folder / "matched_trials.csv")
    metadata = pd.read_csv("results/metadata/trials.csv")
    checks = []
    for recording, rows in matched.groupby("recording_id"):
        events = pd.read_csv(folder / f"{recording}_events.csv")
        fixations = events.loc[events.code.eq(99), "sample"].to_numpy()
        onset = rows.onset_sample.to_numpy()
        index = np.searchsorted(fixations, onset, side="left") - 1
        interval = np.full(len(rows), np.nan)
        valid = index >= 0
        interval[valid] = (onset[valid] - fixations[index[valid]]) / 1024
        checks.append({
            "recording_id": recording,
            "fixation_interval_outside_0_2_to_0_9s": int((~((interval >= .2) & (interval <= .9))).sum()),
            "median_timing_difference_ms": rows.timing_difference_s.median() * 1000,
            "max_absolute_timing_difference_ms": rows.timing_difference_s.abs().max() * 1000,
        })
    pd.DataFrame(checks).to_csv(folder / "timing_checks.csv", index=False)
    synchronized = metadata.merge(matched.drop(columns="behavior_eligible"),
                                  on=["recording_id", "source_row"], validate="one_to_one")
    synchronized.to_csv(folder / "synchronized_trials.csv", index=False)
    eligible = synchronized.loc[synchronized.behavior_eligible]
    counts = eligible.groupby(["recording_id", "stimulus_label", "choice_label"]).size()
    counts.rename("trials").reset_index().to_csv(folder / "joint_counts.csv", index=False)
    print(f"Matched trials: {len(synchronized)}")
    print(f"Behaviorally eligible matched trials: {len(eligible)}")
    print(f"Eligible errors: {int(eligible.error.sum())}")
    print("Fixation interval flags:", sum(c["fixation_interval_outside_0_2_to_0_9s"] for c in checks))


if __name__ == "__main__":
    main()
