"""Match extracted EEG events to behavior using order and reaction timing."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def feedback_candidates(events, rate):
    candidates = []
    previous_feedback = -1
    onsets = events.loc[events.code.eq(100), "sample"].to_numpy()
    for row in events.loc[events.code.eq(101)].itertuples():
        start = np.searchsorted(onsets, previous_feedback, side="right")
        stop = np.searchsorted(onsets, row.sample, side="left")
        onset = int(onsets[start]) if stop - start == 1 else None
        candidates.append({
            "onset_sample": onset,
            "feedback_sample": row.sample,
            "duration": (row.sample - onset) / rate if onset is not None else np.nan,
        })
        previous_feedback = row.sample
    return pd.DataFrame(candidates)


def align_rows(reaction_times, durations, tolerance):
    """Align ordered sequences with gaps, using timing as the match cost."""
    n, m = len(reaction_times), len(durations)
    if n == m:
        return list(zip(range(n), range(m)))
    width = max(100, abs(n - m) + 20)
    costs = np.full((n + 1, m + 1), np.inf)
    moves = np.zeros((n + 1, m + 1), dtype=np.uint8)
    costs[0, :min(m, width) + 1] = np.arange(min(m, width) + 1)
    costs[:min(n, width) + 1, 0] = np.arange(min(n, width) + 1)
    moves[0, 1:] = 2
    moves[1:, 0] = 1
    for i in range(1, n + 1):
        for j in range(max(1, i - width), min(m, i + width) + 1):
            rt, duration = reaction_times[i - 1], durations[j - 1]
            if np.isfinite(rt) and np.isfinite(duration):
                match_cost = min(4.0, abs(rt - duration) / tolerance)
            else:
                match_cost = 0.9
            options = (costs[i - 1, j - 1] + match_cost,
                       costs[i - 1, j] + 1, costs[i, j - 1] + 1)
            move = int(np.argmin(options))
            costs[i, j] = options[move]
            moves[i, j] = move
    pairs = []
    i, j = n, m
    while i or j:
        move = moves[i, j]
        if move == 0:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif move == 1:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, default=Path("results/synchronization"))
    parser.add_argument("--tolerance", type=float, default=0.035)
    args = parser.parse_args()
    metadata = pd.read_csv("results/metadata/trials.csv")
    inventory = pd.read_csv(args.events / "event_inventory.csv")
    matched_tables, reports = [], []
    for record in inventory.itertuples():
        trials = metadata.loc[metadata.recording_id.eq(record.recording_id)].reset_index(drop=True)
        events = pd.read_csv(args.events / f"{record.recording_id}_events.csv")
        candidates = feedback_candidates(events, record.sampling_hz)
        pairs = align_rows(trials.RT.to_numpy(), candidates.duration.to_numpy(), args.tolerance)
        for trial_index, event_index in pairs:
            trial = trials.iloc[trial_index]
            event = candidates.iloc[event_index]
            if not np.isfinite(event.duration) or not np.isfinite(trial.RT):
                continue
            difference = event.duration - trial.RT
            if abs(difference) > args.tolerance:
                continue
            onset = int(event.onset_sample)
            matched_tables.append({
                "recording_id": record.recording_id, "source_row": trial.source_row,
                "onset_sample": onset, "feedback_sample": int(event.feedback_sample),
                "estimated_response_sample": onset + round(trial.RT * record.sampling_hz),
                "timing_difference_s": difference,
                "behavior_eligible": trial.behavior_eligible,
            })
        reports.append({"recording_id": record.recording_id, "behavior_rows": len(trials),
                        "feedback_events": len(candidates), "aligned_candidates": len(pairs)})
    matched = pd.DataFrame(matched_tables)
    matched.to_csv(args.events / "matched_trials.csv", index=False)
    report = pd.DataFrame(reports).merge(
        matched.groupby("recording_id").agg(matched=("source_row", "size"),
                                            eligible=("behavior_eligible", "sum")).reset_index(),
        on="recording_id", how="left")
    report.to_csv(args.events / "reconciliation.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
