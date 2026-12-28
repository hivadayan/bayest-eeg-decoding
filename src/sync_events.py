"""Reconcile BayEst-01 behavioral rows with BDF status events."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def read_status_events(path):
    """Read low eight trigger bits directly from the BDF status channel."""
    with path.open("rb") as stream:
        header = stream.read(256)
        signals = int(header[252:256])
        header_size = int(header[184:192])
        records = int(header[236:244])
        duration = float(header[244:252])
        signal_header = stream.read(header_size - 256)
    labels = [signal_header[i * 16:(i + 1) * 16].decode("ascii").strip() for i in range(signals)]
    samples = [int(signal_header[216 * signals + 8 * i:216 * signals + 8 * i + 8]) for i in range(signals)]
    index = labels.index("Status")
    rate = samples[index] / duration
    data = np.memmap(path, dtype=np.uint8, mode="r", offset=header_size,
                     shape=(records, sum(samples) * 3))
    start = sum(samples[:index]) * 3
    status = np.array(data[:, start:start + samples[index] * 3:3]).reshape(-1)
    changes = np.flatnonzero(status != np.r_[0, status[:-1]])
    changes = changes[status[changes] != 0]
    return pd.DataFrame({"sample": changes, "code": status[changes]}), rate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/synchronization"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv("results/metadata/trials.csv")
    reports = []
    for path in sorted((args.data / "EEG" / "raw").glob("s[0-9][0-9]_eeg.bdf")):
        recording = path.name[:3]
        events, rate = read_status_events(path)
        events.to_csv(args.output / f"{recording}_events.csv", index=False)
        trials = metadata.loc[metadata.recording_id.eq(recording)].copy()
        core = events.loc[events.code.isin([99, 100, 101])].reset_index(drop=True)
        reports.append({
            "recording_id": recording, "sampling_hz": rate, "behavior_rows": len(trials),
            "fixations": int(core.code.eq(99).sum()), "onsets": int(core.code.eq(100).sum()),
            "feedback": int(core.code.eq(101).sum()),
        })
    pd.DataFrame(reports).to_csv(args.output / "event_inventory.csv", index=False)
    print(pd.DataFrame(reports).to_string(index=False))


if __name__ == "__main__":
    main()
