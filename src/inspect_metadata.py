"""Inventory BayEst-01 recordings and validate behavioral labels."""

import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Dataset data directory")
    parser.add_argument("--output", type=Path, default=Path("results/metadata"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    tables = []
    inventory = []
    for path in sorted((args.data / "Data").glob("s[0-9][0-9]_bhv_data.txt")):
        table = pd.read_csv(path, sep="\t")
        recording_id = path.name[:3]
        eeg_path = args.data / "EEG" / "raw" / f"{recording_id}_eeg.bdf"
        table.insert(0, "recording_id", recording_id)
        table.insert(1, "source_row", range(len(table)))
        table["stimulus_label"] = table["diffOri"].map(lambda x: "left" if x < 0 else "right" if x > 0 else None)
        table["choice_label"] = table["response"].where(table["response"].isin(["left", "right"]))
        table["label_valid"] = table["stimulus_label"].notna() & table["choice_label"].notna()
        table["error_agrees"] = table["label_valid"] & (
            (table["stimulus_label"] != table["choice_label"]) == table["error"].eq(1)
        )
        table["behavior_eligible"] = (
            table["error_agrees"]
            & table["goodTrials"].eq(1)
            & table["RT"].gt(0)
            & table["RT"].le(2)
            & (recording_id != "s09")
        )
        inventory.append({
            "recording_id": recording_id,
            "eeg_present": eeg_path.is_file(),
            "eeg_bytes": eeg_path.stat().st_size if eeg_path.is_file() else 0,
            "behavior_rows": len(table),
            "eligible_rows": int(table["behavior_eligible"].sum()),
            "label_disagreements": int((table["label_valid"] & ~table["error_agrees"]).sum()),
            "duplicate_trial_keys": int(table.duplicated(["blockNo", "trialNo"]).sum()),
        })
        tables.append(table)

    if not tables:
        raise ValueError("No matching behavioral files found")
    trials = pd.concat(tables, ignore_index=True)
    trials.to_csv(args.output / "trials.csv", index=False)
    pd.DataFrame(inventory).to_csv(args.output / "inventory.csv", index=False)
    eligible = trials.loc[trials["behavior_eligible"]]
    counts = eligible.groupby(["recording_id", "stimulus_label", "choice_label"]).size()
    counts.rename("trials").reset_index().to_csv(args.output / "joint_counts.csv", index=False)
    print(f"Recordings: {len(inventory)}")
    print(f"Behavioral rows: {len(trials)}")
    print(f"Provisionally eligible rows: {len(eligible)}")
    print(f"Incorrect eligible rows: {int(eligible['error'].sum())}")
    print(f"Label disagreements: {sum(item['label_disagreements'] for item in inventory)}")
    print(f"Duplicate trial keys: {sum(item['duplicate_trial_keys'] for item in inventory)}")


if __name__ == "__main__":
    main()
