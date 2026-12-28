"""Screen s02 and s17 for exact duplicate raw EEG segments."""
import argparse
import hashlib
from pathlib import Path

import numpy as np


def first_channel(path):
    with path.open("rb") as stream:
        header = stream.read(256)
        signals = int(header[252:256])
        header_size = int(header[184:192])
        records = int(header[236:244])
        signal_header = stream.read(header_size - 256)
    samples = [int(signal_header[216 * signals + 8*i:216 * signals + 8*i + 8])
               for i in range(signals)]
    data = np.memmap(path, dtype=np.uint8, mode="r", offset=header_size,
                     shape=(records, sum(samples) * 3))
    return data[:, :samples[0] * 3].copy().tobytes(), samples[0] * 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    folder = args.data / "EEG" / "raw"
    reference, width = first_channel(folder / "s02_eeg.bdf")
    target, target_width = first_channel(folder / "s17_eeg.bdf")
    matches = []
    for start in range(0, len(target) - target_width + 1, target_width):
        segment = target[start:start + target_width]
        position = reference.find(segment[:48])
        if position >= 0 and reference[position:position + target_width] == segment:
            matches.append((start // 3, position // 3))
    print("Exact one-second first-channel matches:", len(matches))
    print("s02 SHA256:", hashlib.sha256(reference).hexdigest())
    print("s17 SHA256:", hashlib.sha256(target).hexdigest())
    print("First matching sample pairs:", matches[:10])


if __name__ == "__main__":
    main()
