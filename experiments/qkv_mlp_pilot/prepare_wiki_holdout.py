"""Extract five held-out enwik9 segments beyond both training corpora."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path


ANCHORS = (300_000_000, 450_000_000, 600_000_000, 750_000_000, 900_000_000)
SEGMENT_SIZE = 1_000_000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--train-metadata", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    training = json.loads(args.train_metadata.read_text())
    if training["extra_end_in_enwik9_exclusive"] > ANCHORS[0]:
        raise ValueError("The first holdout anchor overlaps the training corpus")
    args.output.mkdir(parents=True, exist_ok=False)
    segments = []
    with zipfile.ZipFile(args.archive) as archive, archive.open("enwik9") as source:
        for anchor in ANCHORS:
            source.seek(anchor)
            window = source.read(2 * SEGMENT_SIZE)
            boundary = window.find(b"\n  <page>")
            if boundary < 0 or boundary + 1 + SEGMENT_SIZE > len(window):
                raise ValueError(f"No complete holdout segment near byte {anchor}")
            start = anchor + boundary + 1
            segment = window[boundary + 1 : boundary + 1 + SEGMENT_SIZE]
            name = f"enwik9-{anchor // 1_000_000}m"
            (args.output / f"{name}.bin").write_bytes(segment)
            segments.append({"name": name, "start": start, "end_exclusive": start + len(segment),
                             "sha256": hashlib.sha256(segment).hexdigest()})
    metadata = {"source": training["source"], "enwik9_sha1": training["enwik9_sha1"],
                "training_end_exclusive": training["extra_end_in_enwik9_exclusive"],
                "segments": segments}
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
