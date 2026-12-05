"""Prepare enwik9 training bytes while preserving both existing holdouts."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path


CHUNK_BYTES = 8 * 1024 * 1024


def find_next_page(source, offset):
    source.seek(offset)
    marker = source.read(CHUNK_BYTES).find(b"\n  <page>")
    if marker < 0:
        raise ValueError(f"Cannot locate a Wikipedia page boundary after {offset}")
    return offset + marker + 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--enwik8", required=True, type=Path)
    parser.add_argument("--holdout-metadata", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    holdout = json.loads(args.holdout_metadata.read_text())
    base = args.enwik8.read_bytes()
    if len(base) != 100_000_000:
        raise ValueError("Expected the original 100 MB of enwik8")
    temporary = args.output.with_suffix(".bin.part")
    archive_hash = hashlib.sha1()
    output_hash = hashlib.sha256()
    intervals = []
    with zipfile.ZipFile(args.archive) as archive:
        member_size = archive.getinfo("enwik9").file_size
        if member_size != 1_000_000_000:
            raise ValueError("Expected the original 1 GB of enwik9")
        with archive.open("enwik9") as source:
            start = find_next_page(source, len(base))
            for segment in holdout["segments"]:
                end = segment["start"]
                if not start < end < segment["end_exclusive"]:
                    raise ValueError("Holdout byte intervals overlap or are out of order")
                intervals.append((start, end))
                start = find_next_page(source, segment["end_exclusive"])
            intervals.append((start, member_size))
        with archive.open("enwik9") as source, temporary.open("wb") as target:
            prefix = source.read(len(base))
            if prefix != base:
                raise ValueError("enwik8 must be the exact enwik9 prefix")
            archive_hash.update(prefix)
            offset = len(prefix)
            while chunk := source.read(CHUNK_BYTES):
                archive_hash.update(chunk)
                stop = offset + len(chunk)
                for begin, end in intervals:
                    left, right = max(offset, begin), min(stop, end)
                    if left < right:
                        part = chunk[left - offset:right - offset]
                        target.write(part)
                        output_hash.update(part)
                offset = stop
    if archive_hash.hexdigest() != holdout["enwik9_sha1"]:
        raise ValueError("enwik9 archive checksum mismatch")
    extra_bytes = sum(end - start for start, end in intervals)
    if temporary.stat().st_size != extra_bytes:
        raise ValueError("Incomplete corpus write")
    extra_seams = []
    offset = 0
    for start, end in intervals[:-1]:
        offset += end - start
        extra_seams.append(offset)
    temporary.replace(args.output)
    metadata = {
        "source": holdout["source"], "enwik9_sha1": archive_hash.hexdigest(),
        "enwik8_sha256": hashlib.sha256(base).hexdigest(),
        "extra_sha256": output_hash.hexdigest(), "extra_bytes": extra_bytes,
        "extra_seams": extra_seams, "enwik9_training_intervals": [[0, 90_000_000], *intervals],
        "holdout": holdout,
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
