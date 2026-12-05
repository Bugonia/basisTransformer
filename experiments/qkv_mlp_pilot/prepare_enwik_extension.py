"""Extract extra training bytes from enwik9, beyond the enwik8 holdout."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path


ENWIK9_SHA1 = "2996e86fb978f93cca8f566cc56998923e7fe581"
CHUNK_SIZE = 8 * 1024 * 1024
PAGE_START = b"\n  <page>"


def prepare(archive, enwik8, output, size):
    reference = enwik8.read_bytes()
    if len(reference) != 100_000_000:
        raise ValueError("Expected exactly 100,000,000 bytes in enwik8")

    source_hash = hashlib.sha1()
    extra_hash = hashlib.sha256()
    temporary = output.with_suffix(output.suffix + ".part")
    with zipfile.ZipFile(archive) as bundle, bundle.open("enwik9") as source:
        if bundle.getinfo("enwik9").file_size != 1_000_000_000:
            raise ValueError("Unexpected enwik9 size")
        prefix = source.read(len(reference))
        if prefix != reference:
            raise ValueError("The first 100,000,000 bytes of enwik9 differ from enwik8")
        source_hash.update(prefix)

        chunk = source.read(CHUNK_SIZE)
        boundary = chunk.find(PAGE_START)
        if boundary < 0:
            raise ValueError("Could not locate the first complete Wikipedia page after enwik8")
        extra_start = len(reference) + boundary + 1
        remaining = size
        with temporary.open("wb") as target:
            while chunk:
                source_hash.update(chunk)
                payload = chunk[boundary + 1 :][:remaining]
                target.write(payload)
                extra_hash.update(payload)
                remaining -= len(payload)
                boundary = -1
                chunk = source.read(CHUNK_SIZE)

    if remaining or source_hash.hexdigest() != ENWIK9_SHA1:
        raise ValueError("Incomplete extension or enwik9 checksum mismatch")
    temporary.replace(output)
    metadata = {
        "source": "https://mattmahoney.net/dc/enwik9.zip",
        "enwik9_sha1": source_hash.hexdigest(),
        "enwik8_sha256": hashlib.sha256(reference).hexdigest(),
        "extra_sha256": extra_hash.hexdigest(),
        "extra_start_in_enwik9": extra_start,
        "extra_end_in_enwik9_exclusive": extra_start + size,
        "extra_bytes": size,
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--enwik8", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--bytes", type=int, default=180_000_000)
    args = parser.parse_args()
    if args.bytes < 1:
        parser.error("--bytes must be positive")
    prepare(args.archive, args.enwik8, args.output, args.bytes)
