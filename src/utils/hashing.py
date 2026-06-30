"""
hashing.py - File hashing utility.

Not currently called anywhere in the active pipeline. Kept as a small,
reusable utility for a likely future need: deduplicating PDFs (skip
re-processing a file that was already ingested under a different name) by
comparing content hashes rather than file names.
"""
import hashlib
from pathlib import Path


def compute_file_sha256(file_path: Path) -> str:
    """Computes the SHA-256 hash of a file, reading it in 64 KB chunks."""
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        for byte_block in iter(lambda: f.read(65536), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()
