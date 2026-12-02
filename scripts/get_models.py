"""Download the two ChronoGPT 1999 checkpoints at the pinned revisions and verify them.

Usage: python scripts/get_models.py [--dest data/raw]
Each checkpoint is ~7.4 GB (float32). sha256 values are the Git-LFS object ids of the
files used on 29 Nov 2026.
"""
import argparse
import hashlib
from pathlib import Path

from huggingface_hub import snapshot_download

MODELS = {
    "chrono-gpt-instruct-v1-19991231": {
        "repo": "manelalab/chrono-gpt-instruct-v1-19991231",
        "revision": "297f9ba7262dc86e71084ba214f4ee05a891c638",
        "sha256": "4f05a2ad38bd0068e5da2a90e857d9dcf06cdc1c2c0caecf4d1d2422e316c24f",
    },
    "chrono-gpt-v1-19991231": {
        "repo": "manelalab/chrono-gpt-v1-19991231",
        "revision": "45d6568340081add5c5b1444feb17a94b8f8199d",
        "sha256": "233f9c2d25269ced28f665c66cf9321cc4ac41d54d9c08b2c58a6d667ee64b37",
    },
}


def sha256(p, chunk=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="data/raw")
    ap.add_argument("--only", default="", help="comma list of model names")
    a = ap.parse_args()
    for name, m in MODELS.items():
        if a.only and name not in a.only.split(","):
            continue
        d = Path(a.dest) / name
        snapshot_download(m["repo"], revision=m["revision"], local_dir=d)
        got = sha256(d / "pytorch_model.bin")
        status = "OK" if got == m["sha256"] else f"MISMATCH (got {got})"
        print(f"{name}: {status}")


if __name__ == "__main__":
    main()
