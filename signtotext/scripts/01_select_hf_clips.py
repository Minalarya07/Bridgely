#!/usr/bin/env python3
"""List the Hugging Face ASL repo and choose one video per gloss.

The CSV in the repo does not match the uploaded filenames. Each file is
named part_N/<id>-<GLOSS>.mp4, so the gloss is taken from the filename.
"""

from __future__ import annotations

import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

from huggingface_hub import list_repo_tree

REPO = "ZahidYasinMittha/American-Sign-Language-Dataset"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dataset" / "hf_selection.csv"
MIN_BYTES = 30_000
NAME_RE = re.compile(r"^part_\d+/(\d+)-(.+)\.mp4$", re.IGNORECASE)
AUG_RE = re.compile(r"_aug_\d+\.mp4$", re.IGNORECASE)
VIDEO_N_RE = re.compile(r"_video_\d+$", re.IGNORECASE)
STAMP_RE = re.compile(r"_20\d{6}_\d+(?:_\d+)?$")
TRAILING_N_RE = re.compile(r"_\d+$")
DICT_RE = re.compile(r"\s*•\s*ASL Dictionary$", re.IGNORECASE)


def lookup_key(gloss: str) -> str:
    return re.sub(r"\s+", " ", gloss.strip().lower())


def gloss_from_plain_name(filename: str) -> str | None:
    """Turn pear_video_0.mp4 or pear_5.mp4 into pear. Skip augmented copies."""
    if AUG_RE.search(filename):
        return None
    stem = filename[:-4]
    stem = DICT_RE.sub("", stem).strip()
    stem = STAMP_RE.sub("", stem)
    stem = VIDEO_N_RE.sub("", stem)
    stem = TRAILING_N_RE.sub("", stem).strip(" _-")
    return stem or None


def main() -> int:
    primary: dict[str, list[tuple[str, str, int]]] = defaultdict(list)
    backup: dict[str, list[tuple[str, str, int]]] = defaultdict(list)
    scanned = 0
    skipped = 0

    print(f"listing {REPO}", flush=True)
    for item in list_repo_tree(REPO, repo_type="dataset", recursive=True):
        path = getattr(item, "path", "") or ""
        if not path.lower().endswith(".mp4"):
            continue
        scanned += 1
        size = int(getattr(item, "size", 0) or 0)
        match = NAME_RE.match(path)
        if match:
            gloss = match.group(2).strip()
            primary[lookup_key(gloss)].append((gloss, path, size))
        else:
            filename = path.rsplit("/", 1)[-1]
            gloss = gloss_from_plain_name(filename)
            if gloss is None:
                skipped += 1
            else:
                backup[lookup_key(gloss)].append((gloss, path, size))
        if scanned % 10000 == 0:
            print(
                f"scanned {scanned} videos, {len(primary)} id glosses, "
                f"{len(backup)} plain glosses",
                flush=True,
            )

    groups = primary
    filled = 0
    for key, rows in backup.items():
        if key not in groups:
            groups[key] = rows
            filled += 1

    OUT.parent.mkdir(parents=True, exist_ok=True)
    chosen = 0
    too_small = 0
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["lookup_key", "gloss", "repo_path", "size_bytes", "candidates"],
        )
        writer.writeheader()
        for key in sorted(groups):
            usable = [row for row in groups[key] if row[2] >= MIN_BYTES]
            if not usable:
                too_small += 1
                continue
            usable.sort(key=lambda row: row[2])
            gloss, path, size = usable[len(usable) // 2]
            writer.writerow(
                {
                    "lookup_key": key,
                    "gloss": gloss,
                    "repo_path": path,
                    "size_bytes": size,
                    "candidates": len(groups[key]),
                }
            )
            chosen += 1

    print(
        f"scanned {scanned} videos, skipped {skipped} augmented names, "
        f"filled {filled} glosses from plain filenames, chose {chosen}, "
        f"dropped {too_small} tiny-only glosses",
        flush=True,
    )
    print(f"wrote {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
