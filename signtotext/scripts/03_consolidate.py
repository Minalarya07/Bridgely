#!/usr/bin/env python3
"""Merge selected Hugging Face clips with the local archive.

Hugging Face supplies one word clip per gloss. The archive fills word gaps
and contributes the alphabet and the sentence clips. Broken videos are left
out. mapping.csv is the lookup table for the player.
"""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path("/Users/nischalpoudel/Downloads/archive")
SELECTION = ROOT / "dataset" / "hf_selection.csv"
MIRROR = ROOT / "dataset" / "hf_mirror"
OUT = ROOT / "dataset" / "consolidated"
MAPPING = OUT / "mapping.csv"


def lookup_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def sentence_key(text: str) -> str:
    text = lookup_key(text)
    return text.strip(" .?!\"'")


def safe_name(gloss: str, used: set[str]) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]', "", gloss).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        cleaned = "untitled"
    stem = cleaned
    number = 2
    while f"{stem}.mp4".lower() in used:
        stem = f"{cleaned} ({number})"
        number += 1
    filename = f"{stem}.mp4"
    used.add(filename.lower())
    return filename


def playable(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 5_000:
        return False
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    duration = result.stdout.strip()
    return result.returncode == 0 and duration not in {"", "N/A"}


def place(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() or dest.is_symlink():
        dest.unlink()
    try:
        os.link(src, dest)
    except OSError:
        shutil.copy2(src, dest)


def main() -> int:
    if OUT.exists():
        shutil.rmtree(OUT)
    words = OUT / "words"
    letters = OUT / "letters"
    sentences = OUT / "sentences"
    for folder in (words, letters, sentences):
        folder.mkdir(parents=True)

    used_word_names: set[str] = set()
    rows: list[dict[str, str]] = []
    seen_words: set[str] = set()
    hf_ok = hf_bad = 0

    selection = list(csv.DictReader(SELECTION.open(encoding="utf-8")))
    print(f"checking {len(selection)} huggingface clips", flush=True)
    for index, item in enumerate(selection, start=1):
        src = MIRROR / item["repo_path"]
        if not playable(src):
            hf_bad += 1
            continue
        filename = safe_name(item["gloss"], used_word_names)
        place(src, words / filename)
        rows.append(
            {
                "category": "word",
                "lookup_key": item["lookup_key"],
                "display_text": item["gloss"],
                "video_path": f"words/{filename}",
                "source": "huggingface",
                "source_file": item["repo_path"],
            }
        )
        seen_words.add(item["lookup_key"])
        hf_ok += 1
        if index % 400 == 0:
            print(f"huggingface {index}/{len(selection)}", flush=True)

    archive_added = archive_overlap = archive_bad = 0
    word_dir = ARCHIVE / "ASL_Sign" / "words"
    print("checking archive words", flush=True)
    for src in sorted(word_dir.glob("*.mp4")):
        key = lookup_key(src.stem)
        if key in seen_words:
            archive_overlap += 1
            continue
        if not playable(src):
            archive_bad += 1
            continue
        filename = safe_name(src.stem, used_word_names)
        place(src, words / filename)
        rows.append(
            {
                "category": "word",
                "lookup_key": key,
                "display_text": src.stem,
                "video_path": f"words/{filename}",
                "source": "archive",
                "source_file": str(src.relative_to(ARCHIVE)),
            }
        )
        seen_words.add(key)
        archive_added += 1

    letter_ok = letter_bad = 0
    for src in sorted((ARCHIVE / "ASL_Sign" / "letters").glob("*.mp4")):
        match = re.match(r"([a-z])-abc\.mp4$", src.name, re.IGNORECASE)
        if not match or not playable(src):
            letter_bad += 1
            continue
        letter = match.group(1).lower()
        filename = f"{letter}.mp4"
        place(src, letters / filename)
        rows.append(
            {
                "category": "letter",
                "lookup_key": letter,
                "display_text": letter.upper(),
                "video_path": f"letters/{filename}",
                "source": "archive",
                "source_file": str(src.relative_to(ARCHIVE)),
            }
        )
        letter_ok += 1

    sentence_text = json.loads((ARCHIVE / "mapping.txt").read_text(encoding="utf-8"))
    sentence_ok = sentence_bad = 0
    for sentence_id, text in sentence_text.items():
        src = ARCHIVE / "ASL_Sign" / "sentences" / f"{sentence_id}.mp4"
        if not playable(src):
            sentence_bad += 1
            continue
        filename = f"{sentence_id}.mp4"
        place(src, sentences / filename)
        rows.append(
            {
                "category": "sentence",
                "lookup_key": sentence_key(text),
                "display_text": text,
                "video_path": f"sentences/{filename}",
                "source": "archive",
                "source_file": f"ASL_Sign/sentences/{filename}",
            }
        )
        sentence_ok += 1

    fieldnames = [
        "category",
        "lookup_key",
        "display_text",
        "video_path",
        "source",
        "source_file",
    ]
    with MAPPING.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(
        f"words huggingface={hf_ok} bad={hf_bad} "
        f"archive_added={archive_added} archive_overlap={archive_overlap} "
        f"archive_bad={archive_bad}",
        flush=True,
    )
    print(
        f"letters={letter_ok} bad={letter_bad} "
        f"sentences={sentence_ok} bad={sentence_bad}",
        flush=True,
    )
    print(f"mapping rows {len(rows)} -> {MAPPING}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
