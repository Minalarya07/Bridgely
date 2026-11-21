#!/usr/bin/env python3
"""Download the one selected video per gloss from Hugging Face."""

from __future__ import annotations

import csv
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "ZahidYasinMittha/American-Sign-Language-Dataset"
ROOT = Path(__file__).resolve().parents[1]
SELECTION = ROOT / "dataset" / "hf_selection.csv"
DEST = ROOT / "dataset" / "hf_mirror"
FAILURES = ROOT / "dataset" / "hf_download_failures.csv"
WORKERS = 6


def download_one(row: dict[str, str]) -> tuple[str, str, str]:
    repo_path = row["repo_path"]
    expected = int(row["size_bytes"])
    target = DEST / repo_path
    if target.is_file() and target.stat().st_size == expected:
        return repo_path, "skip", ""
    try:
        hf_hub_download(
            repo_id=REPO,
            filename=repo_path,
            repo_type="dataset",
            local_dir=str(DEST),
        )
    except Exception as exc:  # network and hub errors are reported per file
        return repo_path, "fail", str(exc)
    if not target.is_file() or target.stat().st_size < 30_000:
        return repo_path, "fail", "downloaded file missing or too small"
    return repo_path, "ok", ""


def main() -> int:
    rows = list(csv.DictReader(SELECTION.open(encoding="utf-8")))
    DEST.mkdir(parents=True, exist_ok=True)
    ok = skip = fail = 0
    failures: list[tuple[str, str]] = []
    print(f"downloading {len(rows)} clips into {DEST}", flush=True)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(download_one, row) for row in rows]
        for done, future in enumerate(as_completed(futures), start=1):
            repo_path, status, error = future.result()
            if status == "ok":
                ok += 1
            elif status == "skip":
                skip += 1
            else:
                fail += 1
                failures.append((repo_path, error))
                print(f"FAIL {repo_path}: {error}", flush=True)
            if done % 50 == 0 or done == len(rows):
                print(
                    f"{done}/{len(rows)} ok={ok} skip={skip} fail={fail}",
                    flush=True,
                )

    with FAILURES.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["repo_path", "error"])
        writer.writerows(failures)
    print(f"finished ok={ok} skip={skip} fail={fail}", flush=True)
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
