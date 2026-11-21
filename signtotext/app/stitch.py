"""Join resolved clips into one H.264 video."""

from __future__ import annotations

import hashlib
import subprocess
import threading
from pathlib import Path

from app.catalog import Catalog, Plan

WIDTH = 640
HEIGHT = 360
FPS = 30
_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def _lock_for(key: str) -> threading.Lock:
    with _locks_guard:
        lock = _locks.get(key)
        if lock is None:
            lock = threading.Lock()
            _locks[key] = lock
        return lock


def output_path(cache_dir: Path, plan: Plan) -> Path:
    identity = "|".join(segment.video_path for segment in plan.segments)
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20]
    return cache_dir / f"{digest}.mp4"


def stitch(catalog: Catalog, plan: Plan, cache_dir: Path) -> Path:
    if not plan.segments:
        raise ValueError("nothing to stitch")
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = output_path(cache_dir, plan)
    lock = _lock_for(dest.name)
    with lock:
        if dest.is_file() and dest.stat().st_size > 0:
            return dest
        sources = [catalog.clip_file(segment.video_path) for segment in plan.segments]
        partial = dest.with_suffix(".partial.mp4")
        _encode(sources, partial)
        partial.replace(dest)
        return dest


def _encode(sources: list[Path], dest: Path) -> None:
    filters: list[str] = []
    labels: list[str] = []
    for index, _source in enumerate(sources):
        label = f"v{index}"
        filters.append(
            f"[{index}:v]"
            f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease,"
            f"pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2:color=black,"
            f"setsar=1,fps={FPS},format=yuv420p"
            f"[{label}]"
        )
        labels.append(f"[{label}]")
    filters.append(f"{''.join(labels)}concat=n={len(sources)}:v=1:a=0[v]")
    command = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        *[arg for source in sources for arg in ("-i", str(source))],
        "-filter_complex",
        ";".join(filters),
        "-map",
        "[v]",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dest),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0 or not dest.is_file():
        detail = (result.stderr or "ffmpeg failed").strip()
        raise RuntimeError(detail[-800:])
