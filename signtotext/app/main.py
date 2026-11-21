"""Text-to-sign HTTP API.

A frontend can:
  POST /api/plan   to see which clips will play
  GET  /api/sign?text=...   as the src of a <video> element
  POST /api/sign   with JSON {"text": "..."} for the same mp4
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from app.catalog import Catalog
from app.stitch import stitch

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset" / "consolidated"
CACHE = ROOT / "dataset" / "renders"
MAX_CLIPS = 80

catalog = Catalog(DATASET)
app = FastAPI(title="Text to sign", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class TextIn(BaseModel):
    text: str = Field(min_length=1, max_length=500)


def _plan_or_error(text: str):
    plan = catalog.plan(text)
    if not plan.normalized:
        raise HTTPException(status_code=400, detail="Enter some text to sign.")
    if not plan.segments:
        raise HTTPException(
            status_code=400,
            detail="None of those words are in the dataset.",
        )
    if len(plan.segments) > MAX_CLIPS:
        raise HTTPException(
            status_code=400,
            detail=f"That line needs more than {MAX_CLIPS} clips. Shorten it.",
        )
    return plan


def _video_response(text: str) -> FileResponse:
    plan = _plan_or_error(text)
    try:
        path = stitch(catalog, plan, CACHE)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=f"Missing clip: {exc}") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return FileResponse(
        path,
        media_type="video/mp4",
        filename="sign.mp4",
    )


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "ok": True,
        "words": len(catalog.words),
        "letters": len(catalog.letters),
        "sentences": len(catalog.sentences),
    }


@app.post("/api/plan")
def plan_sign(body: TextIn) -> dict[str, object]:
    """Return the clip sequence without stitching."""
    return _plan_or_error(body.text).as_dict()


@app.get("/api/sign")
def sign_get(text: str = Query(min_length=1, max_length=500)) -> FileResponse:
    """Stitch the clips and return one mp4. Use this as a video src."""
    return _video_response(text)


@app.post("/api/sign")
def sign_post(body: TextIn) -> FileResponse:
    """Same mp4 as GET /api/sign, with the text in a JSON body."""
    return _video_response(body.text)


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Text to sign</title>
  <style>
    body { font-family: system-ui, sans-serif; margin: 2rem auto; max-width: 42rem; padding: 0 1rem; }
    form { display: flex; gap: 0.5rem; }
    input { flex: 1; font: inherit; padding: 0.5rem; }
    button { font: inherit; padding: 0.5rem 0.8rem; }
    video { width: 100%; margin-top: 1rem; background: #111; }
    pre { white-space: pre-wrap; }
  </style>
</head>
<body>
  <h1>Text to sign</h1>
  <form id="form">
    <input id="text" name="text" value="hello thank you" maxlength="500" required>
    <button type="submit">Play</button>
  </form>
  <video id="player" controls playsinline></video>
  <pre id="plan"></pre>
  <script>
    const form = document.getElementById("form");
    const input = document.getElementById("text");
    const player = document.getElementById("player");
    const plan = document.getElementById("plan");
    form.addEventListener("submit", (event) => {
      event.preventDefault();
      const text = input.value.trim();
      player.src = "/api/sign?text=" + encodeURIComponent(text);
      player.play();
      fetch("/api/plan", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text })
      }).then((response) => response.json()).then((body) => {
        plan.textContent = JSON.stringify(body, null, 2);
      });
    });
  </script>
</body>
</html>
"""
