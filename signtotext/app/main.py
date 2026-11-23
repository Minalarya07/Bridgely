"""Text-to-sign HTTP API.

A frontend can:
  POST /api/plan   to see which clips will play
  GET  /api/sign?text=...   as the src of a <video> element
  POST /api/sign   with JSON {"text": "..."} for the same mp4
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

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


class SuggestIn(BaseModel):
    text: str = Field(default="", max_length=120)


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


@app.post("/api/suggest")
def suggest_words(body: SuggestIn) -> dict[str, object]:
    """Return conservative contextual suggestions from Gemini.

    The API key is read only from the backend environment. The browser sends
    only the active word/context, never a secret or the full application state.
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=503, detail="Gemini suggestions are not configured.")

    context = body.text.strip()
    if not context:
        return {"suggestions": []}

    prompt = f"""You are an assistive keyboard autocomplete engine.
Given this short typing context: {context!r}
Return exactly 3 simple, common English word suggestions.
Rules:
- If the final token is incomplete, complete that token.
- If the context ends with whitespace, suggest the most natural next words.
- Prefer everyday conversational words suitable for a Deaf/hearing communication app.
- Never return names, technical terms, slang, obscure words, or phrases.
- Return only a JSON array of uppercase words, with no markdown or explanation."""

    payload = json.dumps(
        {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
                "thinkingConfig": {"thinkingBudget": 0},
                "maxOutputTokens": 120,
            },
        }
    ).encode("utf-8")
    request = Request(
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.5-flash:generateContent?key={api_key}",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(request, timeout=8) as response:
            result = json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=502, detail="Gemini suggestions are unavailable.") from exc

    try:
        response_text = result["candidates"][0]["content"]["parts"][0]["text"]
        suggestions = json.loads(response_text)
        if not isinstance(suggestions, list):
            raise ValueError("Gemini returned a non-list")
        clean = [
            word.strip().upper()
            for word in suggestions
            if isinstance(word, str)
            and re.fullmatch(r"[A-Za-z][A-Za-z'-]*", word.strip())
        ]
    except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=502, detail="Gemini returned invalid suggestions.") from exc

    return {"suggestions": list(dict.fromkeys(clean))[:3]}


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
