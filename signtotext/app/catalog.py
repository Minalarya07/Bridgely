"""Resolve English text to clips in the consolidated dataset."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

MAX_PHRASE_TOKENS = 4
# English function words that are not signed as their own gloss.
# "a" also exists as a letter clip, which is the wrong sign for the article.
SKIP_TOKENS = frozenset({"a", "an", "the", "is", "am", "are", "was", "were", "be", "of"})


def normalize(text: str) -> str:
    text = text.lower().replace("\u2019", "").replace("'", "")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@dataclass(frozen=True)
class Segment:
    text: str
    category: str
    video_path: str

    def as_dict(self) -> dict[str, str]:
        return {
            "text": self.text,
            "category": self.category,
            "video_path": self.video_path,
        }


@dataclass(frozen=True)
class Plan:
    text: str
    normalized: str
    mode: str
    segments: tuple[Segment, ...]
    skipped: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "text": self.text,
            "normalized": self.normalized,
            "mode": self.mode,
            "segments": [segment.as_dict() for segment in self.segments],
            "skipped": list(self.skipped),
        }


class Catalog:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.words: dict[str, str] = {}
        self.letters: dict[str, str] = {}
        self.sentences: dict[str, str] = {}
        mapping = self.root / "mapping.csv"
        with mapping.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                key = normalize(row["lookup_key"])
                if not key:
                    continue
                category = row["category"]
                path = row["video_path"]
                if category == "word":
                    self.words.setdefault(key, path)
                elif category == "letter":
                    self.letters.setdefault(key, path)
                elif category == "sentence":
                    self.sentences.setdefault(key, path)

    def clip_file(self, relative: str) -> Path:
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root) or not path.is_file():
            raise FileNotFoundError(relative)
        return path

    def plan(self, text: str) -> Plan:
        normalized = normalize(text)
        if not normalized:
            return Plan(text=text, normalized="", mode="empty", segments=(), skipped=())

        sentence = self.sentences.get(normalized)
        if sentence:
            segment = Segment(text=normalized, category="sentence", video_path=sentence)
            return Plan(
                text=text,
                normalized=normalized,
                mode="sentence",
                segments=(segment,),
                skipped=(),
            )

        tokens = normalized.split(" ")
        segments: list[Segment] = []
        skipped: list[str] = []
        index = 0
        while index < len(tokens):
            matched = self._longest_word(tokens, index)
            if matched is not None:
                length, key, path = matched
                segments.append(Segment(text=key, category="word", video_path=path))
                index += length
                continue
            token = tokens[index]
            if token in SKIP_TOKENS:
                skipped.append(token)
            elif token.isalpha():
                spelled = self._fingerspell(token)
                if spelled:
                    segments.extend(spelled)
                else:
                    skipped.append(token)
            else:
                skipped.append(token)
            index += 1

        return Plan(
            text=text,
            normalized=normalized,
            mode="words",
            segments=tuple(segments),
            skipped=tuple(skipped),
        )

    def _longest_word(self, tokens: list[str], index: int) -> tuple[int, str, str] | None:
        upper = min(MAX_PHRASE_TOKENS, len(tokens) - index)
        for length in range(upper, 0, -1):
            key = " ".join(tokens[index : index + length])
            path = self.words.get(key)
            if path:
                return length, key, path
        return None

    def _fingerspell(self, token: str) -> list[Segment]:
        segments: list[Segment] = []
        for letter in token:
            path = self.letters.get(letter)
            if path is None:
                return []
            segments.append(Segment(text=letter, category="letter", video_path=path))
        return segments
