"""Text buffer, undo, and frequency-ranked word completion."""

from __future__ import annotations

import re
from pathlib import Path

QUICK_PHRASES = ("Yes", "No", "Help", "Water", "Thanks", "Please")
_PREFIX = re.compile(r"[A-Za-z]+$")


def load_word_list(path: Path) -> list[str]:
    words: list[str] = []
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        word = line.split("#", 1)[0].strip().lower()
        if not word or word in seen:
            continue
        if not word.isalpha():
            continue
        seen.add(word)
        words.append(word)
    return words


def completions(words: list[str], prefix: str, limit: int = 6) -> list[str]:
    """First matches win. `words` must already be ranked by frequency."""
    prefix = prefix.lower()
    if not prefix:
        return []
    found: list[str] = []
    for word in words:
        if word.startswith(prefix) and word != prefix:
            found.append(word)
            if len(found) >= limit:
                break
    return found


class TextEngine:
    def __init__(self, words: list[str]):
        self.words = words
        self.text = ""
        self._undo: list[str] = []

    def current_prefix(self) -> str:
        match = _PREFIX.search(self.text)
        return match.group(0) if match else ""

    def _at_sentence_start(self) -> bool:
        stripped = self.text.rstrip()
        return stripped == "" or stripped.endswith((".", "!", "?"))

    def _snapshot(self) -> None:
        self._undo.append(self.text)
        if len(self._undo) > 50:
            self._undo.pop(0)

    def insert_char(self, ch: str) -> None:
        self._snapshot()
        if ch.isalpha() and self._at_sentence_start():
            ch = ch.upper()
        self.text += ch

    def insert_space(self) -> None:
        if self.text.endswith(" ") or self.text == "":
            return
        self._snapshot()
        self.text += " "

    def insert_word(self, word: str) -> None:
        self._snapshot()
        prefix = self.current_prefix()
        if prefix:
            self.text = self.text[: -len(prefix)]
        if word[:1].isalpha() and self._at_sentence_start():
            word = word[:1].upper() + word[1:]
        self.text += word + " "

    def insert_phrase(self, phrase: str) -> None:
        self._snapshot()
        if self.text and not self.text.endswith(" "):
            self.text += " "
        self.text += phrase + " "

    def backspace(self) -> None:
        if not self.text:
            return
        self._snapshot()
        self.text = self.text[:-1]

    def undo(self) -> None:
        if not self._undo:
            return
        self.text = self._undo.pop()

    def suggestions(self) -> tuple[list[str], str]:
        """Return (labels, kind) where kind is 'phrase' or 'word'."""
        prefix = self.current_prefix()
        if not prefix:
            return list(QUICK_PHRASES), "phrase"
        labels = []
        for word in completions(self.words, prefix):
            if word[:1].isalpha() and self._at_sentence_start():
                labels.append(word[:1].upper() + word[1:])
            else:
                labels.append(word)
        return labels, "word"
