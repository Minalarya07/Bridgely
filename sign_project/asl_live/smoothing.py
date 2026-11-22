"""Rule-based grammar smoothing for the live ASL subtitles.

Pure functions only: no camera, no model, no network. live_app.py calls
smooth() on the words it has accepted; test_smoothing.py calls the same code.

The rules are deliberately simple:
  1. drop consecutive duplicate words (the same sign often fires twice),
  2. replace known word sequences with natural English (PHRASES in config.py,
     longest sequence first),
  3. join the result with spaces, capitalise the first letter, and end with
     "." or "?" or "!".

No language model is involved, so the output is predictable and testable.
"""
from . import config

# Words that turn a sentence into a question (lowercase model labels).
QUESTION_WORDS = {"what", "where", "who", "when", "why", "how", "which"}

# Words that make a sentence an exclamation. "please" is left out on purpose
# so "Yes, water please." keeps a full stop.
EXCLAMATION_WORDS = {"hello", "thankyou", "thanks", "sorry"}


def clean_words(words):
    """Return the words with consecutive duplicates removed.

    Only neighbours are compared, so ["no", "water", "no"] keeps both "no"s.
    """
    cleaned = []
    for word in words:
        if not cleaned or word != cleaned[-1]:
            cleaned.append(word)
    return cleaned


def _apply_phrases(words, phrases):
    """Replace the longest matching word tuples, scanning left to right."""
    # Longest first, so ("yes", "water") wins over ("yes",).
    ordered = sorted(phrases.items(), key=lambda item: -len(item[0]))
    pieces = []
    i = 0
    while i < len(words):
        for key, phrase in ordered:
            size = len(key)
            if size and tuple(words[i:i + size]) == key:
                pieces.append(phrase)
                i += size
                break
        else:
            pieces.append(words[i])
            i += 1
    return pieces


def _punctuation(words):
    """Choose the sentence ending from the words that were signed."""
    lowered = {word.lower() for word in words}
    if lowered & QUESTION_WORDS:
        return "?"
    if lowered & EXCLAMATION_WORDS:
        return "!"
    return "."


def smooth(words, phrases=None):
    """Turn a list of sign words into one readable sentence.

    Args:
        words: iterable of lowercase model labels, in signing order.
        phrases: optional phrase table; defaults to config.PHRASES. The tests
            use this to try a temporary table without editing config.py.

    Returns:
        A string such as "Yes, water please." or "" when there are no words.
    """
    words = clean_words(list(words))
    if not words:
        return ""

    table = config.PHRASES if phrases is None else phrases
    text = " ".join(piece for piece in _apply_phrases(words, table) if piece)
    if not text:
        return ""

    text = text[0].upper() + text[1:]
    if text[-1] not in ".?!":
        text += _punctuation(words)
    return text
