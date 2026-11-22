"""Unit tests for asl_live.smoothing.

No camera, model or network is needed. Usage (from the project root):
    .\\venv311\\Scripts\\python.exe -m asl_live.test_smoothing
"""
import sys
from pathlib import Path

# Allow both "python -m asl_live.test_smoothing" and direct execution.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from asl_live import config
from asl_live.smoothing import clean_words, smooth


def main():
    # clean_words: only consecutive duplicates are removed.
    assert clean_words([]) == []
    assert clean_words(["hello"]) == ["hello"]
    assert clean_words(["hello", "hello", "hello"]) == ["hello"]
    assert clean_words(["hello", "yes", "yes", "hello"]) == [
        "hello", "yes", "hello"
    ]
    assert clean_words(["no", "no", "water", "water", "no"]) == [
        "no", "water", "no"
    ]

    # smooth: no words gives no subtitle.
    assert smooth([]) == ""

    # smooth: one-word phrases and punctuation.
    assert smooth(["hello"]) == "Hello!"
    assert smooth(["thankyou"]) == "Thank you!"
    assert smooth(["yes"]) == "Yes."
    assert smooth(["no"]) == "No."
    assert smooth(["water"]) == "Water."

    # smooth: consecutive duplicates are cleaned before the phrase table.
    assert smooth(["no", "no", "no"]) == "No."
    assert smooth(["yes", "yes", "water"]) == "Yes, water please."

    # The longest phrase wins: ("yes", "water") beats ("yes",).
    assert smooth(["yes", "water"]) == "Yes, water please."
    assert smooth(["yes"]) == "Yes."

    # A temporary table can be passed in, which is how new phrases are tested.
    custom = {("water", "help"): "I need water"}
    assert smooth(["water", "help"], phrases=custom) == "I need water."

    # Capitalisation and question mark.
    assert smooth(["what"]) == "What?"
    assert smooth(["what", "water"]) == "What water?"

    # Unknown words fall back to themselves.
    assert smooth(["book"]) == "Book."

    # The real config has the five starter phrases for DEMO_VOCAB.
    assert len(config.PHRASES) >= 5
    assert ("hello",) in config.PHRASES
    assert ("thankyou",) in config.PHRASES
    assert ("yes",) in config.PHRASES
    assert ("no",) in config.PHRASES
    assert ("yes", "water") in config.PHRASES

    print("All smoothing tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
