"""Index <-> word mapping for the 250-word ASL model.

The map is read directly from the provided samples.zip so the read-only
reference folder is never modified. Its keys are already in sorted order
("TV" first), which is exactly the order the training notebook used when it
encoded labels with sorted(train_df["sign"].unique()).
"""
import json
import zipfile

from .config import SAMPLES_ZIP

LABEL_MAP_MEMBER = "sign_to_prediction_index_map.json"


def _load_sign_map():
    with zipfile.ZipFile(SAMPLES_ZIP) as zf:
        with zf.open(LABEL_MAP_MEMBER) as f:
            mapping = json.load(f)
    indices = sorted(mapping.values())
    if indices != list(range(len(mapping))):
        raise ValueError("Label map indices are not contiguous from 0")
    return mapping


SIGN_TO_INDEX = _load_sign_map()
INDEX_TO_SIGN = {index: sign for sign, index in SIGN_TO_INDEX.items()}
NUM_CLASSES = len(SIGN_TO_INDEX)

# Readable aliases used by the rest of the code.
WORD_TO_INDEX = SIGN_TO_INDEX
INDEX_TO_WORD = INDEX_TO_SIGN


def word_to_index(word):
    """Return the class index for a word."""
    return WORD_TO_INDEX[word]


def index_to_word(index):
    """Return the word for a class index."""
    return INDEX_TO_WORD[int(index)]
