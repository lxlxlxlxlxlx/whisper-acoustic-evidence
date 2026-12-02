"""English character vocabulary used by the frozen encoder readout."""

import re

CHARS = " 'ABCDEFGHIJKLMNOPQRSTUVWXYZ"
VOCAB = ["<blank>"] + list(CHARS)
CHAR_TO_ID = {c: i + 1 for i, c in enumerate(CHARS)}


def clean_text(text):
    return re.sub(r"\s+", " ", re.sub(r"[^A-Z' ]", " ", text.upper())).strip()


def encode(text):
    return [CHAR_TO_ID[c] for c in clean_text(text)]


def collapse(ids):
    out, prev = [], None
    for k in ids:
        if k and k != prev:
            out.append(VOCAB[k])
        prev = k
    return "".join(out).strip()


def min_frames(ids):
    return len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))
