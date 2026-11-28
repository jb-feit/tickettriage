"""Rule-based style drift: make tickets look like they were typed by different customers.

`perturb(text, level, rng)` with level 0 returns the text unchanged; level 1 applies every
transformation often. Everything is driven by the random generator passed in, so the same seed
always produces the same drifted text (reproducible experiments).

This is SIMULATED drift. It changes the wording, not the meaning; the true intent stays the same.
Later an LLM paraphraser can replace or complement it (same interface).
"""

from __future__ import annotations

import random
import re
import string

ABBREVIATIONS = {
    "you": "u",
    "your": "ur",
    "please": "pls",
    "thanks": "thx",
    "thank you": "thx",
    "because": "bc",
    "i am": "im",
    "want to": "wanna",
    "going to": "gonna",
    "are": "r",
    "with": "w/",
    "information": "info",
}
FILLERS_BEFORE = ["hi, ", "hello ", "hey there, ", "good morning, ", "urgent: ", "ok so "]
FILLERS_AFTER = [" asap", " pls help", " thanks in advance", " !!!", " ???", " ty"]

_ABBREV_RE = re.compile(
    r"\b(" + "|".join(sorted(map(re.escape, ABBREVIATIONS), key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
_PUNCT = str.maketrans("", "", string.punctuation.replace("[", "").replace("]", ""))


def _typo(word: str, rng: random.Random) -> str:
    """One keyboard-style mistake: swap, drop or double a letter."""
    if len(word) < 4 or not word.isalpha():
        return word
    i = rng.randrange(1, len(word) - 1)
    kind = rng.choice(("swap", "drop", "double"))
    if kind == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2 :]
    if kind == "drop":
        return word[:i] + word[i + 1 :]
    return word[:i] + word[i] + word[i:]


def perturb(text: str, level: float, rng: random.Random) -> str:
    """Apply random style changes. Each one fires with a probability that grows with level."""
    if level <= 0:
        return text
    level = min(level, 1.0)
    out = text

    if rng.random() < level:  # chat-style abbreviations
        out = _ABBREV_RE.sub(lambda m: ABBREVIATIONS[m.group(0).lower()], out)
    if rng.random() < level:  # no capital letters
        out = out.lower()
    if rng.random() < level * 0.7:  # no punctuation (keeps the [Placeholder] brackets)
        out = out.translate(_PUNCT)
    words = out.split()  # typos: up to ~25% of the words at level 1
    out = " ".join(_typo(w, rng) if rng.random() < level * 0.25 else w for w in words)
    if rng.random() < level * 0.5:
        out = rng.choice(FILLERS_BEFORE) + out
    if rng.random() < level * 0.5:
        out = out + rng.choice(FILLERS_AFTER)
    return re.sub(r"\s+", " ", out).strip() or text
