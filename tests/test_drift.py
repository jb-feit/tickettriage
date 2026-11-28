import random

from tickettriage.drift import perturb

TEXTS = [
    "I want to cancel my order [Order Number], please help.",
    "Could you tell me how to track my refund? Thank you.",
    "I am trying to change the shipping address on my account.",
] * 20


def test_level_zero_changes_nothing():
    rng = random.Random(0)
    assert [perturb(t, 0.0, rng) for t in TEXTS] == TEXTS


def test_same_seed_same_output():
    a = [perturb(t, 0.7, random.Random(1)) for t in TEXTS]
    b = [perturb(t, 0.7, random.Random(1)) for t in TEXTS]
    assert a == b


def test_more_drift_changes_more_texts():
    def changed(level):
        rng = random.Random(3)
        return sum(perturb(t, level, rng) != t for t in TEXTS)

    assert changed(0.2) < changed(0.9)
    assert changed(0.9) >= len(TEXTS) * 0.8


def test_placeholders_survive_and_text_never_empty():
    rng = random.Random(5)
    for _ in range(50):
        out = perturb(TEXTS[0], 1.0, rng)
        assert out.strip()
        assert "[" in out and "]" in out  # punctuation removal keeps [Order Number] brackets
