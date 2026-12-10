"""Fast unit tests for detector/detectgpt.py.

No model downloads: GPT-2 and T5 are replaced by tiny fakes, so these
tests check the plumbing (masking, parsing, scoring maths), not model quality.
"""
import math
import random
import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from detector import detectgpt as dg

SAMPLES = [
    "The old lighthouse keeper had watched a thousand storms roll in from the Atlantic.",
    "Learning to bake bread taught me more about patience than any book ever could.",
    "The committee reviewed several proposals before settling on a balanced plan.",
]


# ---------------------------------------------------------------- fakes
class FakeTok:
    """Tokenizer stand-in: one token per word; decode returns a fixed string."""

    def __init__(self, decoded=""):
        self.decoded = decoded

    def __call__(self, text, **kwargs):
        n = len(text.split())
        return SimpleNamespace(input_ids=torch.zeros((1, n), dtype=torch.long))

    def decode(self, ids, **kwargs):
        return self.decoded


class FakeT5:
    def generate(self, input_ids, **kwargs):
        return torch.zeros((1, 3), dtype=torch.long)


class FakeLM:
    """Returns a fixed mean NLL, so log_prob should return -loss."""

    def __init__(self, loss):
        self.loss = loss

    def __call__(self, input_ids, labels=None):
        return SimpleNamespace(loss=torch.tensor(self.loss))


# ---------------------------------------------------------------- mask_spans
@pytest.mark.parametrize("text", SAMPLES)
def test_mask_spans_sentinels_are_sequential(text):
    random.seed(0)
    masked, n = dg.mask_spans(text)
    assert n >= 1
    for i in range(n):
        assert masked.count(f"<extra_id_{i}>") == 1
    assert f"<extra_id_{n}>" not in masked


@pytest.mark.parametrize("text", SAMPLES)
def test_mask_spans_removes_expected_word_count(text):
    random.seed(1)
    masked, n = dg.mask_spans(text)
    # each span of SPAN_LENGTH words collapses into one sentinel
    assert len(masked.split()) == len(text.split()) - n * (dg.SPAN_LENGTH - 1)


def test_mask_spans_is_deterministic_with_seed():
    random.seed(42)
    a = dg.mask_spans(SAMPLES[0])
    random.seed(42)
    b = dg.mask_spans(SAMPLES[0])
    assert a == b


# ---------------------------------------------------------------- t5_fill
def test_t5_fill_stitches_replacements():
    masked = "the <extra_id_0> sat on <extra_id_1> mat"
    tok = FakeTok("<pad> <extra_id_0> big cat <extra_id_1> the</s>")
    out = dg.t5_fill(masked, 2, FakeT5(), tok)
    assert out == "the big cat sat on the mat"


def test_t5_fill_missing_span_becomes_empty():
    # current behaviour: an unfilled sentinel is silently replaced by ""
    tok = FakeTok("<pad> <extra_id_0> big</s>")
    out = dg.t5_fill("a <extra_id_0> b <extra_id_1> c", 2, FakeT5(), tok)
    assert "<extra_id" not in out
    assert out.split() == ["a", "big", "b", "c"]


def test_perturb_passage_falls_back_to_original_on_error(monkeypatch):
    # Documents a SILENT fallback (to be made visible in Phase 1).
    def boom(*a, **k):
        raise RuntimeError("parse failed")

    monkeypatch.setattr(dg, "t5_fill", boom)
    out = dg.perturb_passage(SAMPLES[0], None, None, n_perturbations=3)
    assert out == [SAMPLES[0]] * 3


# ---------------------------------------------------------------- log_prob
def test_log_prob_is_negative_mean_nll():
    assert dg.log_prob(SAMPLES[0], FakeLM(2.5), FakeTok()) == pytest.approx(-2.5)


def test_log_prob_too_short_is_nan():
    assert math.isnan(dg.log_prob("hi", FakeLM(1.0), FakeTok()))


# ---------------------------------------------------------------- discrepancy
def test_perturbation_discrepancy_formula(monkeypatch):
    lps = {"orig": -1.0, "p1": -2.0, "p2": -3.0}
    monkeypatch.setattr(dg, "perturb_passage", lambda t, *a, **k: ["p1", "p2"])
    monkeypatch.setattr(dg, "log_prob", lambda t, *a, **k: lps[t])
    d = dg.perturbation_discrepancy("orig", None, None, None, None)
    expected = (-1.0 - np.mean([-2.0, -3.0])) / (np.std([-2.0, -3.0]) + 1e-8)
    assert d == pytest.approx(expected)
    assert d > 0  # original more likely than its perturbations


def test_perturbation_discrepancy_all_nan_returns_nan(monkeypatch):
    monkeypatch.setattr(dg, "perturb_passage", lambda t, *a, **k: ["x"])
    monkeypatch.setattr(dg, "log_prob", lambda t, *a, **k: float("nan"))
    assert math.isnan(dg.perturbation_discrepancy("orig", None, None, None, None))


# ---------------------------------------------------------------- known bugs
# Strict xfail: when a bug is fixed, the test XPASSes, pytest fails the run,
# and you remove the marker.
LONG_TEXT = " ".join(f"w{i}" for i in range(200))


@pytest.mark.parametrize("seed", range(10))
def test_mask_spans_keeps_unmasked_words_in_order(seed):
    random.seed(seed)
    masked, n = dg.mask_spans(LONG_TEXT)
    kept = [w for w in masked.split() if not w.startswith("<extra_id_")]
    assert len(kept) == 200 - n * dg.SPAN_LENGTH
    it = iter(LONG_TEXT.split())
    assert all(w in it for w in kept)  # subsequence of the original


@pytest.mark.xfail(strict=True, reason="Known bug: spans can touch, giving '<extra_id_0> <extra_id_1>'")
def test_mask_spans_no_adjacent_sentinels():
    for seed in range(50):
        random.seed(seed)
        masked, _ = dg.mask_spans(LONG_TEXT)
        assert not re.search(r"<extra_id_\d+> <extra_id_\d+>", masked), f"seed={seed}"


@pytest.mark.xfail(strict=True, reason="Known off-by-one: last span start (n_words - span_length) is never chosen")
def test_mask_spans_last_word_can_be_masked():
    for seed in range(200):
        random.seed(seed)
        masked, _ = dg.mask_spans("a b c d e", mask_rate=0.5, span_length=2)
        if not masked.endswith(" e"):
            return
    pytest.fail("last word was never masked in 200 tries")
