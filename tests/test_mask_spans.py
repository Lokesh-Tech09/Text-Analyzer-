"""Tests for Mini_GPT.mask_spans (pure Python, no model downloads).

Tests marked xfail(strict=True) document known bugs. When you fix a bug,
its test starts passing, pytest reports XPASS as a failure, and you then
remove the xfail marker.
"""
import random
import re

import pytest

from Mini_GPT import mask_spans

SENTINEL = re.compile(r"<extra_id_(\d+)>")
TEXT_200 = " ".join(f"w{i}" for i in range(200))


def _sentinel_ids(masked):
    return [int(m) for m in SENTINEL.findall(masked)]


@pytest.mark.parametrize("seed", range(20))
def test_sentinel_count_matches_n_masks(seed):
    random.seed(seed)
    masked, n_masks = mask_spans(TEXT_200)
    assert _sentinel_ids(masked) == list(range(n_masks))


def test_number_of_spans_follows_mask_rate():
    random.seed(0)
    _, n_masks = mask_spans(TEXT_200, mask_rate=0.15, span_length=2)
    assert n_masks == int(200 * 0.15 / 2)  # 15 spans


@pytest.mark.parametrize("seed", range(20))
def test_unmasked_words_kept_in_order(seed):
    random.seed(seed)
    masked, n_masks = mask_spans(TEXT_200, span_length=2)
    kept = [w for w in masked.split() if not SENTINEL.fullmatch(w)]
    original = TEXT_200.split()
    assert len(kept) == len(original) - 2 * n_masks
    it = iter(original)
    assert all(w in it for w in kept)  # kept is a subsequence of original


def test_short_text_still_gets_one_mask():
    random.seed(0)
    masked, n_masks = mask_spans("hello world")
    assert n_masks == 1
    assert "<extra_id_0>" in masked


@pytest.mark.xfail(strict=True, reason="Known bug: spans can be adjacent, giving '<extra_id_0> <extra_id_1>'")
def test_no_adjacent_sentinels():
    for seed in range(50):
        random.seed(seed)
        masked, _ = mask_spans(TEXT_200)
        assert not re.search(r"<extra_id_\d+> <extra_id_\d+>", masked), f"seed={seed}"


@pytest.mark.xfail(strict=True, reason="Known off-by-one: last valid span start (n_words - span_length) is never chosen")
def test_last_word_can_be_masked():
    words = "a b c d e".split()
    hit = False
    for seed in range(200):
        random.seed(seed)
        masked, _ = mask_spans(" ".join(words), mask_rate=0.5, span_length=2)
        if not masked.endswith(" e"):
            hit = True
            break
    assert hit
