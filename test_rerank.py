"""Tests for re-ranking logic, hard-negative mining and the listwise loss (no downloads)."""
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from benchmark_rerank import rerank_at_depth
from candidates import tidy
from reranker import listwise_loss, mine_hard_negatives


def q(text, gold):
    return SimpleNamespace(text=text, answer_ids=gold)


def test_rerank_at_depth_reorders_only_the_head():
    cands = [[10, 11, 12, 13, 14]]
    scores = np.array([[0.1, 0.9, 0.5, 5.0, 9.0]])
    assert rerank_at_depth(cands, scores, 3) == [[11, 12, 10, 13, 14]]   # 13, 14 stay put: beyond the depth
    assert rerank_at_depth(cands, scores, 5) == [[14, 13, 11, 12, 10]]


def test_rerank_can_promote_gold_from_rank_5_to_1():
    cands = [[1, 2, 3, 4, 99]]
    scores = np.array([[0.0, 0.0, 0.0, 0.0, 3.0]])
    assert rerank_at_depth(cands, scores, 5)[0][0] == 99
    assert rerank_at_depth(cands, scores, 4)[0][0] != 99      # too shallow: gold never reaches the reranker


def test_hard_negatives_exclude_gold_and_skip_top_hits():
    questions = [q("a", [5])]
    retrieved = [[5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]]
    groups = mine_hard_negatives(questions, retrieved, n_neg=4, skip_top=2, depth=30)
    text, pos, negs = groups[0]
    assert pos == 5 and 5 not in negs
    assert 7 not in negs and 8 not in negs          # the two closest non-gold hits are skipped (likely false negatives)
    assert len(negs) == 4 and set(negs) <= {9, 10, 11, 12, 13, 14, 15, 16}


def test_hard_negatives_skip_questions_without_enough_candidates():
    assert mine_hard_negatives([q("a", [1])], [[1, 2, 3]], n_neg=4) == []


def test_listwise_loss_low_when_positive_scores_highest():
    good = torch.tensor([5.0, 0.0, 0.0, 0.0, 6.0, 1.0, 1.0, 1.0])
    bad = torch.tensor([0.0, 5.0, 0.0, 0.0, 0.0, 1.0, 6.0, 1.0])
    assert listwise_loss(good, 4) < 0.1 < listwise_loss(bad, 4)


def test_listwise_loss_uniform_is_log_group_size():
    assert listwise_loss(torch.zeros(16), 8).item() == pytest.approx(math.log(8))


def test_tidy():
    assert tidy("It does n't cover it , ( usually ) .") == "It doesn't cover it, (usually)."
