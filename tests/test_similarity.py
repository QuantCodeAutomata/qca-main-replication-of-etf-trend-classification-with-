"""
Tests for src/similarity.py

Verifies:
- Jaccard distance formula correctness
- Distance matrix symmetry
- Diagonal is zero
- Hypothesis verification logic
- Edge cases (empty sets, identical sets)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.similarity import (
    jaccard_distance,
    jaccard_similarity,
    compute_pairwise_jaccard,
    compute_overlap_summary,
    compute_common_across_all,
    verify_em_similarity_hypothesis,
)


# ─────────────────────────────────────────────────────────────────────────────
# Tests: jaccard_distance
# ─────────────────────────────────────────────────────────────────────────────

def test_jaccard_distance_identical_sets():
    """Jaccard distance between identical sets should be 0."""
    A = {"a", "b", "c"}
    assert jaccard_distance(A, A) == 0.0


def test_jaccard_distance_disjoint_sets():
    """Jaccard distance between disjoint sets should be 1."""
    A = {"a", "b"}
    B = {"c", "d"}
    assert jaccard_distance(A, B) == 1.0


def test_jaccard_distance_partial_overlap():
    """Jaccard distance with partial overlap."""
    A = {"a", "b", "c"}
    B = {"b", "c", "d"}
    # |intersection| = 2, |union| = 4
    # distance = 1 - 2/4 = 0.5
    assert abs(jaccard_distance(A, B) - 0.5) < 1e-10


def test_jaccard_distance_empty_sets():
    """Jaccard distance between two empty sets should be 1."""
    assert jaccard_distance(set(), set()) == 1.0


def test_jaccard_distance_one_empty():
    """Jaccard distance when one set is empty should be 1."""
    A = {"a", "b"}
    assert jaccard_distance(A, set()) == 1.0
    assert jaccard_distance(set(), A) == 1.0


def test_jaccard_distance_range():
    """Jaccard distance should be in [0, 1]."""
    A = {"a", "b", "c", "d"}
    B = {"c", "d", "e", "f"}
    d = jaccard_distance(A, B)
    assert 0.0 <= d <= 1.0


def test_jaccard_distance_symmetry():
    """Jaccard distance should be symmetric."""
    A = {"a", "b", "c"}
    B = {"b", "c", "d", "e"}
    assert abs(jaccard_distance(A, B) - jaccard_distance(B, A)) < 1e-10


# ─────────────────────────────────────────────────────────────────────────────
# Tests: jaccard_similarity
# ─────────────────────────────────────────────────────────────────────────────

def test_jaccard_similarity_plus_distance_equals_one():
    """Similarity + distance should equal 1."""
    A = {"a", "b", "c"}
    B = {"b", "c", "d"}
    assert abs(jaccard_similarity(A, B) + jaccard_distance(A, B) - 1.0) < 1e-10


def test_jaccard_similarity_identical():
    """Similarity of identical sets should be 1."""
    A = {"x", "y", "z"}
    assert jaccard_similarity(A, A) == 1.0


# ─────────────────────────────────────────────────────────────────────────────
# Tests: compute_pairwise_jaccard
# ─────────────────────────────────────────────────────────────────────────────

def test_pairwise_jaccard_diagonal_zero():
    """Diagonal of distance matrix should be 0."""
    selected = {
        "ECH": ["a", "b", "c"],
        "EWZ": ["b", "c", "d"],
        "IVV": ["c", "d", "e"],
    }
    dist = compute_pairwise_jaccard(selected)
    for ticker in selected:
        assert dist.loc[ticker, ticker] == 0.0


def test_pairwise_jaccard_symmetry():
    """Distance matrix should be symmetric."""
    selected = {
        "ECH": ["a", "b", "c"],
        "EWZ": ["b", "c", "d"],
        "IVV": ["c", "d", "e"],
    }
    dist = compute_pairwise_jaccard(selected)
    for t1 in selected:
        for t2 in selected:
            assert abs(dist.loc[t1, t2] - dist.loc[t2, t1]) < 1e-10


def test_pairwise_jaccard_values_in_range():
    """All distances should be in [0, 1]."""
    selected = {
        "ECH": ["a", "b", "c"],
        "EWZ": ["b", "c", "d"],
        "IVV": ["e", "f", "g"],
    }
    dist = compute_pairwise_jaccard(selected)
    assert (dist.values >= 0).all()
    assert (dist.values <= 1 + 1e-10).all()


def test_pairwise_jaccard_known_values():
    """Test with known Jaccard distances."""
    # ECH = {a, b, c}, EWZ = {b, c, d}
    # intersection = {b, c}, union = {a, b, c, d}
    # distance = 1 - 2/4 = 0.5
    selected = {
        "ECH": ["a", "b", "c"],
        "EWZ": ["b", "c", "d"],
    }
    dist = compute_pairwise_jaccard(selected)
    assert abs(dist.loc["ECH", "EWZ"] - 0.5) < 1e-10


# ─────────────────────────────────────────────────────────────────────────────
# Tests: compute_overlap_summary
# ─────────────────────────────────────────────────────────────────────────────

def test_overlap_summary_keys():
    """Overlap summary should have one entry per pair."""
    selected = {
        "ECH": ["a", "b", "c"],
        "EWZ": ["b", "c", "d"],
        "IVV": ["c", "d", "e"],
    }
    summary = compute_overlap_summary(selected)
    assert "ECH-EWZ" in summary
    assert "ECH-IVV" in summary
    assert "EWZ-IVV" in summary


def test_overlap_summary_intersection_count():
    """Intersection count should be correct."""
    selected = {
        "ECH": ["a", "b", "c"],
        "EWZ": ["b", "c", "d"],
    }
    summary = compute_overlap_summary(selected)
    assert summary["ECH-EWZ"]["n_intersection"] == 2  # {b, c}


def test_overlap_summary_union_count():
    """Union count should be correct."""
    selected = {
        "ECH": ["a", "b", "c"],
        "EWZ": ["b", "c", "d"],
    }
    summary = compute_overlap_summary(selected)
    assert summary["ECH-EWZ"]["n_union"] == 4  # {a, b, c, d}


# ─────────────────────────────────────────────────────────────────────────────
# Tests: compute_common_across_all
# ─────────────────────────────────────────────────────────────────────────────

def test_common_across_all_three():
    """Should correctly identify features common to all three ETFs."""
    selected = {
        "ECH": ["a", "b", "c", "x"],
        "EWZ": ["a", "b", "d", "x"],
        "IVV": ["a", "e", "f", "x"],
    }
    common = compute_common_across_all(selected)
    assert set(common["all_three"]) == {"a", "x"}


def test_common_em_only():
    """Should identify features in ECH+EWZ but not IVV."""
    selected = {
        "ECH": ["a", "b", "c"],
        "EWZ": ["a", "b", "d"],
        "IVV": ["a", "e", "f"],
    }
    common = compute_common_across_all(selected)
    # ECH ∩ EWZ = {a, b}; ECH ∩ EWZ - IVV = {b}
    assert "b" in common["ECH_EWZ_only"]
    assert "a" not in common["ECH_EWZ_only"]  # a is in IVV too


# ─────────────────────────────────────────────────────────────────────────────
# Tests: verify_em_similarity_hypothesis
# ─────────────────────────────────────────────────────────────────────────────

def test_hypothesis_confirmed_when_ech_ewz_closest():
    """Hypothesis should be confirmed when ECH-EWZ is the closest pair."""
    # ECH and EWZ share more features → smaller Jaccard distance
    selected = {
        "ECH": ["a", "b", "c", "d"],
        "EWZ": ["a", "b", "c", "e"],  # 3 common with ECH
        "IVV": ["f", "g", "h", "i"],  # 0 common with ECH or EWZ
    }
    dist = compute_pairwise_jaccard(selected)
    result = verify_em_similarity_hypothesis(dist)
    assert result["hypothesis_confirmed"] is True


def test_hypothesis_not_confirmed_when_ivv_closer():
    """Hypothesis should not be confirmed when IVV is closer to ECH than EWZ."""
    selected = {
        "ECH": ["a", "b", "c", "d"],
        "EWZ": ["e", "f", "g", "h"],  # 0 common with ECH
        "IVV": ["a", "b", "c", "d"],  # identical to ECH
    }
    dist = compute_pairwise_jaccard(selected)
    result = verify_em_similarity_hypothesis(dist)
    assert result["hypothesis_confirmed"] is False


def test_hypothesis_distances_recorded():
    """Hypothesis result should record all three pairwise distances."""
    selected = {
        "ECH": ["a", "b", "c"],
        "EWZ": ["b", "c", "d"],
        "IVV": ["c", "d", "e"],
    }
    dist = compute_pairwise_jaccard(selected)
    result = verify_em_similarity_hypothesis(dist)
    assert "J_ECH_EWZ" in result
    assert "J_ECH_IVV" in result
    assert "J_EWZ_IVV" in result
