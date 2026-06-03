import numpy as np
import pytest

from traq_chatgpt import (
    softmax,
    coverage,
    write_list,
    read_list,
)

# =====================================================
#  SOFTMAX
# =====================================================

def test_softmax_sum_to_one():
    vec = np.array([1.0, 2.0, 3.0])
    result = softmax(vec)
    assert np.isclose(result.sum(), 1.0)


def test_softmax_positive_values():
    vec = np.array([1.0, 2.0, 3.0])
    result = softmax(vec)
    assert all(result > 0)


def test_softmax_single_value():
    vec = np.array([10.0])
    result = softmax(vec)
    assert np.isclose(result[0], 1.0)


# =====================================================
#  COVERAGE
# =====================================================

def test_coverage_basic():
    result = coverage(
        [0.8, 0.9, 0.4],
        [0.7, 0.2, 0.9],
        0.5,
        0.5
    )
    assert result == [True, False, False]


def test_coverage_all_valid():
    result = coverage([0.9, 0.9], [0.9, 0.9], 0.5, 0.5)
    assert result == [True, True]


def test_coverage_none_valid():
    result = coverage([0.1, 0.1], [0.1, 0.1], 0.5, 0.5)
    assert result == [False, False]


def test_coverage_mixed():
    result = coverage([0.6, 0.4], [0.6, 0.6], 0.5, 0.5)
    assert result == [True, False]


def test_coverage_types():
    result = coverage([0.6], [0.6], 0.5, 0.5)

    assert isinstance(result, list)
    assert isinstance(result[0], bool)


# =====================================================
#  WRITE / READ
# =====================================================

def test_write_read_list(tmp_path):
    data = [1, 2, 3]
    file = tmp_path / "file.pkl"

    write_list(data, file)
    result = read_list(file)

    assert result == data


def test_empty_list(tmp_path):
    data = []
    file = tmp_path / "empty.pkl"

    write_list(data, file)
    result = read_list(file)

    assert result == data


def test_read_nonexistent():
    with pytest.raises(Exception):
        read_list("fake.pkl")


# =====================================================
#  ROBUSTESSE / EDGE CASES
# =====================================================

def test_softmax_large_values():
    vec = np.array([1000, 1000])
    result = softmax(vec)

    assert np.isclose(result.sum(), 1.0)


def test_coverage_empty_lists():
    result = coverage([], [], 0.5, 0.5)
    assert result == []


# =====================================================
#  TEST DE STABILITÉ (important)
# =====================================================

def test_softmax_no_nan():
    vec = np.array([1.0, 2.0, 3.0])
    result = softmax(vec)

    assert not np.isnan(result).any()