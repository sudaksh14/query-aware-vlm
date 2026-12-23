"""Synthetic checks: known answers for the hull, and no false gain when the need for tokens is pure luck."""
import numpy as np
from token_headroom import hull, evaluate, cheapest_best, stable, with_ci

L = np.array([36., 144., 576.])


def test_hull():
    assert hull(L, [50, 60, 70], 144) == 60
    assert abs(hull(L, [50, 60, 70], 90) - 55) < 1e-9
    assert hull(L, [50, 60, 55], 576) == 60          # never forced to spend the budget
    assert hull(L, [50, 40, 70], 306) == 60          # a bad middle point is skipped by mixing 36 and 576


def test_luck_inflates_oracle_but_not_cross():
    rng = np.random.default_rng(0); n = 20000
    A, B = (rng.random((n, 3)) < 0.5).astype(float), (rng.random((n, 3)) < 0.5).astype(float)
    w, img = np.ones(n), np.arange(n)
    assert evaluate(B, cheapest_best(B), w, L)[2] > 30
    r = with_ci(B, cheapest_best(A), w, L, img, B=100)
    assert abs(r["gain"]) < 1.5


def test_real_need_is_found_by_cross():
    rng = np.random.default_rng(1); n = 20000
    need = rng.integers(0, 3, n)
    make = lambda: ((np.arange(3)[None] >= need[:, None]) & (rng.random((n, 1)) < 0.9)).astype(float)
    A, B = make(), make()
    assert evaluate(B, cheapest_best(A), np.ones(n), L)[2] > 10


def test_stable():
    S = np.array([[1, 1, 1], [0, 1, 1], [1, 0, 1], [0, 0, 1], [1, 1, 0], [0.3, 0.6, 0.6]], float)
    assert stable(S).tolist() == [0, 1, 2, 2, 0, 1]
