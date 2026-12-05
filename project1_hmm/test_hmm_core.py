"""Checks for hmm_core.py.  Run:  python -m pytest project1_hmm -q"""

import numpy as np
import pytest

import hmm_core as hc

RNG = np.random.default_rng(0)


def random_stochastic(rows, cols):
    M = RNG.random((rows, cols)) + 0.05
    return M / M.sum(axis=1, keepdims=True)


@pytest.fixture
def model():
    return random_stochastic(3, 3), random_stochastic(3, 3), random_stochastic(1, 3)[0]


def test_estimation_rows_sum_to_one():
    states = np.array([0, 0, 1, 2, 1, 0, 2, 2, 1])
    obs = np.array([1, 0, 2, 2, 1, 0, 1, 2, 0])
    P = hc.normalize_rows(hc.count_transitions(states, 3))
    E = hc.normalize_rows(hc.count_emissions(states, obs, 3, 3))
    assert hc.is_stochastic(P) and hc.is_stochastic(E)
    # 0 is followed by 0, 1, 2 once each
    np.testing.assert_allclose(P[0], [1 / 3, 1 / 3, 1 / 3])


def test_forward_matches_brute_force(model):
    P, E, pi = model
    obs = np.array([0, 2, 1, 1, 0])
    _, p_forward = hc.forward(obs, P, E, pi)
    p_brute, _, _ = hc.brute_force(obs, P, E, pi)
    assert p_forward == pytest.approx(p_brute, rel=1e-12)
    _, logp = hc.forward_scaled(obs, P, E, pi)
    assert logp == pytest.approx(np.log(p_brute), rel=1e-12)


def test_viterbi_matches_brute_force(model):
    P, E, pi = model
    obs = np.array([2, 2, 0, 1, 0, 2])
    path, logp, _ = hc.viterbi(obs, P, E, pi)
    _, best_path, best_p = hc.brute_force(obs, P, E, pi)
    assert tuple(path) == best_path
    assert logp == pytest.approx(np.log(best_p), rel=1e-12)


def test_steady_state(model):
    P, _, _ = model
    s = hc.steady_state(P)
    np.testing.assert_allclose(s @ P, s, atol=1e-12)
    assert s.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(hc.n_step_matrix(P, 200)[0], s, atol=1e-10)


def test_absorption_gamblers_ruin():
    # Fair gambler's ruin on {0,1,2,3}: from 1, P(reach 3) = 1/3, E[T] = 2.
    P = np.array([[1, 0, 0, 0],
                  [.5, 0, .5, 0],
                  [0, .5, 0, .5],
                  [0, 0, 0, 1.]])
    res = hc.absorption_analysis(P, targets=[0, 3])
    np.testing.assert_allclose(res.B, [[2 / 3, 1 / 3], [1 / 3, 2 / 3]])
    np.testing.assert_allclose(res.t, [2, 2])
