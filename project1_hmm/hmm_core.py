"""
Core Markov-chain and Hidden-Markov-Model routines for Project 1.

Notation (as in the course hand-out):
    P  : transition matrix of the hidden chain   (N x N)
    E  : emission matrix, E[i, k] = P(O_t = k | X_t = i)   (N x M)
    pi : initial distribution of the hidden chain   (length N)

Everything is written with NumPy only, so every step of the computation is
visible (no HMM library is used).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np


# --------------------------------------------------------------------------
# Estimation from labelled data (R2 / R6)
# --------------------------------------------------------------------------
def count_transitions(states: np.ndarray, n_states: int) -> np.ndarray:
    """C[i, j] = number of times state i is immediately followed by state j."""
    counts = np.zeros((n_states, n_states), dtype=int)
    for a, b in zip(states[:-1], states[1:]):
        counts[a, b] += 1
    return counts


def count_emissions(states: np.ndarray, obs: np.ndarray,
                    n_states: int, n_symbols: int) -> np.ndarray:
    """C[i, k] = number of time steps with hidden state i and observation k."""
    counts = np.zeros((n_states, n_symbols), dtype=int)
    for s, o in zip(states, obs):
        counts[s, o] += 1
    return counts


def normalize_rows(counts: np.ndarray) -> np.ndarray:
    """Maximum-likelihood estimate: divide every row by its total."""
    counts = np.asarray(counts, dtype=float)
    totals = counts.sum(axis=1, keepdims=True)
    if np.any(totals == 0):
        raise ValueError("A row has no observations; cannot normalise it.")
    return counts / totals


def is_stochastic(M: np.ndarray, tol: float = 1e-12) -> bool:
    """True when every entry is >= 0 and every row sums to 1."""
    M = np.atleast_2d(M)
    return bool(np.all(M >= -tol) and np.allclose(M.sum(axis=1), 1.0, atol=tol))


# --------------------------------------------------------------------------
# n-step behaviour and steady state (R3 / R4)
# --------------------------------------------------------------------------
def n_step_matrix(P: np.ndarray, n: int) -> np.ndarray:
    """P^n: entry (i, j) = P(X_{t+n} = j | X_t = i)."""
    return np.linalg.matrix_power(P, n)


def distribution_after(pi: np.ndarray, P: np.ndarray, n: int) -> np.ndarray:
    """Row vector pi * P^n = distribution of X_n when X_0 ~ pi."""
    return np.asarray(pi, dtype=float) @ n_step_matrix(P, n)


def steady_state(P: np.ndarray) -> np.ndarray:
    """
    Solve  pi = pi P  together with  sum(pi) = 1.

    pi (P - I) = 0  is rewritten as  (P - I)^T pi^T = 0; one of the (linearly
    dependent) balance equations is replaced by the normalisation equation so
    that the system has a unique solution.
    """
    n = P.shape[0]
    A = (P - np.eye(n)).T
    A[-1, :] = 1.0
    b = np.zeros(n)
    b[-1] = 1.0
    return np.linalg.solve(A, b)


# --------------------------------------------------------------------------
# Absorbing-chain analysis (R5)
# --------------------------------------------------------------------------
@dataclass
class AbsorptionResult:
    order: list[int]          # state order of the canonical matrix
    transient: list[int]
    absorbing: list[int]
    P_modified: np.ndarray    # chain with the target state(s) made absorbing
    canonical: np.ndarray     # [[Q, R], [0, I]]
    Q: np.ndarray
    R: np.ndarray
    N: np.ndarray             # fundamental matrix (I - Q)^-1
    B: np.ndarray             # absorption probabilities N R
    t: np.ndarray             # expected steps to absorption N 1


def make_absorbing(P: np.ndarray, targets: list[int]) -> np.ndarray:
    """Copy of P in which every target state only returns to itself."""
    P_abs = P.copy()
    for s in targets:
        P_abs[s, :] = 0.0
        P_abs[s, s] = 1.0
    return P_abs


def absorption_analysis(P: np.ndarray, targets: list[int]) -> AbsorptionResult:
    """Canonical form, fundamental matrix, absorption probabilities and times."""
    n = P.shape[0]
    P_abs = make_absorbing(P, targets)
    transient = [s for s in range(n) if s not in targets]
    absorbing = list(targets)
    order = transient + absorbing
    canonical = P_abs[np.ix_(order, order)]

    k = len(transient)
    Q = canonical[:k, :k]
    R = canonical[:k, k:]
    N = np.linalg.inv(np.eye(k) - Q)
    B = N @ R
    t = N @ np.ones(k)
    return AbsorptionResult(order, transient, absorbing, P_abs, canonical,
                            Q, R, N, B, t)


# --------------------------------------------------------------------------
# HMM algorithms (R7 / R8)
# --------------------------------------------------------------------------
def forward(obs: np.ndarray, P: np.ndarray, E: np.ndarray,
            pi: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Forward algorithm (unscaled).

        alpha_1(i)     = pi_i * E[i, o_1]
        alpha_{t+1}(j) = [ sum_i alpha_t(i) P[i, j] ] * E[j, o_{t+1}]
        P(O)           = sum_i alpha_T(i)

    Returns the full alpha table (T x N) and P(O).  Use for short sequences;
    for long ones use `forward_scaled` to avoid numerical underflow.
    """
    obs = np.asarray(obs, dtype=int)
    T, Nst = len(obs), P.shape[0]
    alpha = np.zeros((T, Nst))
    alpha[0] = pi * E[:, obs[0]]
    for t in range(1, T):
        alpha[t] = (alpha[t - 1] @ P) * E[:, obs[t]]
    return alpha, float(alpha[-1].sum())


def forward_scaled(obs: np.ndarray, P: np.ndarray, E: np.ndarray,
                   pi: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Forward algorithm with per-step scaling (Rabiner, 1989).

    alpha_hat_t is normalised to sum to 1 at each step, c_t is the scaling
    factor, and  log P(O) = sum_t log c_t.  Returns (alpha_hat, log P(O)).
    """
    obs = np.asarray(obs, dtype=int)
    T, Nst = len(obs), P.shape[0]
    alpha_hat = np.zeros((T, Nst))
    log_prob = 0.0
    a = pi * E[:, obs[0]]
    for t in range(T):
        if t > 0:
            a = (alpha_hat[t - 1] @ P) * E[:, obs[t]]
        c = a.sum()
        alpha_hat[t] = a / c
        log_prob += np.log(c)
    return alpha_hat, float(log_prob)


def viterbi(obs: np.ndarray, P: np.ndarray, E: np.ndarray,
            pi: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """
    Viterbi algorithm in log space.

        delta_1(i)     = log pi_i + log E[i, o_1]
        delta_{t+1}(j) = max_i [ delta_t(i) + log P[i, j] ] + log E[j, o_{t+1}]
        psi_{t+1}(j)   = argmax_i [ delta_t(i) + log P[i, j] ]

    Returns (best path, log-probability of that path, delta table).
    """
    obs = np.asarray(obs, dtype=int)
    T, Nst = len(obs), P.shape[0]
    with np.errstate(divide="ignore"):
        logP, logE, logpi = np.log(P), np.log(E), np.log(pi)

    delta = np.zeros((T, Nst))
    psi = np.zeros((T, Nst), dtype=int)
    delta[0] = logpi + logE[:, obs[0]]
    for t in range(1, T):
        scores = delta[t - 1][:, None] + logP          # scores[i, j]
        psi[t] = scores.argmax(axis=0)
        delta[t] = scores.max(axis=0) + logE[:, obs[t]]

    path = np.zeros(T, dtype=int)
    path[-1] = int(delta[-1].argmax())
    for t in range(T - 1, 0, -1):
        path[t - 1] = psi[t, path[t]]
    return path, float(delta[-1].max()), delta


# --------------------------------------------------------------------------
# Brute-force references (used only to verify the algorithms)
# --------------------------------------------------------------------------
def joint_probability(states, obs, P, E, pi) -> float:
    """P(X = states, O = obs) for one given hidden path."""
    p = pi[states[0]] * E[states[0], obs[0]]
    for t in range(1, len(obs)):
        p *= P[states[t - 1], states[t]] * E[states[t], obs[t]]
    return float(p)


def brute_force(obs, P, E, pi) -> tuple[float, tuple[int, ...], float]:
    """Enumerate all N^T hidden paths: returns P(O), best path, its probability."""
    Nst = P.shape[0]
    total, best_p, best_path = 0.0, -1.0, None
    for path in itertools.product(range(Nst), repeat=len(obs)):
        p = joint_probability(path, obs, P, E, pi)
        total += p
        if p > best_p:
            best_p, best_path = p, path
    return total, best_path, best_p
