"""
Project 1 - Application of a Hidden Markov Model (Team A)

Hidden states  X_t : monthly temperature-anomaly regime of the study area
                     {Cooler than normal, Near normal, Warmer than normal}
Observations   O_t : monthly specific-humidity anomaly
                     {Drier than normal, Normal humidity, More humid than normal}

Data: data/processed_data/data_to_work.csv (NASA MERRA-2 / GPM IMERG monthly
area averages, Jan 1998 - Sep 2025, prepared by the team in notebooks/).

Run from the repository root:
    python project1_hmm/run_project1.py

Every number quoted in REPORT.md is written by this script to
project1_hmm/results/results.md, and every figure to project1_hmm/figures/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyArrowPatch
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hmm_core as hc  # noqa: E402

# --------------------------------------------------------------------------
# Paths and constants
# --------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA_FILE = ROOT / "data" / "processed_data" / "data_to_work.csv"
FIG = HERE / "figures"
RES = HERE / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

STATES = ["Cooler than normal", "Near normal", "Warmer than normal"]
STATE_SHORT = ["Cooler", "Near", "Warmer"]
SYMBOLS = ["Drier than normal", "Normal humidity", "More humid than normal"]
SYMBOL_SHORT = ["Drier", "Normal", "Humid"]
RAIN_SYMBOLS = ["Very low", "Some rain", "Relatively wet"]

HUMIDITY_THRESHOLD = 0.4      # g/kg, see REPORT.md section R1
N_STEPS_TABLE = [1, 2, 3, 6, 12, 50]
LARGE_N = 50
COLORS = ["#2c7fb8", "#7f7f7f", "#d7301f"]   # cooler / near / warmer

np.set_printoptions(precision=4, suppress=True)
sys.stdout.reconfigure(encoding="utf-8")

md: list[str] = []          # results.md lines
summary: dict = {}          # results.json


def section(title: str) -> None:
    md.append(f"\n## {title}\n")
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def table(df: pd.DataFrame, caption: str | None = None, digits: int = 4) -> None:
    if caption:
        md.append(f"**{caption}**\n")
        print(f"\n{caption}")
    md.append(df.to_markdown(floatfmt=f".{digits}f") + "\n")
    print(df.round(digits).to_string())


def text(line: str) -> None:
    md.append(line + "\n")
    print(line)


def mat(M, rows, cols) -> pd.DataFrame:
    return pd.DataFrame(np.asarray(M), index=rows, columns=cols)


# --------------------------------------------------------------------------
# R1 - Load data, define hidden states and observation symbols
# --------------------------------------------------------------------------
df = pd.read_csv(DATA_FILE)
# The file has one row per month, starting January 1998, without a date column.
df.index = pd.date_range("1998-01-01", periods=len(df), freq="MS", name="month")
month = df.index.month

# Sanity check of that assumption: the stored calendar-month normal must be
# identical for all rows that share a calendar month.
assert df.groupby(month)["temperature_normal_c"].nunique().eq(1).all(), \
    "Rows are not consecutive months starting in January 1998"

# Hidden state: temperature_state already created by the team (+/-1 degC rule).
x = df["temperature_state"].map({s: i for i, s in enumerate(STATES)}).to_numpy()
assert not np.isnan(x.astype(float)).any()

# Observation: humidity anomaly against the same calendar month's normal.
df["humidity_normal_gkg"] = df.groupby(month)["specific_humidity_gkg"].transform("mean")
df["humidity_anomaly_gkg"] = df["specific_humidity_gkg"] - df["humidity_normal_gkg"]
df["humidity_symbol"] = pd.cut(
    df["humidity_anomaly_gkg"],
    bins=[-np.inf, -HUMIDITY_THRESHOLD, HUMIDITY_THRESHOLD, np.inf],
    labels=SYMBOLS, right=False,
)
# Keep the ">" / "<" convention of the temperature rule: anomaly in [-th, th] is normal.
df.loc[df["humidity_anomaly_gkg"] == HUMIDITY_THRESHOLD, "humidity_symbol"] = SYMBOLS[1]
o = df["humidity_symbol"].cat.codes.to_numpy()

section("R1 - Data, hidden states and observation symbols")
text(f"Data file: `{DATA_FILE.relative_to(ROOT).as_posix()}`, {len(df)} monthly rows, "
     f"{df.index[0]:%b %Y} - {df.index[-1]:%b %Y}.")
text(f"Std of temperature anomaly: {df['temperature_anomaly_c'].std():.3f} degC; "
     f"std of humidity anomaly: {df['humidity_anomaly_gkg'].std():.3f} g/kg; "
     f"humidity threshold used: +/-{HUMIDITY_THRESHOLD} g/kg.")
text(f"Correlation(temperature anomaly, humidity anomaly) = "
     f"{df['temperature_anomaly_c'].corr(df['humidity_anomaly_gkg']):.3f}; "
     f"correlation(temperature anomaly, precipitation anomaly) = "
     f"{df['temperature_anomaly_c'].corr(df['precipitation_mm'] - df.groupby(month)['precipitation_mm'].transform('mean')):.3f}.")
state_counts = pd.Series(np.bincount(x, minlength=3), index=STATES, name="months")
symbol_counts = pd.Series(np.bincount(o, minlength=3), index=SYMBOLS, name="months")
table(state_counts.to_frame(), "Hidden-state counts", 0)
table(symbol_counts.to_frame(), "Observation-symbol counts", 0)
table(pd.crosstab(df["temperature_state"], df["humidity_symbol"]),
      "Joint counts (hidden state x observation)", 0)

# Is the (first-order) Markov property reasonable?  Likelihood-ratio (G) tests
# on the hidden-state sequence (Anderson & Goodman, 1957).
n2 = hc.count_transitions(x, 3).astype(float)
expected0 = np.outer(n2.sum(1), n2.sum(0)) / n2.sum()
mask = n2 > 0
G01 = 2 * np.sum(n2[mask] * np.log(n2[mask] / expected0[mask]))
df01 = (3 - 1) ** 2
n3 = np.zeros((3, 3, 3))
for h, i, j in zip(x[:-2], x[1:-1], x[2:]):
    n3[h, i, j] += 1
n_hi = n3.sum(axis=2, keepdims=True)          # n(h, i, .)
n_ij = n3.sum(axis=0, keepdims=True)          # n(., i, j)
n_i = n3.sum(axis=(0, 2), keepdims=True)      # n(., i, .)
m3 = n3 > 0
ratio = (n3 / np.where(n_hi > 0, n_hi, 1)) / (n_ij / n_i)
G12 = 2 * np.sum(n3[m3] * np.log(ratio[m3]))
df12 = 3 * (3 - 1) ** 2
p01, p12 = chi2.sf(G01, df01), chi2.sf(G12, df12)
order_tbl = pd.DataFrame({
    "H0": ["months are independent (order 0)", "first-order Markov (order 1)"],
    "H1": ["first-order Markov (order 1)", "second-order Markov (order 2)"],
    "G statistic": [G01, G12], "df": [df01, df12], "p-value": [p01, p12],
}).set_index("H0")
table(order_tbl, "Markov-order likelihood-ratio tests on the hidden-state sequence")
text(f"Order 0 is rejected (p = {p01:.2e}): this month's state depends on last month's. "
     f"Order 1 is {'not ' if p12 > 0.05 else ''}rejected against order 2 (p = {p12:.3f}): "
     f"once last month is known, the month before adds "
     f"{'no significant' if p12 > 0.05 else 'significant'} information.")
summary["markov_order_tests"] = {"G01": G01, "p01": p01, "G12": G12, "p12": p12}

# --------------------------------------------------------------------------
# R2 / R6 - Estimate P, E and pi
# --------------------------------------------------------------------------
C_P = hc.count_transitions(x, 3)
C_E = hc.count_emissions(x, o, 3, 3)
P = hc.normalize_rows(C_P)
E = hc.normalize_rows(C_E)
pi = np.bincount(x, minlength=3) / len(x)

section("R2 / R6 - Transition matrix P, emission matrix E, initial distribution pi")
table(mat(C_P, STATES, STATES), "Transition counts (month t -> month t+1)", 0)
table(mat(P, STATES, STATES), "Transition matrix P")
table(mat(C_E, STATES, SYMBOLS), "Emission counts", 0)
table(mat(E, STATES, SYMBOLS), "Emission matrix E")
table(pd.DataFrame([pi], index=["pi"], columns=STATES), "Initial distribution pi")
text(f"Row sums of P: {P.sum(axis=1)}  -> all equal 1: {hc.is_stochastic(P)}")
text(f"Row sums of E: {E.sum(axis=1)}  -> all equal 1: {hc.is_stochastic(E)}")
text(f"Sum of pi: {pi.sum():.6f}")
assert hc.is_stochastic(P) and hc.is_stochastic(E) and np.isclose(pi.sum(), 1)
summary["P"] = P.tolist()
summary["E"] = E.tolist()
summary["pi"] = pi.tolist()


# ---------- figures: state-transition diagram, HMM structure, heatmaps -----
def draw_chain(ax, M, labels, pos, colors, title, absorbing=()):
    r = 0.2
    centre = np.mean(list(pos.values()), axis=0)
    for i, (xi, yi) in pos.items():
        lw = 3.5 if i in absorbing else 1.5
        ax.add_patch(Circle((xi, yi), r, fc=colors[i], ec="black", lw=lw, alpha=0.9, zorder=3))
        ax.text(xi, yi, labels[i].replace(" ", "\n"), ha="center", va="center",
                color="white", fontsize=9, fontweight="bold", zorder=4)
    n = M.shape[0]
    for i in range(n):
        for j in range(n):
            p = M[i, j]
            if p <= 0:
                continue
            (x1, y1), (x2, y2) = pos[i], pos[j]
            if i == j:
                # self-loop drawn outside the node, pointing away from the layout centre
                d = np.array([x1, y1]) - centre
                d = d / (np.linalg.norm(d) + 1e-9)
                perp = np.array([-d[1], d[0]])
                c = np.array([x1, y1])
                a = c + d * r * 0.7 + perp * r * 0.7
                b = c + d * r * 0.7 - perp * r * 0.7
                ax.add_patch(FancyArrowPatch(a, b, connectionstyle="arc3,rad=-1.9",
                                             arrowstyle="-|>", mutation_scale=14, lw=1.4,
                                             color="black", zorder=2))
                lp = c + d * (r + 0.36)
                ax.text(*lp, f"{p:.3f}", ha="center", va="center", fontsize=10,
                        bbox=dict(fc="white", ec="none", pad=1), zorder=5)
                continue
            rad = 0.22
            ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), connectionstyle=f"arc3,rad={rad}",
                                         arrowstyle="-|>", mutation_scale=16, lw=1.4,
                                         shrinkA=r * 300 / 2.2, shrinkB=r * 300 / 2.2,
                                         color="black", zorder=2))
            dx, dy = x2 - x1, y2 - y1
            lx = (x1 + x2) / 2 + 0.5 * rad * dy
            ly = (y1 + y2) / 2 - 0.5 * rad * dx
            ax.text(lx, ly, f"{p:.3f}", ha="center", va="center", fontsize=10,
                    bbox=dict(fc="white", ec="none", pad=1), zorder=5)
    ax.set_title(title, fontsize=12)
    ax.set_aspect("equal")
    ax.set_xlim(-0.8, 2.8)
    ax.set_ylim(-0.75, 2.4)
    ax.axis("off")


TRI = {0: (0.0, 0.0), 1: (1.0, 1.55), 2: (2.0, 0.0)}
fig, ax = plt.subplots(figsize=(7.5, 6.5), dpi=150)
draw_chain(ax, P, STATES, TRI, COLORS, "State-transition diagram of the hidden chain (P)")
fig.savefig(FIG / "p1_state_transition_diagram.png", bbox_inches="tight")
plt.close(fig)

# HMM structure: hidden states (top) emit observation symbols (bottom)
fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
hx = [0, 1.6, 3.2]
for i in range(3):
    ax.add_patch(Circle((hx[i], 1.6), 0.36, fc=COLORS[i], ec="black", zorder=3))
    ax.text(hx[i], 1.6, STATES[i].replace(" than ", "\nthan\n"), ha="center", va="center",
            color="white", fontsize=9, fontweight="bold", zorder=4)
    ax.add_patch(plt.Rectangle((hx[i] - 0.6, -0.25), 1.2, 0.5, fc="#fff3c4", ec="black", zorder=3))
    ax.text(hx[i], 0.0, SYMBOLS[i].replace(" than ", "\nthan "), ha="center", va="center",
            fontsize=8.5, zorder=4)
for i in range(3):
    for k in range(3):
        p = E[i, k]
        end_x = hx[k] + (i - 1) * 0.38         # each source lands on its own spot
        ax.annotate("", xy=(end_x, 0.6), xytext=(hx[i], 1.23),
                    arrowprops=dict(arrowstyle="-|>", lw=0.6 + 4 * p, color=COLORS[i],
                                    alpha=0.85, linestyle="--"), zorder=2)
        lx, ly = end_x, 0.42                   # label sits under its own arrowhead
        ax.text(lx, ly, f"{p:.2f}", fontsize=8.5, ha="center", va="center", color=COLORS[i],
                fontweight="bold", bbox=dict(fc="white", ec=COLORS[i], lw=0.6, pad=1.2), zorder=5)
ax.text(-0.95, 1.6, "Hidden\nstate $X_t$", ha="center", va="center", fontsize=10)
ax.text(-0.95, 0.0, "Observed\nsymbol $O_t$", ha="center", va="center", fontsize=10)
ax.set_xlim(-1.4, 3.95)
ax.set_ylim(-0.5, 2.1)
ax.set_aspect("equal")
ax.axis("off")
ax.set_title("HMM structure: emission probabilities E[i, k] (arrow width ~ probability)")
fig.savefig(FIG / "p1_hmm_structure.png", bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=150)
for ax, M, cols, title in [(axes[0], P, STATE_SHORT, "Transition matrix P"),
                           (axes[1], E, SYMBOL_SHORT, "Emission matrix E")]:
    im = ax.imshow(M, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(3), cols)
    ax.set_yticks(range(3), STATE_SHORT)
    ax.set_xlabel("next hidden state" if M is P else "observed symbol")
    ax.set_ylabel("current hidden state")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center",
                    color="white" if M[i, j] > 0.6 else "black")
    ax.set_title(title)
fig.colorbar(im, ax=axes, shrink=0.8, label="probability")
fig.savefig(FIG / "p1_P_E_heatmaps.png", bbox_inches="tight")
plt.close(fig)

# --------------------------------------------------------------------------
# R3 - n-step behaviour
# --------------------------------------------------------------------------
section("R3 - n-step behaviour")
rows = {f"n = {n}": hc.distribution_after(pi, P, n) for n in [0] + N_STEPS_TABLE}
table(pd.DataFrame(rows, index=STATES).T, "Distribution pi * P^n starting from pi (empirical frequencies)")
e0 = np.array([1.0, 0.0, 0.0])
rows = {f"n = {n}": hc.distribution_after(e0, P, n) for n in [0] + N_STEPS_TABLE}
table(pd.DataFrame(rows, index=STATES).T,
      "Distribution pi0 * P^n starting from pi0 = (1, 0, 0) (a 'Cooler than normal' month)")
for n in [2, 3, LARGE_N]:
    table(mat(hc.n_step_matrix(P, n), STATES, STATES), f"P^{n}")
P2, P3, PL = hc.n_step_matrix(P, 2), hc.n_step_matrix(P, 3), hc.n_step_matrix(P, LARGE_N)
selected = pd.DataFrame({
    "P^2": [P2[2, 2], P2[0, 0], P2[0, 2], P2[2, 0]],
    "P^3": [P3[2, 2], P3[0, 0], P3[0, 2], P3[2, 0]],
    f"P^{LARGE_N}": [PL[2, 2], PL[0, 0], PL[0, 2], PL[2, 0]],
}, index=["Warmer -> Warmer", "Cooler -> Cooler", "Cooler -> Warmer", "Warmer -> Cooler"])
table(selected, "Selected n-step transition probabilities")
summary["n_step"] = {"P2": P2.tolist(), "P3": P3.tolist(), f"P{LARGE_N}": PL.tolist()}

fig, axes = plt.subplots(1, 2, figsize=(13, 4.3), dpi=150, sharey=True)
ns = np.arange(0, 25)
for ax, start, name in [(axes[0], pi, r"$\pi$ = empirical frequencies"),
                        (axes[1], e0, r"$\pi_0$ = (1, 0, 0)  (start Cooler)")]:
    traj = np.array([hc.distribution_after(start, P, n) for n in ns])
    for j in range(3):
        ax.plot(ns, traj[:, j], "o-", ms=3.5, color=COLORS[j], label=STATES[j])
    ax.set_xlabel("n (months ahead)")
    ax.set_title(f"Distribution of $X_n$, {name}")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("probability")
axes[0].legend()
fig.savefig(FIG / "p1_n_step_distribution.png", bbox_inches="tight")
plt.close(fig)

# --------------------------------------------------------------------------
# R4 - Steady state
# --------------------------------------------------------------------------
section("R4 - Steady state")
ss = hc.steady_state(P)
table(pd.DataFrame([ss, pi], index=["steady state (pi = pi P)", "empirical frequency"],
                   columns=STATES), "Steady-state distribution")
text(f"Check pi P - pi = {ss @ P - ss}  (max |error| = {np.abs(ss @ P - ss).max():.2e})")
conv = None
for n in range(1, 500):
    if np.abs(hc.n_step_matrix(P, n) - ss).max() < 1e-6:
        conv = n
        break
text(f"Every row of P^n equals the steady state to within 1e-6 from n = {conv} on; "
     f"max |P^{LARGE_N} - steady| = {np.abs(PL - ss).max():.2e}.")
text("Mean recurrence times 1/pi_i (months): " +
     ", ".join(f"{s}: {1 / v:.2f}" for s, v in zip(STATES, ss)))
eigvals = np.sort(np.abs(np.linalg.eigvals(P)))[::-1]
text(f"|eigenvalues| of P: {eigvals}; the second largest ({eigvals[1]:.4f}) sets the "
     f"convergence speed (error ~ {eigvals[1]:.3f}^n).")
summary["steady_state"] = ss.tolist()
summary["convergence_n_1e-6"] = conv

# --------------------------------------------------------------------------
# R5 - Absorption analysis
# --------------------------------------------------------------------------
section("R5 - Absorption analysis")


def report_absorption(targets, label):
    res = hc.absorption_analysis(P, targets)
    names = [STATES[i] for i in res.order]
    tn = [STATES[i] for i in res.transient]
    an = [STATES[i] for i in res.absorbing]
    text(f"\n### {label}\n")
    table(mat(res.P_modified, STATES, STATES), "Modified matrix (target made absorbing)")
    table(mat(res.canonical, names, names), "Canonical form [[Q, R], [0, I]] (transient states first)")
    table(mat(res.Q, tn, tn), "Q (transient -> transient)")
    table(mat(res.R, tn, an), "R (transient -> absorbing)")
    table(mat(res.N, tn, tn), "Fundamental matrix N = (I - Q)^-1")
    table(mat(res.B, tn, an), "Absorption probabilities B = N R")
    table(pd.DataFrame({"t = N 1 (months)": res.t}, index=tn), "Expected number of steps to absorption")
    lim = hc.n_step_matrix(res.P_modified, 2000)
    table(mat(lim, STATES, STATES), "P_abs^n for n = 2000 (what P^n converges to)")
    return res


resA = report_absorption([2], "Scenario A - 'Warmer than normal' made absorbing "
                              "(expected months until the first warm-anomaly month)")
# Kac check: mean return time to Warmer = 1 + sum_j P[W, j] * t_j
t_full = np.zeros(3)
t_full[resA.transient] = resA.t
ret = 1 + P[2] @ t_full
text(f"Consistency check: mean return time to 'Warmer' = 1 + sum_j P[W,j] t_j = {ret:.4f} "
     f"= 1/pi_W = {1 / ss[2]:.4f}")
assert np.isclose(ret, 1 / ss[2])

resB = report_absorption([0, 2], "Scenario B - both extremes absorbing "
                                 "(starting from 'Near normal', which extreme comes first?)")
summary["absorption_A"] = {"N": resA.N.tolist(), "B": resA.B.tolist(), "t": resA.t.tolist()}
summary["absorption_B"] = {"N": resB.N.tolist(), "B": resB.B.tolist(), "t": resB.t.tolist()}

fig, axes = plt.subplots(1, 2, figsize=(12, 4), dpi=150)
axes[0].bar([STATES[i] for i in resA.transient], resA.t, color=[COLORS[i] for i in resA.transient])
for k, v in enumerate(resA.t):
    axes[0].text(k, v, f"{v:.2f}", ha="center", va="bottom")
axes[0].set_ylabel("expected months")
axes[0].set_title("A: expected months until first 'Warmer than normal'")
axes[1].bar(["absorbed in\nCooler", "absorbed in\nWarmer"], resB.B[0], color=[COLORS[0], COLORS[2]])
for k, v in enumerate(resB.B[0]):
    axes[1].text(k, v, f"{v:.3f}", ha="center", va="bottom")
axes[1].set_ylim(0, 1)
axes[1].set_title(f"B: from 'Near normal' (expected {resB.t[0]:.2f} months)")
fig.savefig(FIG / "p1_absorption.png", bbox_inches="tight")
plt.close(fig)

# --------------------------------------------------------------------------
# R7 - Forward algorithm
# --------------------------------------------------------------------------
section("R7 - Evaluation with the Forward algorithm")

# (a) short sequence, solved step by step and checked by brute force
short_obs = np.array([2, 2, 1])   # Humid, Humid, Normal
alpha, p_short = hc.forward(short_obs, P, E, pi)
p_brute, best_brute, best_brute_p = hc.brute_force(short_obs, P, E, pi)
text("(a) Short sequence O = (" + ", ".join(SYMBOLS[k] for k in short_obs) + ")")
table(mat(alpha, [f"t = {t + 1} ({SYMBOL_SHORT[k]})" for t, k in enumerate(short_obs)], STATES),
      "Forward variables alpha_t(i)", 6)
text(f"P(O) = sum_i alpha_3(i) = {p_short:.6f}; brute force over all 3^3 = 27 hidden paths "
     f"gives {p_brute:.6f}.")
assert np.isclose(p_short, p_brute)

# (b) the last 12 observed months
last = df.iloc[-12:]
obs12 = o[-12:]
x12 = x[-12:]
alpha12, p12 = hc.forward(obs12, P, E, pi)
_, logp12 = hc.forward_scaled(obs12, P, E, pi)
text(f"\n(b) Observed humidity symbols {last.index[0]:%b %Y} - {last.index[-1]:%b %Y}: "
     + ", ".join(SYMBOL_SHORT[k] for k in obs12))
table(mat(alpha12, [f"{d:%b %Y} ({SYMBOL_SHORT[k]})" for d, k in zip(last.index, obs12)], STATES),
      "Forward variables alpha_t(i)", 8)
text(f"P(O) = {p12:.6e}; log P(O) = {logp12:.4f} (scaled forward gives {np.log(p12):.4f}).")
filt = alpha12 / alpha12.sum(axis=1, keepdims=True)
table(mat(filt, [f"{d:%b %Y}" for d in last.index], STATES),
      "Filtered probabilities P(X_t = i | O_1..O_t) = alpha_t(i) / sum_j alpha_t(j)")

# (c) compare with a sequence of the same length drawn as 'all Normal'
for name, seq in [("12 x Normal humidity", np.full(12, 1)),
                  ("12 x More humid", np.full(12, 2)),
                  ("alternating Drier / More humid", np.tile([0, 2], 6))]:
    _, lp = hc.forward_scaled(seq, P, E, pi)
    text(f"log P(O) for '{name}': {lp:.4f}")

# (d) the whole 333-month record
_, logp_all = hc.forward_scaled(o, P, E, pi)
text(f"\n(d) Whole record (T = {len(o)}): log P(O) = {logp_all:.4f} "
     f"(per month {logp_all / len(o):.4f}).")
summary["forward"] = {"short_P": p_short, "last12_P": p12, "last12_logP": logp12,
                      "all_logP": logp_all}

# --------------------------------------------------------------------------
# R8 - Viterbi decoding
# --------------------------------------------------------------------------
section("R8 - Decoding with the Viterbi algorithm")
path_s, lp_s, _ = hc.viterbi(short_obs, P, E, pi)
text("(a) Short sequence: most likely hidden path = " + " -> ".join(STATES[i] for i in path_s)
     + f", P(path, O) = {np.exp(lp_s):.6f} (brute force: "
     + " -> ".join(STATES[i] for i in best_brute) + f", {best_brute_p:.6f}).")
assert tuple(path_s) == best_brute

path12, lp12, delta12 = hc.viterbi(obs12, P, E, pi)
dec = pd.DataFrame({
    "observed humidity": [SYMBOLS[k] for k in obs12],
    "Viterbi state": [STATES[i] for i in path12],
    "actual state (not used)": [STATES[i] for i in x12],
}, index=[f"{d:%b %Y}" for d in last.index])
table(dec, "(b) Viterbi decoding of the last 12 months")
acc12 = (path12 == x12).mean()
text(f"P(best path, O) = {np.exp(lp12):.6e}; share of P(O) explained by this single path = "
     f"{np.exp(lp12) / p12:.3f}. Agreement with the actual labels: {acc12:.1%} "
     f"({(path12 == x12).sum()}/12).")
table(mat(delta12, [f"{d:%b %Y}" for d in last.index], STATES), "Viterbi scores delta_t(i) (log scale)", 3)

path_all, _, _ = hc.viterbi(o, P, E, pi)
acc_all = (path_all == x).mean()
baseline = (x == 1).mean()
cm = pd.crosstab(pd.Series([STATES[i] for i in x], name="actual"),
                 pd.Series([STATES[i] for i in path_all], name="Viterbi")).reindex(
    index=STATES, columns=STATES, fill_value=0)
text(f"\n(c) Whole record: Viterbi agrees with the actual temperature state in {acc_all:.1%} of months "
     f"(always guessing 'Near normal' gives {baseline:.1%}).")
table(cm, "Confusion matrix, whole record (in-sample)", 0)

# Out-of-sample check: estimate on 1998-2019, decode 2020-2025.
split = df.index < "2020-01-01"
Ptr = hc.normalize_rows(hc.count_transitions(x[split], 3))
Etr = hc.normalize_rows(hc.count_emissions(x[split], o[split], 3, 3))
pitr = np.bincount(x[split], minlength=3) / split.sum()
path_te, _, _ = hc.viterbi(o[~split], Ptr, Etr, pitr)
acc_te = (path_te == x[~split]).mean()
base_te = (x[~split] == 1).mean()
text(f"(d) Out-of-sample: parameters from 1998-2019 ({split.sum()} months), Viterbi on "
     f"2020-2025 ({(~split).sum()} months): agreement {acc_te:.1%} "
     f"(always 'Near normal': {base_te:.1%}).")
summary["viterbi"] = {"last12_path": [STATES[i] for i in path12], "last12_accuracy": acc12,
                      "all_accuracy": acc_all, "baseline": baseline,
                      "test_accuracy_2020_2025": acc_te, "test_baseline": base_te}

# Alternative observation: the team's precipitation_group column
section("Why humidity and not precipitation as the observation")
o_rain = df["precipitation_group"].map({s: i for i, s in enumerate(RAIN_SYMBOLS)}).to_numpy()
E_rain = hc.normalize_rows(hc.count_emissions(x, o_rain, 3, 3))
table(mat(E_rain, STATES, RAIN_SYMBOLS), "Emission matrix if precipitation_group were the observation")
_, logp_rain = hc.forward_scaled(o_rain, P, E_rain, pi)
path_rain, _, _ = hc.viterbi(o_rain, P, E_rain, pi)
acc_rain = (path_rain == x).mean()
text(f"Viterbi with precipitation symbols: agreement {acc_rain:.1%}; decoded states used: "
     f"{sorted({STATES[i] for i in path_rain})}.")
text(f"Viterbi with humidity symbols: agreement {acc_all:.1%}.")
summary["precipitation_alternative"] = {"E": E_rain.tolist(), "accuracy": acc_rain,
                                        "logP": logp_rain}

# Viterbi figures
fig, axes = plt.subplots(2, 1, figsize=(13, 5.5), dpi=150, sharex=True,
                         gridspec_kw={"height_ratios": [1, 1.4]})
idx = np.arange(12)
axes[0].scatter(idx, obs12, s=90, c=[["#8c510a", "#bdbdbd", "#01665e"][k] for k in obs12])
axes[0].set_yticks(range(3), SYMBOL_SHORT)
axes[0].set_ylim(-0.5, 2.5)
axes[0].set_title("Observed humidity symbols")
axes[0].grid(alpha=0.3)
axes[1].plot(idx, x12, "s-", color="black", ms=8, label="actual (hidden) state", alpha=0.6)
axes[1].plot(idx, path12, "o--", color="#d95f0e", ms=6, label="Viterbi path")
axes[1].set_yticks(range(3), STATE_SHORT)
axes[1].set_ylim(-0.5, 2.5)
axes[1].set_xticks(idx, [f"{d:%b\n%Y}" for d in last.index])
axes[1].legend(loc="upper left")
axes[1].set_title(f"Viterbi decoding, agreement {acc12:.0%}")
axes[1].grid(alpha=0.3)
fig.savefig(FIG / "p1_viterbi_last12.png", bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(15, 3.6), dpi=150)
ax.plot(df.index, x, drawstyle="steps-mid", color="black", alpha=0.5, label="actual state")
ax.plot(df.index, path_all + 0.08, drawstyle="steps-mid", color="#d95f0e", lw=1, label="Viterbi (offset +0.08)")
ax.set_yticks(range(3), STATE_SHORT)
ax.set_title(f"Viterbi decoding of the whole record from humidity only (agreement {acc_all:.1%})")
ax.legend(loc="upper left", ncol=2)
ax.grid(alpha=0.3)
fig.savefig(FIG / "p1_viterbi_full_record.png", bbox_inches="tight")
plt.close(fig)

# --------------------------------------------------------------------------
# Save outputs
# --------------------------------------------------------------------------
(RES / "results.md").write_text("# Project 1 - computed results\n\n_Generated by "
                                "`project1_hmm/run_project1.py`; do not edit by hand._\n"
                                + "\n".join(md), encoding="utf-8")
(RES / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
out = df[["temperature_c", "temperature_anomaly_c", "temperature_state",
          "specific_humidity_gkg", "humidity_normal_gkg", "humidity_anomaly_gkg",
          "humidity_symbol"]].copy()
out["viterbi_state"] = [STATES[i] for i in path_all]
out.to_csv(RES / "hmm_sequences.csv", index_label="month")
print(f"\nSaved results to {RES} and figures to {FIG}")
