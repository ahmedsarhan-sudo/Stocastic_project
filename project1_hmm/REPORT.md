# Project 1 — Application of a Hidden Markov Model

**Inferring the monthly temperature-anomaly regime of Egypt from humidity observations**

Stochastic Processes, Fall 2026, Course Project 1 · **Team A** · Submitted 5 December 2026

## Team members

| #  | Name | ID |
|----|------|----|
| 1  |      |    |
| 2  |      |    |
| 3  |      |    |
| 4  |      |    |
| 5  |      |    |
| 6  |      |    |
| 7  |      |    |
| 8  |      |    |
| 9  |      |    |
| 10 |      |    |

## Summary

We model the month-to-month behaviour of the temperature anomaly over Egypt
(24.5–37° E, 21.5–33° N) as a three-state hidden Markov chain. We cannot see
that state in this model. Each month we only see whether the air was drier, normal or
more humid than usual for that calendar month. All matrices are estimated from
333 months of NASA satellite and reanalysis data (Jan 1998 – Sep 2025). We then
analyse the hidden chain (n-step behaviour, steady state, absorption) and use
the Forward and Viterbi algorithms on real observation sequences.

Main findings:

- **Persistence.** A month that is warmer than normal is followed by another
  warm month 38.3 % of the time. That is 2.7 times the long-run rate.
- **Long-run proportions.** In the long run, 71.1 % of months are near normal,
  14.8 % are cooler and 14.2 % are warmer than normal.
- **Time to a warm anomaly.** Starting from a near-normal month, the first
  warmer-than-normal month comes after 9.8 months on average.
- **Decoding.** From the humidity readings alone, Viterbi recovers the true state
  in 73.0 % of months over the whole record, and in 11 of the last 12 months.

All calculations are implemented in Python (NumPy) in
[`hmm_core.py`](hmm_core.py) and [`run_project1.py`](run_project1.py).
No HMM library was used. Every number in this report is printed by
`run_project1.py` and saved in [`results/results.md`](results/results.md).

---

## R1 — Problem and model

### The problem

Egypt's monthly temperature follows a strong seasonal cycle: the normal
temperature is 13.5 °C in January and 30.4 °C in August. What matters for
agriculture, energy demand and public health is the **anomaly**, meaning how
far a month is from the normal for *that* calendar month. Warm anomalies raise
cooling-energy demand and heat stress. Cool anomalies affect winter crops.

We ask three questions:

1. How do anomaly regimes follow one another from month to month?
2. How long until the next warm-anomaly month?
3. Can the regime be inferred from humidity, a different and cheaper
   measurement, when temperature itself is not used?

### Data

| Item | Value |
|---|---|
| File | `data/processed_data/data_to_work.csv` (prepared by the team in `notebooks/`) |
| Sources | NASA MERRA-2 (2 m temperature, 2 m specific humidity) and GPM IMERG (precipitation), area-averaged over the study box through NASA Giovanni |
| Period | January 1998 – September 2025, **333 consecutive months** |
| Variables used | `temperature_state` (hidden state), `specific_humidity_gkg` (to build the observation) |

### Hidden states $X_t$ (temperature-anomaly regime)

The normal for each calendar month is the average over all years. The anomaly
is the observed temperature minus that normal. The states use the team's ±1 °C
rule, which is about one standard deviation of the anomaly (0.955 °C):

| Index | Hidden state | Rule | Months |
|---|---|---|---|
| 0 | Cooler than normal | anomaly < −1 °C | 49 |
| 1 | Near normal | −1 °C ≤ anomaly ≤ +1 °C | 237 |
| 2 | Warmer than normal | anomaly > +1 °C | 47 |

### Observation symbols $O_t$ (specific-humidity anomaly)

We use the same method for humidity: monthly specific humidity minus its
calendar-month normal. The threshold is ±0.4 g/kg, which is again about one
standard deviation (0.367 g/kg). This makes it the same kind of rule as the
temperature threshold.

| Index | Symbol | Rule | Months |
|---|---|---|---|
| 0 | Drier than normal | anomaly < −0.4 g/kg | 38 |
| 1 | Normal humidity | −0.4 ≤ anomaly ≤ +0.4 g/kg | 253 |
| 2 | More humid than normal | anomaly > +0.4 g/kg | 42 |

**Why humidity is a sensible observation.** Warmer air can hold more water
vapour (the Clausius–Clapeyron relation). So a warm anomaly tends to show up as
a humid anomaly, and the two anomaly series have correlation 0.60. We also
tried the team's `precipitation_group` column as the observation. Its
correlation with the temperature anomaly is only −0.22. With it, Viterbi
decodes *every* month as "Near normal", so it carries almost no information
about the hidden state (see R8, last part). We therefore use humidity.

### Why the Markov property is reasonable

**Physical reason.** Monthly anomalies are driven by slowly varying factors:
sea-surface temperature of the Mediterranean and Red Sea, soil moisture, and
persistent large-scale circulation patterns. These carry "memory" from one
month to the next. Most of that memory is held in the *current* state of the
atmosphere and ocean, which is exactly what the Markov property assumes:

$$P(X_{t+1}=j \mid X_t=i, X_{t-1}, \dots, X_1) = P(X_{t+1}=j \mid X_t=i).$$

**Statistical check.** We ran likelihood-ratio (G) tests on the 333-month state
sequence:

| H0 | H1 | G | df | p-value |
|---|---|---|---|---|
| months are independent (order 0) | first-order Markov | 29.25 | 4 | 7.0 × 10⁻⁶ |
| first-order Markov (order 1) | second-order Markov | 18.25 | 12 | 0.108 |

Independence is strongly rejected: last month's state clearly matters. The
first-order model is **not** rejected against a second-order one at the 5 %
level, so knowing the month before last adds no significant information. A
first-order chain is both necessary and sufficient here.

**HMM assumption.** The second assumption of an HMM is that $O_t$ depends only
on $X_t$. It is reasonable here because the humidity anomaly and the temperature
anomaly of the same month respond to the same air mass.

---

## R2 / R6 — HMM parameters P, E and π

### Estimation

The hidden states are known for the historical record, so every parameter is a
**maximum-likelihood estimate from counts**:

$$p_{ij} = \frac{n_{ij}}{\sum_k n_{ik}}, \qquad
e_i(k) = \frac{m_{ik}}{\sum_l m_{il}}, \qquad
\pi_i = \frac{\#\{t : X_t = i\}}{T}.$$

Here $n_{ij}$ counts transitions $i \to j$ between consecutive months, and
$m_{ik}$ counts months with state $i$ and symbol $k$.

**Choice of π.** The data form one long sequence, so the usual estimate of π
from the first month alone would just be (0, 1, 0). Instead we take π as the
fraction of all months spent in each state. This is the best estimate of the
state of a month picked without other information. R4 shows that it is almost
equal to the steady state.

**Transition counts and transition matrix P**

| from \ to | Cooler | Near | Warmer | Row total |
|---|---|---|---|---|
| Cooler | 14 | 31 | 4 | 49 |
| Near | 33 | 178 | 25 | 236 |
| Warmer | 2 | 27 | 18 | 47 |

$$P = \begin{pmatrix}
0.2857 & 0.6327 & 0.0816\\
0.1398 & 0.7542 & 0.1059\\
0.0426 & 0.5745 & 0.3830
\end{pmatrix}$$

(rows and columns ordered Cooler, Near, Warmer)

**Emission counts and emission matrix E**

| state \ symbol | Drier | Normal | More humid |
|---|---|---|---|
| Cooler | 20 | 28 | 1 |
| Near | 17 | 201 | 19 |
| Warmer | 1 | 24 | 22 |

$$E = \begin{pmatrix}
0.4082 & 0.5714 & 0.0204\\
0.0717 & 0.8481 & 0.0802\\
0.0213 & 0.5106 & 0.4681
\end{pmatrix}$$

**Initial distribution**

$$\pi = (0.1471,\; 0.7117,\; 0.1411)$$

**Row-sum check.** Every row of P sums to 1, every row of E sums to 1, and π
sums to 1. The script verifies this with `is_stochastic` and stops with an
error if any check fails.

**Reading the matrices.**

- The diagonal of P (0.29, 0.75, 0.38) shows that every regime tends to
  persist.
- A jump straight from one extreme to the other is rare: Warmer → Cooler has
  probability 0.043 and Cooler → Warmer has 0.082.
- In E, a cool month is "drier than normal" 41 % of the time but almost never
  "more humid" (2 %).
- A warm month is "more humid" 47 % of the time and almost never "drier" (2 %).

### State-transition diagram (R2)

![State-transition diagram of the hidden chain](figures/p1_state_transition_diagram.png)

### HMM structure (hidden states and emissions)

![HMM structure with emission probabilities](figures/p1_hmm_structure.png)

![Heatmaps of P and E](figures/p1_P_E_heatmaps.png)

---

## R3 — n-step behaviour

The distribution after $n$ steps is $\pi^{(n)} = \pi \, P^n$, and
$(P^n)_{ij} = P(X_{t+n}=j \mid X_t=i)$.

**Starting from π (empirical frequencies):**

| n | Cooler | Near | Warmer |
|---|---|---|---|
| 0 | 0.1471 | 0.7117 | 0.1411 |
| 1 | 0.1476 | 0.7110 | 0.1415 |
| 2 | 0.1476 | 0.7109 | 0.1415 |
| 3 | 0.1476 | 0.7108 | 0.1416 |
| 12 | 0.1476 | 0.7108 | 0.1416 |
| 50 | 0.1476 | 0.7108 | 0.1416 |

Because π is already almost the steady state, it hardly changes. To show the
dynamics, we also start from a month known to be **Cooler than normal**,
$\pi_0 = (1, 0, 0)$:

| n | Cooler | Near | Warmer |
|---|---|---|---|
| 0 | 1.0000 | 0.0000 | 0.0000 |
| 1 | 0.2857 | 0.6327 | 0.0816 |
| 2 | 0.1736 | 0.7048 | 0.1216 |
| 3 | 0.1533 | 0.7113 | 0.1354 |
| 6 | 0.1477 | 0.7109 | 0.1414 |
| 12 | 0.1476 | 0.7108 | 0.1416 |
| 50 | 0.1476 | 0.7108 | 0.1416 |

**n-step transition matrices**

$$P^2 = \begin{pmatrix}
0.1736 & 0.7048 & 0.1216\\
0.1499 & 0.7182 & 0.1319\\
0.1088 & 0.6802 & 0.2110
\end{pmatrix},\quad
P^3 = \begin{pmatrix}
0.1533 & 0.7113 & 0.1354\\
0.1489 & 0.7123 & 0.1388\\
0.1352 & 0.7031 & 0.1617
\end{pmatrix},\quad
P^{50} = \begin{pmatrix}
0.1476 & 0.7108 & 0.1416\\
0.1476 & 0.7108 & 0.1416\\
0.1476 & 0.7108 & 0.1416
\end{pmatrix}$$

**Selected n-step probabilities**

| Event | n = 2 | n = 3 | n = 50 |
|---|---|---|---|
| Warmer → Warmer | 0.2110 | 0.1617 | 0.1416 |
| Cooler → Cooler | 0.1736 | 0.1533 | 0.1476 |
| Cooler → Warmer | 0.1216 | 0.1354 | 0.1416 |
| Warmer → Cooler | 0.1088 | 0.1352 | 0.1476 |

**Interpretation.**

- If this month is warmer than normal, the chance that the month two months
  from now is also warm is 21 %, against a long-run rate of 14 %. After three
  months it is 16 %, so the extra chance is almost gone.
- After about six months the current anomaly no longer tells us anything: every
  row of $P^n$ is the same.

![n-step distribution](figures/p1_n_step_distribution.png)

---

## R4 — Steady state

We solve $\pi = \pi P$ with $\sum_i \pi_i = 1$. We write it as
$(P - I)^\top \pi^\top = 0$, replace one of the dependent equations by
$\pi_1 + \pi_2 + \pi_3 = 1$, and solve the 3 × 3 linear system:

| | Cooler | Near | Warmer |
|---|---|---|---|
| Steady state $\pi^*$ | **0.1476** | **0.7108** | **0.1416** |
| Fraction of months observed in each state (1998–2025) | 0.1471 | 0.7117 | 0.1411 |

The residual is $\max|\pi^* P - \pi^*| = 5.6 \times 10^{-17}$.

**Interpretation.**

- In the long run, about **71 %** of months are near normal, **14.8 %** are
  cooler and **14.2 %** are warmer than normal.
- The model reproduces the observed frequencies almost exactly.
- Mean recurrence times $1/\pi^*_i$: a cooler-than-normal month comes back on
  average every **6.8 months**, and a warmer-than-normal month every
  **7.1 months**.

**Confirmation with $P^n$.**

- Every row of $P^n$ equals $\pi^*$ to within $10^{-6}$ from $n = 12$ on.
- $P^{50}$ matches $\pi^*$ to machine precision ($1.1 \times 10^{-16}$).
- The eigenvalues of P have moduli 1, 0.293 and 0.130. The error therefore
  shrinks like $0.293^n$, which explains the fast convergence.
- The chain is irreducible and aperiodic (all $p_{ij} > 0$), so the steady state
  is unique and is the limit from any starting distribution.

---

## R5 — Absorption analysis

The chain has no natural absorbing state. As the hand-out suggests, we make a
target state absorbing. We study two scenarios.

### Scenario A — "Warmer than normal" made absorbing

Question: *starting from each state, how many months until the first
warmer-than-normal month?*

**Canonical form.** Transient states come first (Cooler, Near), then the
absorbing state (Warmer):

$$P_A = \left(\begin{array}{cc|c}
0.2857 & 0.6327 & 0.0816\\
0.1398 & 0.7542 & 0.1059\\ \hline
0 & 0 & 1
\end{array}\right)
= \begin{pmatrix} Q & R\\ 0 & I \end{pmatrix},\quad
Q = \begin{pmatrix} 0.2857 & 0.6327\\ 0.1398 & 0.7542 \end{pmatrix},\quad
R = \begin{pmatrix} 0.0816\\ 0.1059 \end{pmatrix}$$

**Fundamental matrix, absorption probabilities and expected times:**

$$N = (I-Q)^{-1} = \begin{pmatrix} 2.8222 & 7.2651\\ 1.6058 & 8.2026 \end{pmatrix},\quad
B = NR = \begin{pmatrix} 1\\ 1 \end{pmatrix},\quad
t = N\mathbf{1} = \begin{pmatrix} 10.09\\ 9.81 \end{pmatrix}\text{ months}$$

**Interpretation.**

- **t**: starting from a cooler month, the first warm-anomaly month comes after
  **10.1 months** on average. Starting from a near-normal month, it comes after
  **9.8 months**.
- **N**: starting from Near normal, the process spends on average 8.2 months
  in Near normal and 1.6 months in Cooler before the warm month arrives.
- **B**: B = 1 because there is only one absorbing state. A warm anomaly is
  certain to happen eventually.
- **Check.** By Kac's formula, the mean return time to Warmer is
  $1 + \sum_j p_{Wj} t_j = 7.0638$. This equals $1/\pi^*_W = 7.0638$ from R4,
  so the two analyses agree.
- **Limit of $P^n$.** For the modified chain, $P_A^n$ converges to a matrix
  whose every row is (0, 0, 1): in the long run all probability ends up in the
  absorbing state.

### Scenario B — both extremes made absorbing

Question: *starting from a near-normal month, which extreme comes first, and
when?* Here B is no longer trivial.

$$Q = (0.7542),\quad R = (0.1398\;\; 0.1059),\quad
N = (4.069),\quad B = NR = (0.569\;\; 0.431),\quad t = 4.07 \text{ months}$$

**Interpretation.**

- Starting from Near normal, the chain leaves the near-normal regime after
  **4.07 months** on average.
- When it leaves, the next extreme is cooler with probability **56.9 %** and
  warmer with probability **43.1 %**.
- $P_B^n$ converges to the matrix with rows (1, 0, 0), (0.569, 0, 0.431) and
  (0, 0, 1).

![Absorption results](figures/p1_absorption.png)

---

## R7 — Evaluation with the Forward algorithm

The Forward algorithm computes $P(O \mid \lambda)$ by summing over all hidden
paths in $O(TN^2)$ operations:

$$\alpha_1(i) = \pi_i\, e_i(o_1), \qquad
\alpha_{t+1}(j) = \Big[\sum_i \alpha_t(i)\, p_{ij}\Big]\, e_j(o_{t+1}), \qquad
P(O) = \sum_i \alpha_T(i).$$

### (a) Worked example: O = (More humid, More humid, Normal)

| t | symbol | $\alpha_t$(Cooler) | $\alpha_t$(Near) | $\alpha_t$(Warmer) |
|---|---|---|---|---|
| 1 | More humid | 0.003003 | 0.057057 | 0.066066 |
| 2 | More humid | 0.000238 | 0.006645 | 0.014787 |
| 3 | Normal | 0.000929 | 0.011583 | 0.003261 |

**Result.** $P(O) = 0.000929 + 0.011583 + 0.003261 = \mathbf{0.015773}$.

**Check.** We enumerated all $3^3 = 27$ hidden paths by brute force and got the
same value. The unit tests also check the Forward algorithm against brute force
on random models.

### (b) A real sequence: the last 12 months (Oct 2024 – Sep 2025)

The observed humidity symbols were:

Normal, Normal, Normal, **More humid**, Normal, Normal, Normal, Normal, Normal,
Normal, **More humid**, Normal

$$P(O) = 9.150 \times 10^{-4}, \qquad \log P(O) = -6.9966$$

The scaled forward algorithm, which avoids underflow on long sequences, gives
the same log-probability. The full α table is in `results/results.md`.

**Filtered probabilities.** Normalising each $\alpha_t$ gives the filtered
probability $P(X_t \mid o_1,\dots,o_t)$:

- After a "More humid" month (Jan 2025 and Aug 2025), the probability of
  Warmer jumps from about 0.08 to **0.49**.
- After a "Normal" month, Near normal returns to about 0.80.

**Comparison with other sequences of the same length:**

| Sequence (12 months) | log P(O) |
|---|---|
| Actual Oct 2024 – Sep 2025 | −7.00 |
| 12 × Normal humidity | −3.23 |
| 12 × More humid | −20.14 |
| alternating Drier / More humid | −27.24 |

**Interpretation.**

- The actual sequence is quite typical.
- A full year of humid anomalies would be about $e^{13}$ times less likely.
- Rapid switching between dry and humid is the least likely, because the model
  has learned that regimes persist and that extreme-to-extreme jumps are rare.

### (c) Whole record

For all 333 months, $\log P(O) = -233.42$, or −0.70 per month.

---

## R8 — Decoding with the Viterbi algorithm

Viterbi finds $\arg\max_{X} P(X, O)$ by dynamic programming in log space:

$$\delta_1(i) = \log \pi_i + \log e_i(o_1), \qquad
\delta_{t+1}(j) = \max_i\big[\delta_t(i) + \log p_{ij}\big] + \log e_j(o_{t+1}),$$

followed by backtracking through $\psi_{t+1}(j) = \arg\max_i[\delta_t(i) + \log p_{ij}]$.

### (a) Worked example: O = (More humid, More humid, Normal)

- Most likely path: **Warmer → Warmer → Near normal**, with
  $P(X, O) = 0.005770$.
- Brute force over the 27 paths gives the same path.

### (b) The last 12 months

| Month | Observed humidity | Viterbi state | Actual state (not used by Viterbi) |
|---|---|---|---|
| Oct 2024 | Normal humidity | Near normal | Near normal |
| Nov 2024 | Normal humidity | Near normal | Near normal |
| Dec 2024 | Normal humidity | Near normal | Near normal |
| Jan 2025 | More humid than normal | Near normal | **Warmer than normal** |
| Feb 2025 | Normal humidity | Near normal | Near normal |
| Mar 2025 | Normal humidity | Near normal | Near normal |
| Apr 2025 | Normal humidity | Near normal | Near normal |
| May 2025 | Normal humidity | Near normal | Near normal |
| Jun 2025 | Normal humidity | Near normal | Near normal |
| Jul 2025 | Normal humidity | Near normal | Near normal |
| Aug 2025 | More humid than normal | Near normal | Near normal |
| Sep 2025 | Normal humidity | Near normal | Near normal |

Probability of the best path: $P(X^*, O) = 3.96 \times 10^{-5}$. The decoded path
matches the actual state in **11 of 12 months**.

**Why January 2025 is missed.**

- Its δ scores are close: −4.204 for Near normal against −4.403 for Warmer.
- A single "More humid" month is not enough evidence to leave the very
  persistent Near-normal state ($p_{NN} = 0.754$) and come back next month.
- Filtering (R7) put Warmer at 0.49 for that month, so the evidence was almost
  balanced.
- The best single path accounts for only 4.3 % of $P(O)$. Many other paths are
  nearly as likely.

![Viterbi decoding of the last 12 months](figures/p1_viterbi_last12.png)

### (c) Whole record and an out-of-sample check

- **In-sample.** Over all 333 months, the Viterbi path from humidity alone
  agrees with the actual temperature state in **73.0 %** of months. Always
  guessing "Near normal" scores 71.2 %.
- **Out-of-sample.** We estimated P, E and π on 1998–2019 and decoded 2020–2025
  (69 months). Agreement was **71.0 %**, against a 63.8 % baseline, so the gain
  holds on data the model never saw.
- **Confusion matrix (in-sample):**

| actual \ Viterbi | Cooler | Near | Warmer |
|---|---|---|---|
| Cooler | 10 | 38 | 1 |
| Near | 6 | 223 | 8 |
| Warmer | 1 | 36 | 10 |

- **Pattern of errors.** When Viterbi says Cooler or Warmer, it is usually right
  (10 of 17 and 10 of 19), and it almost never mixes up the two extremes. Most
  errors are extreme months labelled Near normal. This is the expected cautious
  behaviour when the observation is only partly informative.

![Viterbi over the whole record](figures/p1_viterbi_full_record.png)

### Humidity versus precipitation as the observation

If the team's `precipitation_group` (Very low / Some rain / Relatively wet) is
used as the observation instead, the emission rows are almost the same for
every state:

| state \ symbol | Very low | Some rain | Relatively wet |
|---|---|---|---|
| Cooler | 0.245 | 0.224 | 0.531 |
| Near | 0.414 | 0.283 | 0.304 |
| Warmer | 0.255 | 0.340 | 0.404 |

In that case Viterbi labels every month "Near normal" (71.2 %, the same as the
baseline). This confirms the choice made in R1.

---

## Discussion and limitations

- **Thresholds.** The ±1 °C and ±0.4 g/kg thresholds are working choices of
  about one standard deviation. They are not official definitions from a
  weather service. Different thresholds change the matrices, but not the
  method.
- **Baseline climate.** The monthly normals are averaged over 1998–2025, which
  includes a warming trend. A strict forecasting study would take the normals
  from the training period only.
- **Time-homogeneity.** We assume one P for all seasons and years. With only
  333 months, a separate P for each season would be poorly estimated.
- **Spatial average.** The data are an average over a large area, not a single
  weather station.
- **Hidden state in practice.** Temperature is easy to measure, so the HMM here
  is mainly a demonstration of inference. It shows how much one variable
  (humidity) tells us about another (thermal regime) when only the first is
  available.

---

## Requirement checklist

| Req. | Where in this report | Code |
|---|---|---|
| R1 Problem and model | R1 (states, symbols, Markov-property test) | `run_project1.py` (R1 block) |
| R2 Transition matrix, diagram, row sums | R2 / R6 | `count_transitions`, `normalize_rows`, `is_stochastic`, `draw_chain` |
| R3 n-step (n = 2, 3, 50) | R3 | `distribution_after`, `n_step_matrix` |
| R4 Steady state + $P^n$ check | R4 | `steady_state` |
| R5 Canonical form, N, B, t | R5 (scenarios A and B) | `absorption_analysis` |
| R6 HMM parameters P, E, π; R2–R5 on hidden chain | R2 / R6, R3–R5 | `count_emissions` |
| R7 Forward algorithm | R7 | `forward`, `forward_scaled` |
| R8 Viterbi algorithm | R8 | `viterbi` |

## How to run

From the repository root (Python 3.10 or newer, with numpy, pandas, scipy,
matplotlib and tabulate installed):

```
python project1_hmm/run_project1.py      # all results, figures, results.md
python -m pytest project1_hmm -q         # checks Forward/Viterbi vs brute force, etc.
```

| File | Contents |
|---|---|
| `hmm_core.py` | estimation, n-step, steady state, absorption, Forward, Viterbi, brute-force checks |
| `run_project1.py` | the full analysis for R1–R8, figures and result tables |
| `test_hmm_core.py` | unit tests |
| `results/results.md`, `results/results.json` | every computed number |
| `results/hmm_sequences.csv` | month-by-month states, symbols and Viterbi path |
| `figures/` | all figures used in this report |

## References

- L. R. Rabiner, "A tutorial on hidden Markov models and selected applications
  in speech recognition", *Proc. IEEE* 77(2), 1989.
- T. W. Anderson and L. A. Goodman, "Statistical inference about Markov chains",
  *Ann. Math. Statist.* 28(1), 1957.
- NASA GES DISC, Giovanni: MERRA-2 `M2TMNXSLV` (T2M, QV2M) and GPM IMERG
  `GPM_3IMERGDF` v07.
