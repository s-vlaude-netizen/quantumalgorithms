# Research Log

Chronological, append-only. Negative results stay in — an idea that fails under
realistic noise is a result, and re-deriving that it fails costs more than
writing it down.

Every entry records: what was asked, what was measured, what the number was,
and what it means. Claims without a measurement behind them are marked
`[unverified]`.

---

## Session 1 — 2026-08-25

### Setup

Environment: Qiskit 2.5.2, Aer 0.17.2, qiskit-ibm-runtime 0.49.0 (68 fake
backends carrying real IBM calibration snapshots), qiskit-nature 0.8.0,
PySCF 2.14.0. 4 CPU cores, 15 GB RAM.

### Framing decision: what to optimise

Simulator wall-clock is the wrong objective. On hardware the cost of a
variational algorithm is circuit executions, so the ledger optimises

```
hardware_seconds = n_shots × (circuit_duration + reset_delay)
                 + n_circuits × per_circuit_overhead
```

with `circuit_duration` computed as the critical path through the *transpiled*
circuit using the target's real per-gate durations, `reset_delay = 250 µs`
(representative of reset-by-delay on IBM Eagle/Heron), and a 1 ms per-circuit
load overhead. Simulator seconds are recorded separately for transparency and
never used to compare algorithms.

Consequence for interpreting everything below: **grouping does not reduce
shots, it reduces circuits and variance-per-shot.** At a fixed shot budget,
better grouping means each group gets more shots and the energy estimate is
tighter; it also cuts the per-circuit overhead term.

### Verified: problem encodings

Checked independently rather than trusted:

| check | result |
|---|---|
| H₂/STO-3G total FCI (electronic + nuclear) | −1.1374 Ha — matches literature |
| LiH/STO-3G total FCI | −7.882 Ha — matches literature |
| MaxCut on triangle / C₅ / K₄ | 2 / 4 / 4 — all correct |
| Portfolio QUBO → Ising vs. direct objective enumeration | exact match to 1e-8 |
| Portfolio optimum respects cardinality constraint | yes (|x| = B) |

### Verified: measurement grouping

The dangerous failure mode is a basis change that is *almost* right — energies
stay plausible and every downstream benchmark is silently wrong. So the
grouping is checked algebraically, not by sampling: for random 4-qubit states
and random 20-term Hamiltonians, the expectation values reconstructed through
each group's basis change match exact statevector expectation values to 1e-10,
for all three methods (`none`, `qwc`, `commuting`). 21 tests pass.

General-commuting groups use a Clifford obtained by inverting
`synth_circuit_from_stabilizers` on a GF(2)-independent generating subset. When
that Clifford fails to diagonalise every member (it should not, but a silent
wrong answer is unacceptable), the code falls back to term-by-term measurement
rather than returning a wrong energy.

### Result 1 — grouping effectiveness on molecular Hamiltonians

Greedy clique cover, terms ordered by |coefficient| descending:

| molecule | qubits | terms | ungrouped | QWC | commuting | commuting vs. naive |
|---|---|---|---|---|---|---|
| H₂ | 2 | 5 | 4 | 2 | 2 | 2.0× |
| H₄ | 6 | 165 | 164 | 37 | **10** | **16.4×** |
| LiH | 10 | 631 | 630 | 172 | **41** | **15.4×** |
| BeH₂ (4e,6o) | 10 | 327 | 326 | 91 | **16** | **20.4×** |

(Re-measured after the reproducibility fix in Result 8. The commuting counts —
the ones that matter — are unchanged; the QWC counts moved by one each, which is
the tie-break change and not a physical difference.)

General commuting beats QWC by 4.2–5.6× on these Hamiltonians. Grouping time is
negligible (< 1 s for LiH). This is the cheapest large win available and it is
now the package default.

### Result 2 — the hardware-efficient ansatz is not the bottleneck

Before blaming noise for VQE error, checked whether the ansatz can represent
the answer at all. Exact (statevector, BFGS, 6 restarts) optimisation of the
2-qubit H₂ Hamiltonian:

| ansatz | parameters | best exact energy error |
|---|---|---|
| hea:1 | 8 | 6.0e-12 |
| hea:2 | 12 | 1.0e-11 |
| hea:3 | 16 | 4.3e-13 |

So for H₂ the ansatz is fully expressive. A first end-to-end run
(COBYLA, 4096 shots/eval, 80 iterations) reached only 2.6e-2 Ha error on the
*noiseless* simulator — ~16× worse than chemical accuracy (1.594e-3 Ha).

**The error is the optimiser under shot noise, not the ansatz and not the
device.** That reframes the research target: the lever is how the shot budget
is spent, across measurement groups and across optimiser iterations.

### Design decision: budget parity

Comparing optimisers by tuning `maxiter` per optimiser is not a comparison. The
shot budget is now enforced inside the energy oracle (`BudgetExceeded`), so
every configuration is stopped at exactly the same number of circuit
executions and the question becomes only "how well did it spend them".

Headline metric is `noiseless_error`: the exact energy at the parameters the
optimiser ended on. This separates *did we find the right state* from *can we
read the energy off precisely* — different problems with different fixes.

### Variance model

Shot allocation across groups uses Neyman allocation, `n_g ∝ sqrt(Var_g)`, on a
running variance estimate. Two choices that differ from the literature:

1. **Variance is measured empirically from the shots already taken** — the
   per-shot group value automatically contains every intra-group covariance,
   which a `(Σ|c_i|)²` proxy gets badly wrong for large commuting groups. Costs
   no extra circuits.
2. **The estimate forgets** (`decay = 0.85` per batch). Group variances are
   *not* stationary: they change as the ansatz state moves during optimisation.
   An estimator that never forgets is biased toward the variance of a state the
   optimiser has already left. `[unverified]` — the decay value is a guess and
   needs an ablation.

Shrinkage toward the `(Σ|c_i|)²` prior with pseudo-count 64 keeps early
allocations from chasing noise in a variance estimated from a handful of shots.

### Result 3 — variance-adaptive shot allocation  ⚠️ **SUPERSEDED — see Result 18**

*Original entry, kept because the correction is the point.* Experiment 001, H₂,
ideal simulator, 120k shot budget, **4 seeds**. Paired against
`cobyla|qwc|uniform` on `noiseless_error`:

| configuration | ratio | W/L/T |
|---|---|---|
| `qwc \| coefficient` | 0.628 | 4/0/0 |
| **`qwc \| adaptive`** | **0.264** | **4/0/0** |
| `spsa \| commuting \| adaptive` | 0.487 | 4/0/0 |

At the time this was read as "Neyman allocation gives a 3.8× error reduction at
equal shot count, worth ~14× fewer shots". **That reading does not survive more
seeds.** See Result 18.

### Result 4 — a fixed shot budget has an interior optimum in shots-per-evaluation

At fixed budget `B`, spending `s` shots per evaluation buys `B/2s` iterations.
Sweep on H₂, 120k budget, 8 seeds (experiment 002):

| shots/eval | ~iters | COBYLA | SPSA |
|---|---|---|---|
| 256 | 234 | 1.44e-2 | 1.05e-2 |
| 1024 | 58 | 7.66e-3 | 7.41e-3 |
| **2048** | **29** | **3.89e-3** | 6.10e-3 |
| **4096** | **14** | 1.42e-2 | **4.90e-3** |
| 8192 | 7 | 1.91e-2 | 7.44e-3 |

Both are U-shaped with a clear interior optimum, ~5× between best and worst.
There is an analytic reason: SPSA's accumulated parameter noise over `K` steps
at fixed budget goes as `K^(2-2α)/B ≈ K^0.8/B` with `α ≈ 0.6`, so *more*
iterations means *more* accumulated noise, while too few means no convergence.

### Negative result — adaptive shot escalation across iterations does not pay

Two schemes tried, both worse than fixed-shot baselines on H₂:

* **iCANS** (per-parameter shots from gradient variance). Needs `2n` circuit
  evaluations per step — 24 for a 12-parameter ansatz — and lost badly
  (2.2e-1 vs COBYLA's 2.3e-3).
* **Adaptive SPSA controlled on gradient SNR.** The rule
  `s* = τ²σ²/(2c²g²)` diverges: the gradient genuinely goes to zero at the
  minimum, so no finite shot count meets a fixed SNR target. It saturated at
  `max_shots` within a few iterations. Measured 1.1e-2 vs plain SPSA's 6.5e-3.
* **Adaptive SPSA controlled on resolvable energy change**, `s* = (σ_E /
  (κ·|ΔE|))²`, which cannot diverge because both sides shrink together. Still
  worse: 1.99e-2 vs SPSA's 6.10e-3, over 8 seeds.

Consistent with Result 4: many cheap noisy iterations lose to few precise ones
in this regime. The shot-frugal literature's gains may need larger parameter
counts or looser budgets than tested here. **Not pursuing further until the
`ansatz` and `budget` regimes below are settled.**

### Two bugs found in my own implementations (recorded so they stay fixed)

1. **iCANS self-limiting shot rule.** I had written the denominator as
   `(χ² + b + ξ/s)`. Because `s` appears on both sides, it pins itself to the
   floor: measured 535 iterations *all* at the 8-shot minimum, energy bouncing
   over a 0.5 Ha range, pure random walk. The correct rule has only `(χ² + b)`.

2. **Gain schedules anchored to a sentinel `maxiter`.** Under a shot budget the
   real stopping point is `budget/(2·shots)`, but SPSA's `A = 0.1·maxiter` was
   being anchored to the `maxiter=10000` sentinel the budget-limited driver
   passes. That freezes the step size at a near-constant tiny value for the
   whole run. This is a trap for *any* budget-matched comparison of optimisers
   with decaying schedules, and it looks exactly like a shot-allocation result.
   Fixed via `estimate_horizon()`.

### Result 5 — the standard hardware-efficient ansatz destroys the reference state

The single largest effect found this session, and it is a correctness bug in
standard practice rather than a tuning question.

A textbook hardware-efficient ansatz applies **fixed** CX entangler layers. They
act regardless of the parameters, so at `θ = 0` the circuit is *not* the initial
state. Measured on H₄:

| ansatz | overlap with Hartree-Fock at θ=0 | energy at θ=0 |
|---|---|---|
| `hea:2` (fixed CX) | **0.0000** | −1.1462 Ha |
| `hea:2:linear:cry` | **1.0000** | −5.1608 Ha (= HF exactly) |

So the standard advice — "initialise near zero so you start at Hartree-Fock" —
is **false** for the standard ansatz. The optimiser starts on a state orthogonal
to the reference, 4 Ha from the answer, and never recovers within a realistic
budget. Replacing CX with controlled rotations (identity at θ=0) fixes it:

| ansatz | env | median error (4 seeds) |
|---|---|---|
| `hea:2` | ideal | 1.609 Ha |
| `hea:2` | fake_kolkata | 2.039 Ha |
| **`hea:2:linear:cry`** | ideal | **0.0497 Ha** |
| **`hea:2:linear:cry`** | fake_kolkata | **0.0481 Ha** |

**32× error reduction**, for 10 extra parameters and no extra circuit depth
beyond the CX pair each controlled rotation compiles to.

Secondary but important: once the start is correct, **device noise costs almost
nothing here** (0.0481 under fake_kolkata vs 0.0497 ideal). The failure that
looked like a noise problem was never a noise problem. That is a reminder to
always check the ideal-simulator result before attributing an error to noise.

Caveat that keeps this honest: 0.048 Ha is still 30× worse than chemical
accuracy, and H₄'s correlation energy is only 0.0418 Ha — so at this budget we
have recovered essentially *none* of the correlation energy and are sitting at
roughly the Hartree-Fock level. The ansatz is no longer the bottleneck; the
budget and the optimiser are.

### Result 6 — Aer's cost is per-circuit, not per-shot (research-loop speedup)

A 6-qubit noisy circuit costs ~0.45 s per `run()` call at *both* 1k and 4k
shots. Adaptive allocation gives every group a distinct shot count, so naive
batching means one call per group — a ~10× simulation slowdown for exactly the
configuration most worth studying.

Fix: run all circuits once in a single batch at `max(plan)` shots and draw each
group's allotment from the returned counts without replacement. A subset of iid
multinomial draws is distributed exactly as that many iid draws, so this is
statistically identical; only surplus *simulator* effort is spent, and the
ledger still charges the planned shots.

Validated against direct sampling over 4000 trials: mean difference 6.2e-4
against a 2σ band of 1.9e-3, standard-deviation ratio 0.9959. Measured effect on
an H₄ device-noise run: **>600 s → 29.8 s (>20×)**.

### Result 7 — covariance-aware grouping, and a reproducibility failure that had to be fixed first

New idea, implemented this session. Standard grouping minimises the *number* of
groups. Under Neyman allocation the quantity that actually sets the shot cost is

```
total variance = (Σ_g √Var_g)²,   Var_g = Σ_{i,j∈g} c_i c_j Cov(P_i, P_j)
```

The cross terms mean count and variance can disagree: two **anticorrelated**
observables in one group make it cheaper to estimate than either term alone
suggests. So group to minimise variance, not count.

**Everything below is the second set of numbers.** The first set was not
reproducible, and the story of why is in the next section — it is the more
useful result of the two.

Scored against the covariance of the exact ground state (where a converged VQE
sits). Ratio < 1 is better; `control` is the group-count control:

| molecule | terms | grouping | groups | variance | ratio | control |
|---|---|---|---|---|---|---|
| H₂ | 5 | count-minimising | 2 | 0.1245 | 1.000 | — |
| H₂ | | cov-aware / HF | 2 | 0.1245 | 1.000 | 1.000 |
| H₂ | | cov-aware / oracle | 2 | 0.1245 | 1.000 | 1.000 |
| H₄ | 165 | count-minimising | 10 | 1.1680 | 1.000 | — |
| H₄ | | cov-aware / HF | 11 | 1.1293 | 0.967 | 1.089 |
| H₄ | | cov-aware / oracle | 11 | 1.1293 | 0.967 | 1.089 |
| LiH | 631 | count-minimising | 41 | 0.6909 | 1.000 | — |
| LiH | | **cov-aware / HF** | 44 | 0.5378 | **0.778** | 1.238 |
| LiH | | cov-aware / oracle | 45 | 0.5830 | 0.844 | 1.389 |

**On LiH — the largest system tested — a 22% variance reduction, worth 1.29×
fewer shots for equal accuracy, using only a free Hartree-Fock reference.**
Marginal on H₄ (3%), nothing on H₂. The benefit grows with term count, which is
the right direction: the method needs enough terms per group for the cross terms
to matter.

Two things make this trustworthy rather than suggestive:

* **The group-count control.** Covariance-aware grouping produces *more* groups
  than count-minimising, and more groups also means finer-grained Neyman
  allocation — so the win could have been an artefact of count alone. Control:
  split the count-minimising grouping at random to the same group count. It
  scores 1.089–1.389 — *worse* than baseline in every case, as it should be,
  since splitting destroys the beneficial anticorrelations. The effect is the
  covariance structure, not the count.
* **The variance model predicts measured sampling variance.** At the exact H₄
  ground state, 150 independent 20k-shot estimates: predicted σ 0.00715 vs
  measured 0.00705 for cov-aware; predicted 0.00764 vs measured 0.00794 for the
  baseline. Both estimators unbiased to within their standard error.

**The greedy search, not the covariance quality, is the bottleneck.** The
Hartree-Fock reference (0.778) reproducibly *beats* the exact-ground-state
oracle (0.844) on LiH. Perfect covariance information does not give the best
partition, so the limiting factor is the greedy placement, not what it is fed.
That redirects the next step: improve the search (local refinement, annealing on
the partition), not the reference state.

### Result 8 — the results above were not reproducible, three times over

Worth its own entry because it invalidated a full round of measurements and the
cause is invisible in any single run.

The same computation, in three separate processes, returned **11, 11 and 13
groups with variance ratios of 0.809, 0.927 and 0.795**. Within a process it was
perfectly deterministic, which is what made it hard to see.

Root cause, confirmed by hashing the coefficient array across processes:
**PySCF returns different Hamiltonian coefficients every run.** Three identical
`build_molecule("H4")` calls gave three different SHA-256 hashes, with
coefficients differing in the 15th significant digit — multithreaded BLAS in the
integral transform, whose summation order varies between runs.

That difference is ~12 orders of magnitude below chemical accuracy and
physically meaningless. It is not meaningless to a greedy algorithm: 2 of 164
placements in the H₄ grouping had candidate costs agreeing to within 1e-12, and
those flipped, changing the whole downstream partition.

Fixed in three places:

1. Molecular Hamiltonians are canonicalised on construction — coefficients
   rounded to 12 decimals, terms sorted by Pauli label.
2. The greedy ordering rounds |coefficient| and breaks ties on the label.
3. The covariance greedy's cost comparison rounds the delta and breaks ties on
   the group index; a raw float comparison there was the second flip point.

Verified: identical coefficient hash, identical group counts and identical
variance ratio to 6 decimals across three fresh processes.

**Generalised lesson, now a standing rule:** any greedy or sorting-based step
in this repository must have an explicit tie-break, and any result that depends
on one must be checked across processes, not just across calls. Single-process
determinism proves nothing.

### Result 9 — local refinement of the partition is the bigger lever

Direct follow-up on Result 7's diagnosis that the greedy placement, not the
covariance quality, was the bottleneck. Added a steepest-descent local search:
repeatedly move the single term whose relocation most reduces total √variance,
until no move helps. Compatibility is enforced, so every group stays
simultaneously measurable.

Final reproducible numbers (experiment 003, commuting grouping, scored against
the exact-ground-state covariance; `control` = random split to the same group
count):

| molecule | terms | grouping | groups | variance | ratio | control |
|---|---|---|---|---|---|---|
| H₂ | 5 | count-minimising | 2 | 0.1245 | 1.000 | — |
| H₂ | | all cov-aware variants | 2 | 0.1245 | 1.000 | 1.000 |
| H₄ | 165 | count-minimising | 10 | 1.1680 | 1.000 | — |
| H₄ | | cov-aware / HF | 11 | 1.1293 | 0.967 | 1.089 |
| H₄ | | cov-aware / oracle | 11 | 1.1293 | 0.967 | 1.089 |
| H₄ | | **cov-aware / HF + refined** | 11 | 0.8269 | **0.708** | 1.089 |
| LiH | 631 | count-minimising | 41 | 0.6909 | 1.000 | — |
| LiH | | cov-aware / HF | 44 | 0.5378 | 0.778 | 1.238 |
| LiH | | cov-aware / oracle | 45 | 0.5830 | 0.844 | 1.389 |
| LiH | | **cov-aware / HF + refined** | 44 | 0.4366 | **0.632** | 1.238 |

**29% (H₄) and 37% (LiH) variance reduction, worth 1.41× and 1.58× fewer shots
for equal accuracy** — using only a free Hartree-Fock covariance reference. Both
converge to a local optimum of single-term moves (19 moves / 2 s on H₄, 82 moves
/ 85 s on LiH), which is negligible against the shots saved.

Refinement matters more than the covariance-greedy itself: refining the *plain
count-minimising* partition already reaches 0.858 (H₄) and 0.700 (LiH). The
greedy start still helps, but the search is where the value is — exactly what
Result 7's "oracle loses to Hartree-Fock" signal implied.

**Validated empirically, not just predicted.** 300 independent 20k-shot
estimates at the exact H₄ ground state:

| grouping | predicted σ | measured σ | bias (sem 4e-4) |
|---|---|---|---|
| count-minimising | 0.007642 | 0.007858 | −0.000054 |
| cov-aware + refined | 0.006430 | 0.006241 | −0.000073 |

Model accurate to ~3%, both estimators unbiased, and the *measured* variance
ratio (0.631) slightly beats the predicted one (0.708).

Caveats kept in view: H₂ shows nothing (2 groups either way), the benefit grows
with term count, and this is still a fixed-state measurement — the grouping is
**not yet wired into `ShotEstimator`**, so no end-to-end VQE run has used it.

### Result 10 — the hardware-efficient ansatz is stuck at Hartree-Fock *by construction*

This supersedes the optimistic reading of Result 5 and explains every flat H₄
measurement in this session.

Experiment 001 repeated on H₄ (8 seeds, 300k budget, ideal simulator,
`hea:2:linear:cry`) showed the allocation effect **vanishing**: every
configuration landed at 5.0–5.9e-2 Ha, ratios 0.90–1.01 against the baseline,
nothing significant (p ≥ 0.29). On H₂ the same comparison gave 0.264.

Chasing that down:

1. **Budget is not the limit.** 150k and 600k shot budgets give bit-identical
   errors (5.1476e-2). COBYLA spends the whole budget (49 and 196 evaluations)
   and gets nowhere.
2. **Shot noise is not the limit.** With exact noiseless energies and up to
   10 000 evaluations, COBYLA converges to **4.182e-2 Ha** — and H₄'s
   correlation energy is **0.04182 Ha**. The optimiser lands on Hartree-Fock and
   recovers *exactly zero* correlation energy.
3. **The start is an exact stationary point.** Finite-difference gradient of
   `hea:2:linear:cry` at θ = 0: `|∇| = 0.00e+00`, with **0 of 46** parameters
   having a non-zero derivative.
4. **Depth does not fix it.** `hea:6:linear:cry`, 114 parameters, 30 two-qubit
   gates: `|∇| = 0.00e+00`, 0 of 114, BFGS from zero converges to 4.182e-2 —
   Hartree-Fock again.
5. **Larger initial perturbations make it worse**, not better: median error over
   5 seeds goes 4.182e-2 (scale 0) → 4.225e-2 (0.2) → 4.993e-2 (1.0).

**Why**, and this is the useful part: the first-order response of a
real-amplitude ansatz at the Hartree-Fock determinant connects only to *single*
excitations, and Brillouin's theorem says those have zero coupling to HF.
Correlation energy lives in *double* excitations, which such an ansatz reaches
only at second order. So the gradient vanishes identically, at any depth.

The contrast makes it unambiguous:

| ansatz | params | 2q gates | \|∇\| at θ=0 | non-zero grads | best exact error |
|---|---|---|---|---|---|
| **UCCSD** | 26 | **1096** | **0.551** | 14/26 | **9.7e-06** ✓ chemical accuracy |
| hea:2:linear:cry | 46 | 10 | 0.000 | 0/46 | 4.182e-2 (= HF) |
| hea:6:linear:cry | 114 | 30 | 0.000 | 0/114 | 4.182e-2 (= HF) |

UCCSD's generators *are* double excitations, so it has gradient at HF and
reaches chemical accuracy. It also has **110× more two-qubit gates**, which at
realistic error rates is fatal.

Even given a good start, the hardware-efficient ansatz is under-expressive here:
BFGS from large random starts reaches only 2.155e-2 on H₄ — still 13× worse than
chemical accuracy.

**Consequences for this project, which are large:**

* Result 5's "32× improvement" from reference-preserving entanglers is real
  *relative to the fixed-CX ansatz*, but it buys a graceful failure, not a
  solution: the run now lands exactly on Hartree-Fock instead of on garbage.
  Zero correlation energy either way.
* Every H₄ measurement of allocation, grouping and optimiser in this session was
  taken in a regime where the optimiser could not move. Those H₄ numbers say
  nothing about the methods, only about the ansatz. The H₂ results (Results 3
  and 4) stand — H₂ converges.
* The bottleneck is not measurement. **It is the ansatz.** Measurement-side
  work — which is most of this session — only pays off once a run is actually
  shot-noise-limited, and on H₄ nothing was.

The real gap this opens: UCCSD-like coupling to double excitations at
hardware-efficient depth. That is the next thing to build (candidates in
NEXT_STEPS: quantum-number-preserving gate fabrics, Givens-rotation networks,
k-UpCCGSD).

### Result 11 — grouping still pays for wall-clock and hardware time

Independent of the above, from the same H₄ run (identical shot counts by
construction):

| grouping | groups | hardware seconds | simulator wall seconds |
|---|---|---|---|
| none | 164 | 92.6 | 63.4 |
| qwc | 37 | 80.1 | 17.9 |
| commuting | 10 | 78.0 | 6.5 |

**10× faster to simulate and 16% less hardware time**, at identical shots. The
hardware-time gain is modest because the 250 µs reset delay dominates the cost
model; the simulation gain is what makes the research loop usable.

### Result 12 — the ansatz gap, quantified on real device calibration

Given Result 10 (hardware-efficient ansätze cannot leave Hartree-Fock), the
question is what the alternatives actually cost on hardware. Transpiled to real
device targets, with fidelity estimated as `(1 - e_2q)^n_2q` times a T1 decay
term over the circuit's real duration:

**fake_kolkata** (Eagle era, median 2q error 0.75%, median T1 111 µs):

| ansatz | 2q gates | duration | total fidelity |
|---|---|---|---|
| hea:2:linear:cry | 20 | 6.4 µs | **0.61** |
| puccd | 315 | 101.7 µs | 0.0004 |
| succd | 861 | 277.9 µs | 0.0000 |
| uccsd | 1342 | 430.8 µs | 0.0000 |

**fake_torino** (Heron, median 2q error 0.42%, median T1 185 µs):

| ansatz | 2q gates | duration | total fidelity |
|---|---|---|---|
| hea:2:linear:cry | 20 | 1.9 µs | **0.87** |
| puccd | 317 | 30.3 µs | **0.099** |
| succd | 867 | 82.2 µs | 0.0018 |
| uccsd | 1350 | 127.6 µs | 0.0001 |

So the situation is a clean scissor:

* The only ansatz that survives the device (HEA, fidelity 0.61–0.87) **cannot
  move off Hartree-Fock** — zero gradient, at any depth.
* The cheapest ansatz that *can* move (PUCCD) retains **10% signal** on the best
  simulated device and is still under-expressive: 1.6e-2 Ha, 10× worse than
  chemical accuracy.
* Everything expressive enough to reach chemical accuracy (UCCSD, 9.7e-6)
  retains ~0.01% — nothing at all.

**Target, now quantified:** an ansatz that couples to double excitations within
**≲ 50 two-qubit gates**. At Heron's 0.42% that is fidelity ≈ 0.81, comparable
to the hardware-efficient ansatz.

### Result 13 — Qiskit's UCC compilation is ~6× off the achievable gate count

The target above looks less remote after counting what PUCCD actually needs.

On H4 (2 occupied, 2 virtual spatial orbitals), PUCCD has **4 parameters** — four
paired double excitations. A double-excitation rotation (the 4-qubit Givens
rotation mixing |1100⟩ and |0011⟩) has a known decomposition in **~13 CNOTs**.
So 4 × 13 ≈ **52 two-qubit gates** should suffice.

Qiskit's `UCC` produces **317**.

The reason is the compilation strategy: qiskit-nature builds each excitation as
a Trotterised product of Pauli-string exponentials, and each of the eight Pauli
strings making up one double excitation is compiled to its own CNOT ladder. The
ladders share structure that the generic transpiler does not exploit.

**Predicted payoff of compiling double excitations directly as Givens
rotations:** 317 → ~52 two-qubit gates on H4, which moves Heron fidelity from
0.099 to roughly 0.80 — from unusable to comparable with the hardware-efficient
ansatz, while *keeping* the non-zero gradient at Hartree-Fock that the
hardware-efficient ansatz lacks.

`[unverified]` — this is an estimate from gate counting, not a measurement. It is
the single most promising concrete lead out of this session and the first thing
to build next.

### Result 14 — the double-excitation gate, built and verified: 26 gates against ~79

Acting on Result 13's lead. `qres/fermionic.py` compiles the double excitation
directly as a two-level Givens rotation instead of as eight Pauli-string
exponentials.

Construction: three CNOTs relabel the basis so that |0011> and |1100> differ in
a single qubit — `CX(0→1), CX(2→3), CX(0→2)` sends them to |0101> and |0100> —
a multi-controlled RY acts there, and the CNOTs are undone. The three controls
are necessary and sufficient: solving `d^c=0, c^a=1, b^a=0` gives exactly those
two states and no others, so the gate cannot leak outside the intended subspace.

| construction | two-qubit gates | correct? |
|---|---|---|
| qiskit-nature (Trotterised Paulis) | ~79 per excitation | yes |
| two `mcx` around half-angle RYs | 34 | yes |
| **Qiskit `mcry` synthesis** | **26** | **yes** |
| relative-phase `rccx` chain | 14 | **no** — error 0.15–1.0 |

**3× fewer two-qubit gates than the Trotterised compilation**, verified as an
operator against the exact target matrix to 1e-12 over seven angles. Not the
~13 the literature's hand-optimised decomposition reaches, but most of the way
there and it is exact.

The `rccx` variant is instructive and is kept in the test suite as a regression
guard. It is 14 gates — better than the target — and wrong: the relative phases
do not cancel between the two occurrences. The error scales with the angle
(0.15 at θ=0.3, 1.0 at θ=π), so at small angles it looks nearly right, which is
exactly how a wrong excitation gate would get adopted.

Properties verified, not assumed: exact operator match, particle-number
preservation (no amplitude leaks between Hamming-weight sectors), action
confined to the two-dimensional subspace, the group law `G(a)G(b) = G(a+b)`, and
**non-zero derivative at the reference state** — the property the
hardware-efficient ansatz lacks and the whole reason for the module.

Still to do before this pays off: assembling these gates into a full ansatz
needs the Jordan-Wigner Z-strings between non-adjacent orbitals, which the bare
4-qubit gate does not carry. That is the next step, and until it is done the 3×
is a per-gate figure, not an end-to-end one.

### Result 15 — a shallow PUCCD that is exactly the same operator, and where its advantage goes

`qres/fermionic.py` now assembles the verified Givens gates into a full PUCCD.
It reproduces `qiskit_nature`'s `PUCCD` **as a unitary** at random parameters,
to 8.4e-13 on H₄ and 4.9e-14 on H₂ — the same operator, not merely a similar
ansatz.

Getting there required a correction worth recording. A first version handled no
Jordan-Wigner Z-strings and **matched H₂ exactly** — orbitals 0 and 1 are
adjacent, so the string is empty by accident — while being off by 1.38 on H₄,
where α₁ lies between the occupied and virtual indices. Testing on the smaller
molecule alone would have shipped a wrong ansatz with a passing test.

The string is cheap to handle: the excitation operator is `G ⊗ Z_string`, so the
rotation runs backwards on the odd-parity branch, and conjugating the rotation
target by a CNOT from each string qubit does exactly that (`X RY(t) X = RY(-t)`).
Two CNOTs per string qubit, no extra controls.

**Where the advantage goes**, on H₄:

| circuit | abstract 2q | routed on Heron | routing penalty |
|---|---|---|---|
| qiskit-nature PUCCD | 277 | 315 | 1.14× |
| **this module** | **114** | 240 | **2.11×** |
| advantage | **2.43×** | 1.31× | |

The compilation is 2.43× cheaper in gate count and keeps only **1.31×** after
routing. The reason is locality, not compilation: qiskit-nature's Pauli ladders
are CNOT chains between *adjacent* qubits in the Jordan-Wigner ordering, which
map onto a heavy-hex device almost for free, while the 4-qubit Givens gates act
on qubits `(i, M+i, a, M+a)` — scattered across the blocked-spin ordering — and
the transpiler pays in SWAPs.

**The fix is the spin-orbital ordering, and it is not free.** Interleaving
(`α₀ β₀ α₁ β₁ …`) would put each excitation's four qubits in two adjacent pairs.
But interleaving changes the Jordan-Wigner *algebra*, not just the layout: the
spin partner then lies *inside* the parity string, so the strings must be
re-derived and re-verified against a reference that uses the same ordering.
Attempted and abandoned this session — a naive relabelling produced duplicate
qubit indices, which is the symptom of exactly that problem. Next session's
work.

Honest summary of the lead: **2.43× in gate count, 1.31× on hardware today**, and
a plausible route to recovering most of the gap through qubit ordering. Not the
6× the gate-counting estimate in Result 13 suggested; that estimate ignored
routing entirely.

### Result 16 — the gap, measured across the whole excitation family: ~32×

Experiment 005 screens every candidate on the three things that must hold at
once. H4, `fake_torino` (Heron), exact optimisation for the accuracy column:

| ansatz | params | 2q | \|grad@0\| | exact error | chem? | fidelity | verdict |
|---|---|---|---|---|---|---|---|
| hea:2:linear:cry | 46 | 20 | **0.000** | 3.67e-2 | no | 0.865 | stuck |
| hea:4:linear:cry | 80 | 40 | **0.000** | 1.72e-2 | no | 0.767 | stuck |
| puccd | 4 | 317 | 0.446 | 1.63e-2 | no | 0.099 | inexact |
| puccd:2 | 8 | 638 | 0.630 | **1.63e-2** | no | 0.0095 | inexact |
| puccd:3 | 12 | 959 | 0.772 | **1.63e-2** | no | 0.0009 | inexact |
| puccsd | 12 | 460 | 0.446 | 1.59e-2 | no | 0.038 | inexact |
| succd | 10 | 867 | 0.489 | 9.02e-3 | no | 0.0018 | inexact |
| succd:2 | 20 | 1738 | 0.691 | 2.23e-3 | no | 0.0000 | inexact |
| **ucc-d:1** | 18 | 1308 | 0.551 | **1.08e-4** | **YES** | 0.0001 | noisy |

**Nothing passes.** The requirement is a scissor with a measured width:

* reaching chemical accuracy needs **~1300 two-qubit gates**
* surviving the device (fidelity > 0.5) allows **~40**
* **the gap is ~32×**

Two sub-results that sharpen it:

**Repeating paired doubles is useless.** `puccd`, `puccd:2` and `puccd:3` give
*identical* error — 1.631e-2 at k = 1, 2 and 3 — while tripling the gate count
and dropping fidelity from 0.099 to 0.0009. The paired-doubles manifold is
closed under composition, so extra repetitions add parameters that reach no new
states. This kills "add k-fold repetitions" as a route to expressibility for
paired doubles specifically.

**Singles contribute essentially nothing**, as Brillouin's theorem predicts:
`puccsd` (12 parameters, singles + paired doubles) reaches 1.589e-2 against
`puccd`'s (4 parameters, doubles only) 1.631e-2 — a 2.6% improvement for three
times the parameters. And `ucc-d:1`, doubles only, reaches chemical accuracy
with 18 parameters where full UCCSD needs 26 for 9.7e-6. **Doubles are where
essentially all of the correlation energy is**, which is exactly why the
hardware-efficient ansatz — whose first-order response reaches only singles —
cannot move.

Against that 32× gap, this session's compilation work (Result 15) buys 2.43×
abstract, 1.31× routed. Useful, and nowhere near sufficient on its own.

### Result 17 — evaluations-per-parameter is the binding constraint everywhere

Repeating the end-to-end measurement-grouping test with UCCSD — chosen because
it *does* have gradient at Hartree-Fock and therefore converges — at a 200k shot
budget gave **1.39e-1 Ha**, worse than the stuck hardware-efficient ansatz's
5e-2.

Not a contradiction: 200 000 shots at 4096 per evaluation is **48 evaluations
for 26 parameters**, and COBYLA spends 27 of them constructing its initial
simplex. The optimiser barely starts, and with UCCSD's large gradient it
overshoots when it does.

This is the same constraint behind every flat result in this session, stated
once properly:

    usable budget  ≳  10 × n_parameters × shots_per_evaluation

For H4/UCCSD at 4096 shots that is ≈ 1.07M shots minimum; 200k is 5× short. Any
future budget-matched comparison has to be sized against the parameter count, or
it measures the simplex construction rather than the algorithm.

### Result 18 — the headline allocation result does not replicate at 24 seeds

Re-ran experiment 001 on H₂ with **24 seeds** instead of 4, same budget, same
everything else. Adaptive Neyman allocation against uniform:

| | 4 seeds (Result 3) | 24 seeds |
|---|---|---|
| median ratio | **0.264** | **0.776** |
| wins / losses | 4 / 0 | 14 / 10 |
| sign-test p | 0.125 (the floor at n=4) | **0.541** |

The effect is real in the median — 4.19e-3 against 8.25e-3, a ~1.7× shot saving
— but it is **not statistically significant**, and the interquartile ranges
overlap heavily ([1.9e-3, 7.0e-3] against [2.9e-3, 1.7e-2]). The 3.8× was a
small-sample artefact: with 4 seeds, 4/0 wins is the best obtainable outcome and
carries almost no evidence.

**Honest restatement:** variance-adaptive allocation gives a median error ratio
of ~0.78 on H₂ (≈ 1.7× fewer shots for equal accuracy), suggestive but not
significant at 24 seeds. It is not the 14× the first entry claimed.

One result *is* significant, and it is negative: ungrouped measurement with
coefficient-weighted allocation is reliably **worse** than the baseline —
ratio 1.271, 5/19, **p = 0.007**.

I set "multiple seeds, median + IQR, paired sign test" as a standing rule at the
start of this session and then reported a 4-seed result as a headline anyway.
The rule now has a number attached: **for VQE error comparisons, 4 seeds is not
enough to distinguish a 4× effect from nothing.**

### Result 19 — reference preservation and non-zero gradient are in direct conflict

Chasing Result 18 turned up why the same experiment gave 2.3e-3 in the first
session and 2.1e-2 later: **the ansatz had changed**, and the "fixed" version is
worse on H₂.

Gradient at θ = 0 on H₂, where both ansätze start *exactly* on the Hartree-Fock
determinant (overlap 1.0000):

| ansatz | overlap with HF | \|∇\| at θ=0 | non-zero | converged error |
|---|---|---|---|---|
| `hea:2` (fixed CX) | 1.0000 | **0.181** | 1/12 | **4.2e-3** |
| `hea:2:linear:cry` | 1.0000 | **0.000** | 0/14 | 2.1e-2 (= E_corr, stuck) |

**The mechanism**: fixed entangling gates act whatever the parameters are, so
the later rotation layers see an *entangled* state and acquire a non-zero
derivative. Controlled-rotation entanglers are the identity at θ=0 — which is
exactly how they preserve the reference — so every layer sees a computational
basis state and Brillouin's theorem zeroes every gradient.

**The property that preserves the reference is the property that kills the
gradient.** They cannot both come from the entangler.

This corrects Result 5, which reported the controlled-rotation ansatz as a "32×
improvement". That is true on H₄, where fixed CX *destroys* the reference
(overlap 0.0000) and lands on garbage. It is false on H₂, where fixed CX
preserves the reference *and* has gradient, and the controlled version is 5×
worse. Neither ansatz is right; the requirement is both properties at once, and
neither construction delivers them.

Plausible resolution, untested: initialise the *entangler* parameters away from
zero while leaving the rotation parameters at zero — entanglement enough for a
gradient, while staying near the reference. `[unverified]`

### Result 20 — the stationarity fix works, and does not help where it was needed

Result 19 left a candidate fix: offset only the *entangler* parameters from
zero, buying a gradient while staying near the reference. Tested.

**It works, under noiseless gradient-based optimisation.** BFGS from the offset
start:

| entangler offset | H₂ overlap w/ HF | \|∇\| at start | H₂ error | H₄ error |
|---|---|---|---|---|
| 0.0 | 1.0000 | **0.000** | 2.03e-2 (= E_corr) | 4.18e-2 (= E_corr) |
| **0.1** | 0.9988 | 0.092 | **9.1e-11** | 4.18e-2 |
| **0.5** | 0.9689 | 0.435 | **2.5e-9** | **2.01e-2** |
| π/2 | 0.7071 | 0.865 | 2.03e-2 | 3.52e-2 |
| π | 0.0000 | **0.000** | 7.9e-1 | 3.27 |

H₂ goes from stuck at Hartree-Fock to **chemical accuracy by seven orders of
magnitude**, from an offset of 0.1. H₄ halves its error. The diagnosis is
confirmed exactly: 0 *and* π are both stationary (a controlled rotation is
identity at 0 and a Clifford at π), and anything interior is not.

**It does not help under shot noise with a gradient-free optimiser.** Same
ansätze through the actual VQE driver, COBYLA, 200k budget, 6 seeds, ideal
simulator:

| ansatz | H₂ median | H₂ ≤ chem acc | H₄ median |
|---|---|---|---|
| `hea:2` (fixed CX, no offset) | **3.34e-3** | 1/6 | 1.53 |
| `hea:2:linear:cry` (offset 0.5) | 2.36e-2 | 0/6 | 0.248 |

The offset *hurts* on H₂ — 2.4e-2 against 3.3e-3. COBYLA cannot exploit the
gradient the offset buys; it only pays for starting further from the reference
(overlap 0.97 rather than 1.00) at a worse energy.

**So the conflict is relocated, not solved.** The ingredients now exist —
a start that both preserves the reference and has a gradient — but extracting
value from a gradient needs an optimiser that uses gradients, and every
gradient-based method tested this session (iCANS, parameter-shift) is far too
expensive in circuit evaluations to be affordable. Default left at 0.0;
the parameter is there for gradient-based use.

That is a fair summary of the whole session's arc: each fix exposes that the
next thing along was the real constraint.

### Result 21 — SPSA uses the offset, but not enough to win

The cheapest candidate from Result 20's open item, tested: SPSA already
estimates a gradient in two evaluations per step, so it should be able to use
the offset start that COBYLA cannot. H₂, 200k budget, **12 seeds**, ideal
simulator:

| ansatz | offset | optimiser | median error | best | ≤ chem acc |
|---|---|---|---|---|---|
| `hea:2` (fixed CX) | 0.0 | COBYLA | 7.21e-3 | 1.47e-3 | 1/12 |
| **`hea:2` (fixed CX)** | **0.0** | **SPSA** | **4.46e-3** | 2.61e-3 | 0/12 |
| `hea:2:linear:cry` | 0.0 | COBYLA | 2.17e-2 | 2.04e-2 | 0/12 |
| `hea:2:linear:cry` | 0.0 | SPSA | 2.10e-2 | 3.43e-3 | 0/12 |
| `hea:2:linear:cry` | 0.3 | SPSA | 1.43e-2 | 9.57e-3 | 0/12 |
| `hea:2:linear:cry` | 0.5 | SPSA | 1.36e-2 | 4.23e-3 | 0/12 |

**Half-confirmed.** SPSA *does* extract value from the offset where COBYLA could
not: 2.10e-2 → 1.36e-2, a 1.5× improvement, and monotone in the offset. So the
mechanism is right.

But it does not clear the bar. The best configuration remains the plain
fixed-CX ansatz with SPSA at 4.46e-3, and the acceptance test set in NEXT_STEPS
(beat 3.34e-3 median, chemical accuracy in more than 1/6 of runs) is **not
met** by any combination tested. Nothing reaches chemical accuracy reliably on
H₂ — the best single run out of 96 was 1.47e-3, and the best rate 1/12.

The remaining candidates from that item — Rosalin's random operator sampling
and quantum natural gradient — are untested.

---

## Session 1 — closing state

**What is solid and reproducible:**

* general-commuting grouping: 15–20× fewer circuits than ungrouped (Result 1)
* covariance-aware grouping with local refinement: 0.63 variance ratio on LiH,
  predicted variance confirmed against 300 sampled estimates, group-count
  confound controlled for (Results 7, 9)
* direct Givens compilation of double excitations: 2.43× fewer two-qubit gates,
  verified to be the *same operator* as qiskit-nature's to 8e-13 (Results 14, 15)
* an interior optimum in shots-per-evaluation, with an analytic reason (Result 4)
* 81 tests, every piece of measurement machinery checked algebraically

**What was retracted within the session:**

* the 3.8× allocation win → 1.3× and not significant at 24 seeds (Results 3, 18)
* "32× from reference-preserving entanglers" → true on H₄, false on H₂, and
  neither ansatz is right (Results 5, 19)

**The one thing that would unblock the rest:** an optimiser that can use a
gradient at a cost the shot budget can bear. Every measurement-side result in
this repository is worth 1.3–1.6×; the ansatz/optimiser gap is 32×.

### Open question carried forward

Scaling `fake_kolkata`'s gate errors to 0.5× / 0.25× / 0.1× left the energy
error at the reference state essentially unchanged (0.089 / 0.084 / 0.089 Ha),
i.e. it saturates. Disabling thermal relaxation moved it only slightly
(−1.2570 → −1.2473), so T1/T2 is *not* the explanation. Unresolved — most
likely readout error, or the scaling not reaching the channel it should.
`[unverified]` Needs a controlled ablation before any claim is made about where
the noise floor comes from.

---

---

## Session 2 — 2026-08-25 (10:24 UTC)

### Result 22 — shot noise was never being resampled, and it changed the answers

Found while trying to separate the shot-noise floor from the optimiser limit:
`NoiseEnvironment.run` passed a **fixed** `seed_simulator` on every call, so Aer
returned the *identical* counts for the same circuit every time.

```
raw env.run twice gives identical counts: True
```

Repeated estimates at the same parameters differed only because the adaptive
allocation drifted, not because any noise was redrawn. The optimiser was
therefore facing a **frozen rough landscape**, not a stochastic one — and could
fit itself to one particular noise realisation instead of averaging over it.
This looks entirely normal from the outside and silently distorted every
optimisation result in session 1.

Fixed by advancing a per-environment run counter, which keeps runs reproducible
(the seed sequence is fixed by the base seed) while making each draw
independent. Verified: the measured sampling error is now ~6× larger than the
apparent variation before, and scales correctly as 1/√N —

| shots | measured σ | bias / sem |
|---|---|---|
| 512 | 0.0177 | 0.50 |
| 2 048 | 0.0076 | 2.23 |
| 20 000 | 0.0024 | −1.88 |
| 200 000 | 0.00076 | −1.83 |

— unbiased, and 4× the shots gives 2× the precision as it must. Regression-tested
on both ideal and noisy backends.

### Result 23 — with real shot noise, SPSA beats COBYLA by 2× (p = 0.001)

Re-ran the optimiser comparison with the fix. H₂, ideal simulator, 200k budget,
**16 seeds**, paired against `hea:2` + COBYLA:

| ansatz | optimiser | median | IQR | ratio | W/L | p |
|---|---|---|---|---|---|---|
| `hea:2` | COBYLA | 1.84e-2 | [9.0e-3, 2.3e-2] | 1.000 | — | — |
| **`hea:2`** | **SPSA** | **5.80e-3** | [4.5e-3, 8.9e-3] | **0.485** | **15/1** | **0.001** |
| `hea:2` | SPS k=1, 512 shots | 1.04e-2 | [5.5e-3, 1.7e-2] | 0.642 | 10/6 | 0.454 |
| `hea:2` | SPS k=2, 512 shots | 8.74e-3 | [5.0e-3, 1.9e-2] | 0.771 | 9/7 | 0.804 |
| `hea:2:linear:cry` | COBYLA | 2.84e-2 | [2.4e-2, 3.3e-2] | 1.685 | 1/15 | **0.001** |
| `hea:2:linear:cry` | SPSA | 1.07e-2 | [9.0e-3, 1.2e-2] | 0.641 | 12/4 | 0.077 |

**The first statistically significant positive result in this repository:
SPSA halves COBYLA's error, 15 wins out of 16, p = 0.001.**

And it only appears once the noise is real. In session 1 COBYLA measured 7.21e-3
against SPSA's 4.46e-3 — nearly competitive. With resampled noise COBYLA
degrades to 1.84e-2 while SPSA barely moves (5.80e-3). **COBYLA's apparent
competence was an artefact of the frozen landscape**: it builds a local
quadratic model, which is exactly the thing that works on a deterministic rough
function and fails on a genuinely stochastic one. SPSA is designed for the
stochastic case and is unaffected.

Also now significant, and negative: the reference-preserving `cry` ansatz is
**worse** than fixed CX under COBYLA (ratio 1.685, 1/15, p = 0.001), consistent
with Result 19's stationary-start diagnosis.

### Result 24 — stochastic parameter-shift solves the step-count problem and does not help

Built to address the arithmetic that killed gradient methods in session 1: a
full parameter-shift gradient costs `2n` evaluations, so H₂ at 2048 shots and a
200k budget affords **four** gradient steps. `stochastic_parameter_shift`
updates `k` randomly chosen coordinates per step at `2k` evaluations, with Adam
moments kept per-coordinate and bias-corrected by each coordinate's own visit
count.

It does what it was designed to do — **195 to 781 gradient steps** instead of
four — and it does not help: 8.74e-3 at best against SPSA's 5.80e-3, and no
configuration significant against the COBYLA baseline (p ≥ 0.45).

So the step count was never the binding constraint either. Sweeping `k ∈ {1,2}`
and shots ∈ {128, 512} moved the median by less than 1.4× across the whole grid.
Nothing tested reaches chemical accuracy on H₂ at 200k shots: **0 of 16** for
every configuration.

### Result 25 — the gap is shot noise, not the optimiser and not the step count

The decisive control from NEXT_STEPS, run first because it says *which* problem
to work on. Same optimisers, **exact** energies, matched evaluation counts —
98 evaluations is what a 200k budget at 2048 shots affords:

| evaluations | COBYLA | SPSA | SPS k=1 |
|---|---|---|---|
| **98** | **4.96e-05** | 2.00e-03 | 4.06e-03 |
| 390 | 2.24e-09 | 1.30e-03 | 1.66e-03 |
| 1 562 | 2.24e-09 | 8.06e-04 | 8.52e-04 |
| 10 000 | 2.24e-09 | 5.98e-04 | 5.47e-05 |

**COBYLA reaches chemical accuracy on H₂ in 98 noiseless evaluations** — the
exact count the shot-noise run gets, where it manages only 1.84e-2. A 370× gap
with the evaluation count held fixed. The optimiser has plenty of steps; each
one is just too noisy.

This reverses session 1's conclusion that measurement-side work "has nothing to
act on". That was true of H₄, where the ansatz was stuck at Hartree-Fock. H₂ is
genuinely shot-noise-limited, and it is the measurement side that binds.

Second thing the table shows: **SPSA is a slow optimiser even without noise**,
plateauing near 6e-4 at 10 000 evaluations where COBYLA hits 2.2e-9 at 390.
So neither baseline has both properties — COBYLA converges fast and collapses
under noise; SPSA tolerates noise and converges slowly.

### Result 26 — precision alone does not rescue COBYLA; it has to arrive on a schedule

If COBYLA's failure were simple noise sensitivity, precise evaluations would fix
it. They do not. H₂, 12 seeds, 48 evaluations each, varying shots per evaluation:

| σ per evaluation | COBYLA | SPSA |
|---|---|---|
| 7.60e-3 | 1.93e-2 | 3.53e-3 |
| 1.90e-3 | 1.19e-2 | 2.80e-3 |
| 9.50e-4 | 4.57e-3 | 2.95e-3 |
| 4.75e-4 (51.2M shots) | 2.68e-3 | — |

At σ = 4.75e-4, already **below** chemical accuracy, COBYLA still manages only
2.68e-3 — 54× worse than its own noiseless 4.96e-5.

The reason is structural: near the optimum the energy *differences* a
model-based method interpolates shrink quadratically in the distance to the
minimum, while shot noise stays flat. Whatever fixed precision is chosen, the
model eventually fits noise. Precision has to escalate as the run converges.

A second measurement pins the mechanism. Restarting COBYLA from its own
converged point with more shots:

| restart `rhobeg` | error before | error after |
|---|---|---|
| **1.0** | 2.008e-2 | **2.223e-3** |
| 0.3 | 2.008e-2 | 1.895e-2 |
| 0.1 | 2.008e-2 | 1.744e-2 |
| 0.03 | 2.008e-2 | 2.044e-2 |

A *large* trust region on restart is 9× better than a small one — the opposite
of the natural guess. A small region re-converges inside the same
noise-induced basin; a large one escapes it and re-explores with the newly
precise evaluations.

### Result 27 — the shot ladder: 2.1× better than SPSA, p = 0.006, and it needs headroom

`shot_ladder` runs a model-based optimiser to convergence at one shot count,
then restarts it from that point with more shots, repeating. H₂, ideal, paired
against SPSA:

| budget | levels | SPSA median | ladder median | ratio | W/L | p | ladder ≤ chem acc |
|---|---|---|---|---|---|---|---|
| 200 000 | 2 | 4.10e-3 | 6.83e-3 | 1.710 | 3/13 | **0.021** | 0/16 |
| 800 000 | 2 | 4.56e-3 | 3.11e-3 | 0.825 | 10/6 | 0.454 | 2/16 |
| 3 200 000 | 2 | 4.20e-3 | 2.90e-3 | 0.594 | 11/5 | 0.210 | 4/16 |
| 12 800 000 | 3 | 4.54e-3 | **2.50e-3** | **0.465** | 12/4 | 0.077 | **5/16** |

and at 12 seeds with hand-set levels, the best configuration was significant:
**L=3, growth 6 at 12.8M — ratio 0.467, 12 wins / 0 losses, p = 0.000.**

Chemical-accuracy hit rate goes from SPSA's 1/16 to **5/16**. Nothing in this
repository had reached it reliably before.

Two engineering points that make the difference between working and not:

* **The schedule must be derived from the budget.** Splitting a budget
  geometrically across levels whose shot counts *also* grow geometrically
  starves the expensive rungs: 4 levels growing 8× on 200k hands the top rung
  262 144 shots per evaluation and a 175k allowance — not one evaluation. Fixing
  the evaluations per rung at `E = 2(n+1)` and solving
  `s₀·E·(gᴸ−1)/(g−1) = budget` spends the whole budget with every rung fed.
* **Over-laddering is worse than not laddering.** At 800k, four levels measured
  2.48× *worse* than SPSA (0/12 wins, p = 0.000). The automatic level rule keeps
  the bottom rung at ≥ 4096 shots, which reproduces the measured best count at
  every budget tested (800k → 2, 3.2M → 2, 12.8M → 3).

**Honest limit:** below roughly `8 · E · min_useful_shots` (≈ 800k for
12-parameter H₂) there is no room for two well-fed rungs and the ladder is
significantly *worse* than SPSA. It is a budget-rich method, and the crossover
is now measured rather than guessed.

### Result 28 — an exact fast path for noiseless runs, 14x

Every group circuit is `ansatz + basis_change`, so the expensive prefix is
shared. Profiling an H4/UCCSD evaluation showed where the time actually went:

| step | share |
|---|---|
| `assign_parameters` on the ten transpiled group circuits | **65%** (5.07 s of 7.76 s) |
| Aer runs | 19% |
| `depth()` recomputed inside the loop | 11% |

So the fix is not a faster simulator. Without noise, simulating the ansatz once
and applying each group's shallow Clifford basis change to that state is
*exactly* equivalent, and only the ansatz needs its parameters bound. Depths and
two-qubit counts are structural and are now computed once at construction.

**2.31 s → 0.164 s per evaluation, 14×**, verified unbiased against the exact
energy (bias/sem = −0.65 over 10 samples) and still stochastic. Gated on
`backend is None`: under a noise model the ansatz produces a mixed state and the
shortcut would silently discard the noise, so it must not be reachable by a
flag.

### Result 29 — deeper QAOA widens the spread faster than it raises the median

Fell out of a test that broke once shot noise was resampled. 8-node 3-regular
MaxCut, 60k budget, 8 seeds:

| depth | median AR | range |
|---|---|---|
| p = 1 | 0.492 | [0.474, 0.506] |
| p = 2 | 0.513 | [0.188, 0.599] |
| p = 3 | 0.584 | [0.010, **0.706**] |

Depth raises the *ceiling* — 0.706 against 0.506 — and destroys reliability:
**three of eight seeds at p = 3 fail almost completely** (0.010–0.025). Over
seeds 0–5 the p = 3 median (0.343) is *below* p = 1's (0.492); the 8-seed median
only looks better because two good seeds happened to land in it.

At a fixed shot budget the optimiser's failure rate grows with depth faster than
the reachable approximation ratio improves. Reporting a median over a handful of
seeds — which is what QAOA depth studies usually show — hides a 40% failure rate.

The test that caught this had asserted single-seed monotonicity and passed only
because the noise was frozen. Its replacement asserts the spread claim, which is
the part that survives.

### Result 30 — the measurement work does pay off, once the regime is shot-limited

The question session 1 could not answer, now answerable because Result 25 showed
where the binding constraint actually is.

H₂ is shot-noise-limited but has only 2 measurement groups, so grouping cannot
matter there. H₄ has 10 commuting groups but its hardware-efficient ansatz is
stuck at Hartree-Fock. **H₄ + UCCSD** has both: it converges (1.08e-4 under exact
optimisation) and has groups worth arranging. Run with `shot_ladder`, ideal
simulator, 12 seeds, paired:

| budget | grouping | groups | median error | ratio | W/L | p |
|---|---|---|---|---|---|---|
| 4 000 000 | commuting | 10 | 1.131e-1 | 1.000 | — | — |
| 4 000 000 | **covariance+refine** | 19 | **8.269e-2** | **0.798** | **10/2** | **0.039** |
| 16 000 000 | commuting | 10 | 7.549e-2 | 1.000 | — | — |
| 16 000 000 | covariance+refine | 19 | 7.831e-2 | 0.884 | 7/5 | 0.774 |

**At 4M the covariance-aware grouping is significantly better end to end**
(ratio 0.798, p = 0.039) — the first time any of session 1's measurement work has
shown a significant benefit in a full optimisation rather than at a fixed state.
Not significant at 16M.

Three caveats that keep this honest, and the third is serious:

* This compares two *badly converged* runs. Both errors (0.08–0.11 Ha) exceed
  H₄'s correlation energy of 0.042 Ha, so both are worse than simply stopping at
  Hartree-Fock. A ratio between two failures is weak evidence.
* The covariance grouping produced **19** groups here against the **11** measured
  in session 1's experiment 003 for the same molecule and reference. That
  discrepancy is unexplained and needs chasing before the number is trusted.
* The likely cause of the poor convergence is that `shot_ladder`'s `rhobeg = 1.0`
  was tuned on H₂'s hardware-efficient ansatz. UCCSD's meaningful parameter scale
  is ~0.1, so a 1-radian initial trust region throws the optimiser away from
  Hartree-Fock in a 26-dimensional space. `[unverified]` — the probe testing this
  was lost to a container restart and needs re-running.

### Result 31 — the trust region has to match the ansatz, and H4/UCCSD needs more budget than 4M

Chasing Result 30's third caveat. `shot_ladder`'s `rhobeg = 1.0` was tuned on
H₂'s hardware-efficient ansatz; UCCSD's meaningful parameter scale is ~0.1.
H₄ + UCCSD, 4M budget, 8 seeds (stopping at Hartree-Fock would score 0.0418):

| `rhobeg` | median error | best seed |
|---|---|---|
| 1.00 | 1.002e-1 | 7.39e-2 |
| 0.30 | 1.485e-1 | 8.67e-2 |
| **0.10** | **4.856e-2** | 4.15e-2 |
| 0.03 | 5.201e-2 | **3.86e-2** |

The trust region matters a lot — 0.1 halves the error against the default — and
it is **the opposite direction from H₂**, where a *large* `rhobeg` was 9× better
on restart (Result 26). There is no universal value: it has to scale with the
ansatz's parameter scale, which for a coupled-cluster ansatz is set by the
amplitudes and for a hardware-efficient one by nothing in particular.

**But even at the best setting, H₄ + UCCSD at 4M shots barely beats Hartree-Fock**
(4.86e-2 against 4.18e-2; only the best of 8 seeds, 3.86e-2, is below it at all).
So Result 30's significant covariance-grouping win (ratio 0.798, p = 0.039) is
confirmed as a comparison between two runs that both fail. It is real — the
pairing is seed-matched and the sign test is sound — but it is a 20% improvement
on a method that is not working, and it should not be quoted as a validated
end-to-end benefit until the underlying run converges.

What that needs: enough budget that UCCSD's 26 parameters get the evaluations
the exact-optimisation control (Result 25) shows are required. That is the next
measurement, and it is expensive — the 14× fast path from Result 28 is what
makes it affordable at all.

---

## Session 3 — 2026-08-25 (15:25 UTC)

### Result 32 — a second numerical-stability hole, in the covariances this time

Chasing Result 30's unexplained group count. The Hartree-Fock determinant built
as a bare circuit and the UCCSD ansatz evaluated at `θ = 0` are **the same
state** — overlap 1.000000, maximum amplitude difference **2.6e-12** — and gave
**11 groups and 19 groups** on H₄.

Same failure mode as Result 8, one level down. Result 8 fixed the *coefficient*
tie-break by rounding to 12 decimals; the covariance matrix carries the same ulp
noise and nothing rounded it, so near-ties in the greedy flipped on differences
12 orders of magnitude below anything physical.

Fixed by rounding the covariance matrix to 9 decimals before any greedy step
consumes it — covariances here are O(1e-2) to O(1), so that discards nothing
real and leaves 1000× margin over the noise. Both reference paths now give
identical partitions (11 groups, 19 moves, ratio 0.708), and experiment 003's
numbers are unchanged, meaning the fix brought the estimator path into agreement
with the correct one rather than moving it.

**Consequence: Result 30's significant end-to-end win was measured on the
19-group accident, not the intended partition.** It had to be re-run.

### Result 33 — re-run: the covariance grouping's end-to-end benefit is not robust

Same experiment with the corrected partition and `rhobeg` matched to UCCSD's
parameter scale. H₄ + UCCSD, ideal, 12 seeds, paired:

| budget | commuting | covariance+refine | ratio | W/L | p |
|---|---|---|---|---|---|
| 4 000 000 | 4.847e-2 | 4.553e-2 | 0.780 | 8/4 | 0.388 |
| 16 000 000 | 4.062e-2 | **4.302e-2** | **1.085** | 5/7 | 0.774 |
| 64 000 000 | 3.913e-2 | 3.854e-2 | 0.864 | 8/4 | 0.388 |

Three budgets, three different answers — 0.780, 1.085, 0.864 — **none
significant**. The p = 0.039 of Result 30 does not survive the fix.

**Honest statement, replacing Result 30's:** covariance-aware grouping's
predicted variance benefit (0.708 on H₄, 0.632 on LiH) is real and validated
against direct sampling *at a fixed state*. It does **not** translate into a
reliable end-to-end shot saving in this setup. Averaged over the three budgets
the ratio is ~0.91, which is the size of effect that 12 seeds cannot resolve.

### Result 34 — why H₄ never converges: the shot cost, quantified

16× more budget (4M → 64M) moved the error only from 4.85e-2 to 3.91e-2, against
Hartree-Fock's 4.18e-2 — a 6% improvement on doing nothing, after 64 million
shots. Meanwhile the exact-energy control at the *same* evaluation count (108,
which is what 4M buys) reaches **9.636e-3**, four times better than Hartree-Fock.

So it is shot noise again, and now it can be costed. Measuring the estimator's
single-evaluation σ and asking what it takes to push σ below chemical accuracy:

| system | params | Σ\|c\| | σ at 4096 shots | shots for σ = 1.594 mHa | × 10(n+1) evaluations |
|---|---|---|---|---|---|
| H₂ / hea:2 | 12 | 2.04 | 3.82e-3 | 23 556 | **~3.1M** |
| H₄ / UCCSD | 26 | 10.94 | 1.98e-2 | 631 527 | **~170M** |

The H₂ figure checks out against measurement: the shot ladder first reached
chemical accuracy reliably at 12.8M (5/16 seeds), comfortably above the 3.1M
floor. **The H₄ figure says every budget tested was too small** — 64M is 2.7×
short of the requirement.

The scaling is the useful part. Per-shot variance goes as `(Σ|c|)²`, and the
evaluation count as `n`, so the shot cost to chemical accuracy scales as

    shots  ~  (Σ|c|)² · n / ε²

H₄'s Σ|c| is 5.4× H₂'s and it has 2.2× the parameters: 5.4² × 2.2 ≈ 64×, against
the measured 55× (3.1M → 170M). **This is the real barrier to VQE on molecules,
and it is not the hardware** — Σ|c| grows with system size faster than anything
in this repository reduces it.

Against that scaling, every measurement-side improvement here buys a constant
factor: general-commuting grouping ~15×, covariance-aware refinement ~1.6× in
predicted variance, the shot ladder ~2× in error. Useful, and none of them
changes the exponent.

Also confirmed: `rhobeg = 0.1` beats 1.0 on UCCSD **even with exact energies**
(9.636e-3 against 2.872e-2 at 108 evaluations), so Result 31's trust-region
finding was genuine tuning and not a noise artefact.

### Result 35 — double factorisation is a qubitisation technique, not a VQE one

Acting on Result 34's conclusion that only `Σ|c|` matters, and on NEXT_STEPS
naming Hamiltonian factorisation "the single most promising direction". It is
not, and the measurement was cheap enough that it should have come first.

Implemented double factorisation properly — eigendecompose the reshaped
two-electron tensor, diagonalise each symmetric factor — and verified it
reconstructs the two-body integrals to **1.9e-15**.

**The 1-norm goes the wrong way**, 5–10× *up*:

| molecule | Pauli Σ\|c\| | DF factors | DF 1-norm | ratio |
|---|---|---|---|---|
| H₂ | 0.988 | 3 | 10.401 | 10.53 |
| H₄ | 8.466 | 10 | 41.149 | 4.86 |
| LiH | 12.342 | 21 | 60.482 | 4.90 |
| BeH₂ (4e,6o) | 14.763 | 28 | 114.535 | 7.76 |

That comparison is asymmetric and I do not rest anything on it: the qubit
Hamiltonian's identity term needs no measurement and is excluded, while the
corresponding constant is still inside the factorised form. The 1-norm is only a
proxy anyway.

**The symmetric comparison, on the quantity that actually sets shot cost** —
total estimator variance under Neyman allocation, both schemes scored at the
Hartree-Fock reference:

| molecule | Pauli groups | Pauli variance | DF factors | DF variance | ratio |
|---|---|---|---|---|---|
| H₂ | 2 | 0.0327 | 3 | 0.1309 | **4.00** |
| H₄ | 10 | 0.5811 | 10 | 5.8409 | **10.05** |
| LiH | 41 | 0.4146 | 21 | 2.8281 | **6.82** |

**Double factorisation is 4–10× worse for VQE sampling**, even though it needs
*fewer* measurement settings (21 factors against 41 groups on LiH).

The reason is structural and should have been predictable: each factor is a
**squared** one-body operator, and squaring inflates the variance. Double
factorisation's 1-norm advantage is real for **qubitisation and QPE**, where λ
enters the query complexity of a block encoding. VQE pays a *sampling variance*,
which is a different quantity, and the transformation that helps one hurts the
other.

So the direction NEXT_STEPS ranked first is closed. Recorded as a regression
test rather than just prose: if the ratio ever inverts, this finding is wrong
and the direction reopens.

**What this leaves.** Of the three levers named for attacking the scaling wall,
one is now measured and dead. Active-space reduction trades accuracy for cost
and does not change the exponent either. Classical shadows remain untested and
are the only candidate left that changes *how* observables are estimated rather
than how the same estimator is arranged.

### Result 36 — classical shadows are worse too, and get worse with size

The third and last lever named against the scaling wall, checked the same cheap
way. The random-Pauli shadow estimator's variance carries a `3^k` factor for a
Pauli of weight `k`, so the question is whether molecular Hamiltonians'
high-weight terms kill it. Scored against general-commuting grouping at the
Hartree-Fock reference:

| molecule | terms | max weight | grouped variance | shadow variance | ratio |
|---|---|---|---|---|---|
| H₂ | 5 | 2 | 0.0327 | 1.246 | **38×** |
| H₄ | 165 | 6 | 0.5811 | 25.86 | **44×** |
| LiH | 631 | 10 | 0.4146 | 152.77 | **369×** |

The weight distribution shows exactly where it goes. On LiH the weight-9 and
weight-10 terms are **33 of 631** and carry **67% of the shadow variance**,
because `3^10 = 59 049`:

```
LiH   w=1:12t/5%   w=2:51t/3%   w=3:98t/4%   w=4:124t/6%   w=5:118t/1%
      w=6:88t/3%   w=7:72t/4%   w=8:34t/7%   w=9:20t/27%   w=10:13t/40%
```

And the penalty **grows** with system size — 38× → 44× → 369× — which is the
opposite of what a scaling fix has to do. Fermionic Hamiltonians produce
high-weight Paulis by construction (the Jordan-Wigner strings), so this is
structural rather than an artefact of these particular molecules.

**Caveat, and it is a real one:** this is the *random-Pauli* shadow estimator.
Derandomised shadows (Huang et al. 2021) choose measurement settings to target
the specific observables at hand and are substantially better. That variant is
**untested here**, and this result does not speak to it.

### Where that leaves the three levers

All three candidates named in Result 34 for attacking `shots ~ (Σ|c|)² n / ε²`
are now measured:

| lever | result |
|---|---|
| Double factorisation | **4–10× worse** for sampling variance (Result 35) |
| Active-space reduction | trades accuracy for cost; does not change the exponent |
| Classical shadows (random Pauli) | **38–369× worse**, worsening with size |

**General-commuting grouping with Neyman allocation is the best measurement
scheme available here**, and nothing tested changes the scaling. That is the
honest state of the question: the constant factors this repository has found are
real (grouping ~15×, refinement ~1.6×, the shot ladder ~2×), and the exponent is
untouched.

The one candidate left standing is derandomised shadows. If that also fails, the
conclusion is that VQE's measurement cost on molecules is not fixable at the
estimator level, and the remaining routes are algorithmic — fewer parameters, or
a different algorithm entirely.

### Result 37 — the 170M prediction is falsified: the cost model is a lower bound, not a budget

Result 34 predicted H₄ + UCCSD needs ~170M shots from the estimator's noise
scaling. Tested at 256M, 8 seeds, above the predicted requirement:

| budget | median | best seed | beats Hartree-Fock | ≤ chemical accuracy |
|---|---|---|---|---|
| 64 000 000 | 3.799e-2 | 3.246e-2 | 5/8 | **0/8** |
| 256 000 000 | 3.656e-2 | **1.766e-2** | 5/8 | **0/8** |

**4× the budget moves the median 4%** (3.80e-2 → 3.66e-2), and nothing reaches
chemical accuracy at either. The prediction is wrong.

What the model got right is the estimator: σ does fall as 1/√shots, and the H₂
figure (~3.1M) checked out against measurement. What it omits is that a precise
evaluation is only useful if the optimiser can exploit it — and Result 26 had
already shown it cannot: COBYLA at σ = 4.75e-4, *below* chemical accuracy,
still managed only 2.68e-3 against its noiseless 4.96e-5.

So the correct statement is that

    shots  ≳  (Σ|c|)² n / ε²

is a **lower bound on the estimator side**, not a sufficient budget. The
optimiser adds a second requirement that the model does not capture, and on H₄
that one binds first.

One thing does improve with budget: the *best* seed goes from 3.25e-2 to
1.77e-2, so the tail is moving even where the median is not. That points at
optimiser variance rather than estimator noise as what is left.

### Result 38 — the complete measurement-scheme ranking

Derandomised shadows implemented (greedy over product bases, minimising
`Σ_i c_i² exp(-decay·hits_i)`, with coverage enforced afterwards — a first
version left terms at zero hits, which makes the estimator undefined rather
than imprecise and showed up as an infinite variance).

All five schemes scored on the same metric — total estimator variance under
Neyman allocation, at the Hartree-Fock reference:

| scheme | H₂ | H₄ | LiH | settings on LiH |
|---|---|---|---|---|
| **general commuting + Neyman** | **1.00** | **1.00** | **1.00** | **41** |
| QWC + Neyman | 1.00 | 1.67 | 3.24 | 172 |
| derandomised shadows | 3.00 | 3.20 | 4.79 | 351 |
| double factorisation | 4.00 | 10.05 | 6.82 | 21 |
| random-Pauli shadows | 38.1 | 44.5 | 368.5 | — |

**General-commuting grouping with Neyman allocation wins on every molecule.**

Derandomisation is a large improvement on random shadows (369× → 4.8× on LiH)
but still loses, and the reason is structural rather than a tuning failure: its
settings are **product bases**, so it can only ever measure qubit-wise-commuting
sets together, while commuting grouping uses a Clifford. It also needs *more*
settings than a QWC cover (351 against 172 on LiH) because coverage forces
redundancy. Its better allocation does not make up for its weaker grouping.

Double factorisation is the interesting outlier: it needs the **fewest settings
of all** (21 against 41) and is still 6.8× worse, because each of those settings
measures a *squared* operator.

Caveat: this derandomisation is a simplified greedy, not the paper's exact
algorithm, so the 3–5× is an upper bound on how well it does. The structural
argument — product bases cannot beat Clifford grouping on setting count — does
not depend on the implementation.

**Conclusion for the measurement side.** Five schemes, one metric, three
molecules: the scheme this repository already defaults to is the best of them,
and none of the alternatives changes the `(Σ|c|)²` scaling. The measurement
question is, as far as these tests reach, settled.

---

## Session 4 — 2026-08-25 (20:24 UTC)

### Result 39 — multi-start does not beat one long run; selection eats the gain

The clue from Result 37 was that at 256M on H₄ the *best* seed reached 1.77e-2
while the median stayed at 3.66e-2 — a 2× gap that is optimiser variance, not
estimator noise. Splitting the budget across starts is the obvious way to buy
it, so it was implemented, with the selection charged honestly: a fraction of
the budget is reserved to re-evaluate every candidate at equal precision and
pick the lowest.

That honesty matters. Ranking candidates by each run's own best *observed* value
would be free and wrong — it is the minimum of many noisy draws, biased low by
roughly the run's own noise, so it would systematically favour the **noisiest**
run rather than the best one.

H₂, `hea:2`, 16 seeds, paired against the single-start ladder:

| budget | K=2 | K=4 | K=8 |
|---|---|---|---|
| 3 200 000 | 1.93 (3/13, **p=0.021**) | 2.05 (3/13, **p=0.021**) | 2.44 (2/14, **p=0.004**) |
| 12 800 000 | 1.02 (8/8) | 1.32 (7/9) | 1.30 (5/11) |

**Significantly worse at the smaller budget**, and no better at the larger one.
The mechanism is the one Result 27 already established: the shot ladder needs
budget headroom, and eight starts of 400k each all sit below its crossover.

H₄ + UCCSD at 16M agrees — single start 4.062e-2, K=2 4.989e-2, K=4 4.811e-2.

**But the selection was also being done badly**, which is worth separating. At
`audit_fraction = 0.1` of 12.8M split eight ways, each candidate is scored with
160k shots — σ ≈ 6.1e-4 against a candidate spread of ~1e-3, so the ranking is
barely better than a coin flip. Sweeping it:

| configuration | median | ≤ chemical accuracy | ratio vs single |
|---|---|---|---|
| ladder, single start | 1.691e-3 | 7/16 | 1.000 |
| K=8, audit 0.10 | 2.544e-3 | 4/16 | 1.298 |
| **K=8, audit 0.30** | **1.517e-3** | **9/16** | 0.827 (9/7, p=0.804) |
| K=8, audit 0.50 | 2.281e-3 | 4/16 | 1.244 |
| K=3, audit 0.30 | 2.073e-3 | 6/16 | 1.402 |

Non-monotone, with an optimum: too little audit makes the ranking unreliable,
too much starves the starts. **At the best setting multi-start is
statistically indistinguishable from a single run** (ratio 0.827, p = 0.804) —
it reaches chemical accuracy on 9/16 seeds against 7/16, which is worth noting
and is not significant.

**Conclusion:** the optimiser variance is real, and diversification cannot
capture it at equal budget because selecting the good run costs about as much as
producing it.

### Result 40 — automatic trust-radius estimation: three principled attempts, three failures

`rhobeg` has no universal value — H₂'s hardware-efficient ansatz wants 1.0 and
H₄'s UCCSD wants 0.1, each 2–9× worse at the other's setting (Results 26, 31) —
so estimating it from the problem seemed like the obvious cleanup. It does not
work, and the three failures are each instructive:

| attempt | rule | H₂ (wants 1.0) | H₄ (wants 0.1) | why it failed |
|---|---|---|---|---|
| 1 | step that moves E by 10σ | 0.8 ✓ | 0.2 / 0.8, unstable ✗ | keys on *noise* scale; UCCSD's noise is large while its parameter scale is small |
| 2 | where quadratic breaks, `E(2r)=4E(r)` | 0.05 ✗ | 0.05 ✗ | wrong model — at a non-stationary point the energy is linear-dominated, ratio 2 not 4, so the test fails everywhere |
| 3 | where linear breaks, `E(2r)=2E(r)` | 0.05 ✗ | 0.05 ✗ | right test (COBYLA *is* a linear-model method), defeated by noise: σ is 2.7e-3 / 1.4e-2 at 8192 shots and swamps the departure from linearity |

Attempt 3 is the one matched to the algorithm and it still fails, which makes
the common cause clear: **the signal — where a model stops holding — is smaller
than the shot noise at any affordable probe cost.** Each estimate cost 90k shots
and bought nothing.

So the function now refuses rather than guessing, and the measured values live
in a documented table with the physical reason they differ: a hardware-efficient
ansatz's parameters are rotation angles with period 2π and no preferred scale,
while a coupled-cluster ansatz's are cluster amplitudes, physically O(0.1), so a
1-radian step leaves the region where the ansatz means anything.

Shipping a heuristic that is right on one system and wrong on the other would be
worse than requiring the choice.

### Result 41 — the shot ladder already *is* the practical stochastic trust region

The last open optimiser item, and it closes negatively for a reason worth
keeping.

A STORM-style method ties its **sample count to its trust radius**: the model
must be fully linear on the region, `|model − f| ≤ κ·radius²`, and with shot
noise `σ₁/√n` per evaluation that is `n ≥ (σ₁/(κ·radius²))²`. Shots therefore
grow as `radius⁻⁴` — halving the radius costs 16× the shots, which is exactly
the escalation `shot_ladder` performs by hand, arriving from the geometry
instead of from tuning. That is the design Result 26 argues for.

It loses anyway. H₂, `hea:2`, 12.8M shots, 16 seeds, paired against the ladder,
sweeping the accuracy constant over four orders of magnitude:

| configuration | median | iterations | ≤ chem acc | ratio | p |
|---|---|---|---|---|---|
| **shot ladder** | **1.691e-3** | — | **7/16** | 1.000 | — |
| STORM κ=1, 4 probes | 1.152e-2 | 68 | 0/16 | 6.24 | 0.000 |
| STORM κ=100, 4 probes | 9.875e-3 | 112 | 1/16 | 4.44 | 0.001 |
| **STORM κ=1000, 4 probes** | **8.263e-3** | 187 | 1/16 | **3.28** | 0.001 |
| STORM κ=10000, 4 probes | 1.127e-2 | 7340 | 0/16 | 4.45 | 0.000 |

**Never closer than 3.3×, always significant.** And κ=10 000 gives 7 340
iterations while still losing 4.4×, so it is not iteration starvation either.

One real bug was found and fixed along the way, worth its own note. The first
version estimated the gradient with a *single* simultaneous-perturbation probe
and then stepped a full radius **along that random direction**. In 12 dimensions
a random direction has cosine ~1/√n with the true gradient, so the realised
decrease fell far short of the predicted one, every step was rejected, and each
rejection shrank the radius — which under the `radius⁻⁴` rule quadruples the
next iteration's cost. A death spiral, and measurably so: **6 iterations, all
rejected, the energy never moving off Hartree-Fock, and the whole 12.8M budget
spent.** Averaging four probes and stepping along the average fixed the spiral
and bought 2× (9.5 → 6.2), which was not enough.

**Why it loses, and the useful part of the finding.** The comparison is not
really "trust region versus ladder". It is *a four-probe gradient plus a trust
region* versus *a full COBYLA model plus precision escalation*. COBYLA builds an
`n`-dimensional linear model from `n+1` points and takes model-informed steps; a
four-probe average in 12 dimensions is a far cruder direction. Doing STORM
properly needs the `n+1`-point interpolation set — at which point it *is*
COBYLA with adaptive sampling, which is what the ladder already assembles.

So: **the precision-escalation idea is right and already implemented; the model
is what the ladder gets for free by delegating to COBYLA, and hand-rolling a
cheaper one loses more than the adaptive radius gains.**

### Session 4 closing state

All three optimiser sub-items are now measured and all three close negatively:

| item | result |
|---|---|
| Multi-start | significantly worse at small budgets (2.44×, p = 0.004); indistinguishable at best (0.827, p = 0.80) |
| Automatic `rhobeg` | three principled heuristics, three failures; the signal is below the shot noise |
| Noise-aware trust region | never closer than 3.3×, p ≤ 0.001 across four orders of magnitude in κ |

`shot_ladder` with a per-ansatz `rhobeg` remains the best optimiser found, at
1.691e-3 median and 7/16 chemical accuracy on H₂ at 12.8M shots.

---

## Session 5 — 2026-08-26 (00:24 UTC)

### Result 42 — the classical baseline, which nothing here had been measured against

Four sessions of shot counts with no reference point for what they are worth.
Same molecules, same Hamiltonians, standard quantum chemistry on one CPU core:

| molecule | HF | MP2 | CCSD | CCSD(T) | **FCI** | best VQE here |
|---|---|---|---|---|---|---|
| H₂ | 2.03e-2 | 7.29e-3 | 1.58e-7 | 1.58e-7 | **2.7e-14 / 35 ms** | 1.69e-3 @ 12.8M shots |
| H₄ | 4.18e-2 | 1.37e-2 | 4.39e-6 | 3.85e-6 | **3.6e-12 / 132 ms** | 3.66e-2 @ 256M shots |
| LiH | 2.04e-2 | 7.51e-3 | 1.05e-5 | 2.11e-6 | **2.2e-12 / 141 ms** | — |

**Exact diagonalisation solves all three to twelve decimal places in about a
tenth of a second.** CCSD(T) — the method that actually scales — reaches chemical
accuracy in 90–240 ms. The VQE in this repository reaches chemical accuracy on
**none** of them, at any budget tested, with the best result on H₄ (3.66e-2
after 256 million shots) still barely better than doing nothing and taking the
Hartree-Fock energy (4.18e-2).

This does not invalidate the work — these molecules are instruments, chosen
*because* the exact answer is available to check against. But every claim about
quantum resources in this log has to be read next to this table, and until now
it was not there to read.

### Result 43 — what the scaling law says about where a crossover could be

The transferable result is not any particular shot count but the scaling
(Result 34): `shots ~ (Σ|c|)² · n / ε²`. With the classical baseline in place it
can be turned into a statement about system size. Measuring `Σ|c|` across five
molecules at STO-3G:

| molecule | spatial orbitals | qubits | Pauli terms | Σ\|c\| |
|---|---|---|---|---|
| H₂ | 2 | 2 | 5 | 0.99 |
| H₄ | 4 | 6 | 165 | 8.47 |
| LiH | 6 | 10 | 631 | 12.34 |
| BeH₂ | 7 | 12 | 666 | 21.52 |
| H₂O | 7 | 12 | 1086 | 72.00 |

A power-law fit gives **Σ|c| ~ N^2.78**, so

> **Corrected by Result 53.** This fit is not identifiable from these five
> points: BeH₂ and H₂O sit at the *same* N = 7 with Σ|c| differing 3.35×, and
> the predictors N and Z are 88% collinear (VIF 4.6). Measured one direction at
> a time over thirteen molecules, adding atoms at fixed nuclear charge gives
> `N^-0.39` while adding basis functions to a fixed molecule gives `N^2.87`.
> The headline below survives — the basis-limit direction is the one that
> matters, and it gives N^9.7 — but the exponent here was assigned by default to
> the only variable in the model, not measured.


```
shots  ~  N^5.55 · n / ε²
```

With UCCSD's parameter count `n ~ N⁴`, that is **N^9.6 in shots**. The classical
competitor that scales is CCSD(T) at **N⁷ in operations** — and a shot is
microseconds on hardware against nanoseconds for a floating-point operation, so
the unit conversion moves the comparison further the wrong way, not closer.

**Where that leaves the question the project was asked.** On this evidence VQE
as built here does not have a route to beating CCSD(T) on molecular ground
states: it scales worse *and* starts from a constant factor of ~10⁹.

The one lever that changes the exponent rather than the constant is `n`. If an
adaptive ansatz reached a given accuracy with `n ~ N²` instead of `N⁴`, the
scaling would be `N^7.6` — the same order as CCSD(T), which is where a real
comparison would begin. That is the quantitative case for the next item, and it
is the only one the measurements support.

**Limits of this extrapolation, stated because they are large:** five points
over `N = 2..7` is a narrow range for a power-law fit; STO-3G is a minimal basis
and `N` grows with basis size in real calculations; and FCI's own exponential
scaling means it does lose eventually — the relevant competitor is CCSD(T) or
DMRG, not FCI. The exponent is what this data says, not a settled number.

### Result 44 — ADAPT-VQE needs far fewer parameters, and that is not the same as costing less

The direction Result 43 argued for, built and measured. ADAPT-VQE grows the
ansatz greedily: measure `∂E/∂θ_k = <ψ|i[H, A_k]|ψ>` for every operator in a
pool, append the largest, re-optimise everything, repeat.

**The parameter reduction is real and large.** Exact arithmetic, stopping at
chemical accuracy:

| molecule | ADAPT parameters | fixed UCCSD | reduction | ADAPT error |
|---|---|---|---|---|
| H₂ | **1** | 3 | 3× | 6.7e-16 |
| H₄ | **9** | 26 | 2.9× | 1.20e-3 ✓ |
| LiH | **5** | 92 | **18.4×** | 1.53e-3 ✓ |

One operator suffices for H₂ to machine precision. LiH reaches chemical accuracy
with five of a 92-operator pool.

**But the parameter count is not the cost.** Each growth step measures the
gradient of *every* pool operator, and those commutators do not share
measurement groups with the Hamiltonian:

| molecule | H terms / groups | union with all `[H, A_k]` | cost of one sweep |
|---|---|---|---|
| H₂ | 5 / 2 | 10 / 4 | 2.0× an energy |
| H₄ | 165 / 10 | 1 415 / 101 | 10.1× |
| LiH | 631 / 41 | 29 855 / 1 154 | **28.1×** |

Two corrections make the accounting fair, and they pull in opposite directions.

**Gradients need far less precision than energies** — they only have to *rank*
operators. Adding noise to exact gradients and checking whether the argmax
survives, over 400 trials:

| σ | H₄ picks best | LiH picks best |
|---|---|---|
| 0.010 | **100%** | **100%** |
| 0.030 | 90% | 100% |
| 0.100 | 37% | 46% |

σ = 0.01 is tolerable against chemical accuracy's 1.6e-3, and shots go as 1/σ²,
so a gradient sweep costs ~**39× less** than the group count suggests.

**And the optimiser cost has to be measured, not assumed.** Charging
`10k` evaluations per step was wrong in both directions:

| molecule | ADAPT optimiser evals (measured) | fixed UCCSD to chemical accuracy (measured) |
|---|---|---|
| H₄ | **670** | **109** |
| LiH | 128 | *(pending — 92 parameters, BFGS needs 93 evaluations per gradient)* |

**H₄: ADAPT costs 673 evaluations against fixed UCCSD's 109 — six times worse**,
despite using 2.9× fewer parameters. The reason is structural: ADAPT
re-optimises after every growth step, so nine steps means nine optimisations,
while UCCSD's single optimisation converges quickly from Hartree-Fock (which,
for a coupled-cluster ansatz, has non-zero gradient — Result 16).

LiH's five steps cost only 128, so there the arithmetic should favour ADAPT; the
UCCSD comparison is still running.

**The honest statement:** ADAPT's parameter reduction is genuine and grows with
system size, but total cost is governed by the *number of growth steps*, not the
final parameter count. It wins where few operators suffice and loses where many
are needed — and H₄, the harder correlation problem of the two, is where it
loses. A parameter count is not a cost, and this is the third time in this
project that a headline ratio has not survived being charged properly.

### Result 45 — charged gradient-free, ADAPT loses on H₂ and H₄ too

Result 44's comparison used BFGS, which needs `n+1` evaluations per gradient and
so penalises the many-parameter side unfairly. Redone gradient-free (COBYLA),
which is the setting that matters — under shot noise there are no cheap analytic
gradients — counting evaluations until chemical accuracy is first reached, with
gradient sweeps charged at the 39×-discounted rate the ranking-precision
measurement justifies:

| molecule | method | params | evaluations | sweeps | total | ratio |
|---|---|---|---|---|---|---|
| H₂ | UCCSD | 3 | 18 | — | 18 | — |
| H₂ | ADAPT | **1** | 23 | 1 | 23 | **0.78× — worse** |
| H₄ | UCCSD | 26 | 134 | — | 134 | — |
| H₄ | ADAPT | **9** | 645 | 9 | 647 | **0.21× — 5× worse** |

**Even on H₂, where ADAPT needs one parameter against UCCSD's three, it costs
more.** The growth-step overhead is not amortised at any size tested so far.

The mechanism is the same one Result 44 identified and is now visible at both
sizes: ADAPT pays a full re-optimisation per growth step. Nine steps on H₄ cost
645 evaluations where UCCSD's single optimisation needs 134. The gradient sweeps
are *not* the problem — after the precision discount they contribute 2 of 647.

LiH, where the parameter reduction is largest (5 against 92), is still running;
it is the case that could still favour ADAPT and the claim is incomplete without
it.

What this changes about Result 43's argument: the case for ADAPT was that `n` is
the only factor in `shots ~ (Σ|c|)² n / ε²` that nothing else touches. That
remains true of the *final* parameter count, but the cost of *finding* those
parameters is not captured by `n` at all, and on these molecules it dominates.
The scaling argument was about the wrong quantity.

### Result 46 — the obvious fix works and is not enough

Result 45 localised ADAPT's cost precisely: 645 of 647 evaluations on H₄ are
re-optimisation, not gradient sweeps. So the fix is to stop re-optimising
everything at every growth step. Three schedules, gradient-free, exact energies:

| molecule | schedule | evaluations | error | vs fixed UCCSD |
|---|---|---|---|---|
| H₄ | full (standard ADAPT) | 645 | 1.20e-3 | 0.21× |
| H₄ | every 3rd step full | 413 | 1.20e-3 | 0.32× |
| H₄ | **lazy** (new parameter only, one full pass at the end) | **205** | 1.26e-3 | **0.65×** |

**The lazy schedule is 3.1× cheaper than standard ADAPT at the same accuracy**,
which is a real improvement to the method. It still loses to fixed UCCSD by 1.5×.

H₂ is unaffected — one growth step means there is no schedule to choose.

So the sequence on H₄ is: ADAPT starts 5× worse than UCCSD, the best available
re-optimisation schedule recovers 3.1× of that, and it ends 1.5× worse. Closing
the remaining gap would need the growth-step overhead to disappear entirely,
which is not a schedule question.

### Where the ADAPT direction stands

The premise (Result 43) was that `n` is the only factor in
`shots ~ (Σ|c|)² n / ε²` that nothing else here touches, so an ansatz with
smaller `n` is the one lever on the exponent. Measured:

* **The parameter reduction is real and large** — 1 vs 3 on H₂, 9 vs 26 on H₄,
  5 vs 92 on LiH, growing with system size.
* **It does not transfer to cost.** On H₂ and H₄, ADAPT is 1.3× and 1.5× more
  expensive than fixed UCCSD even with the best schedule, because the cost of
  *finding* the parameters is not measured by `n`.
* **LiH is unfinished** and is the case where the 18× parameter reduction could
  still win. Its UCCSD arm needs COBYLA on 92 parameters with a deep circuit per
  evaluation and has run for over half an hour.

The honest position: a smaller final ansatz is not the same as a cheaper
algorithm, and the scaling argument that motivated this direction was about the
wrong quantity. Whether the largest parameter reductions eventually pay for the
search that finds them is exactly what the LiH number will say.

### Result 47 — batched + lazy ADAPT: cost parity with UCCSD at half the circuit

ADAPT's cost is *(number of growth steps)* × *(cost of one re-optimisation)*.
The lazy schedule (Result 46) shrinks the second factor 3.1×; batching several
operators per step shrinks the first. The trade for batching is a worse operator
choice, since operators 2..b are picked from gradients measured before operator
1 was added. Both together, on H₄ against fixed UCCSD's 134 evaluations:

| batch | lazy | params | evaluations | total | error | vs UCCSD |
|---|---|---|---|---|---|---|
| 1 | no | 9 | 645 | 647 | 1.20e-3 | 0.21× *(standard ADAPT)* |
| 1 | yes | 9 | 205 | 207 | 1.26e-3 | 0.65× |
| 2 | no | 10 | 461 | 462 | **1.08e-4** | 0.29× |
| 3 | yes | 9 | 145 | 146 | 1.55e-3 | 0.92× |
| **5** | **yes** | **10** | **140** | **141** | 3.29e-4 | **0.95×** |

**4.6× cheaper than standard ADAPT**, and essentially cost parity with fixed
UCCSD (141 evaluations against 134) while using **10 parameters instead of 26**.

The parameters are not the point on their own — the circuit is. Transpiled to
`fake_torino`:

| ansatz | params | two-qubit gates | depth | fidelity estimate |
|---|---|---|---|---|
| **batched ADAPT** | **10** | **665** | **1809** | **0.061** |
| fixed UCCSD | 26 | 1350 | 3804 | 0.0034 |

**2.0× fewer two-qubit gates, 2.1× shallower, and 18× more surviving signal**,
at the same optimisation cost and reaching chemical accuracy (3.29e-4).

That is a real improvement and it is worth being precise about its size: 0.061
fidelity is still far from usable — Result 12 put the threshold at ~40
two-qubit gates for fidelity above 0.5, and this is 665. Batched ADAPT closes
about one order of magnitude of a gap that was 32×; it does not close the gap.

The batch/accuracy trade is also visible and useful: `batch=2` without the lazy
schedule reaches **1.08e-4** — an order of magnitude better than chemical
accuracy — at 0.29×, so the knob buys accuracy as well as cost.

---

## Session 6 — 2026-08-26 (05:25 UTC)

### Result 48 — ADAPT's gradient sweep under real shot noise: 2.6× my estimate, still negligible

Everything in Results 44–47 was exact arithmetic, which is the wrong setting for
a project whose premise is realistic noise. The gradient sweep is where that
mattered most: its cost was estimated from group counts and a 39× precision
discount, both of which are assumptions.

Measured instead. Each pool gradient is the expectation of the ordinary
observable ``i[H, A_k]``, so it goes through the same grouped estimator as an
energy and is charged to the same ledger. H₄, 12 trials per point:

| shots per operator | picks the best operator | σ | shots per sweep |
|---|---|---|---|
| 1 024 | 33% | 0.0722 | 26 624 |
| 4 096 | 33% | 0.0398 | 106 496 |
| **16 384** | **100%** | 0.0206 | **425 984** |
| 65 536 | 100% | 0.0109 | 1 703 936 |
| 262 144 | 100% | 0.0051 | 6 815 744 |

Reliable ranking needs **16 384 shots per operator, 426k per sweep**. The
threshold sits between σ = 0.04 (33%) and σ = 0.02 (100%), which matches the
noise-injection estimate of Result 44 (σ = 0.03 → 90%) — that part held up.

**The accounting survives.** An H₄ energy at chemical-accuracy precision needs
~631k shots (Result 34), so one sweep is **0.67 energy evaluations**, against the
0.26 assumed. A 2.6× correction on a term that contributes 2 of 141 evaluations:
batched ADAPT's total goes from 141 to 141.3 and its ratio against fixed UCCSD
stays at **0.90×**.

So the conclusion of Result 47 is unchanged by putting the gradients on real
shots — which is worth having checked rather than assumed, because the estimate
that turned out to be right was built from two guesses.

### Result 49 — a correlated-noise bug in the estimator, found by ranking 26 observables

Caught while measuring the above. `ShotEstimator` seeded its sampling RNG from
``environment.seed`` alone, so every estimator built against the same
environment drew the **same noise realisation**.

For a single energy that is invisible. It is not invisible when a pool of 26
observables is measured against each other and ranked: their errors move
together, and the ranking is distorted in a way no single-estimator test would
show. Fixed by seeding each instance from ``(environment.seed, instance_count)``.

The measured effect on H₄ gradient ranking at 1 024 shots per operator:
picking the best operator was unchanged at 33%, but **top-3 accuracy went from
42% to 58%** — the correlation was suppressing the near-misses specifically.

Worth noting what kind of bug this is: the same class as Result 22 (shot noise
never resampled) and Result 32 (covariances flipping on ulp noise). All three
are cases where the *statistics* of the simulation were wrong in a way that
produced entirely plausible numbers. That is now three, and they were found by
three different downstream measurements rather than by inspection.


### Result 50 — the optimisation side gets its classical anchor, and it is worse news than the chemistry one

The user named optimisation first among the useful areas, and after five
chemistry-heavy sessions this project had QAOA code but no honest yardstick for
it — exactly the gap Result 42 closed on the chemistry side. Closing it here.

The comparison has a different shape, which is why it was worth doing
separately. Molecular ground states have CCSD(T): polynomial and very accurate,
so VQE is racing a fast exact-ish method. MaxCut is NP-hard, so the classical
competitor is an *approximation* algorithm and the question becomes whether QAOA
beats a **guarantee** rather than an exact answer. That framing predicts a
narrow but real opening for the quantum side.

It does not survive measurement.

**First, the head-to-head on 3-regular MaxCut**
(`experiments/exp007_maxcut_classical_vs_qaoa.py`, QAOA best-sample over the
shots charged):

| n | greedy | local search | Goemans-Williamson | QAOA p=1 | QAOA p=3 |
|---|---|---|---|---|---|
| 10 | 1.000 | **1.000** (0.8 ms) | 1.000 (93 ms) | 1.000 (71.7k shots) | 1.000 (178k shots) |
| 14 | 0.842 | **1.000** (1.3 ms) | 1.000 (210 ms) | 1.000 (75.8k shots) | 1.000 (129k shots) |
| 18 | 0.840 | **1.000** (0.9 ms) | 1.000 (141 ms) | 0.960 (65.5k shots) | 1.000 (127k shots) |

QAOA does reach the optimum as a sampler — at p=3, on all three. So does
hill-climbing, in **about a millisecond**, against 10⁵ circuit executions.

**Second, and this is the part that closes the question.** If local search wins
only because these instances are easy, harder families should open a gap. Five
families, 20 seeds each, denominator = instances actually built:

| family | n | greedy optimal | local search | **Goemans-Williamson** |
|---|---|---|---|---|
| 3-regular | 12/16/20 | 25% | 100 / 100 / 95% | **100 / 100 / 100%** |
| 5-regular | 12/16/20 | 0–15% | 100 / 95 / 90% | **100 / 100 / 100%** |
| 9-regular | 12/16/20 | 10–35% | 100 / 100 / 100% | **100 / 100 / 100%** |
| Erdős–Rényi p=0.5 | 12/16/20 | 0–15% | 95 / 100 / 80% | **100 / 100 / 100%** |
| weighted dense p=0.8 | 12/16/20 | 5–15% | 95 / 95 / 90% | **100 / 100 / 90%** |

**Goemans-Williamson finds the exact optimum on 14 of 15 rows — 100% of
instances — in 66–191 ms.** Not 0.878-approximate: exact, on every instance
where brute force can confirm it. Greedy is genuinely weak (0–35%), so the
families do discriminate; they just do not discriminate against the SDP.

The methodological consequence is the sharper finding, and it generalises past
this repository: **any QAOA benchmark at n ≤ 20 reporting an approximation ratio
below 1.0 is reporting it on instances a 100 ms classical algorithm solves
exactly.** The ratio is not measuring the hard part of MaxCut, because at these
sizes there is no hard part left. That is the same conclusion as Result 42 —
these systems are instruments, not targets — reached by a completely different
route, and it now covers both areas the user named.

What this does *not* establish: that GW stays exact as n grows. It cannot, since
MaxCut is NP-hard and GW is polynomial. The crossover is simply above 26
variables, where brute force stops and I lose the ability to score anything
honestly. Finding that crossover needs a strong classical solver as the
reference instead of exhaustive search — that is the next question, and it is a
classical one before it is a quantum one.

**Two bugs found on the way here, both of the "plausible numbers" kind.**

*The offset, double-subtracted.* Converting a sampled energy to a cut, I wrote
`cut = -(best_sampled - offset)` while `cost_of_bitstring` already carries the
offset. QAOA came out at ratios 0.39–0.45 — below random guessing — which is
wrong in the direction that looks like a real negative result and would have
been very easy to write up as one.

*The graph generator, failing silently.* `_random_regular_edges` used plain
rejection sampling: discard the whole draw on the first collision. At degree 5
that succeeded on **3 of 10 seeds**. My sweep caught the exception, skipped the
instance, and divided by 10 anyway — printing "local search optimal on 30% of
5-regular instances", a dramatic-looking result that was entirely a wrong
denominator. The giveaway was the mean ratio in the same row reading 1.0000: if
the heuristic misses the optimum 70% of the time it cannot average exactly
optimal. Fixed with edge-swap repair (now 20/20 at every degree tested through
9-regular) and the denominator changed to instances actually built.

That makes **five** bugs in this project where the statistics were wrong but the
numbers looked reasonable, and the count is the point: not one was found by
reading the code. Each was caught by a downstream measurement being internally
inconsistent — here, a mean that contradicted the rate printed beside it.

**One improvement to the baseline itself**, found by a test rather than a
benchmark. Local search seeded restart 0 from the all-zeros assignment — cut
zero, the worst possible start, and hill-climbing does not recover: on a
14-vertex Erdős-Rényi instance it settled at 28 where plain greedy reached 31.
Restart 0 now starts from the greedy solution, so the result is at least as good
as greedy by construction. The classical baseline this project measures QAOA
against should be the strongest cheap one available, and this is the direction
that makes the quantum side's job harder, not easier.

### Result 51 — where classical certainty on MaxCut actually ends, and what it costs to get there

Result 50 left one question, and it is the prerequisite for every quantum
comparison this project could still run: Goemans-Williamson is *exactly* optimal
on 100% of instances up to n = 20, so where does that stop? MaxCut is NP-hard;
it cannot hold forever.

The difficulty is that "exact" stops being checkable at the same place it stops
being obvious — brute force ends around 24 variables. So the method is
**agreement between two strong, independent classical methods**: GW's SDP
relaxation, and iterated local search given exactly the wall-clock GW spent on
the same instance. While they agree, that is strong evidence the optimum is
found. Where they diverge, neither is known to be optimal and nothing can be
scored. 3-regular MaxCut, 12 instances per size
(`experiments/exp008_where_classical_certainty_ends.py`):

| n | agree | GW wins | **ILS wins** | mean gap | brute force says |
|---|---|---|---|---|---|
| 16 | 12/12 | 0 | 0 | 0 | both exact, 12/12 |
| 20 | 12/12 | 0 | 0 | 0 | both exact, 12/12 |
| 24 | 12/12 | 0 | 0 | 0 | both exact, 12/12 |
| 30 | 12/12 | 0 | 0 | 0 | — |
| 40 | 12/12 | 0 | 0 | 0 | — |
| **60** | 10/12 | 0 | **2** | 0.21% | — |
| **80** | 5/12 | 0 | **7** | 0.53% | — |
| **100** | 0/12 | 0 | **12** | 2.55% | — |

**Certainty ends between n = 40 and n = 60.** Up to 40 the two methods agree on
every single instance, and wherever brute force can check them they are both
exactly optimal. At 60 they first diverge; by 100 they disagree on all twelve.

**Goemans-Williamson never wins once at a matched budget** — not at any size, on
any instance. That reverses what an unmatched comparison said: at n = 60 with a
fixed 300-iteration ILS, GW won 82 to 81, and it would have been easy to write
that down. GW had 2.3 s against ILS's 36 ms. Given the same 2.3 s, ILS takes it.
The reference has to be given at least the compute of the method it is judging,
or the comparison measures the budget.

**The cheap method degrades much earlier**, which sets the other boundary:

| n | 1 ms local search matches best | mean ratio |
|---|---|---|
| 16–20 | 12/12 | 1.0000 |
| 24 | 11/12 | 0.9973 |
| 30 | 8/12 | 0.9898 |
| 40 | 4/12 | 0.9847 |
| 60–100 | 0–1/12 | 0.9624–0.9847 |

So there are three regimes, and only the third is a place where a quantum method
could say anything:

* **n ≤ 20** — a millisecond of hill-climbing is exactly optimal. This is where
  essentially every QAOA benchmark in the literature lives, including this
  project's own Result 50. Nothing measurable happens here.
* **n ≈ 24–40** — the cheap method starts failing (12/12 → 4/12), but the two
  strong methods still agree everywhere. The optimum is effectively known; it
  just costs ~1 s instead of ~1 ms.
* **n ≥ 60** — the strong methods disagree, nobody knows the optimum, and the
  standing classical champion is *iterated local search*, not the SDP.

**What this means for the quantum side of this project, concretely.** A QAOA
result that means anything needs n ≥ 60 — 60+ qubits, and at p = 3 that is
several thousand two-qubit gates on a device where Result 50's n = 18 runs
already cost 10⁵ shots. And the thing it would have to beat is not
Goemans-Williamson's 0.878 guarantee. It is a fifty-line hill-climber that finds
a 2.55% better cut in about one second. That is a much harder target than the
framing "QAOA versus a 0.878-approximation" suggests, and the framing is the
part that was wrong.

**One bug found, and it is the interesting kind — more compute made it worse.**
The first run of this experiment reported ILS missing the optimum on one n = 16
instance *despite 11 705 iterations*, while an earlier validation had it exact
20/20 at only 500. More compute cannot lose. The cause: the perturbation was a
fixed `round(0.15 n)` vertices — 2 flips at n = 16 — and a fixed perturbation
size defines a reachable set that no amount of time escapes. On that instance
ILS sat at cut 20 against an optimum of 21 through **20 000 iterations**, while
4 flips found 21 within 2 000.

Fixed by escalating the perturbation on stagnation and resetting it on
improvement. The reference is now 320/320 exactly optimal across four instance
families at n = 14–20, including the instance that was previously unreachable.

Worth recording as a pattern rather than an incident: this is the same shape as
the ansatz sitting on an exact stationary point (Results 10, 19, 20). In both
cases the search was structurally unable to reach the answer, and in both cases
the symptom was a number that stopped improving while looking entirely
plausible. **A plateau is a hypothesis about the search, not about the problem.**
The test for it is cheap — change the neighbourhood, not the runtime.

### Result 52 — QAOA measured where it counts, at 60 to 1 000 vertices, and it loses to a millisecond of hill-climbing

Results 50 and 51 established the constraint: a MaxCut number means nothing
below n = 40, because two independent classical methods are still exactly
optimal there. A real QAOA measurement has to happen at **n ≥ 60** — which is
also where statevector simulation dies, since 2⁶⁰ amplitudes do not exist. That
is why this project had never made one.

**The way past it is QAOA's own structure.** At depth `p`, `⟨Z_u Z_v⟩` depends
only on the vertices within `p` hops of the edge `(u,v)`; every gate outside
that light cone commutes through or cancels. So the energy of a 1 000-vertex
instance is a sum of independent 6- or 14-qubit simulations, and the cost does
not grow with `n` at all. `qres/lightcone.py`.

**It is exact, and verified twice over.** Against full statevector simulation on
graphs small enough for both: largest disagreement **7.1e-15** across four graph
families at p = 1, 2, 3. And independently against theory — the trained p=1
angle came out γ = 0.6155 with an expected cut of 62.321 on 90 edges, which is
**0.6924 of the edge count**, the analytic value Farhi et al. derived for QAOA
p=1 on 3-regular graphs. Two unrelated checks, four digits.

**The measurement** (`experiments/exp009_qaoa_where_it_counts.py`), scored
against iterated local search, which Result 51 established as the classical
champion in this regime:

| n | QAOA p=1 | QAOA p=2 | **1 ms hill-climb** |
|---|---|---|---|
| 60 | 0.767 | 0.839 | **0.988** |
| 100 | 0.756 | 0.827 | **0.964** |
| 200 | 0.758 | 0.826 | **0.949** |
| 500 | 0.772 | 0.843 | **0.960** |
| 1 000 | 0.800 | 0.873 | **0.997** |

**QAOA at p=2 loses to a millisecond of hill-climbing at every size, and it is
not close** — 0.83–0.87 against 0.95–1.00.

The accounting is as generous to QAOA as it can possibly be made. That column is
the *exact expected* cut, with optimal angles, perfect noiseless execution,
infinite shots, and no transpilation. Every one of those is free here and none
of them is free on hardware. The classical column is fifty lines of numpy that
finished before the QAOA circuit could be transpiled.

**Parameter transfer works perfectly, and it does not help.** The light cone is
`n`-independent on a regular graph, which *predicts* that optimal angles should
be too. Measured: angles trained on one 60-vertex instance, applied to 100 and
200 without re-optimisation, against angles re-optimised per instance:

| n | p | transferred | re-optimised | gain |
|---|---|---|---|---|
| 100 | 1 | 103.534 | 103.537 | **0.002%** |
| 100 | 2 | 113.228 | 113.238 | **0.009%** |
| 200 | 1 | 207.568 | 207.569 | **0.000%** |
| 200 | 2 | 226.427 | 226.467 | **0.018%** |

So the fixed-angle literature has a real mechanism rather than a lucky
empirical finding, and this repository can now say why. But it closes the
direction rather than opening it: **QAOA's instance-specific outer loop was never
the bottleneck.** Removing it entirely — the largest win that line of work could
possibly deliver — buys 0.018%. What limits QAOA here is what the depth-`p`
ansatz can express, and no amount of optimiser cleverness touches that.

**What would be needed instead.** Closing the gap to 0.95 means much larger `p`.
At p = 11 — roughly where the literature puts the crossover with
Goemans-Williamson's 0.878 — the light cone on a 3-regular graph reaches ~2¹¹
vertices, i.e. the entire graph, so this technique stops working and so does
every other simulation. On hardware it is ~990 two-qubit gate layers across 60+
qubits, at a fidelity where Result 50's 18-vertex runs already needed 10⁵ shots.
That is the honest cost of the comparison, and it is the third independent route
to the same conclusion this project keeps reaching.

**On making it fast enough to be possible at all.** The first working version
took 30.6 s per energy at n = 1 000, p = 2 — far too slow to optimise against.
Three changes, each found by measuring rather than guessing:

| change | n=1000, p=2 | speedup |
|---|---|---|
| first working version | 30 643 ms | — |
| exact canonical form for tree cones | 1 952 ms | 15.7× |
| colour refinement for cyclic cones | 1 431 ms | 1.4× |
| direct numpy evolution, no Qiskit per call | **437 ms** | 3.3× |
| | | **70× total** |

The first came from noticing that 1 433 of 1 500 cones looked distinct when a
random 3-regular graph is locally tree-like and they are almost all isomorphic —
the degree-based key simply could not see it. The last came from noticing that a
14-qubit cone is 16 384 amplitudes but took 21 ms: the runtime was
`QuantumCircuit` construction and gate dispatch, not linear algebra. Hoisting the
diagonal cost layer and applying the mixer by reshaping made the physics visible
again. p=1 went 13.3 ms → **0.5 ms** on the same graph.

Both are the same lesson in different clothes: the expensive thing was not the
computation, it was the bookkeeping around it.

### Result 53 — the Σ|c| scaling law was not identifiable from the data it was fitted on

Result 42 measured `Σ|c| ~ N^2.78` across five molecules at STO-3G and built the
project's headline on it: `shots ~ N^5.55 · n / ε²`, hence **N^9.6** against
CCSD(T)'s N⁷. That headline is the answer to the question this project was
asked, so it is worth checking whether the fit under it can carry it.

It cannot, and the reason is visible inside the original table. Two of its five
molecules sit at the **same N = 7**: BeH₂ at Σ|c| = 21.52 and H₂O at 72.00 — a
**3.35× spread at identical orbital count**. A function of N alone cannot produce
two values at one N. The fit passed a line through them and reported an exponent
anyway, with residual std 0.477 (a typical factor of 1.6 off).

**Why it could not be identified.** In a minimal basis the orbital count is
decided by which atoms are present, so N and total nuclear charge move together:
across the original five, `corr(log N, log Z) = 0.884`, variance inflation 4.6.
A regression on collinear predictors cannot attribute the growth to either. The
exponent was not measured; it was assigned by default to the only variable in
the model.

**Separating them** needed a wider set, so nine molecules were added spanning
charge at fixed orbital count and back (`H6, H8, HF, NH3, CH4, Li2, LiF, BH3`
alongside the existing ones). Across all thirteen:

| model | fit | residual std |
|---|---|---|
| N only | `Σ|c| ~ N^2.63` | 0.535 |
| **N and Z** | `Σ|c| ~ N^0.68 Z^1.89` | **0.167** (3.2× better) |

Adding nuclear charge cuts the residual by a factor of three, so Σ|c| genuinely
depends on more than orbital count. But N and Z are still 83% correlated here
too, so those individual exponents are not trustworthy either. The identifiable
measurements are the two directions taken **one at a time**:

**Direction 1 — more atoms, same total charge.** Four systems at Z = 10, orbital
count 6 → 9:

| | HF | H₂O | NH₃ | CH₄ |
|---|---|---|---|---|
| orbitals | 6 | 7 | 8 | 9 |
| Σ\|c\| | 78.32 | 72.00 | 66.09 | 68.03 |

`Σ|c| ~ N^-0.39` — **flat, slightly decreasing.** Spreading the same electrons
over more orbitals does not increase the coefficient sum at all.

**Direction 2 — more basis functions, same molecule.** H₂ at STO-3G, 6-31G,
cc-pVDZ (N = 2, 4, 10, nuclear charge fixed at 2):

| basis | orbitals | terms | Σ\|c\| |
|---|---|---|---|
| STO-3G | 2 | 5 | 0.99 |
| 6-31G | 4 | 159 | 10.26 |
| cc-pVDZ | 10 | 2 951 | 103.76 |

`Σ|c| ~ N^2.87`.

**So the two directions have opposite signs**, and the original single exponent
was averaging over them in whatever proportion the molecule set happened to
contain. That it landed near 2.87 was luck, not measurement.

**What this changes, and what it does not.** The headline survives *for the
direction that matters*: approaching the complete-basis limit on a fixed
molecule costs `N^2.87` in Σ|c|, so `shots ~ N^5.74 · n / ε²`, and with `n ~ N⁴`
that is **N^9.7** — essentially the N^9.6 already recorded. The conclusion that
VQE as built here has no route to beating CCSD(T) is unaffected.

What changes is what the number is *about*, and this part is practically useful:

* **Qubit count is the wrong figure of merit for VQE shot cost.** It is the
  number everyone quotes, and at fixed chemistry it predicts almost nothing:
  Σ|c| ranges 12.34 (LiH) to 78.32 (HF) at the same six orbitals, a 6.3× spread
  in a quantity that enters the shot count *squared* — 40× in shots.
* **The cheap direction in qubits is the useless direction in accuracy.** Adding
  atoms buys qubits at no cost in Σ|c|, which is why minimal-basis benchmarks on
  ever-larger molecules look encouraging. But a minimal-basis answer is not a
  better answer; the chemistry is at the basis limit, and that is the direction
  that costs N^2.87.
* **Nuclear charge is the variable to report.** For drug-like systems — many
  C/N/O atoms — it is the Z-dependence that sets the bill, not the qubit count
  that gets quoted.

**The pattern, since this is now the sixth of its kind.** Every earlier instance
(Results 22, 32, 49, 50, 51) was a case where the *statistics* were wrong while
the numbers looked plausible. This one is the same failure at the level of a
model: a fit reported with two decimal places, from five points, with its
predictors 88% collinear and a 3.35× contradiction sitting inside its own input
table. Nothing about the output looked wrong. The check that found it was
plotting the residuals against a variable that was not in the model.

### Result 54 — the measurement-scheme ranking is not a small-Hamiltonian artefact; the advantage grows

NEXT_STEPS carried one caveat on Result 38 from the moment it was written: the
five-scheme ranking was established on H₂, H₄ and LiH, none of them past 631
Pauli terms, and nothing in the repository could say whether the ordering was a
property of measurement schemes or of very small Hamiltonians. Result 53 added
nine molecules, so it can finally be tested
(`experiments/exp011_scheme_ranking_at_scale.py`).

Same metric as Result 38 — total estimator variance under Neyman allocation at
the Hartree-Fock reference — ratios against general-commuting grouping:

| molecule | terms | qubits | groups | QWC groups | **QWC ratio** | random shadows |
|---|---|---|---|---|---|---|
| H₂ | 5 | 2 | 2 | 2 | 1.00 | 38.1 |
| H₄ | 165 | 6 | 10 | 37 | 1.67 | 44.5 |
| LiH | 631 | 10 | 41 | 172 | 3.23 | 368.5 |
| BeH₂ | 666 | 12 | 37 | 191 | **5.80** | 1501.2 |
| HF | 631 | 10 | 39 | 175 | **6.96** | 512.2 |
| H₂O | 1 086 | 12 | 51 | 283 | **9.08** | 547.8 |

The original three reproduce exactly (1.00, 1.67, 3.23 against the logged 1.00,
1.67, 3.24). And the answer to the caveat is the opposite of what it feared:
**the default's advantage grows with system size**, from 1.67× on H₄ to 9.08× on
H₂O. The small molecules were understating it.

Note also that HF and LiH have *identical* term counts (631) and adjacent
qubit counts, yet their ratios differ 2.2× — the same lesson as Result 53, that
Hamiltonian size does not determine Hamiltonian structure.

**A ceiling worth recording, because it bounds this whole line of work.** The
metric needs the full covariance matrix over Pauli terms, and measured across
these systems it costs `seconds ~ terms^2.9`:

| molecule | terms | covariance |
|---|---|---|
| LiH | 631 | 13 s |
| H₂O | 1 086 | 57 s |
| NH₃ | 2 949 | 1 175 s |
| CH₄ | 6 892 | ~4 h (not run) |

So the quantity Result 38 ranks schemes on **cannot be evaluated at all for a
molecule of practical interest.** Grouping itself is cheap (2.7 s at 1 086
terms); it is the scoring that does not scale. Any claim about measurement
schemes above ~3 000 terms is extrapolation, and this log should say so wherever
it makes one.

### Result 55 — under a real device model the measurement-scheme ranking inverts, because the error is bias and shots cannot buy bias down

Result 54 confirmed the Result 38 ranking structurally and found the default's
advantage *growing* with size — 9.08× on H₂O. That metric is total estimator
variance, and it is blind to the one thing that decides the question on
hardware.

Qubit-wise commuting groups reach their measurement basis with single-qubit
rotations. General-commuting groups need a **Clifford diagonalisation**:
entangling gates, on a device where entangling gates are the error source. The
variance formula counts none of them. So both schemes were run through
`fake_torino`-class noise (`heron`) at matched shots, 24 seeds, against the
exact value of the same state (`experiments/exp012_grouping_under_noise.py`):

| molecule | device | scheme | depth | 2-qubit gates | median error | **vs QWC** |
|---|---|---|---|---|---|---|
| H₄ | ideal | commuting | 24 | 17 | 1.437e-3 | **0.93** |
| H₄ | ideal | QWC | 2 | 0 | 1.541e-3 | 1.00 |
| H₄ | **heron** | commuting | 87 | **43** | 6.821e-2 | **1.29** |
| H₄ | **heron** | QWC | 4 | **0** | 5.304e-2 | 1.00 |
| LiH | ideal | commuting | 44 | 38 | 1.835e-3 | **0.59** |
| LiH | ideal | QWC | 2 | 0 | 3.103e-3 | 1.00 |
| LiH | **heron** | commuting | 234 | **125** | 8.610e-2 | **1.37** |
| LiH | **heron** | QWC | 4 | **0** | 6.297e-2 | 1.00 |

**In the ideal case the variance metric is accurate.** LiH's variance ratio of
3.23 predicts an error ratio of 1/√3.23 = 0.56; measured, 0.59. The formula
works.

**Under device noise the ranking inverts on both molecules** — 0.93 → 1.29 and
0.59 → 1.37. The mechanism is in the table: on LiH the diagonalisation costs
**125 two-qubit gates against zero**.

**Why, precisely — and this is the part that generalises.** A shot sweep on
H₄ at 12 seeds, comparing median error against the mean bias:

| device | scheme | 25k shots | 100k | 400k | IQR at 25k → 400k |
|---|---|---|---|---|---|
| ideal | commuting | 3.227e-3 | 2.407e-3 | **1.059e-3** | 5.26e-3 → 2.00e-3 |
| ideal | QWC | 9.573e-3 | 2.979e-3 | **1.225e-3** | 1.31e-2 → 1.70e-3 |
| heron | commuting | 7.185e-2 | 7.051e-2 | **6.875e-2** | 7.24e-3 → 1.62e-3 |
| heron | QWC | 5.242e-2 | 5.095e-2 | — | 1.46e-2 → 9.14e-3 |

Ideal: 16× the shots buys 3.0× the accuracy — textbook `1/√n`. Heron: 16× the
shots buys **4.3%**. And the measured bias at heron equals the median error to
three digits (7.132e-2 against 7.185e-2 at 25k shots).

The IQR falls exactly as designed in both cases — √4 per 4× shots. The
statistical machinery is working perfectly. **The total error simply does not
contain enough statistics to care.**

**What this bounds.** A large part of this repository optimises estimator
*variance*: Neyman allocation, covariance-aware grouping with local refinement,
the shot ladder, the whole Result 38 ranking. Every one of those improvements is
real, and this does not retract any of them. But they are improvements to a
quantity that is **not the error** once the circuits reach Heron-class depth:
there the error is bias, and no shot allocation reaches it.

So the measurement-scheme results have a domain, and it should be stated
wherever they are: they hold in the shot-noise-limited regime, which is the
ideal simulator and low-depth circuits, and they invert on a device noise model
at these depths. Result 54's 9.08× advantage on H₂O is a real fact about
variance and probably a *disadvantage* on hardware, since H₂O's diagonalisations
are deeper than LiH's.

**And the honest scale.** Both schemes land at 5–9e-2 Hartree under heron,
against chemical accuracy at 1.6e-3 — 30–55× too large, from the Hartree-Fock
reference state alone, before any ansatz or optimisation. The 1.37× between
schemes is a rounding error on a number that is already out of range. Choosing
the measurement scheme is not what stands between this and a useful answer.

This is the fourth independent route to the same wall (Results 42, 50, 51 being
the others), and the first one that arrives from inside the measurement work
itself.

### Result 56 — the first thing in this project to actually reduce device error: 9×, and it is not the method the literature emphasises

Result 55 promoted error mitigation from a middling item to the top of the queue
with a concrete target: on `heron`, the H₄ Hartree-Fock energy is measured at
5.3e-2 Hartree against chemical accuracy of 1.6e-3, and shots cannot fix it
because the error is bias.

**Diagnose before treating.** Rather than reaching for zero-noise extrapolation
because that is what the literature emphasises, the bias was decomposed first by
switching the noise channels off one at a time (8 seeds, 50k shots):

| readout | thermal | grouping | bias |
|---|---|---|---|
| on | on | QWC | 5.193e-2 |
| **off** | on | QWC | **1.740e-3** |
| on | off | QWC | 5.194e-2 |
| on | on | commuting | 6.770e-2 |
| **off** | on | commuting | **1.646e-2** |

**97% of the bias is readout error.** Thermal relaxation contributes nothing
measurable. LiH replicates: 3.977e-2 with readout, **9.879e-4** without — below
chemical accuracy.

That immediately predicts ZNE will fail here, and says why: global folding
amplifies the *state-preparation* circuit, which for a Hartree-Fock reference is
two X gates. There is nothing there to amplify.

It also isolates Result 55's mechanism exactly. General-commuting grouping's
readout-free bias is **1.646e-2** against QWC's **1.740e-3** — a 9.5× penalty
that is precisely the cost of its Clifford diagonalisations.

**The measurement**, every arm charged the same 200 000 total shots with
mitigation overhead taken *out of* that budget rather than added to it, 12 seeds
(`experiments/exp013_zero_noise_extrapolation.py`):

| arm | median error | IQR | **vs unmitigated** |
|---|---|---|---|
| unmitigated | 5.263e-2 | 6.78e-3 | 1.00 |
| ZNE linear (1,3) | 5.454e-2 | 8.14e-3 | **1.04** |
| ZNE linear (1,3,5) | 5.598e-2 | 1.00e-2 | **1.06** |
| ZNE richardson (1,3,5) | 5.565e-2 | 2.50e-2 | **1.06** |
| readout, 10% calibration | 7.554e-3 | 8.39e-3 | **0.14** |
| **readout, 25% calibration** | **5.583e-3** | 7.33e-3 | **0.11** |

**ZNE is worse than doing nothing** — all three variants, 1.04–1.06×. Not a
failure of the implementation: folding is verified to preserve the ideal state to
1e-12 and the extrapolators are exact on linear and quadratic data. It is aimed
at a bias that is not there.

**Readout mitigation gives 9×**, from 5.263e-2 to 5.583e-3, and that is the
first genuine reduction in device error this project has produced. Everything
before it moved variance, which Result 55 showed is not the error.

**The honest remaining gap.** 5.583e-3 is still 3.5× short of chemical accuracy,
and the decomposition says why: a perfect readout correction would leave the
1.740e-3 of gate bias, so the method is recovering most of the 97% but is
limited by calibration statistics — which is exactly why the 25% arm beats the
10% arm. The route to closing it is a cheaper calibration (tensored or M3-style)
that buys more shots per calibration point, not a better estimator.

**One thing found on the way that is worth as much as the mitigation.** The
calibration must be measured on the qubits the estimator actually uses. At
optimisation level 2 on a 133-qubit Heron target, the transpiler placed a
six-qubit problem on physical qubits **[66, 5, 87, 81, 60, 51]**, whose readout
fidelity is **0.945–0.976** — against **0.684–0.747** on qubits 0–5.

So the transpiler's layout selection is already performing 8× of readout
mitigation for free, silently, and an early version of this experiment that
calibrated on qubits 0–5 measured a 35× improvement against a baseline that was
8× too weak. Both numbers were real; only one was a fair comparison.

**And 18× off the calibration cost.** `assignment_matrix` ran its 2ⁿ calibration
circuits one at a time — 228 s for 64 trivial six-qubit circuits, essentially all
of it per-run simulator setup. Batching them into one call: **12.7 s**, identical
statistics.

### Result 57 — the approximate calibration beats the exact one, and drives the total to 16×

Result 56 left readout mitigation at 5.583e-3 Hartree, 3.5× short of chemical
accuracy, with the diagnosis that **calibration statistics** were the limiter
(the 25%-of-budget arm beat the 10% arm). The exact calibration needs 2ⁿ
circuits, so at a fixed budget each one gets very few shots — 64 circuits on H₄,
1 024 on a ten-qubit problem, and hopeless past ~14 qubits.

The standard escape is to assume readout errors are independent per qubit, so
the assignment matrix factorises: **two** calibration circuits (all zeros, all
ones) give every qubit's 2×2 response and the full matrix is their Kronecker
product. That trades a modelling error for a statistical one, and at a fixed
budget the statistical saving is 2ⁿ⁻¹ times more shots per calibration point.

**The trade is not close.** Same experiment, same 200 000 total shots per arm,
12 seeds:

| arm | median error | bias | **vs unmitigated** |
|---|---|---|---|
| unmitigated | 5.263e-2 | 5.232e-2 | 1.00 |
| ZNE (best of three) | 5.454e-2 | 5.330e-2 | 1.04 |
| readout **exact**, 25% calibration | 5.583e-3 | 5.894e-3 | 0.11 |
| readout **tensored**, 10% calibration | 3.629e-3 | 2.204e-3 | **0.07** |
| readout **tensored**, 25% calibration | **3.245e-3** | 2.489e-3 | **0.06** |
| readout **tensored**, **2%** calibration | 3.342e-3 | 4.956e-3 | **0.06** |

The approximation beats the exact method by **1.7×** — it is wrong about
correlations and right about everything else, and on this noise model the
correlations barely exist: the two matrices agree to 0.014 elementwise.

**And calibration is now effectively free.** The 2%-of-budget arm is within 3%
of the 25% arm. Calibration has gone from the limiting cost to a rounding error,
which is what removes the 2ⁿ wall as well: two circuits scale to any qubit count.

**Total: 5.263e-2 → 3.245e-3, a 16× reduction, within 2× of chemical accuracy.**

**And it is at the floor.** Result 56 measured the readout-free bias at
**1.740e-3**; tensored correction reaches a bias of 2.204e-3. So the correction
has removed essentially all of the readout error — there is no more of it left
to take. What remains is gate bias, and the next lever is a different one.

That is worth stating plainly because it closes the item rather than merely
advancing it: **readout mitigation on this system is done.** The 2× still
separating it from chemical accuracy is not readout, and no amount of better
calibration will touch it.

### Result 58 — mitigation does not rescue general-commuting grouping; it exposes it. And the combination is a 19× recipe

NEXT_STEPS carried a guess after Result 55: its verdict that QWC beats
general-commuting grouping on a device rests on a readout bias that mitigation
removes 9× of, so "the ranking may well invert back". That guess was wrong, and
the bias decomposition in Result 56 already contained the refutation.

Readout bias is roughly the same large number for **both** schemes — it is a
property of the qubits, not of the measurement circuit. What differs is gate
bias: **1.646e-2 for commuting against 1.740e-3 for QWC**, the cost of the
Clifford diagonalisations. So the readout bias was *masking* the gap, and
removing it should widen the ratio rather than close it.

Measured, 200 000 total shots per arm, 12 seeds, tensored calibration at 5% of
budget:

| molecule | scheme | unmitigated | **mitigated** |
|---|---|---|---|
| H₄ | QWC | 5.323e-2 | **3.486e-3** |
| H₄ | commuting | 6.770e-2 | **1.511e-2** |
| | *ratio* | *1.27* | ***4.33*** |
| LiH | QWC | 5.906e-2 | **5.627e-3** |
| LiH | commuting | 9.227e-2 | **3.300e-2** |
| | *ratio* | *1.56* | ***5.86*** |

Mitigation makes general-commuting grouping **3.4× (H₄) and 3.8× (LiH) worse
relative to QWC**, not better. Both molecules, same direction, and the
prediction was made from independent data before the measurement.

**The practical recipe, which is what this sequence was for.** Against the
configuration this repository defaulted to before Result 55 — general-commuting
grouping, unmitigated — QWC grouping plus tensored readout mitigation at the
same total shots gives:

| molecule | default (commuting, unmitigated) | **QWC + tensored readout** | gain |
|---|---|---|---|
| H₄ | 6.770e-2 | **3.486e-3** | **19×** |
| LiH | 9.227e-2 | **5.627e-3** | **16×** |

Both are within 2–4× of chemical accuracy on a Heron-class noise model, from a
configuration that was 40–58× away. Two changes, both free: use the cheaper
grouping, and spend 5% of the shot budget on two calibration circuits.

**Why this is worth stating as a recipe rather than two results.** They are the
same mistake seen twice. General-commuting grouping was adopted because it wins
on estimator variance by up to 9.08× (Result 54) — a metric that does not know
gates exist. Mitigation was going to be evaluated with ZNE because that is the
prominent method — which folds a circuit that carries 3% of the error. In both
cases the right move came from measuring where the error actually was, and in
both cases it was the less sophisticated option.

**A note on my own reasoning.** The "may well invert back" line was written into
NEXT_STEPS without checking it against the decomposition table three sections
above it in this same log. The data to rule it out was already recorded. That is
a cheaper failure than a wrong measurement, but it is the same kind: a plausible
statement that nothing had been checked against.

### Result 59 — with a real ansatz the mitigation verdict inverts, and matching the extrapolation to the physics is worth 3.2×

Result 56 concluded that ZNE is useless and readout mitigation is worth 19×. That
conclusion was measured on the Hartree-Fock reference, whose state preparation is
**two X gates**. NEXT_STEPS carried the obvious caveat: with a real ansatz the
gate bias is no longer 3% of the total, and ZNE may earn its place.

**The bias decomposition, redone with an ansatz** (H₄, 8 seeds, 50k shots,
switching readout error off to separate the two):

| ansatz | 2-qubit gates | total bias | readout-free bias | **gate share** |
|---|---|---|---|---|
| Hartree-Fock | 0 | 5.329e-2 | −2.499e-3 | **4.7%** |
| paired doubles (`puccd`) | 317 | **1.408** | **1.342** | **95.4%** |

The picture does not shift, it inverts. And note the magnitude: adding 317
two-qubit gates moves the bias from 5.3e-2 to **1.4 Hartree** — 26× more error
than all of Result 56's mitigation recovered.

**Then the extrapolation itself turned out to be the wrong shape.** The measured
values at scale factors 1, 3, 5 are −3.523, −2.737, −2.593. The step from 1 to 3
is 0.786 and from 3 to 5 is 0.144: that is **saturation**, not a slope. Under a
depolarising channel the expectation decays towards the maximally mixed value as
`(1-p)^s`, so the correct model is `E(s) = a + b r^s` — and a line fitted through
saturated points extrapolates to the wrong place.

Implemented as a third extrapolator (closed form for three points), and measured
with the scale factors sampled **once per seed** and all three extrapolators
applied to the same data, so the comparison is paired (H₄/`puccd`, 150k total
shots per arm, 12 seeds):

| arm | median error | IQR | **vs unmitigated** | wins |
|---|---|---|---|---|
| unmitigated | 1.423 | 3.98e-2 | 1.00 | — |
| ZNE linear | 1.288 | 6.13e-2 | 0.90 | 12/12 |
| ZNE richardson | 7.618e-1 | 1.18e-1 | 0.54 | 12/12 |
| **ZNE exponential** | **4.079e-1** | 2.63e-1 | **0.29** | **12/12** |
| readout tensored (5%) | 1.370 | 2.98e-2 | 0.96 | 11/12 |

**Matching the functional form to the physics is worth 3.2× over the line** and
1.9× over Richardson, on identical measured data — pure post-processing, no
extra shots. And readout mitigation, worth 19× on the HF reference, is worth
**4%** here.

**So each method works exactly where its target error dominates, and the
decomposition predicts which before any of it is run:**

| regime | gate share | what works | what does not |
|---|---|---|---|
| HF reference, 0 two-qubit gates | 4.7% | readout, **19×** | ZNE, 1.04× |
| `puccd`, 317 two-qubit gates | 95.4% | ZNE exponential, **3.4×** | readout, 1.04× |

That is a usable rule rather than two isolated results: **decompose the bias
first, then pick the method.** Both times, choosing by what the literature
emphasises would have picked the wrong one.

**And the honest scale, which no amount of this fixes.** The best mitigated
result with a real ansatz is 0.408 Hartree — **255× chemical accuracy**. Result
56's 3.5e-3 on the HF reference was within 2×, but the HF reference is not a
calculation. Three hundred and seventeen two-qubit gates is what a *four
parameter* ansatz costs on H₄, and it is already far past what a Heron-class
device supports. The binding constraint is the gate budget, which is the same
conclusion the README's ~32× depth gap reached from circuit counting alone —
now confirmed by measuring the error directly.

**One bug, caught by synthetic data rather than by the measurement.** The first
exponential fit took the wrong root: with points spaced by `h`, the measured
ratio is `r^h`, not `r²`. On the *real* data that version still looked like an
improvement over the line (error 0.95 against 1.33) and would have been recorded
as one. Only fitting it to data generated as `a + b r^s` with a known answer
exposed it — the corrected version returns `a + b` to 9e-16, the broken one was
off by 0.8. Checking an estimator against synthetic ground truth costs nothing
and catches what plausible-looking real results cannot.

**One efficiency, since the same lesson keeps recurring.** The three
extrapolators differ only in post-processing of the same measured values, but
the first version of this experiment re-simulated all three scale factors for
each of them — three times the work, and an unpaired comparison as well.
Sampling once per seed and extrapolating three ways is 3× faster *and*
statistically stronger.

### Result 60 — the two-qubit gate budget, measured: about 4.5 mHa per gate, and chemical accuracy is worth less than one

Result 59 established that the gate budget binds — 317 two-qubit gates carried
1.4 Hartree of bias — but not how large the budget is. The README has carried a
"~32× gap" since early on, estimated by comparing a needed gate count against a
surviving one. This measures the thing directly.

**The knob has to change gate count and nothing else.** Ansatz depth does not
qualify: a deeper ansatz prepares a different state, so the exact reference moves
with the circuit and the comparison confounds two things. Instead: the
Hartree-Fock reference padded with cancelling `CX CX = I` pairs, barriers between
them so the transpiler cannot remove them. The ideal state is *exactly*
Hartree-Fock at every gate count (verified to 1e-12), every added gate is real,
and one exact reference serves the whole sweep
(`experiments/exp014_gate_budget.py`, H₄ on `heron`, 100k shots, 8 seeds, best
mitigation recipe from Result 58).

| two-qubit gates | unmitigated | **mitigated** | × chemical accuracy | error per gate |
|---|---|---|---|---|
| 0 | 4.519e-2 | **4.031e-3** | 2.5× | — |
| 4 | 7.381e-2 | 1.981e-2 | 12.4× | 4.95e-3 |
| 8 | 1.627e-1 | 3.624e-2 | 22.6× | 4.53e-3 |
| 16 | 2.000e-1 | 7.428e-2 | 46.4× | 4.64e-3 |
| 32 | 2.644e-1 | 1.449e-1 | 90.5× | 4.53e-3 |
| 64 | 4.295e-1 | 2.618e-1 | 163.6× | 4.09e-3 |
| 128 | 6.525e-1 | 4.951e-1 | 309.4× | 3.87e-3 |
| 256 | 1.077 | 9.608e-1 | 600.5× | 3.75e-3 |

**A two-qubit gate costs about 4.5 mHa of bias**, near-constant across a factor
of 64 in gate count (drifting down only as the state saturates towards
maximally mixed). Chemical accuracy is 1.6 mHa.

**So the budget is less than one two-qubit gate.** Not "small" — under one. And
the zero-gate row says the same thing from the other side: with no entangling
gates at all, the best mitigation this package has still lands at 4.031e-3,
2.5× outside chemical accuracy, on a state that requires no computation.

For scale, from Result 47: UCCSD on H₄ needs **~1300** two-qubit gates to reach
chemical accuracy, and the batched ADAPT ansatz needs **665**. The measured
budget is under 1. That is the ~32× gap the README estimated, re-measured as a
factor of roughly a thousand.

**Mitigation's value decays with depth, exactly as Result 59 predicts.** It is
worth 11.2× at zero gates, 3.7× at 4, 1.6× at 64, and **1.12× at 256** — because
it removes readout bias, whose share of the total falls as gate bias grows.
Mitigation is a fixed-size subtraction from a growing number.

**What this changes about the project's direction.** Every remaining item in
NEXT_STEPS that improves a constant factor — shot allocation, grouping,
optimisers, even mitigation — is working inside a budget of less than one gate.
None of them can matter until the per-gate cost falls by three orders of
magnitude, which is a hardware fact, not an algorithmic one.

The two directions that are *not* constant factors, and the only ones worth
pursuing on this evidence:

* **Fewer gates for the same accuracy.** Result 47's ADAPT work (665 against
  1300) is the right kind of result and still two-and-a-half orders of magnitude
  short. Givens compilation (2.43×) likewise.
* **Problems that need fewer gates in the first place.** Nothing in molecular
  ground states qualifies; the correlation energy is in the doubles and the
  doubles cost entangling gates.

This is the fifth independent route to the same wall (Results 42, 50, 51, 55),
and the first one to price it per gate.

### Result 61 — the gate budget is a device constant, ~0.1% of scale per gate, and it says which problems fit

Result 60 priced a two-qubit gate at 4.5 mHa on H₄. That is in Hartree and only
means something against a scale, so it cannot be quoted at another problem. The
natural scale is the Hamiltonian's coefficient sum — the size of the quantity
being estimated — and expressed that way the chemistry number is **0.053% of
scale per gate**.

Whether that transfers is a real question: MaxCut under QAOA has different
circuits (RZZ layers rather than a state preparation plus QWC measurement),
different Hamiltonians, different units, and a different observable. Measured on
the same device model with the transferred angles from Result 52, 8 seeds:

| problem | n | p | 2-qubit gates | ideal ⟨cut⟩ | noisy ⟨cut⟩ | **loss per gate** |
|---|---|---|---|---|---|---|
| H₄ chemistry | — | — | — | — | — | **0.053%** |
| MaxCut | 8 | 1 | 48 | 7.9761 | 7.6640 | **0.108%** |
| MaxCut | 8 | 2 | 106 | 8.7341 | 8.0179 | **0.113%** |
| MaxCut | 10 | 1 | 62 | 10.0534 | 9.6458 | **0.088%** |
| MaxCut | 10 | 2 | 126 | 11.0215 | 10.0587 | **0.102%** |
| MaxCut | 12 | 1 | 67 | 12.2974 | 11.7269 | **0.095%** |
| MaxCut | 12 | 2 | 159 | 13.5755 | 12.2982 | **0.089%** |

**0.089% to 0.113% across six configurations**, two problem classes, three sizes
and two depths. It is a property of the device, not of the problem, which makes
it quotable as a budget:

```
max two-qubit gates  ~  (required relative accuracy) / 0.001
```

**And that immediately says which problems fit.**

| problem | required relative accuracy | **budget** | what it costs |
|---|---|---|---|
| H₄ chemical accuracy | 1.6e-3 / 8.47 = **0.019%** | **0.2 gates** | 665 (ADAPT) – 1300 (UCCSD) |
| MaxCut, 1% | **1%** | **10 gates** | 67 at n=12, p=1 |
| MaxCut, 5% | **5%** | **50 gates** | 48 at n=8, p=1 |

Chemistry misses its budget by a factor of **~3 000**. MaxCut at
approximation-ratio precision misses by **1.3×**, and at n=8, p=1 actually fits.

That is the quantitative version of something this project kept running into
qualitatively: QAOA demonstrations look plausible on hardware and VQE chemistry
does not, and the reason is not that QAOA is a better algorithm. It is that
MaxCut tolerates a percent of relative error where chemistry tolerates 0.019%.
The device is the same; the requirement differs by five hundred times.

**The synthesis this completes, across Results 42, 50, 51, 52, 55 and 60.**

* Chemistry: **does not fit the device budget** by ~3 000×, and even if it did,
  FCI solves these molecules exactly in 100 ms (Result 42).
* MaxCut: **fits the device budget** at approximation-ratio precision — and
  still loses to a fifty-line hill-climber that finds a better cut in one second
  (Results 51, 52).

So the two areas fail for opposite reasons, and neither failure is fixed by
anything on the measurement or optimiser side. That is the honest state of it,
and it is worth having reached by measurement rather than by argument.

**What that leaves worth doing**, and it is genuinely narrower than when this
started: find a problem whose *required relative accuracy* is loose enough to fit
a hundred-gate budget **and** whose classical baseline is genuinely hard. MaxCut
has the first and fails the second; chemistry has the second and fails the first.
Nothing in this repository has looked for something with both.

### Result 62 — protein folding: the classical side, built first on purpose, and what it does and does not establish

Result 61 narrowed the search to one shape: a problem with a *loose* required
relative accuracy and a *hard* classical baseline. MaxCut has the first and fails
the second; chemistry has the second and fails the first. Protein folding is the
candidate the user named that might have both, and it is the standard
quantum-optimisation showcase.

**Built classical-first, deliberately.** Results 42 and 50 both discovered — after
building the quantum machinery — that the benchmark instances were solved
instantly by a laptop. So `qres/problems/folding.py` contains the HP model, an
exact solver, and a heuristic, and no qubit encoding at all yet.

**Where exact enumeration reaches.** Self-avoiding walks grow as ~2.64ⁿ:

| residues | walks | time |
|---|---|---|
| 10 | 4 067 | 0.03 s |
| 12 | 30 073 | 0.24 s |
| 14 | 220 375 | 1.93 s |
| 16 | 1 604 149 | 15.1 s |

so exact is usable to about 18–20 residues.

**The heuristic, and an honest limit on what it shows.** Simulated annealing
with corner flips, crankshaft rotations and end moves, from random self-avoiding
starts:

| sequence | residues | literature optimum | this annealer | time |
|---|---|---|---|---|
| hp20 | 20 | −9 | −8 | 3.2 s |
| hp24 | 24 | −9 | −7 | 4.0 s |
| hp25 | 25 | −8 | −6 | 3.9 s |
| hp36 | 36 | −14 | −10 | 7.7 s |

It comes within 1–4 contacts in seconds and does not reach the optima. **That is
a fact about this search, not about the problem**, and the distinction is the
whole point: the move set used here is known to be non-ergodic for HP lattice
models, where the standard is the pull-move set. The literature optima in that
table were obtained *classically*. Reading my shortfall as evidence that folding
is classically hard would be Result 51's error run backwards — under-powering
the reference and reporting the gap as a finding.

**Two bugs, one of them the interesting kind.** The energy function refuses
self-intersecting walks with `+inf`, which matters more than it looks: an energy
that accepts overlaps reports *better* scores, because collapsed residues create
spurious contacts. And the annealer originally started from the fully extended
chain — which has no corners and no U-turns, so two of its three moves return
`None` on every residue and it can only wiggle the two ends. Measured, it found
**zero** H-H contacts on two of four benchmarks. Random self-avoiding starts fixed
it. A search that cannot move looks exactly like a search on a hard problem.

**What the budget analysis already says.** HP energies are integer contact
counts, so distinguishing −14 from −13 at hp36 needs about **7%** relative
accuracy — the loose end, like MaxCut, not chemistry's 0.019%. By Result 61 that
is a budget of roughly **70 two-qubit gates**.

Against that: the standard turn encoding needs `2(N-1)` qubits — **38** at
N = 20 and **70** at N = 36 — and its self-avoidance constraints are four-body
and higher penalty terms, which a QAOA cost layer pays for in entangling gates.
Seventy qubits with four-body penalties in a seventy-gate budget is not close.

**So the honest status:** folding passes the accuracy-requirement test that
chemistry fails, and the encoding cost looks likely to fail the budget test
anyway — but "looks likely" is not a measurement, and this log does not record
those. The encoding and its gate count are the open item, and they are the only
thing that would settle it.

### Result 63 — the folding encoding measured: dense, full-weight, and 22× over budget at six residues

Result 62 left one thing open and called it an estimate rather than a
measurement: what the turn encoding actually costs in gates. Estimating it would
have meant hand-deriving the self-avoidance penalty terms, which is exactly where
published encodings differ from each other and where an error is invisible — the
Hamiltonian still looks like a Hamiltonian.

**So it was derived by construction instead.** The energy is a diagonal function
of the turn bits, and a diagonal function of `n` bits has exactly `2ⁿ`
Pauli-Z coefficients which a Walsh-Hadamard transform computes all of. Enumerate,
transform, done — exact by construction, no hand-derived penalties. Verified
against the enumerated energy at **every** basis state, not a sample: 0
mismatches over all 256 states for a six-residue sequence.

| residues | qubits | Pauli terms | max weight | **2-qubit gates per QAOA layer** |
|---|---|---|---|---|
| 6 | 8 | 256 | 8 | **1 538** |
| 7 | 10 | 1 024 | 10 | 8 194 |
| 8 | 12 | 4 046 | 12 | 40 458 |
| 9 | 14 | 16 384 | 14 | 196 610 |
| 10 | 16 | 65 226 | 16 | **912 944** |

**The Hamiltonian is fully dense: 2ⁿ terms at maximum weight `n`.** Every
possible Z-string carries a coefficient. Self-avoidance is a global constraint on
the turn variables, and nothing about it is local.

Against Result 61's budget of ~70 two-qubit gates at 7% relative accuracy:
**six residues already costs 1 538 gates — 22× over.** By ten residues it is
912 944, thirteen thousand times over, and ten residues is a sequence exact
enumeration solves in microseconds.

**The honest bound on this result.** This measures *the naive turn encoding*, not
the best known one. Published constructions (Robert et al. and relatives) spend
ancilla qubits to keep the interaction terms low-weight, and would be far
cheaper than the dense expansion here. What this establishes is narrower and
still useful: **any viable folding encoding has to control locality explicitly,
because the natural formulation of the constraint has none.** The 2ⁿ density is
not an artefact of the expansion method — it is what the energy function is.

**Which closes the arc that started at Result 61.** The search was for a problem
with a loose accuracy requirement *and* a hard classical baseline:

| | accuracy requirement | classical baseline | encoding cost |
|---|---|---|---|
| chemistry | **fails** (0.019%, needs 665–1300 gates against a budget of 0.2) | fails (FCI, 100 ms) | — |
| MaxCut | passes (5%, budget 50, QAOA p=1 uses 48) | **fails** (1 ms hill-climb, Result 51) | passes |
| HP folding | passes (7%, budget ~70) | plausibly passes at N ≥ 36 | **fails** (1 538 gates at N = 6) |

Three problem classes, three different failure points, all measured. The one that
passes the accuracy test and might pass the classical test fails on the encoding
instead — and it fails at a size where the classical answer is instantaneous, so
the failure is not marginal.

### Result 64 — with the standard move set, folding fails the classical test too: 3 of 4 benchmark optima in under a minute

Result 62 recorded my annealer landing 1–4 contacts short of the literature
optima and said plainly that this was a fact about the search, not the problem —
the move set was corner flips, crankshafts and end moves, which is not ergodic
on HP lattices. The table there marked folding's classical baseline as
"plausibly passes at N ≥ 36". That was an estimate, and Result 51's own rule
says an under-powered reference invalidates any comparison drawn against it.

**So the reference was brought up to standard.** Pull moves (Lesh, Mitzenmacher
& Whitesides) added to the move set: pick a free site adjacent to residue `i+1`
and diagonal to residue `i`, move `i` there, and pull the prefix along until the
walk is connected again. Verified over 300 random conformations: **2 884 moves
generated, 0 invalid.**

| sequence | residues | literature optimum | before pull moves | **with pull moves** | time |
|---|---|---|---|---|---|
| hp20 | 20 | −9 | −8 | **−9 optimal** | 33.9 s |
| hp24 | 24 | −9 | −7 | **−9 optimal** | 42.3 s |
| hp25 | 25 | −8 | −6 | **−8 optimal** | 43.6 s |
| hp36 | 36 | −14 | −10 | −13 | 77.6 s |

**Three of four literature optima, in under a minute each, from ~150 lines of
simulated annealing.** The fourth is one contact short at 78 seconds.

**So folding's classical baseline is not hard at these sizes** — criterion 2
fails, exactly as it does for MaxCut. That corrects the "plausibly passes" in
Result 62's table, and it corrects it in the direction the project has now seen
five times: the thing that looked hard was a weak reference.

**The complete picture, all three criteria measured:**

| | accuracy requirement | classical baseline | encoding cost |
|---|---|---|---|
| chemistry | **fails** (0.019% → 0.2-gate budget, needs 665–1300) | **fails** (FCI, 100 ms) | — |
| MaxCut | passes (5% → 50 gates, QAOA p=1 uses 48) | **fails** (1 ms hill-climb) | passes |
| HP folding | passes (7% → ~70 gates) | **fails** (3/4 optima in <1 min) | **fails** (1 538 gates at N=6) |

Every cell that could have been favourable has now been measured, and none is.
The pattern across all three is the same one Result 51 named: **the instances
that can be checked have no hard part left, and the ones that might are out of
reach of the device by orders of magnitude.**

**What is honestly left.** One candidate: the published low-locality folding
encodings, which spend ancilla qubits to bound interaction weight and would be
far cheaper than the dense expansion in Result 63. That would fix the encoding
column — but folding's classical column is now measured as failing too, so
fixing the encoding alone no longer produces a candidate. Finding a problem with
*both* properties remains open, and this project has now ruled out three classes
with measurements rather than arguments.

### Result 65 — the wall is this hardware generation, and it needs to improve ~800×

Every noise result in this log was measured on one device model, `fake_torino`.
That leaves the question the whole project has been circling without asking
directly: **is the wall a fact about quantum computing, or about this
generation of hardware?**

The fake provider ships calibration snapshots from real devices spanning several
generations — median two-qubit error rates from 0.0013 to 0.044. Result 60's
method applies unchanged to each: pad the Hartree-Fock reference with cancelling
`CX CX` pairs so the ideal state never moves, and fit error against gate count
(`experiments/exp015_device_generations.py`, H₄, 60k shots, 6 seeds,
readout-mitigated).

| device | median 2q error | **cost per gate** | ratio | **budget in gates** |
|---|---|---|---|---|
| fake_boston | 0.00127 | 1.219e-3 | 0.96 | **1.31** |
| fake_aachen | 0.00154 | 1.526e-3 | 0.99 | 1.05 |
| fake_marrakesh | 0.00329 | 2.201e-3 | 0.67 | 0.73 |
| fake_fez | 0.00390 | 3.623e-3 | 0.93 | 0.44 |
| **fake_torino** | 0.00419 | **4.473e-3** | 1.07 | 0.36 |
| fake_kolkata | 0.00754 | 4.832e-3 | 0.64 | 0.33 |
| fake_brisbane | 0.00772 | 8.391e-3 | 1.09 | 0.19 |

**The cost per gate simply *is* the device's own two-qubit error rate**, in
Hartree on H₄ — the ratio sits between 0.64 and 1.09 across a six-fold range of
error rates. Fitted, `per-gate cost ~ (2q error)^0.93` with a log-log
correlation of 0.952.

Two things worth noting inside that. `fake_torino` measures 4.473e-3, against
the 4.5e-3 Result 60 obtained by a different route on the same device — an
independent confirmation of the headline number. And the gate-free floor is
~6e-3 on *every* device including the best: at 60k shots that is shot noise, not
the hardware, which is why Result 57 reached 3.2e-3 at 200k.

**So the answer is: this generation.** And the size of what is needed is now a
number rather than an intuition. Batched ADAPT on H₄ needs 665 two-qubit gates
(Result 47). Fitting those inside chemical accuracy needs a per-gate cost of
**2.4e-6**, which this fit places at a two-qubit error rate of **1.6e-6**. The
best device measured here is 0.00127.

**That is a factor of ~800.**

For scale on the trend: across the generations available here the error rate
improved 6× (Eagle's 0.0077 to the best 156-qubit machines' 0.0013), which moved
the budget from 0.19 gates to 1.31. Another 800× would move it to ~1000, which is
where the ansatz this project already has would finally fit.

**What this settles, and what it does not.** It settles the character of the
wall: nothing algorithmic in this repository closes an 800× hardware gap, and
the constant-factor work — grouping, allocation, optimisers, mitigation — is
firmly on the wrong side of it. It does not settle whether 800× is reachable;
that is a hardware roadmap question and this project cannot measure it.

What it does say precisely is what to watch. The single number that decides
whether any of this becomes useful is the **median two-qubit gate error**, and
the threshold for H₄ with a 665-gate ansatz is **~1.6e-6**. Every other quantity
this project has optimised moves the answer by a constant factor; that one moves
it linearly and is the only thing between here and a working calculation.

### Result 66 — the hardware threshold per molecule size, and what that means for the question actually asked

Result 65 gave the threshold for H₄: a two-qubit error rate of ~1.6e-6 against
the 0.00127 of the best calibration snapshot available, a factor of ~800. H₄ is
not a drug. The question this project was set — useful quantum algorithms for
real problems, drug simulation named explicitly — needs that threshold as a
function of molecule size, and every ingredient is now measured rather than
assumed:

* **gate counts**: measured by transpiling UCCSD for each molecule
* **cost per gate = the device's two-qubit error rate**: measured across seven
  devices (Result 65), ratio 0.64–1.09
* **best available error rate**: 0.00127, from real calibration data

| molecule | orbitals | qubits | parameters | **2-qubit gates** | needed 2q error | **factor from best device** |
|---|---|---|---|---|---|---|
| H₂ | 2 | 2 | 3 | 4 | 4.0e-4 | **3×** |
| H₄ | 4 | 6 | 26 | 1 471 | 1.1e-6 | 1 168× |
| LiH | 6 | 10 | 92 | 9 103 | 1.8e-7 | 7 226× |
| H₂O | 7 | 12 | 140 | 24 156 | 6.6e-8 | 19 174× |
| BeH₂ | 7 | 12 | 204 | 26 111 | 6.1e-8 | 20 726× |
| NH₃ | 8 | 14 | 315 | 50 570 | 3.2e-8 | 40 140× |

**Transpiled two-qubit gates scale as N^5.12** in spatial orbitals, log-log
correlation **0.9968** over the five non-degenerate points. (H₂'s UCCSD is three
parameters and four gates — a degenerate point that drags the fit to N^6.71 if
included, so it is excluded and reported.)

Since the required error rate is `chemical accuracy / gates`, it falls as
**N^-5.12**:

| orbitals | gates | needed 2q error | **factor from the best device** |
|---|---|---|---|
| 8 | 47 995 | 3.3e-8 | 38 096× |
| 12 | 382 823 | 4.2e-9 | 303 866× |
| **20** — a small drug-like fragment | 5 237 584 | 3.1e-10 | **4 157 332×** |
| 30 | 41 776 369 | 3.8e-11 | 33 159 993× |
| **50** — a modest drug molecule | 571 562 801 | 2.8e-12 | **453 677 973×** |

**A drug-sized molecule needs a 4.5 × 10⁸ improvement in two-qubit gate error.**
Recent hardware generations delivered 6×.

**The H₂ row is the one to sit with.** It needs only a **3×** improvement — genuinely
within reach of the next generation. And H₂ at STO-3G is a 2×2 matrix
diagonalisation; FCI solves it to twelve decimals in 35 milliseconds (Result 42).
The molecules that fit the hardware are exactly the ones with no reason to be
computed this way, and the gap opens at N^5.12 the moment they stop being
trivial. That is the whole finding of this project in one row of a table.

**What bounds this.** It is UCCSD; the batched ADAPT ansatz is ~2× cheaper
(Result 47) and Givens compilation another 2.43× (Result 30). Stack every
gate-reduction result in this repository and it is perhaps 5×, against 10⁸. It
also assumes the ansatz reaches chemical accuracy at all, which Result 47
established only on small systems. And it is 2D-lattice-free, error-corrected-free
arithmetic: fault tolerance changes the question entirely, at a qubit overhead
this project has not tried to measure.

**What it settles.** The user asked for useful quantum algorithms with a
measurable reduction in runtime or resources at equal or better quality. Across
three problem classes and 66 results, this repository has produced real
reductions — 15–20× from grouping, 2.43× from Givens compilation, 4.6× from
batched ADAPT, 16× from readout mitigation, 3.2× from matching an extrapolation
to the physics, 70× and 21× in its own simulation machinery — and every one of
them is a constant factor sitting in front of a requirement that is between 10³
and 10⁸ away. The measurements say the constant factors are not the problem, and
nothing in this repository was ever going to be.

### Result 67 — quantum machine learning: the one class that fits the hardware, and the one where the problem is defined by the algorithm

NEXT_STEPS said three problem classes had been ruled out with measurements and
that nothing had looked beyond them. That was not quite honest: quantum machine
learning was named in the original task and **this project dismissed it by
argument** — "the classical baseline is too strong" — without measuring it. That
is precisely the move Results 42, 50 and 64 each punished, twice after the
quantum machinery had already been built.

So it was measured, on the same three criteria (`qres/problems/learning.py`).

**Criterion 1, required accuracy: passes trivially.** Classification tolerates
percent-level error. This is what makes QML superficially the most promising of
the four.

**Criterion 3, encoding cost: passes — the only class that does.** A ZZ
feature-map fidelity kernel on two features needs **6 two-qubit gates per kernel
entry** after transpilation. Against Result 61's budget that is comfortable, and
it shows: accuracy under a `heron` noise model is **identical to exact
statevector**. Nothing else in this project has survived contact with a device
unchanged.

**Criterion 2, the classical baseline.** Kernel ridge classifiers over a grid of
linear, RBF and polynomial kernels with a ridge sweep, 12 seeds, 60 test points
each, paired on identical splits:

| dataset | **classical** | **quantum** | quantum wins |
|---|---|---|---|
| linear (two Gaussian blobs) | 0.971 ± 0.022 | **0.528 ± 0.075** | **0/12** |
| moons (interleaving crescents) | 0.983 ± 0.014 | **0.693 ± 0.064** | **0/12** |
| ad hoc (Havlíček construction) | 0.829 ± 0.131 | **0.911 ± 0.133** | **11/12** |

**On linearly separable data the quantum kernel is at 0.528 — chance.** On moons
it is 0.693 against an RBF kernel's 0.983, losing every seed on both.

**On `ad_hoc` it genuinely wins**: 0.911 against 0.829, on 11 of 12 seeds. That
is a real, replicated, 8-point advantage and it should be stated as such.

And `ad_hoc` is *generated by the feature map the kernel is built from* — a
random diagonal observable is measured on the feature-mapped state and its sign
is the label. The kernel is matched to the data by construction. This is the
dataset behind the field's central positive result, included here so the
circularity is measured rather than argued about.

**So the four classes complete like this:**

| | accuracy requirement | classical baseline | encoding cost |
|---|---|---|---|
| chemistry | **fails** (0.019%) | **fails** (FCI, 100 ms) | — |
| MaxCut | passes | **fails** (1 ms hill-climb) | passes |
| HP folding | passes | **fails** (3/4 optima in <1 min) | **fails** (1 538 gates at N=6) |
| **quantum ML** | passes | **passes, on its own data only** | **passes** |

**QML is the only class that fits the hardware, and it fits because the circuits
are shallow — which is the same reason the kernel expresses so little.** Six
two-qubit gates is a similarity measure with almost no structure in it, and on
data that did not come from that measure it is worse than a straight line.

That is a different failure from the other three and worth separating: chemistry,
MaxCut and folding fail on *cost* or on *a strong competitor*. QML's advantage is
real and reproducible but exists only where **the problem was defined by the
algorithm**. A method that beats classical kernels by 8 points on its own
generated data and sits at chance on two Gaussian blobs has demonstrated a
matched filter, not a learner. Whether any naturally-occurring dataset has the
structure this kernel matches is the open question, and nothing here answers it.

**A bug that was flattering the wrong side, caught by a test rather than a
benchmark.** The first version of `ad_hoc` thresholded the observable at zero. A
random ±1 diagonal has no reason to have zero expectation over feature-mapped
states, and it did not: **94% of one class on two of three seeds, 10% on the
third.** On a dataset where a constant classifier scores 0.94, the original
numbers (classical 0.968, quantum 1.000) were measuring almost nothing.

Thresholding at the median instead gives 0.40–0.57 positive across seeds — and
the corrected comparison is *more* favourable to the quantum kernel, not less:
the imbalance had been inflating the classical baseline with majority-class
prediction and hiding a genuine 8-point gap. The bug flattered the side this
project has spent sixty-six results defending, which is worth noting: the
discipline is supposed to cut both ways, and here it did.

**One efficiency, since the same lesson has now appeared four times.** The first
kernel implementation transpiled every entry separately — identical circuit
structure, only parameters differing — and made one simulator call per entry. On
a 40-sample dataset that is 1 120 transpilations and 1 120 calls, and it had not
finished after 25 minutes. Transpiling the parameterised template once and
running in batches of 256: **18 seconds**, at least 80×. The identical mistake
and fix appear in Results 28, 52 and 56. The expensive thing is never the
computation; it is the bookkeeping around it.

### Result 68 — the quantum kernel matches no structural family, only its own output

Result 67 left the QML line with one specific question, and it was the only one
in this project where a positive result was still possible without waiting for
800× better hardware: the quantum kernel beats classical kernels by 8 points on
`ad_hoc`, which its own feature map generated. **Is that pure circularity, or
does it match a structural family that some real dataset might also have?**

The ZZ feature map is periodic in every feature with period 2π and its
entangling layer encodes pairwise differences. So three datasets were built with
exactly that structure but *not* generated by the map — plus a classical
**periodic kernel** added to the baseline grid, so periodic data would not hand
the quantum side a win an RBF simply cannot express:

| dataset | **classical** | **quantum** | quantum wins |
|---|---|---|---|
| linear | 0.973 ± 0.021 | 0.532 ± 0.077 | **0/10** |
| moons | 0.983 ± 0.013 | 0.692 ± 0.059 | **0/10** |
| **periodic** — `sign(cos(x₀+x₁))` | 0.973 ± 0.013 | **0.522 ± 0.065** | **0/10** |
| **interaction** — `sign(cos(x₀−x₁))` | 0.967 ± 0.020 | **0.545 ± 0.037** | **0/10** |
| **parity** — 4 features | 0.685 ± 0.024 | **0.512 ± 0.047** | **0/10** |
| ad hoc — generated by the map | 0.840 ± 0.143 | **0.902 ± 0.144** | **9/10** |

**It is at chance on every structure it should match.** Periodic data: 0.522.
Data built from precisely the pairwise-difference form its entangling layer
encodes: 0.545. It wins nowhere except on its own output.

The `parity` row is the sharpest. That is the one dataset where the *classical*
side is weak — 0.685, the only value under 0.96 outside `ad_hoc` — so there is
real room for a different similarity measure to help. The quantum kernel scores
**0.512**. Where there is room, it does not fill it.

**So the answer is circularity, and the QML line closes.** The kernel is a matched
filter for one specific generative process — the one it is built from. It is not
a feature map that captures periodicity, interactions, or parity in any usable
sense; it captures the exact distribution of `|⟨φ(x)|φ(y)⟩|²` and nothing else.
The question "does any naturally-occurring dataset have this structure" now has
a much narrower meaning than when it was posed: the structure is not *periodic
data* or *interacting data*, it is *data whose labels were produced by measuring
this circuit*.

**Which completes all four problem classes, every criterion measured:**

| | accuracy requirement | classical baseline | encoding cost |
|---|---|---|---|
| chemistry | **fails** (0.019%) | **fails** (FCI, 100 ms) | — |
| MaxCut | passes | **fails** (1 ms hill-climb) | passes |
| HP folding | passes | **fails** (3/4 optima in <1 min) | **fails** (1 538 gates at N=6) |
| quantum ML | passes | **fails** (chance on every non-self-generated structure) | passes |

Four classes, four failures, four different reasons — cost, a strong competitor,
an intractable encoding, and a method whose only success is on data it wrote
itself. None of them is repaired by anything on the measurement, optimiser or
mitigation side, which is where sixty-eight results of effort went.

### Result 69 — the fidelity gap is logarithmic in qubits, and that changes the conclusion

NEXT_STEPS called error correction "the unmeasured question" and "a different
project". It is a different project to *build*, but not to size, and the sizing
turns out to reverse the shape of everything above.

**This is an estimate, not a measurement, and the log should be read
accordingly.** Two measured inputs — the physical two-qubit error rate from
calibration data (Result 65) and gate counts from transpiling real ansätze
(Result 66) — combined with the standard surface-code model
`p_L ≈ 0.1 (p/p_th)^((d+1)/2)` at `p_th = 1e-2`, and `2d²` physical qubits per
logical qubit (`experiments/exp016_error_correction_overhead.py`).

| molecule | logical qubits | gates | needed p_L | distance | **physical qubits** |
|---|---|---|---|---|---|
| H₂ | 2 | 4 | 4.0e-4 | 5 | 100 |
| H₄ | 6 | 1 471 | 1.1e-6 | 11 | **1 452** |
| LiH | 10 | 9 103 | 1.8e-7 | 13 | 3 380 |
| H₂O | 12 | 24 156 | 6.6e-8 | 13 | 4 056 |
| NH₃ | 14 | 50 570 | 3.2e-8 | 15 | 6 300 |
| 20 orbitals — a fragment | 38 | 5.6M | — | 19 | **27 436** |
| 50 orbitals — a drug molecule | 98 | 608M | — | 23 | **103 684** |

**A drug-sized molecule needs ~10⁵ physical qubits, not 4.5 × 10⁸ better
gates.** Those are the same requirement expressed two ways, and the second is an
engineering target while the first is not.

**The reason is that the code distance grows only logarithmically** in the
required error rate. Going from H₄'s requirement (1.1e-6) to the drug molecule's
(2.6e-12) is a factor of **4 × 10⁵** in logical error, and it costs distance 11 →
23 — **4.4× the qubits per logical qubit**. Measured across the model directly:

| target logical error | distance | qubits per logical qubit |
|---|---|---|
| 1e-4 | 7 | 98 |
| 1e-6 | 11 | 242 |
| 1e-8 | 15 | 450 |
| 1e-12 | 25 | 1 250 |

Eight orders of magnitude in the target cost 3.6× the distance and 13× the
qubits. That is the whole reversal: in the bare-metal regime those eight orders
of magnitude were simply unavailable at any price.

The same insensitivity shows in the physical error rate, which is worth stating
because Results 65 and 66 made it the headline:

| H₄ at physical error | distance | physical qubits |
|---|---|---|
| 0.00127 (best available) | 11 | 1 452 |
| 0.00050 | 7 | 588 |
| 0.00010 | 5 | 300 |

An 13× better gate buys 4.8× fewer qubits. Better hardware helps and is not the
binding constraint it appeared to be when the arithmetic was bare-metal.

**So the honest revision to this project's conclusion.** Everything from Result
55 onward measured the NISQ regime — no error correction, bare physical gates —
and in that regime the verdict stands exactly as measured: the gap is 800× to
4.5 × 10⁸ in gate fidelity against 6× per hardware generation, and no algorithmic
work in this repository closes it. But **"NISQ chemistry is hopeless" and "quantum
chemistry is hopeless" are different claims**, and only the first was measured
here. This project spent sixty-eight results establishing the first and reading
it as the second.

**What bounds this estimate, and the bound is large.** It counts only the
surface-code data qubits. Real resource estimates are dominated by **magic-state
distillation** for the non-Clifford gates, which the model above does not include
at all and which routinely multiplies the qubit count by an order of magnitude or
more. It also ignores the *time* cost — every logical gate is many syndrome
rounds — and it uses UCCSD gate counts, where an error-corrected algorithm would
use qubitization or phase estimation with a different, generally larger, count.
**Treat 10⁵ as a lower bound that establishes the shape, not the number.**

The shape is what matters and it is the opposite of the NISQ shape: polynomial in
the thing being bought, logarithmic in the thing that is scarce.

### Result 70 — magic-state distillation costed: the lower bound was tight to 1.25×, and the real problem is time, not qubits

Result 69 gave ~10⁵ physical qubits for a drug-sized molecule and flagged it as a
lower bound, because it counted only surface-code data qubits and omitted
**magic-state distillation** — which "routinely multiplies the qubit count by an
order of magnitude or more". NEXT_STEPS named adding it as the single most useful
remaining item. It is now added, and the caveat was too conservative about itself.

**The measurable input is the non-Clifford rotation count**, and it is far smaller
than the gate count. UCCSD carries one rotation per excitation wrapped in Clifford
basis changes, so most of the circuit needs no magic states at all. Measured by
transpiling to a Clifford+rotation basis with generic bound parameters:

| molecule | 2-qubit gates | rotations | **non-Clifford rotations** |
|---|---|---|---|
| H₂ | 4 | 13 | 4 |
| H₄ | 1 072 | 812 | **152** |
| LiH | 6 700 | 3 618 | 640 |
| H₂O | 12 178 | 5 384 | 1 000 |
| NH₃ | 32 318 | 13 134 | **2 340** |

**Rotations scale as N^3.70**, well below the N^5.12 of two-qubit gates.

Adding Ross-Selinger synthesis (`3 log₂(1/ε)` T gates per rotation) and 15-to-1
distillation (`p → 35p³`, 15 states in, ~12 logical qubits of factory):

| molecule | data qubits | T count | rounds | **total** | distillation factor |
|---|---|---|---|---|---|
| H₂ | 100 | 148 | 1 | 700 | 7.0× |
| H₄ | 1 452 | 7 997 | 1 | **4 356** | 3.0× |
| LiH | 3 380 | 37 651 | 2 | 11 492 | 3.4× |
| NH₃ | 6 300 | 150 790 | 2 | 17 100 | 2.7× |
| 20 orbitals | 27 436 | 4 367 745 | 2 | **44 764** | 1.6× |
| 50 orbitals — a drug | 103 684 | 154 623 421 | 2 | **129 076** | **1.25×** |

**One or two distillation rounds suffice, and the overhead *shrinks* with molecule
size.** Two reasons, both worth stating because they are why the pessimistic
caveat was wrong. The physical error rate (1.27e-3) is already far enough below
threshold that a single 15-to-1 round takes it to 7e-8; and the factory is a
*fixed* footprint — 12 logical qubits — while the data register grows, so it goes
from 7× of the total on H₂ to 25% on a drug molecule.

So Result 69's ~10⁵ becomes **~1.3 × 10⁵** with distillation included. The bound
was tight to 1.25× at the size that matters, not loose by an order of magnitude.

**But the number that should worry a reader is not in the qubit column.** It is
**154 623 421 T gates**. Distillation factories produce magic states at a finite
rate — one state per several code cycles — and every T gate consumes one. A single
factory feeding 1.5 × 10⁸ T gates sequentially, at microsecond-scale code cycles,
is **months of wall-clock**. The fix is parallel factories, which trades the time
back into qubits at roughly linear cost, and that trade is where real resource
estimates spend most of their budget.

> ⚠️ **RETRACTED by Result 71 — "months" is wrong by about two orders of
> magnitude.** The arithmetic was never done; the word was chosen because it
> sounded like the right size for 10⁸ of anything. One factory is **9.9 hours**
> and the parallel floor is **59 minutes**. This was the only quantity in the
> repository asserted rather than computed, and it is the one that turned out
> wrong — which is the argument for the rule, not against it. See Result 71.

**So the honest final shape of the error-corrected estimate:**

* **Qubits: ~1.3 × 10⁵** for a drug-sized molecule. An engineering target.
* **Time: months on one factory**, reducible by parallelising at a qubit cost this
  model does not attempt.
* Still UCCSD, where an error-corrected algorithm would use qubitization or phase
  estimation with different — generally better — T counts.

The qubit figure is the one this project can stand behind; the time figure is the
one it has just learned to ask about. **That is the honest end of this line: not
"quantum chemistry is impossible" but "here is the machine it needs, and here is
which of its two dimensions is still unmeasured".**

---

### Result 71 — the time dimension, and a retraction of this project's own closing claim

Result 70 ended on a sentence that was never computed: that 1.5 × 10⁸ T gates on
one distillation factory is **"months of wall-clock"**. It was written as a
plausible caveat. Every other number in this repository is a measurement or an
explicitly-labelled estimate built from measurements; that one was neither, and
it is the one that turned out to be wrong.

**It is hours, not months** — wrong by roughly two orders of magnitude, in the
direction that makes the conclusion *less* pessimistic.

The model (an estimate, in exactly exp016's sense — measured T counts and code
distances, standard surface-code timing): 1 µs code cycle, a 15-to-1 factory
emitting one state per ~10 d cycles, one T gate teleported into the data block
per ~d cycles.

| case | T gates | distance | one factory | parallel floor |
|---|---|---|---|---|
| H₄ | 7 997 | 11 | 0.9 s | 0.1 s |
| NH₃ | 150 790 | 15 | 22.6 s | 2.3 s |
| **drug/50 orbitals** | **154 623 421** | 23 | **9.9 h** | **59.3 min** |

**Two limits, and which one binds is the finding.** Magic-state *production*
scales down with parallel factories; magic-state *consumption* does not, because
the T gates sit on a sequential algorithm's critical path and are consumed one at
a time however many are waiting. So the floor is real:

| factories | wall-clock | physical qubits | binding |
|---|---|---|---|
| 1 | 9.9 h | 129 076 | factory |
| 5 | 2.0 h | 230 644 | factory |
| **10** | **59.3 min** | 357 604 | **data block** |
| 50 | 59.3 min | 1 373 284 | data block |

Past saturation, factories cost qubits and buy nothing. The qubit/time trade
Result 70 said "real resource estimates spend most of their budget on" turns out
to be **bounded and cheap**: 2.8× the qubits buys 10× the time, and then stops.

**A model artefact that looks like a result, flagged deliberately.** The
saturating factory count is 10 on *every* row. That is not a fact about
chemistry — it is `ceil(period / consumption)` = `ceil(10d / 1d)`, a ratio of two
of my own constants, with the T count and code distance cancelling exactly. It
varies with nothing because it cannot. `tests/test_magic_state_time.py` pins this
explicitly so the column is never quoted as a finding.

**Sensitivity.** Across the plausible range of both constants the answer stays
inside hours: factory period 6 d → 5.9 h, 20 d → 19.8 h; cycle time 1e-7 →
59 min, 1e-6 → 9.9 h. The one assumption that would change the verdict is a
trapped-ion cycle time of 1e-5 s, which gives 4.1 days.

**A boundary bug the test found.** The two limits meet at an exact equality, and
both sides are the same product computed in a different order — so on the
boundary a strict `>` was decided by the last bit of the mantissa.
`saturating_factories` returned 11 instead of 10 for some (T count, distance)
pairs, and the `binding` label could flip arbitrarily. Replaced with the closed
form plus a relative tolerance. This is the eleventh bug in this project that
produced an entirely plausible number.

**What this does not settle, and it is now the only open quantity.** Everything
above is **one circuit execution**. What multiplies it is the algorithm's
repetition count, and that dominates everything else:

| repetitions | wall-clock at the floor |
|---|---|
| 1 | 59.3 min |
| 10³ | 41.2 days |
| 10⁶ | 112.7 years |

A variational loop needs one execution per energy evaluation, and this project
measured H₄ needing ~10⁸ shots without reaching chemical accuracy. So the
repetition count, not the distillation rate, is where the error-corrected
estimate actually lives. Result 70 pointed at the wrong dimension; the honest
statement is that **qubits are an engineering target, single-shot time is an
hour, and the number nobody here has bounded is how many times you must run it.**

`experiments/exp017_magic_state_time.py`, `tests/test_magic_state_time.py`,
`results/exp017_magic_state_time.json`.

---

### Result 72 — the literature check, and every Tier-1 "speedup" is a published method

The README's optimisation section was written to answer a reader's question:
*if you genuinely made VQE or QAOA faster than what is otherwise available, say
so prominently.* The honest form of that question is the one they asked next —
**is there already a quantum algorithm that is just as efficient?** — and it had
never been asked here. It is asked now, and the answer costs this repository its
strongest-sounding claims.

| claim as it stood | what the literature says |
|---|---|
| Givens compilation, 2.43× fewer 2q gates | **standard practice.** Quantum-number-preserving ansatz constructions use exactly this, and PennyLane ships a tutorial on it. Published depth reductions against naive UCCSD reach ~13× (6 600 → 507 at 12 qubits) — **five times what is reproduced here** |
| exponential ZNE, 3.2× over the line | **Endo et al.'s extrapolation.** That a global depolarising channel decays exponentially, so `E(s)=a+b·rˢ` is the right form and Richardson is not, is textbook. The README called this "the result I would defend hardest as a *finding*". It is a reproduction |
| tensored readout calibration, 1.7× at equal budget | **Nation et al.'s construction** — the N × 2×2 factorisation of the assignment matrix, from the same paper that introduced M3, which supersedes it past ~14 qubits and is not implemented here |
| general-commuting grouping, 15–20× | long-standing standard practice |

**So the correct statement is: this repository contains no new quantum
algorithm.** The batched+lazy ADAPT schedule is the only item not found in print,
and "not found" is not "not there" — it was not searched exhaustively and is
recorded as unverified rather than novel.

**What survives as a contribution is empirical.** Three things, all of which
needed measuring rather than reading:

1. **A published ranking inverts under device noise.** General-commuting grouping
   beats QWC by 1.7× on an ideal simulator and *loses* by 1.37× on a Heron-class
   model, because its Clifford basis changes cost 125 two-qubit gates against
   QWC's zero (Result 55). Variance-based papers report the ideal ranking.
2. **The per-gate cost is the device's own two-qubit error rate**, ratio 0.64–1.09
   across seven calibration snapshots (Result 65) — which converts every
   algorithmic question here into one hardware number.
3. **Budget-matched negative results with denominators**, including four classical
   baselines strong enough to close their own problem classes.

**Why this is worth a result number rather than a quiet edit.** The overclaim was
not a lie, it was a *framing*: each multiplier was real and measured, the baseline
was named, and the tier heading said "measured against a standard method". A
reader would still have concluded these were contributions. The rule this gives:
**a measured number against a named baseline is not yet a contribution — the
missing question is whether someone published the same thing first, and it costs
one search per claim to find out.** Eleven results in this project were caught by
tests; this one was caught by a reader asking the obvious question, which is a
cheaper instrument than any test here and was never applied.

README updated: the Tier-1 table now carries citations instead of implied
novelty, and the top of the file says outright that no result here changes a
complexity exponent.

Sources consulted: PennyLane's Givens-rotation tutorial and the
quantum-number-preserving ansatz literature (New J. Phys. 23 113010); Endo,
Benjamin & Li on exponential extrapolation against Li & Benjamin's Richardson
form; Nation, Kang, Sundaresan & Gambetta, *Scalable Mitigation of Measurement
Errors on Quantum Computers* (PRX Quantum 2, 040326).

---

### Result 73 — the fifth time the expensive thing was the bookkeeping, and this time it blocked a measurement

Experiment 018 set out to measure the one quantity in this project that could
move a complexity *exponent* rather than a constant. It ran for **132 CPU-minutes
without finishing a single H6 point** and was killed. That is not a hardware
limit — H6 is 10 qubits, 1 024 amplitudes.

Two causes, both the same shape as Results 28, 52, 56 and 67:

1. **`build()` synthesised a `PauliEvolutionGate` per parameter per energy
   evaluation.** With ~45 parameters and COBYLA at 2 000 evaluations that is
   ~90 000 gate synthesises and `Statevector.evolve` round-trips per growth step,
   for an operation that is closed-form.
2. **`operator_gradients` rebuilt every commutator `H@A − A@H` and re-`simplify`d
   it on every growth step** — ~1 300 symbolic Pauli-algebra products per step on
   H6, recomputing an answer that does not depend on the state and never changes.

**The fix for (1) is exact, not an approximation.** The Pauli strings inside one
fermionic excitation generator commute — the same fact that lets UCC Trotterise a
single excitation without error — so the exponential factorises, and each factor
is closed-form because `P² = I`:

    exp(-i θ A) = Π_j [cos(θ c_j) I − i sin(θ c_j) P_j]

Verified against the gate path to **3e-17**, and `test_adapt.py` now asserts both
the identity and its precondition (that every generator's terms commute), because
the closed form silently degrades to a first-order approximation if that ever
stops holding — it would produce plausible energies, not an error.

The fix for (2) is to build the commutators once as sparse matrices, which also
replaces `expectation_value(SparsePauliOp)` with one matvec.

| | before | after | |
|---|---|---|---|
| H4, ADAPT to chemical accuracy | 16.4 s | **0.39 s** | **42×** |
| H6, ADAPT to chemical accuracy | > 132 min, killed | **7.2 s** | **> 1 100×** |

Same answers: H4 still reaches chemical accuracy with 10 parameters at 3.29e-4,
pinned as a regression test. **A speedup that changes an answer is a bug**, so
each new path is tested against the slow path it replaced rather than against
itself.

**What makes this worth a result rather than a commit note.** The same mistake
has now appeared five times in this repository, and this is the first time it
did more than waste time: it made a measurement look *impossible*. The prior
conclusion would have been "the scaling question cannot be answered with this
harness", and that conclusion would have been wrong — the harness was fine, the
gate dispatch was not. The lesson is now sharper than "profile first": **when a
computation on 1 024 amplitudes takes two hours, the answer is never the
amplitudes.**

`qres/adapt.py`, `tests/test_adapt.py` (5 new equivalence tests).

---

### Result 74 — the adaptive ansatz does not move the exponent, and the last promising direction closes

For several sessions the README and NEXT_STEPS have carried the same sentence:
`n`, the parameter count, is *the one lever in this project that changes an
exponent rather than a constant*, and an adaptive ansatz reaching a given
accuracy with `n ~ N²` would put VQE at `N^7.6` against CCSD(T)'s `N⁷` — "the
only direction the measurements support". It was never measured. The evidence
was three anecdotes across three different molecules: 1 parameter against 3 on
H₂, 9 against 26 on H₄, 5 against 92 on LiH — which looks like an advantage that
grows.

Measured on a **homologous series** instead — H₂/H₄/H₆/H₈ at fixed bond length,
where only N varies — with both ansätze held to the same criterion (energy within
chemical accuracy of FCI):

| N | UCCSD `n` | ADAPT `n` | ratio | ADAPT error | seconds |
|---|---|---|---|---|---|
| 2 | 3 | 1 | 3.00 | 1.62e-09 | 0.1 |
| 4 | 26 | 10 | 2.60 | 3.29e-04 | 0.4 |
| 6 | 117 | 45 | 2.60 | 1.42e-03 | 4.2 |
| 8 | 360 | 145 | **2.48** | 1.46e-03 | 383 |

**Exponents: ADAPT 3.569 ± 0.111, UCCSD 3.439 ± 0.133.**

The difference is 0.13 against a combined standard error of 0.17 — **0.75 standard
errors, indistinguishable** — and its sign is the wrong way round: ADAPT's
exponent is *higher*. The ratio does not grow with N, it **declines** monotonically
from 3.00 to 2.48.

Carried into `shots ~ (Σ|c|)² · n / ε²` with the measured `(Σ|c|)² ~ N^5.7`:

| | shots exponent |
|---|---|
| UCCSD | `N^9.1` |
| ADAPT | `N^9.3` |
| CCSD(T), classically, in operations | `N^7` |

**So ADAPT is a constant factor of ~2.5, and a shrinking one.** The "only
direction the measurements support" does not support it. This closes the last
open line in the project that could have changed a complexity class.

**The anecdote was wrong in the way anecdotes usually are.** LiH's 5-against-92
was a comparison across molecules rather than along a series, and the 18× it
implied does not survive holding the accuracy criterion fixed and varying one
thing. Result 53 recorded exactly this failure for `Σ|c|`; it recurred here
because three convenient numbers were sitting in the log looking like a trend.

**Two honest caveats, neither of which rescues the result.**

1. **The control says the fit is pre-asymptotic.** UCCSD's parameter count is
   textbook `N⁴`; measured here it is 3.44. At N = 2–8 the asymptotic form has
   not set in. But this biases *both* ansätze the same way, so the comparison —
   which is what the conclusion rests on — survives even though neither absolute
   exponent should be quoted.
2. **Four points.** The standard errors above are computed on one degree of
   freedom each and are reported precisely so the slope is not read alone. What
   the data supports is "no distinguishable difference", not "identical".

**What would reopen it:** an ansatz family whose parameter count is *provably*
sub-quartic, tested the same way. Nothing in this repository is a candidate.

`experiments/exp018_adapt_parameter_scaling.py`,
`results/exp018_adapt_parameter_scaling.json`.

---

### Result 75 — the repetition count was a VQE artefact, and the real lever is the block encoding

Result 71 computed the wall-clock of *one* error-corrected circuit execution — 59
minutes at the parallel floor for a drug-sized molecule — and closed on the
quantity it could not bound: **how many executions are needed.** At 10³ that is
41 days and at 10⁶ it is 113 years, and this project had measured H₄ consuming
~10⁸ shots without reaching chemical accuracy. So the open question was whether
repetitions destroy the qubit estimate.

**They do, for VQE — and VQE is the wrong algorithm to error-correct.**

The two families put precision in different places:

* **VQE** is shot-noise-limited. This repository *measured* `shots ~ (Σ|c|)²·n/ε²`
  (Result 42), so precision costs **repetitions**, quadratically.
* **Qubitization + phase estimation** is Heisenberg-limited: ~`πλ/(2ε)` walk
  applications and **O(1) repetitions**. Precision costs **depth**.

Error correction is exactly the technology that makes depth affordable and does
nothing whatsoever about shot count.

With this repository's own measured λ = Σ|c| and Pauli term counts:

| molecule | λ | QPE reps | QPE T gates | VQE reps | VQE T gates | ratio |
|---|---|---|---|---|---|---|
| H₄ | 8.47 | 3 | 3.3e7 | 7.3e8 | 5.8e12 | **1.8e5** |
| LiH | 12.34 | 3 | 1.8e8 | 5.5e9 | 2.1e14 | 1.1e6 |
| H₂O | 72.00 | 3 | 1.8e9 | 2.0e11 | 1.2e16 | 6.7e6 |
| NH₃ | 66.09 | 3 | 4.6e9 | 3.4e11 | 5.2e16 | 1.1e7 |

At Result 71's floor that is **12.6 minutes against 4.25 years** for H₄, and 29
hours against 37 500 years for NH₃.

**And it is a scaling difference, not a constant.** The ratio grows as λ/ε:
tightening the target tenfold costs VQE 100× and QPE 10×. Measured on H₄: ratio
1.8e5 → 1.8e6 → 1.8e7 across three decades of ε.

### The part that matters more, and it is not flattering

The drug-sized case with the naive LCU block encoding used here comes out at
**1.1 × 10¹⁵ T gates, 804 years.** That number is not physics — it is my choice
of encoding, and checking it against the literature (the Result 72 discipline,
this time applied *before* publishing rather than after) places it precisely:

| construction | T gates, FeMoco-scale | reported runtime |
|---|---|---|
| Reiher et al. 2017, Trotter | ~1e14 | years |
| Berry/Gidney 2019, sparse qubitization | ~1e10 | — |
| Lee et al. 2021, tensor hypercontraction | 2.1e10 (5.3e9 Toffoli) | **~4 days** |
| **this experiment, naive LCU** | **1.1e15** | **804 years** |

**So this model reproduces roughly where the field stood in 2017, and is ~5×10⁴
behind the current state of the art.** The gap is neither hardware nor
measurement — it is the Hamiltonian representation inside the block encoding.

That single line of algorithmic work — Trotter → sparse qubitization → tensor
hypercontraction → symmetry-compressed double factorisation — is worth about
**10⁵**, which is *more than every constant factor in this repository combined*,
by two orders of magnitude. None of it was invented here, and this project spent
seventy-four results on the wrong end of the problem: it optimised the
measurement of a Hamiltonian rather than its representation.

**The honest closing of Result 71's question:** repetitions do not destroy the
qubit estimate, because the right algorithm needs three of them. What is left is
depth, and depth is dominated by a factorisation choice this repository never
touched.

`experiments/exp019_repetitions.py`, `tests/test_repetitions.py`,
`results/exp019_repetitions.json`.

---

### Result 76 — the block encoding pays, the crossover was measured, and Result 38's verdict inverts

Result 75 named the block encoding as the one place a large factor was still
available. This is the first candidate measured: **double factorisation**, on
real molecular integrals rather than a model.

The starting point is a verdict this repository already holds. `factorization.py`
was written to shrink the *measurement* 1-norm, and Result 38 ranked it **fourth
of five**. Measuring the 1-norm directly says why:

**the double-factorised 1-norm is LARGER than the Pauli one, by 3.6–10×.**

A measurement scheme is charged the 1-norm alone, so that is simply a loss — and
Result 38 was right. But a *block encoding* is charged `λ × (cost per walk)`, and
double factorisation trades a bigger λ for much cheaper walks: it walks over
~N factors applied as O(N²) Givens rotations, where the LCU walks over
`L ~ N^4.5` Pauli terms.

| molecule | N | L | λ_Pauli | λ_DF | T/walk LCU | T/walk DF | **gain** |
|---|---|---|---|---|---|---|---|
| H₂ | 2 | 5 | 1.0 | 10.4 | 40 | 423 | 0.01 |
| H₄ | 4 | 165 | 8.5 | 41.1 | 1 320 | 1 675 | 0.16 |
| H₆ | 6 | 919 | 21.2 | 88.7 | 7 352 | 3 756 | 0.47 |
| NH₃ | 8 | 2 949 | 66.1 | 261.1 | 23 592 | 6 666 | 0.90 |
| H₈ | 8 | 2 913 | 40.0 | 151.7 | 23 304 | 6 626 | 0.93 |
| **H₁₀** | **10** | **7 151** | **65.6** | **233.4** | **57 208** | **10 294** | **1.56** |

**The crossover is at N = 9, and it was measured rather than predicted.** The
model put it there while the largest molecule available was N = 8 (gain 0.93,
just short). Rather than quote the extrapolation, H₁₀ was added — 10 orbitals,
18 qubits, 7 151 terms, four minutes to build — and it wins at 1.56. The
prediction was tested.

**The mechanism, which is why a crossover exists at all.** Fitted on the H-chain
series, one direction, all four quantities from the same data:

| quantity | scaling |
|---|---|
| Pauli 1-norm | `N^2.59` |
| Pauli terms | `N^4.51` |
| **DF 1-norm** | **`N^1.93`** |
| DF factors | `N^1.65` |

The DF 1-norm grows *more slowly* than the Pauli one, so the penalty DF pays is
**transient**. Without that the curves would never cross and this would be a
constant-factor loss at every size.

Extrapolated to 50 orbitals: **1.30e15 → 3.93e12 T gates, a 332× reduction.**
Still ~200× behind Lee et al.'s tensor hypercontraction (2.1e10), which is the
honest remaining gap and is published work neither arm here implements.

### Four errors of my own, all in the same direction

Worth recording because they were all found by the tests and the data rather
than by reading, and every one flattered the thesis I was arguing:

1. **The prose contradicted the table.** I wrote "DF is better, and by more"
   while every measured molecule showed it losing.
2. **The crossover was an artefact of the scan's starting point.** The experiment
   searched upward from N = 9 and reported N = 9. A test scanning from N = 2
   found it at 8 and failed.
3. **I mixed two scaling directions.** The Pauli side used Result 53's `N^2.86`,
   which is the *basis-limit* direction; this series varies atom count, where
   Result 53 measured `N^-0.39`. Result 53 exists precisely to record that
   confound, and I reproduced it inside a file that cites it. It predicted
   λ = 61.5 at N = 8 against a measured 40.0 — 1.5× high, in DF's favour.
4. **The summary text was hardcoded and went stale.** After H₁₀ was added and
   won, the output still printed "loses on all seven molecules". It is now
   computed from the rows.

The pattern in all four: narration that does not recompute when the data
changes. Three were caught by tests written for something else.

`experiments/exp020_block_encoding.py`, `tests/test_block_encoding.py`,
`results/exp020_block_encoding.json`, H₁₀ added to `qres/problems/chemistry.py`.

---

### Result 77 — tensor hypercontraction: the 1-norm delivers, the rank does not, and the difference is *selecting* versus *optimising*

Result 76 left a measured ~200× gap to Lee et al.'s tensor hypercontraction and
named THC the open item. The question that decides it is not the cost formula
but the **rank**: THC's whole argument is that

    g_pqrs ≈ Σ_{μν} χ_p^μ χ_q^μ Z_{μν} χ_r^ν χ_s^ν

needs only `M ~ O(N)` auxiliary vectors where the Pauli form needs `O(N⁴)`.

**Measured against the energy, not a tensor norm.** A residual in the Coulomb
tensor is not a physical error, so each fit was used to rebuild the Hamiltonian
and its exact ground-state energy compared against the full-information rebuild.
That path is exact to 3.6e-12, so the measured error is the approximation's.

| N | M | M/N | λ_THC | λ_Pauli | λ_THC/λ_Pauli | λ_DF (R76) |
|---|---|---|---|---|---|---|
| 2 | 4 | 2 | 1.38 | 0.99 | 1.39 | 10.4 |
| 4 | 24 | 6 | 5.41 | 8.47 | 0.64 | 41.2 |
| 6 | 48 | 8 | 13.86 | 21.19 | 0.65 | 88.7 |
| 8 | 96 | 12 | 22.29 | 40.01 | **0.56** | 151.7 |

**The positive half: the 1-norm is real.** THC's λ falls from 1.39× the Pauli
norm to **0.56×**, and against double factorisation — the winner of Result 76 —
it is **6.8× smaller at N = 8** (22.3 against 151.7). Since a block encoding's
walk count is proportional to λ, that is exactly the mechanism the literature
attributes THC's advantage to, reproduced here on real integrals.

**The negative half, and it is mine rather than THC's: `M ~ N^2.26 ± 0.13`.**
The ±2 standard error interval is [2.01, 2.52] and excludes 1. So this
construction does *not* deliver the linear rank that makes THC's per-walk cost
collapse, and without that the 200× gap does not close.

**The reason is structural.** This experiment *selects* χ from the double
factorisation's eigenbasis and solves for Z. Published THC *optimises* χ and Z
jointly by nonlinear least squares. A selection can never beat its pool, and the
DF eigenbasis is not the pool that admits an O(N) solution — which is precisely
why the literature does the harder fit. The measurement here bounds what the
cheap route gives: a genuine 1-norm improvement, no rank improvement.

### Three numerical failures, each caught by a different signal

None was caught by reading the code.

1. **Lost symmetry truncated the sweep.** The reconstruction lost chemists'
   8-fold symmetry at the 1e-16 level, qiskit-nature rejected the tensor outright,
   and the sweep **crashed at M/N ≥ 3 on every molecule but H₂** — before the
   ranks where THC begins to work. The conclusion drawn from that run would have
   been far more negative than the data supports. Caught by the crash.
2. **A pseudo-inverse through a 1e18-conditioned design.** Couplings around 1e26
   reproduced the tensor by cancellation, and λ — the quantity the entire cost
   argument rests on — became meaningless. It would have reported **λ = 116 109
   for H₄** as a result. Caught by non-monotonicity: the energy error ran
   3e-3 → 5e10 → 1.6e-12 as the rank grew, and more information cannot make a fit
   worse. That is standing rule 10 doing its job.
3. **Ridge regularisation was necessary but not sufficient.** H₈ at M = 64 passed
   the regulariser-stability check with λ = 1548 while M = 80 gave 50 — stable
   under perturbation, nowhere near converged. A second criterion was needed:
   a rank counts only if its λ is within 2× of every larger rank's.

The pattern across all three: **an ill-conditioned fit produces plausible
individual numbers.** Every one of these would have passed a plausibility read.

`experiments/exp021_tensor_hypercontraction.py`,
`tests/test_hypercontraction.py`, `results/exp021_tensor_hypercontraction.json`.

---

### Result 78 — optimising χ recovers THC's linear rank, and the fit itself is barely reproducible

Result 77 fitted the THC form by **selecting** χ from the double-factorisation
eigenbasis, got `M ~ N^2.26 ± 0.13` against THC's claimed `O(N)`, and named the
reason: a selection cannot beat its pool, where published THC **optimises** χ and
Z jointly. This tests that diagnosis directly — same molecules, same energy
criterion, same guards, only the fit changes.

| N | selected M (R77) | **optimised M** | λ | λ/λ_Pauli |
|---|---|---|---|---|
| 2 | 4 (M/N=2) | 4 (M/N=2) | 1.35 | 1.37 |
| 4 | 24 (M/N=6) | **8 (M/N=2)** | 7.29 | 0.86 |
| 6 | 48 (M/N=8) | **18 (M/N=3)** | 9.06 | **0.43** |

> **Corrected by Result 94.** These thresholds came from penalised, mostly
> unconverged fits on a coarse rank grid. Unpenalised, gauge-fixed fits on a
> one-step grid give **3, 7, 10** for H₂, H₄, H₆ (then 16 for H₈ and 20 for H₁₀).
> They track the `2N − 1` significant eigenvalues of the ERI pair matrix, which
> are the on-site and nearest-neighbour pair densities of the chain. "Linear"
> survives, as `≈ 2N − 1`, but `N^1.33` does not. And the mechanism is the
> chains' locality, not THC.

**`M ~ N^1.33 ± 0.26`, and the ±2σ interval [0.80, 1.86] contains 1.** So the
optimised fit is consistent with the linear rank THC claims. It is also
*distinguishable* from the selected fit, whose interval is [2.00, 2.52] — the two
do not overlap. **Result 77's diagnosis was right: the limitation was the
selection, not the THC form.**

λ improves alongside: 1.37 → 0.86 → 0.43 times the Pauli 1-norm, so the advantage
grows with size rather than being a constant.

### The caveat is the more useful half, and it is large

**The fit is barely reproducible, and the threshold is effectively a random
variable of the procedure.** H₄ at M=8, three runs of the identical
configuration:

| run | energy error | inside chemical accuracy? |
|---|---|---|
| A | 8.09e-5 | yes |
| B | 9.50e-3 | **no** |
| C | 6.86e-5 | yes |

Two runs put H₄'s threshold at M/N = 2, one at 3 or higher. H₆ at M=18 gave
1.7e-5 (converged) on one run and 3.4e-6 (not converged) on the next. And λ moves
non-monotonically across ranks — 8.2, 13.4, 9.1, 30.0, 17.7 on H₆ — which matters
because **λ is exactly the quantity the algorithm cost depends on**.

The mechanism is visible in the restart spread, which is now recorded: at H₄
M=12 the residual differs by **1.6 × 10⁹** between the best and worst of six
starts. The landscape has many near-degenerate optima with very different λ, and
floating-point noise selects among them.

So `N^1.33 ± 0.26` should be read as *"consistent with linear, and not
distinguishable from a range of nearby exponents"*, not as a measurement of 1.33.
Three points and a noisy threshold do not support more.

### Six errors, each caught by a different signal, none by reading the code

1. **The analytic gradient was wrong on both blocks** — a spurious factor of two
   plus an unwarranted symmetrisation on the coupling, a mis-folded factor on χ.
   L-BFGS would have minimised something other than the documented objective.
   Caught by checking against finite differences *before* use.
2. **The first gradient test could not have caught that.** Its target was
   symmetrised the wrong way, so both gradients looked wrong and neither said
   which. A test that cannot distinguish right from wrong is worse than none.
3. **Every H₆ rank exhausted the iteration budget** with the tolerances first
   chosen, so nothing was converged. Caught by two runs disagreeing.
4. **The stability refit used tighter tolerances than the fit it checked** —
   comparing a loosely converged fit against a tightly converged one.
5. **A single start is not a measurement.** Three guards were in place and H₄ at
   M=12 still gave 3.4e-8 and 9.3e-3 on consecutive runs, both converged.
6. **The restart spread was printed but not persisted**, so no test could check
   the one piece of evidence justifying multi-start. Caught by the test failing.

Three of the six were narration or data failing to track a change: the docstring
and header still claiming "two guards" after a third was added, and the spread
living only in stdout. That pattern is now this project's most common failure
mode by a wide margin.

**H₈ was dropped deliberately.** Its M/N=3 rank alone runs ~40 minutes at six
restarts, and a fourth point for an exponent already established as
reproducibility-limited would not improve the claim.

`experiments/exp022_optimised_thc.py`, `tests/test_optimised_thc.py`,
`results/exp022_optimised_thc.json`.

---

### Result 79 — penalising the 1-norm makes the fit reproducible, and exposes a convergence failure it does not fix

Result 78 measured THC's linear rank and then undercut its own headline: the fit
does not reproduce. λ varied 6× across independent fits of the identical
configuration, the residual by 10⁵, and the restart spread reached 1.6 × 10⁹.

That is not a cosmetic problem. **λ is not a diagnostic, it is the cost** — a
block encoding's walk count is proportional to it (Result 75), so an
unreproducible λ is an unreproducible runtime estimate.

Result 78's diagnosis was specific: nothing in the objective preferred the
low-λ optimum among the many near-degenerate ones. Published THC penalises the
1-norm; this project minimised the residual alone. Adding a smooth `|Z|` penalty,
eight independent fits per setting:

**H₄ at M = 12** — the configuration where Result 78 saw 3.4e-8 and 9.3e-3 on two
runs:

| penalty | error spread | λ spread | inside chem. accuracy | converged |
|---|---|---|---|---|
| 0 | 1.0e5 | 6.0× | 7/8 | 8/8 |
| 1e-6 | 1.9e1 | 1.5× | 8/8 | 7/8 |
| **1e-4** | **1.0** | **1.0** | **8/8** | **8/8** |
| 1e-2 | 1.0 | 1.0 | **0/8** | 0/8 |

At 1e-4 all eight fits are **identical** — spread exactly 1.0 in both columns —
and it costs nothing: 8/8 inside chemical accuracy against 7/8, median λ falling
5.59 → 4.37. At 1e-2 nothing converges, so there is a working range and **both**
its edges are measured rather than only the flattering one.

**H₆ at M = 18** — and this is where it gets interesting:

| penalty | error spread | λ spread | inside chem. accuracy | converged |
|---|---|---|---|---|
| 0 | 3.3e1 | 5.0× | 8/8 | **1/8** |
| 1e-4 | 2.9 | **1.0** | 8/8 | **1/8** |
| 1e-2 | 1.0 | 1.0 | 0/8 | 0/8 |

The λ spread collapses to 1.0 exactly as on H₄, and median λ improves more
(14.82 → 8.20, 1.8× against H₄'s 1.28×). **But only one fit in eight converges,
penalty or no penalty.**

### The caveat that makes H₆ weaker evidence than it looks

Seven of eight H₆ fits stop at the iteration cap. Their λ spread of 1.0 may mean
they all found the same optimum — or merely that they all stopped at the same
place. **Those are not the same claim, and this experiment cannot distinguish
them.** H₄'s result stands on its own (8/8 converged); H₆'s replicates the
*number* without replicating the *evidence*.

So the honest statement is: **the penalty demonstrably fixes reproducibility
where the optimiser converges, and H₆ shows the optimiser often does not.** The
reproducibility problem Result 78 opened is solved; a convergence problem it was
hiding is now visible.

That ordering is worth noting. The unpenalised H₆ run also converges 1/8, so this
was true before the penalty and went unrecorded — Result 78 reported iteration
counts but never the *fraction* converging across repeats, which is the statistic
that would have shown it.

### Two errors of my own

1. **A test asserted something untrue.** It demanded relative accuracy 1e-6 from
   the smoothed absolute value, but the smoothing subtracts δ outright, so at
   |z| = 1e-3 that is a 0.1% shift. The achievable property is an *absolute*
   error bounded by δ. The test now asserts the bound that holds; loosening the
   number until it passed would have hidden the actual guarantee.
2. **Two configurations wrote to one results path.** The H₆ run would have
   overwritten H₄'s data while the tests reading that file still claimed to check
   H₄. Paths now carry molecule and rank.

And one process-level failure worth recording because it wasted two cycles: I
reported the H₆ run as started twice when it had not been, both times trusting a
process listing that was counting something else. Checking that the output file
exists and grows is the equivalent of measuring the thing you are claiming.

`experiments/exp023_penalised_thc.py`, `tests/test_penalised_thc.py`,
`results/exp023_penalised_thc_H4_M12.json`,
`results/exp023_penalised_thc_H6_M18.json`.

---

### Result 80 — the H₆ collapse was real, the cap was the problem, and I got the diagnosis wrong the way this repository has a rule about

Result 79 left one question: on H₆ only 1 fit in 8 converged, so its λ spread of
1.0 might mean all eight found the same optimum, or merely that all eight stopped
at the same iteration cap. Three measurements were queued, in ascending cost.
All three ran, and the cheap one settled the diagnosis while the expensive one
overturned my conclusion about it.

#### 1. Why L-BFGS stops — recorded, because it never had been

`scipy` carries the reason in `result.status` and `result.message`, and neither
Result 78 nor 79 stored it. It is unambiguous: **status 1, `STOP: TOTAL NO. OF
ITERATIONS REACHED LIMIT`**, with `nit` exactly at the cap. Not a line-search
failure, not an unreachable tolerance — the budget was too small.

**And it was not merely tight, it was below the median requirement.** H₆ has 432
free parameters against H₄'s 192, and the unpenalised fits need a median of
**46 337** iterations. 20 000 was a constant carried over from the smaller
molecule without re-deriving it, so every H₆ number in Results 78 and 79 was read
off fits stopped roughly a third of the way through.

#### 2. The collapse is real

Run to a budget that converges:

| parameterisation | α | converged | median iters | median λ | **λ spread** | median err |
|---|---|---|---|---|---|---|
| plain | 0 | 7/8 | 46 337 | 16.26 | 9.52 | 1.00e-4 |
| plain | 1e-4 | 7/8 | 36 913 | 8.20 | **1.00** | 7.28e-4 |
| gauge | 0 | **8/8** | 23 738 | 13.14 | 1.59 | **2.33e-5** |
| gauge | 1e-4 | **8/8** | **17 681** | 8.20 | **1.00** | 7.41e-4 |

**The penalty's λ collapse survives convergence**: spread stays exactly 1.00
against the unpenalised 9.52, and median λ halves. Result 79 replicated the
number without the evidence; the evidence is now here and its caveat can be
lifted rather than argued around.

(The experiment's own printed verdict takes the conservative branch, because it
keys on the plain/1e-4 arm at 7/8. The gauge arm settles it at 8/8.)

#### 3. The reparameterisation — where I was wrong, and how

The model has an exact gauge freedom: scaling a χ column by `s` and its Z entries
by `1/s²` leaves the tensor unchanged, so `M` directions of the landscape are
pure coordinate. Normalising the columns inside the objective removes them.

**Before building the experiment I probed it on one fit: 44 300 iterations
gauge-fixed against 45 445 plain, a 2.5% saving. I reported the hypothesis as
wrong.** Across eight starts it is worth:

* **1.95× in iterations** — 46 337 → 23 738 median
* **8/8 convergence instead of 7/8**, and the gauge arms are the only ones whose
  termination messages contain *no* cap hits at all
* **6× in λ spread with no penalty** — 9.52 → 1.59
* **4.3× in energy error** — 1.00e-4 → 2.33e-5, the best of any arm

The mechanism is in the column-norm ratio, which the experiment records: the
plain arm lets the norms drift to **2.07** (2.73 with the penalty), while my
single-start probe saw only **1.3**. The start I probed was the unperturbed
double-factorisation selection — the easiest one. **The flat direction costs
nothing from a good starting point; it costs on the perturbed starts, which are
seven of the eight fits.**

**This is the failure mode this repository has a standing rule about, and Result
78's own headline is "a single start is not a measurement of anything."** I wrote
that sentence, built the multi-start machinery underneath it, and then drew a
conclusion from a single start anyway because it was the cheap thing to check.
The rule was not missing; it was not applied to my own diagnostic. Cheap probes
are for deciding what to measure, never for deciding what is true.

#### What this changes

The two fixes address the same disease by different routes and **compose**:
gauge + penalty converges 8/8 in a median of **17 681** iterations — *below the
original 20 000 cap*. Result 79's budget would have been adequate all along had
the parameterisation been right.

The standing recommendation is now:

* **Gauge-fix always.** It costs nothing, has no hyperparameter, and improves
  convergence, reproducibility *and* accuracy simultaneously.
* **Add the penalty only when λ must be pinned**, and pay for it: it takes the
  spread from 1.59 to 1.00 and costs **30× in energy error** (2.33e-5 → 7.41e-4,
  both inside chemical accuracy). It also has a hard edge — 0/8 inside chemical
  accuracy at α = 1e-2 (Result 79).

  > ⚠️ **SUPERSEDED by Result 90.** The 30× was real but was never the price of a
  > low λ. Past the identifiability boundary, every unpenalised fit can be moved
  > along its exact minimisers to the penalised λ (8.2004 against 8.1995 on H₆ at
  > M=18, from all 8 starts) with its tensor unchanged to 3e-15. That gives the
  > penalty's λ and spread 1.000 at the unpenalised energy error, 47× better than
  > the penalised fits in the same run. Recommendation now: fit unpenalised, then
  > lower λ along the fibre.
* The penalty is nearly gauge-invariant for large |Z| (`h(z) ≈ |z|`), which is
  why it does not fix the flat direction and in fact drifts slightly further.

> ⚠️ **CORRECTED by Result 86.** "Nearly" is wrong, and the error is not
> cosmetic. The 1-norm is **exactly** gauge-invariant — proved symbolically —
> and so is the residual. Two things follow that this entry got backwards:
>
> 1. **No penalty on λ can ever remove the flat direction**, because the penalty
>    is *constant* along it by construction. Gauge fixing is not the better of
>    two options, it is the only one; regularisation cannot substitute for it at
>    any strength. This entry read the penalty's failure as an approximation
>    issue, which suggested a sharper penalty might work. It cannot.
> 2. **The λ spread across restarts was never a gauge artefact.** If λ cannot
>    move along the orbit, the gauge cannot have caused its spread. So gauge
>    fixing's 9.52 → 1.59 improvement is mediated by *conditioning* — the
>    optimiser reaches different basins — not by collapsing a degeneracy in the
>    reported quantity. Different mechanism, and a different thing generalises.
>
> The only genuinely approximate part is the **smoothed** penalty this code
> actually uses, `h(z) = √(z²+δ²) − δ`; its invariance violation is 3.8e-4
> relative at δ = 1e-6 (measured over 2 000 random gauges).

`experiments/exp024_convergence_budget.py`, `tests/test_convergence_budget.py`,
`results/exp024_convergence_H6_M18.json`.

---

### Result 81 — a trapped-ion machine changes the constant, not the verdict

Every noise result in this repository is measured on IBM calibration snapshots,
so every conclusion in it is a *superconducting* conclusion. Quantinuum's Helios
announcement is the occasion to ask whether a different platform changes any of
them, and the honest first step was to establish what the announcement actually
says, because the headline is easy to misread.

**What is published:** 98 physical qubits, all-to-all connected; **99.921%
two-qubit gate fidelity** (so p = 7.9e-4); "48 fully error-corrected logical
qubits" at a **2:1 encoding** via the Iceberg code with 99.99% SPAM; and
separately "50 error-detected logical qubits".

**What is not published, and is what an algorithm would need:** a logical
two-qubit gate error rate, a logical gate count, and a post-selection acceptance
rate. The widely quoted "99.9% at 50 logical qubits" pairs a **physical**
fidelity with a **different configuration's** logical qubit count. Nothing can be
sized on that pairing, and this experiment does not try to.

Two things *are* determinable, and both were measured.

#### Connectivity is worth 1.35×, and it saturates

All-to-all connectivity removes every SWAP the heavy-hex transpiler inserts, and
this repository's gate counts — including the whole Result 66 threshold table —
are post-routing. Held fixed across the two arms: the circuit, the basis gate
set (`rz, sx, x, cx`), the optimisation level, and five transpiler seeds.
**The only difference is the coupling map**, so the ratio is routing and nothing
else. Transpiling one arm to a device target would have confounded connectivity
with the native gate set (`ecr` against `cx`) and the number would have meant
something else.

| molecule | ansatz | qubits | heavy-hex | all-to-all | routing |
|---|---|---|---|---|---|
| H₂ | uccsd | 2 | 4 | 4 | 1.00 |
| H₄ | uccsd | 6 | 1 342 | 997 | 1.35 |
| LiH | uccsd | 10 | 8 710 | 6 457 | 1.35 |
| H₆ | uccsd | 10 | 11 952 | 8 424 | **1.42** |
| BeH₂ | uccsd | 12 | 24 677 | 17 602 | 1.40 |
| BeH₂ | puccd | 12 | 1 834 | 1 297 | 1.41 |

Median **1.35×**, and it **saturates** around 1.4 rather than growing — which is
itself worth recording, because an unbounded routing overhead would have been a
reason to expect much more from all-to-all at scale.

#### The combined advantage is 2.17×

Routing 1.35× times the per-gate error ratio 1.61× (1.27e-3 on the best of the
seven devices in Result 65, against 7.9e-4 published) gives **2.17× median**.

Against Result 66's criterion — chemical accuracy needs (gates × per-gate error)
below 1.6e-3 — **0 of 10 configurations land inside**, the same answer as on
superconducting hardware. H₄/puccd is the closest at 115× outside; BeH₂/uccsd is
8 691× outside.

#### And "error-detected" carries a cost the announcement does not quote

A distance-2 code detects a single fault and **cannot correct it**, so the shot
is discarded. The accepted fraction is (1-p)^gates, which is a shot multiplier —
and shots are what this project already measured to be VQE's binding cost:

| configuration | gates | shots kept |
|---|---|---|
| H₄ / puccd | 233 | 83% |
| H₆ / uccsd | 8 424 | **1.3e-3** |
| BeH₂ / uccsd | 17 602 | **9.1e-7** |

At BeH₂ the machine discards roughly a million shots for every one it keeps.
Error detection buys fidelity at a price that is exponential in circuit volume,
so it does not scale into the regime where the gate counts live.

**So the platform question is closed the same way the optimiser and measurement
lines were: a real factor, measured, in front of a requirement it does not
reach.** What would reopen it is a published *logical* two-qubit error rate,
which would let the error-corrected route of Result 82 be sized on real
hardware numbers rather than on a surface-code model.

`experiments/exp025_trapped_ion.py`, `tests/test_trapped_ion.py`,
`results/exp025_trapped_ion.json`.

---

### Result 82 — 50 logical qubits is a 25-orbital active space, and the error-corrected route is 460× away

This is the closest anything in this repository has come to a chemistry target,
and it arrived from a question about drug metabolism: could you simulate just
the pocket of a drug molecule that touches its target — under ~50 atoms — and
learn something about pharmacokinetics?

Three translations have to happen first, and two of them move the answer by
orders of magnitude.

**Logical qubits are not atoms.** A qubit carries one spin orbital, so 50 logical
qubits is **25 spatial orbitals**. A 50-atom organic fragment has roughly 200
spatial orbitals even in a minimal basis — about 400 qubits. What 25 orbitals
buys is an **active space**: frontier orbitals treated exactly inside a classical
description of everything else, which is the standard technique and the right
frame for the question.

**Pharmacokinetics is mostly not an electronic-structure problem.** Absorption,
distribution and excretion are conformational and solvation thermodynamics over
nanoseconds and thousands of atoms. A 25-orbital ground-state energy says
nothing about them. **One exception decides clearance and half-life:**
metabolism by cytochrome P450, whose Compound I intermediate is a high-valent
iron-oxo species with genuine multireference character. That step *is* an
electronic-structure problem at a transition-metal centre — and it is an
established quantum-advantage candidate (Goings et al., PNAS 2022,
arXiv:2202.01244, which compares DMRG against qubitized phase estimation on
exactly these models and concludes it "has the potential to be a quantum
advantage problem").

So the direction is real. The question is whether the machine reaches it.

#### Criterion 1 — is there a classical gap?

| logical qubits | spatial orbitals | CAS determinants | exact diagonalisation? |
|---|---|---|---|
| 48 | 24 | 7.3e12 | no |
| **50** | **25** | **2.7e13** | **no** |
| 100 | 50 | 1.6e28 | no |

The exact-diagonalisation wall is passed well before 25 orbitals. **But exact
diagonalisation is not the classical baseline** — DMRG and selected CI are, and
they reach considerably further; the P450 literature uses DMRG at bond dimension
1500. So this table shows where the gap **opens**, not where it is established,
and the measurement that would settle it is against DMRG, which this repository
does not have. That is now the blocking item for the whole direction.

#### Criterion 2 — does the hardware reach it?

Two routes, sized with this repository's own measured laws at a trapped-ion
physical error rate of 7.9e-4:

| route | requirement | available | **short by** |
|---|---|---|---|
| variational, physical qubits | 7.4e-11 per-gate error | 7.9e-4 | **1.1e7×** |
| phase estimation, error-corrected | 4.5e4 physical qubits | 98 | **4.6e2×** |

The variational route needs 2.16e7 two-qubit gates at 25 orbitals (from a
measured `gates ~ N^4.80 ± 0.20` on the all-to-all chain) and is hopeless by the
same margin as everywhere else in this repository.

**The error-corrected route is 460× away, and that is the smallest gap recorded
here.** 9.4e10 T gates for one phase-estimation run — which is the same order as
Lee et al. 2021's 2.1e10 for FeMoco, an independent sanity check on the model —
demanding logical error 1.1e-11, met by surface-code distance 19 and two rounds
of distillation: 50 data plus 12 factory logical qubits at 2·19² physical each.

**The two qubit counts are not the same kind of qubit.** Helios's 48 logical are
a 2:1 encoding, which is error *detection*; the 4.5e4 figure assumes a deep
surface code. Comparing them directly would be wrong, and the 460× should be
read as "this is the scale of the engineering gap", not as a schedule.

**And the 460× is an upper bound on the gap, for a reason specific to this
platform.** The surface code is a 2D nearest-neighbour code, and an all-to-all
machine does not need one — high-rate qLDPC codes need far fewer physical qubits
per logical qubit, and Helios's own 2:1 encoding is direct evidence of that. So
applying a surface-code model to a trapped-ion architecture is pessimistic, and
the real gap is smaller than 460×. This is the first time in this repository
that a caveat has pointed in the *favourable* direction.

`experiments/exp026_logical_qubit_budget.py`, `tests/test_logical_qubit_budget.py`,
`results/exp026_logical_qubit_budget.json`.

---

### Result 83 — how hard these states actually are to simulate classically, measured

The question was whether a classical computer can simulate a quantum computer
without a worse complexity class, "since you can just use complex numbers and
pseudorandomness for the measurements".

For a general circuit, no, and the reason is memory rather than cleverness: a
statevector is 2ⁿ complex amplitudes, so 50 qubits is 18 petabytes. "Just complex
numbers in Python" **is** a statevector simulator, and it is what every result in
this repository was produced on.

But "in general" carries the weight in that sentence. Clifford circuits are
simulable in polynomial time at any width (Gottesman–Knill), and a state with
bounded entanglement across every cut is a matrix product state of bounded bond
dimension — which is what DMRG exploits, and DMRG is the real classical
competitor here, not exact diagonalisation. So the measurable question is whether
*these* states are expensive, and it was measured on exact ground states:

| molecule | qubits | exact Schmidt rank | maximal | χ @ 1e-3 | χ @ 1e-6 | χ @ 1e-9 |
|---|---|---|---|---|---|---|
| H₂ | 2 | 2 | 2 | 2 | 2 | 2 |
| H₄ | 6 | 6 | 8 | 3 | 6 | 6 |
| H₆ | 10 | 20 | 32 | 7 | 16 | 20 |
| H₈ | 14 | 70 | 128 | 11 | 38 | 61 |

**The answer depends on the truncation, and that is the finding:**

| discarded weight | growth | fraction of maximal |
|---|---|---|
| 1e-3 | 2^(0.215 n), or `n^0.86 ± 0.22` | 43% |
| 1e-6 | 2^(0.354 n) | 71% |
| 1e-9 | 2^(0.413 n) | 83% |

Exponential at every truncation measured, but with an exponent that is a
function of how much error is accepted — a cheap approximate answer is far
cheaper than an exact one, which is the mechanism DMRG runs on. **Neither
"classically easy" nor "classically hard" is an honest summary of four points
with a ±0.23 exponent**, and it is recorded that way.

**Two caveats, both bounding in the same direction.** The cut is taken in the
repository's qubit ordering and DMRG optimises the orbital ordering, so the real
classical cost is *at most* this. And a hydrogen chain at equilibrium spacing is
quasi-one-dimensional and weakly correlated — the best case for MPS. Neither
transfers to the transition-metal active sites of Result 82, which are exactly
the cases where the classical baseline is in doubt.

So this does not close the advantage question; it locates it. Where the states of
interest are compressible, no quantum method can win, and the systems this
repository can build are substantially compressible at chemical accuracy.

`experiments/exp027_entanglement.py`, `results/exp027_entanglement.json`.

---

### Result 84 — quantum computing for machine learning: the barrier is measured, and it is the input

The question was whether learning could happen *directly* on probabilistic
hardware — using the fact that measurement is stochastic as the resource rather
than as the noise, possibly with no trained quantum parameters at all — and
whether any of it reaches large language models.

#### The intuition is aligned with the one place hardness is established

Two published lines are precisely the thing described, and neither was invented
here:

* **Quantum reservoir computing / quantum extreme learning machines.** The
  quantum dynamics are fixed and *never trained*; only a classical linear
  readout is fitted. "No trainable quantum parameters, the dynamics are the
  model" is the defining property.
* **Quantum circuit Born machines.** The model *is* the measurement
  distribution — sampling is the forward pass. And this is where the strongest
  known separation lives: sampling from IQP and QAOA circuit families is
  classically intractable up to multiplicative error under standard complexity
  assumptions (Coyle et al., *The Born supremacy*, npj Quantum Information 2020).

So "stochasticity as the advantage" points at the part of quantum computing where
hardness is best established — which is a better-founded instinct than the
variational programme this repository spent seventy results on.

**But hardness of sampling is not usefulness of learning.** A distribution that is
hard to sample classically is not thereby a good model of anyone's data, and the
open problem in that literature is exactly generalisation — whether a Born
machine produces valid novel samples or memorises its training set.

#### The measured barrier: loading is linear

To compute on classical data, the data has to get in. Amplitude-encoding a
general vector of dimension `d`, transpiled to a real basis:

| qubits | d | 2-qubit gates | gates/d |
|---|---|---|---|
| 6 | 64 | 57 | 0.89 |
| 8 | 256 | 247 | 0.96 |
| 10 | 1 024 | 1 013 | **0.99** |

`gates = d − 11` at d = 1024; fitted on the asymptotic half, `gates ~ d^1.037 ±
0.007`. **Loading is linear in the data size, and reading the vector classically
is also linear** — so the loading step alone costs what the entire classical
algorithm costs, before the quantum algorithm does anything. No algorithm that
must read its whole input can be exponentially faster than reading it.

This is the same barrier that dequantization results attack from the other side:
when a quantum ML speedup assumes QRAM state preparation, matching the classical
algorithm with ℓ²-norm sampling access removes the exponential gap (Tang and
successors, *Dequantizing algorithms to understand quantum advantage in machine
learning*, Nature Reviews Physics 2022).

#### What that is at the sizes machine learning actually uses

| object | dimension | 2-qubit gates to load |
|---|---|---|
| a 768-dim BERT embedding | 7.7e2 | 7.6e2 |
| a 4096-dim hidden state | 4.1e3 | 4.1e3 |
| one 4096×4096 weight matrix | 1.7e7 | 1.7e7 |
| a 70B-parameter model | 7.0e10 | **6.9e10** |

**For large language models there is no route through this**, and it is not a
hardware-generation problem: one weight matrix costs more two-qubit gates than
every gate this repository has ever counted, at per-gate error rates that would
have to be ~1e-15 to survive the depth.

> ⚠️ **SCOPE CORRECTION.** "No route through this" means *through this barrier* —
> i.e. the family that loads dense classical weights into amplitudes and runs
> quantum linear algebra on them. As originally written, and in the README
> summary ("LLMs: no"), it reads as a general claim about LLMs and quantum
> computing, which the measurement does not support. It specifically does **not**
> exclude: (a) polynomial speedups where classical compute is superlinear in the
> data — loading an `n×n` matrix is `n²` against matmul's `~n^2.37`–`n³`;
> (b) methods whose input is generated rather than read, which this experiment
> measured as the loophole; (c) a combinatorially hard sub-problem with small
> input and output, which sidesteps the barrier by construction. **"No known
> route" is not "provably impossible"** — an impossibility proof would need
> complexity separations nobody has.
>
> The *output* side is worth adding because it is what separates chemistry from
> LLMs structurally: wanting all `n²` numbers back as classical data costs `n²`
> again, while chemistry's answer is one number and never pays it.

#### The loophole, measured rather than asserted

Reporting only the barrier would be the selective quotation this project keeps
catching. Input that is **sparse or generated rather than read** does not pay the
cost:

| sparsity | nonzeros | 2q gates | vs dense |
|---|---|---|---|
| 1.00 | 1 024 | 1 013 | 1.00 |
| 0.25 | 256 | 247 | 0.24 |
| 0.05 | 51 | 57 | **0.06** |

Cost tracks the **nonzeros**, not the dimension. So the live proposals sit
exactly where this barrier does not apply: Born machines, whose input is a
circuit rather than a dataset, and reservoir computing, whose quantum part is
never trained.

#### An error of my own, and it would have produced a false negative

The first version of the sparsity arm measured 1 013 gates at *every* sparsity
and would have reported "sparsity buys nothing". That is a fact about qiskit's
`StatePreparation`, which is a dense decomposition and never inspects the zeros —
not a fact about the problem. **It would have turned an honest "not settled" into
a confident negative**, which is the worst direction for this project's errors to
run. The fixed arm prepares the `s` amplitudes on ⌈log₂ s⌉ qubits, with the
caveat stated explicitly: it assumes the support is known, and an arbitrary
support needs an index permutation that is not measured here.

A second correction in the same experiment: the log-log fit over the full range
read `d^1.201 ± 0.050` because the small-`d` points curve (1 gate at d = 4 is
0.25 per dimension). The ratio is what converges, so the extrapolation uses the
ratio and the fit is quoted on the asymptotic half. Using the inflated slope
would have overstated a 70B model by a further ~50×.

#### The verdict, in the shape the question asked for

**Large language models: one route confidently closed**, on a measured linear
barrier that no hardware generation changes — the amplitude-encoding family. Not
a general no; see the scope correction above.

**Machine learning generally: not settled, and honestly so.** The sampling-based
proposals have a real complexity-theoretic basis and do not pay the input cost.
None has a demonstrated learning advantage on data anyone cares about, and this
repository has already measured its own QML negative — Result 68's kernel is at
chance (0.51–0.55) and wins only on labels its own circuit produced.

`experiments/exp028_data_loading.py`, `tests/test_data_loading.py`,
`results/exp028_data_loading.json`.

---

### Result 85 — the probabilistic classical baseline: the mechanism is visible, the complexity class is not

Every classical baseline in this repository was **deterministic**: FCI (exact,
exponential) and CCSD(T) (polynomial, single-reference). The **probabilistic**
one was missing, and it is the one that decides the advantage question for
chemistry, for a precise reason.

**FCIQMC** samples the same imaginary-time propagation that phase estimation runs
coherently, using signed random walkers on determinants instead of amplitudes on
qubits. Its cost is **polynomial** — however large the determinant space gets —
*unless* the **fermionic sign problem** bites, in which case the walker
population needed grows **exponentially**. So:

* where FCIQMC is efficient, a classical computer solves the problem in
  polynomial time and **no quantum method can have an advantage there**, whatever
  the hardware does
* where the sign problem bites, the classical method fails structurally, and that
  is precisely the window a quantum computer could occupy

Implemented from scratch, vectorised over the CSR row structure, and **validated
against exact diagonalisation on every system** before any scaling was read off
it.

#### What was measured

Walkers needed for chemical accuracy, median over **five** independent seeds
(single runs are non-monotonic in the walker count, so one realisation's
crossing is partly luck):

| geometry | H₂ (N=2) | H₄ (N=4) | H₆ (N=6) | sector sizes |
|---|---|---|---|---|
| equilibrium, r = 0.75 Å | 40 | 40 | 160 | 2 / 20 / 200 |
| **stretched, r = 2.0 Å** | **1 280** | **5 120** | **10 240** | 2 / 20 / 200 |
| factor | 32× | **128×** | 64× | — |

**Correlation strength, not system size, is the axis.** H₂ at two orbitals costs
32× more stretched than at equilibrium — identical system size, identical sector,
purely the correlation regime.

> ⚠️ **CORRECTED by Result 88.** H₂'s sector is two determinants and one
> coupling, so it has **no sign problem at all** — annihilation is exactly zero,
> as this run's own H₂ rows show. Its 32× is statistical, and so are the other
> thresholds: 4× the steps cuts every one of them 4–8×. The deterministic sign
> gap grows with system size at both geometries (0.033 → 0.383 → 2.297 Ha at
> equilibrium, H₄ → H₈), and by H₈ size dominates stretching.

And the diagnostic that is *not* quantised by the walker ladder, the fraction of
spawned walkers annihilated against opposite signs, at the converging point:

| geometry | H₄ | H₆ |
|---|---|---|
| equilibrium | 0.3% | 0.7% |
| stretched | **38.1%** | **32.9%** |

A ~50× change. Nearly four in ten spawned walkers cancel. That is the sign
problem being paid for directly, and it is the robust part of this result.

> ⚠️ **CORRECTED by Result 88.** Each geometry is quoted at its own threshold, and
> the stretched thresholds carry 64–128× more walkers in the same space. At equal
> walker counts the contrast is 3.1× (H₄, 40 walkers) and 1.3× (H₆, 160).

#### What was NOT measured, and this is the honest headline

| geometry | power law | exponential | rms (power) | rms (exp) |
|---|---|---|---|---|
| equilibrium | `N^1.13 ± 0.90` | `2^(0.50 N)` | 0.408 | 0.327 |
| stretched | `N^1.90 ± 0.08` | `2^(0.75 N)` | 0.035 | 0.163 |

The stretched power-law fit looks much better than the exponential one — and
**that discrimination is not real.** The walker ladder steps by factors of two,
so a threshold carries a log-space uncertainty of up to `ln 2 = 0.69`, or ±0.35
taking the true value as uniform within its rung. **Both rms values are below
that floor.** The apparent preference for a power law is smaller than the
measurement's own granularity.

So: **three points over N = 2…6 with a factor-two ladder cannot separate
polynomial from exponential growth**, and the equilibrium arm cannot even fit
either (40, 40, 160 is not log-linear, hence the ±0.90). This experiment measures
a **direction**, not a complexity class, and the direction is unambiguous while
the class is untouched.

That matters for how the numbers get quoted. `N^1.90 ± 0.08` has a seductively
tight error bar that comes from three well-behaved points, not from resolution.

#### What would settle it

Extend the lever arm: H₈ and H₁₀ stretched. H₈'s sector is ~5 000 determinants
and it would likely need 40 000–80 000 walkers, which is hours rather than
minutes but not more. Going from a factor-3 range in N to a factor-5 range, with
a finer ladder, is what separates the two fits.

#### Three bugs, all of which produced plausible output

1. **The reference determinant was chosen by `argmin(diagonal)`** and landed in a
   different particle-number sector with **no couplings at all** — `|H_ref,j|`
   was 7e-18. Every walker sat still, and the projected energy came back as
   *exactly* the Hartree-Fock value at every rung of the ladder: a perfectly
   stable population and a believable 5.8e-2 error that was not a measurement of
   anything. **Caught only because identical energies across 10 → 5 120 walkers
   are impossible for a stochastic method** — rule 10, a number that contradicts
   another number. Fixed by using the Hartree-Fock determinant, restricting the
   exact comparison to the connected sector (`exact_ground_energy` returns the
   *global* minimum, which can live in the wrong electron-number sector), and
   raising if the reference has no couplings.
2. **"0% annihilation" was printed both when nothing cancelled and when nothing
   was spawned at all.** Those are different failures, and the ambiguity is what
   let bug 1 survive a complete run. Now `None`, with gross spawns recorded.
3. **The walker ladder started at 100 and H₄ passed on the first rung**, clipping
   the threshold at the ladder's own floor — the identical grid artefact caught
   in exp029 two rounds earlier. Now factor-two steps from 10. *The same mistake
   twice in one session, in two different experiments.*

And one design error worth keeping: the first version grew the population from a
small seed, which cannot work — with the shift at the Hartree-Fock energy the
growth rate is the **correlation energy** (~0.04 Hartree), so reaching 10⁴
walkers needs an imaginary time of ~250 and half a million steps. It never left
123 walkers on a target of 10 000, which silently made every rung of the ladder
the same measurement. The population is now initialised at the target.

#### What this says about the advantage question

At the sizes this repository can reach, **a probabilistic classical method solves
these molecules with tens to thousands of walkers** — trivial, and no quantum
method can beat it there. The interesting regime is strong correlation, where the
cost rises 32–128× and the sign problem is directly visible at 38%
annihilation. Whether that rise is polynomial or exponential is the question that
decides everything, and it is **exactly the question three small molecules cannot
answer.**

This also sharpens Result 82's target selection: P450 Compound I is worth
studying because a transition-metal centre is **strongly correlated**, not
because it is large.

`experiments/exp030_stochastic_chemistry.py`, `tests/test_stochastic_chemistry.py`,
`results/exp030_stochastic_chemistry.json`.

---

### Result 86 — the THC landscape has an exact gauge group, and that makes gauge fixing necessary rather than preferable

**The first result in this repository whose core claim is a proof rather than a
measurement**, written against a rubric that was supplied for judging these: a
contribution is either something not in the literature that a script genuinely
establishes, or a published claim a script genuinely refutes. This is a modest
instance of the first, and it begins by correcting my own.

#### What Result 80 got wrong

It explained the 1-norm penalty's failure to remove the model's flat direction
with: *"the penalty is nearly gauge-invariant for large |Z|."* Not "nearly" —
**exactly**, and the difference changes the conclusion.

#### The proof

The THC model has an `M`-parameter continuous gauge group

```
    χ_m → s_m χ_m ,      Z_mn → Z_mn / (s_m² s_n²)
```

Under it, **both** the reconstructed tensor and the 1-norm are pointwise
unchanged. Verified in SymPy with free symbols throughout — all 81 entries of a
3-orbital, rank-2 tensor, and the 1-norm difference simplifying to the integer
`0`. That is an identity in the polynomial ring, not agreement on a random draw.
A companion check pins the group rather than merely exhibiting some invariance:
scaling `Z` by `1/(s_m s_n)` instead of `1/(s_m² s_n²)` gives a **non-zero**
difference, so the exponents are the ones stated and not a family.

#### The consequence that matters

**No penalty on λ can remove the flat direction**, at any strength, because the
penalty is constant along it. Result 80 read the failure as an approximation
issue — implying a sharper penalty might work. It cannot. **Gauge fixing is not
the better of two options; it is the only one.**

#### And a correction to how Result 80 read its own numbers

λ is exactly constant along the gauge orbit (drift 2.2e-16, machine precision).
**So the λ spread across restarts was never a gauge artefact** — the gauge cannot
move a quantity it leaves invariant. Gauge fixing's 9.52 → 1.59 improvement is
therefore mediated by **conditioning**: the optimiser reaches different basins.
That is a different mechanism from the one the log implied, and a different thing
generalises from it.

#### The prediction is a lower bound, and saying so took a second measurement

The gauge predicts **at least** `M` flat Hessian directions. The first run read
15 against a predicted 4 on H₂ at rank 4 and I nearly reported the mismatch as
the result. It is not a mismatch: that fit is *exact* (residual 6.2e-21) and the
model over-parameterised — 24 parameters against the 6 independent entries an
8-fold-symmetric 2-orbital tensor has. Checking a genuinely constrained case
instead:

| case | parameters | independent entries | residual | flat directions | M |
|---|---|---|---|---|---|
| H₂, M=4 | 24 | 6 | 6.2e-21 | 15 | 4 |
| **H₄, M=4** | **32** | **55** | **3.5e-01** | **4** | **4** |
| H₄, M=6 | 60 | 55 | 3.3e-04 | 8 | 6 |

Where the model is genuinely under-parameterised, the null space is **exactly**
the gauge group. Where it can fit the tensor exactly, there is more flatness and
it is over-parameterisation, not gauge.

> ⚠️ **SHARPENED by Result 89.** The exact generic count is proved in closed
> form: `M` flat directions (gauge only) iff `M ≤ N(N−1)/2 + 1`, more beyond.
> H₂'s 15 is `24 − P²` with `P² = 9`, not a comparison with 6 independent
> entries. **H₄ at M=6 is inside the boundary and has exactly 6**; the 8 above is
> not reproducible (two re-runs of the same call: 6 and 14) and the Jacobian's
> exact zeros were 6 each time — the rest are near-flat directions under a 1e-6
> cutoff.

And in **every** case the predicted generators lie in the null space,
`max |H g_k| / ‖H‖ = 1.1e-08`.

#### How new is this, honestly

The scaling indeterminacy of a multilinear factorisation is elementary and
well known for CP decompositions. Two things make this worth recording anyway:

* **Published LS-THC does not have this problem at all.** It fixes χ on a grid
  and solves for Z linearly, so there is no joint nonlinear landscape and no
  gauge freedom to fix. The redundancy is a property of the *joint* optimisation
  that Result 78 introduced here, and the literature search found no treatment of
  it in that setting.
* The *consequence* — that λ-penalisation and gauge fixing are not
  interchangeable, because the cost functional is itself invariant — is a
  statement about what can and cannot be fixed by regularisation, and it is
  checkable rather than plausible.

Under the rubric this is a **small A**: proved, apparently unstated for this
setting, and of narrow scope. It is also the only A among 86 results, which is
consistent with Result 72's finding from the other direction.

`experiments/exp031_gauge_structure.py`, `tests/test_gauge_structure.py`,
`results/exp031_gauge_structure.json`.

---

### Result 87 — double factorisation has a gauge group too, and unlike THC's it leaves the cost free to move

Result 86 proved that the THC model has a gauge group under which **both** the
reconstructed tensor and the 1-norm λ are exactly invariant — and the invariance
of λ was the whole consequence: nothing can be optimised along that direction, so
gauge fixing is mandatory and no penalty can substitute.

**Double factorisation has a gauge group too. It is far larger, and λ is *not*
invariant under it.** Same structure, opposite consequence: where THC's gauge
offers nothing, DF's gauge is **free optimisation** — a direction in which the
Hamiltonian is bit-for-bit unchanged while the block-encoding cost falls.

#### The structure, and why the group is the full O(T)

The reshaped two-electron matrix `W_(pq),(rs) = (pq|rs)` is a Gram matrix of
densities, hence positive semidefinite — and its eigenvalues are **measured**
strictly positive on every molecule here rather than assumed (H₂ min 2.2e-2, H₄
2.3e-6, H₆ 4.0e-10). So absorbing the weights, `A_t = √λ_t L^t`, gives

```
    W = Σ_t vec(A_t) vec(A_t)ᵀ
```

invariant under the **full orthogonal group O(T)** acting as `A'_t = Σ_s O_ts A_s`.
That is `T(T−1)/2` parameters: **465 on H₈**, against THC's `M`.

And this repository's own DF 1-norm rewrites as

```
    λ_2body = 2 Σ_t ( Σ_p |eig_p(A_t)| )² = 2 Σ_t ‖A_t‖_*²
```

a sum of **squared nuclear norms** — *not* a function of the outer products
alone, which is exactly why mixing moves it. That substitution is checked against
`DoubleFactorization.one_norm` to 1.4e-14 rather than asserted; minimising a
1-norm of one's own invention would make every number below meaningless.

#### Proved symbolically

Free symbols throughout: the reconstructed tensor is invariant across all 16
entries, and the 1-norm difference has the closed form

```
    Δλ(θ) = 2 |sin 2θ|
```

manifestly non-zero. **Invariant tensor, non-invariant cost, in one expression.**

#### Measured — and the Hamiltonian is the gate, not the gain

| molecule | N | T | dim O(T) | λ before | λ after | **gain** | ‖ΔH‖ | restart spread |
|---|---|---|---|---|---|---|---|---|
| H₂ | 2 | 3 | 3 | 6.944 | 5.407 | 1.284 | 3.0e-15 | 1.000 |
| H₄ | 4 | 10 | 45 | 29.362 | 17.494 | 1.678 | 6.1e-15 | 1.028 |
| H₆ | 6 | 21 | 210 | 65.702 | 32.801 | 2.003 | 3.4e-15 | 1.411 |
| H₈ | 8 | 31 | 465 | 115.499 | 50.074 | **2.307** | 8.6e-12 | 1.456 |

All four converged. `gain ~ N^0.419 ± 0.015`, extrapolating to **4.91× at 50
orbitals**. Since λ sets the qubitized walk count (Result 75), that is the same
factor off the runtime: Result 76's 3.93e12 T gates for a drug-sized molecule
would become ~8.0e11, narrowing the gap to Lee et al.'s tensor hypercontraction
from 185× to ~38×.

**Every gain is a lower bound.** The objective is non-smooth where an eigenvalue
crosses zero, and the landscape is multi-modal — on H₆ and H₈ the identity start
lands far worse than perturbed ones (46.29 against 32.80 on H₆). More restarts
would find more.

The check that actually matters is ‖ΔH‖, not the gain: a rotation that quietly
moved the tensor would show an improvement that is simply a different molecule.
H₈'s 8.6e-12 is larger than the others — the matrix exponential of a 31×31
generator — but it is 1e-13 relative to λ ≈ 115.

#### Honest grading: this is a B, not an A

Under the rubric, and the difference matters:

* **Compressed double factorisation already minimises λ**, and it re-fits the
  factors freely, so its search space *contains* this orbit
  (arXiv:2212.07957, arXiv:2403.03502). The O(T) freedom of a PSD decomposition
  is textbook linear algebra.
* What is contributed is that this reduction is **exact** — zero approximation
  error, no regularisation, no rank truncation — where the compression literature
  does not isolate how much is available for free; and the **THC/DF contrast**,
  which five targeted searches did not turn up and which is the only arguably
  new part. Five searches are not a literature review, and the claim is scoped
  to that.

#### The bug the rubric caught, and it would have inverted the result

The first symbolic witness for non-invariance used `Z = diag(1,−1)` and `X`.
Their real rotations `cos θ·Z + sin θ·X` are unit Bloch vectors, so the
eigenvalues are ±1 at **every** angle and the nuclear norm never moves. The
script reported **"1-norm invariant: True"** — the exact opposite of the truth —
and it was caught only because it flatly contradicted the numerical section of
the same run.

**A witness that happens to lie on an invariant orbit proves nothing**, and a
symbolic `0` is not automatically a theorem. `diag(1,0)` and `diag(0,1)` are not
degenerate and give the closed form above. This is the second round running in
which the productive instrument was not an experiment but a *disagreement between
two routes to the same claim*.

`experiments/exp032_df_gauge.py`, `tests/test_df_gauge.py`,
`results/exp032_df_gauge.json`.

---

### Result 88 — Result 85's walker thresholds measured sampling efficiency, not the sign problem

Result 85 read two things off its FCIQMC runs: **"correlation strength, not
system size, is the axis"**, resting on stretched H₂ costing 32× more than
equilibrium H₂ at identical size, and **"the sign problem is directly visible as
33–38% annihilation against 0.3–0.7%"**. It then named H₈/H₁₀ stretched the
highest-value open measurement in the repository. Three checks, each of which
undercuts a *reading* rather than a number — every measured value in Result 85
reproduces exactly (same code, same seed, identical output).

#### 1. H₂ has no sign problem at all — provably

H₂'s sector is **two determinants joined by one coupling**, at both geometries.
A signed graph without a cycle is always balanced: a diagonal ±1 gauge makes the
matrix stoquastic, and a spawn from a sign-coherent population then always
carries the sign its target already has. **Annihilation is exactly zero** —
not small, zero — and Result 85's own data agree: 0.0% at every rung of both H₂
runs. (Pinned by a test that runs exp030's own `fciqmc` on H₂: gross spawns > 0,
annihilation `== 0.0`.)

So **the 32× that stretched H₂ pays is not the sign problem**, and H₂ was the
only evidence for "correlation, not size" that holds size fixed.

#### 2. The thresholds trade one-for-one against run length

Identical code, seeds and ladder, **4× the propagation steps**:

| system | threshold at 12 000 steps (R85) | at 48 000 steps | factor |
|---|---|---|---|
| H₂ stretched | 1 280 | **160** | 8× |
| H₄ stretched | 5 120 | **1 280** | 4× |
| H₆ stretched | 10 240 | **1 280** | 8× |
| H₆ equilibrium | 160 | **40** | 4× |

A sign-problem wall does not move when the run gets longer; a statistical error
bar does. What Result 85 fitted `N^1.90 ± 0.08` and `2^(0.75 N)` to is
**walkers × steps to reach chemical accuracy** — the sampling efficiency of the
projected-energy estimator, which rises with multireference weight whether or not
there is any sign problem (H₂ proves that). Extending that quantity to H₈/H₁₀
would not have decided anything about a quantum window.

The wall *is* visible in the same data, and it sits much lower: on stretched H₆
the median error is 0.15–0.56 Ha at ≤ 160 walkers **at both run lengths**, and
collapses between 160 and 320 walkers at both. That run-length-independent
collapse is the sign problem; the threshold Result 85 reported sits 30–60× above
it.

#### 3. The annihilation contrast compared different walker counts

"38% against 0.3%" compares each geometry *at its own threshold*, and the
stretched thresholds use 64–128× more walkers in the same 20- or 200-determinant
space — denser populations annihilate more whatever the signs. At the **same**
walker count, from Result 85's own runs:

| | equilibrium | stretched | ratio |
|---|---|---|---|
| H₄, 40 walkers | 0.30% | 0.92% | 3.1× |
| H₆, 160 walkers | 0.74% | 0.98% | 1.3× |

A 1.3–3× effect, not ~50×.

#### What does measure the sign problem, deterministically

The **sign gap**: the ground-state energy of `H` minus that of the same matrix
with every off-diagonal element replaced by `−|H_ij|`. It is the rate at which the
sign-incoherent component outgrows the physical one in a projector Monte Carlo
without annihilation — the quantity FCIQMC's annihilation has to fight (Spencer,
Blunt & Foulkes, J. Chem. Phys. 2012, analyse the annihilation plateau in these
terms). It is zero **if and only if** the sector's sign graph is balanced,
invariant under any determinant sign convention (so under the choice of qubit
mapping), and needs no walkers and no seeds:

| | H₂ | H₄ | H₆ | H₈ |
|---|---|---|---|---|
| sector (determinants) | 2 | 20 | 200 | 2 468 |
| sign graph balanced? | **yes** | no | no | no |
| gap, equilibrium (Ha) | **0** | 0.033 | 0.383 | 2.297 |
| gap, stretched (Ha) | **0** | 0.699 | 1.911 | 4.446 |
| stretched / equilibrium | — | 21× | 5.0× | **1.9×** |

**Both axes matter, and size wins.** Stretching raises the gap at every size, but
the equilibrium gap grows 70× from H₄ to H₈ and the stretched/equilibrium ratio
falls 21× → 5× → 1.9×. By H₈ an equilibrium chain has a larger gap than stretched
H₆. "Correlation strength, not system size" is backwards for the sign problem at
the sizes this repository reaches.

#### What this changes

* **Result 85's scaling fits are withdrawn as sign-problem measurements.** They
  are fits of a run-length-dependent statistical cost, over three points.
* **H₈/H₁₀ "stretched walkers to chemical accuracy" is no longer the
  highest-value measurement** — it would extend the same confounded quantity. The
  sign gap is cheap, deterministic and already computed through H₈; the next
  step is the FCIQMC *annihilation plateau* (population under a fixed shift) as a
  function of `N`, which is the run-length-independent wall directly.
* **P450 as the target is not affected** — a transition-metal centre is still the
  right system — but the reason given (correlation, not size) was not what these
  data showed.

#### One bug of my own, and one waiting for the H₈ extension

1. **The balance check first grew one breadth-first tree from determinant 0**,
   left every other component with gauge 0 — which makes each edge it touches
   look satisfied — and reported H₈ *balanced* alongside a 2.3 Hartree sign gap.
   Caught because the two numbers contradicted each other. It now grows a forest,
   with a test that hides a frustrated triangle in a second block.
2. **exp030's `sector` joins determinants through anything above 1e-12**, and on
   H₈ that includes the residue of Pauli coefficients rounded to 12 decimals: its
   "sector" of 2 624 is the physical block of 2 468 plus eight blocks attached
   only through 1e-12 couplings. Harmless for walkers and for the ground energy
   (checked: identical to 1e-13), but anything minimised over the sector — the
   stoquastic ground state here — would be taken over blocks that are not
   physically connected. exp032 drops couplings below 1e-10 first; an H₈ FCIQMC
   run should too.

`experiments/exp033_sign_structure.py`, `tests/test_sign_structure.py`,
`results/exp033_sign_structure.json`.

---

### Result 89 — the THC gauge is the *only* flat direction up to M = N(N−1)/2 + 1, and past that the fit cannot determine λ

Result 86 proved that THC's reconstructed tensor and its 1-norm are invariant
under an `M`-parameter gauge group, and read the Hessian's null space as a
**lower bound** of `M` flat directions. It left the count open, and explained
the extra flatness it saw as "over-parameterisation where the model fits
exactly". This settles the count **exactly**, in closed form, and the answer has
a consequence Result 86 could not reach.

#### The claim

With `P = N(N+1)/2` orbital pairs, the THC tensor is `V = X Z Xᵀ`, column `m` of
`X` being the rank-one matrix `χ_m χ_mᵀ`. The generic rank of the model's
Jacobian is

```
    P²                                            if M ≥ P
    N·M + M² − M − M·max(0, M + N − 1 − P)         otherwise
```

so any objective built from the reconstructed tensor has **exactly `M` flat
directions — the gauge group and nothing else — if and only if
`M ≤ N(N−1)/2 + 1`**. Past that boundary, the span of the `M` rank-one columns
meets the Veronese variety of rank-one matrices in a positive-dimensional set,
the columns can **slide** along it without changing the span, `Z` re-solves to
keep `V` fixed, and each slide is another exactly flat direction.

> ⚠️ **REFINED by Result 90.** "Nothing else" holds *locally* — no continuous
> flat direction beyond the gauge — but not globally at the boundary rank itself,
> `M = N(N−1)/2 + 1`. There the span meets the rank-one variety in `2^(N−1)`
> points over ℂ by Bézout (8 for H₄). `M` of them are the real columns and
> complex ones pair up, so when `2^(N−1) − M` is odd an extra real point is
> forced: H₄ at M=7 has exactly 8 real rank-one points, so a fit has 8 exact
> representations of the same tensor, with λ from 7.02 to 14 156 on one fit.
> (For H₆ at M=16 the count is 32 − 16, even, so extra real points are possible
> but not forced.) Strictly inside the boundary (H₄ at M=6) the columns
> are the only rank-one points and nothing moves.

#### Proved, and how

* **Lower bound on the rank, computed.** SymPy differentiates the model; a
  closed-form Jacobian is checked against it entry by entry; that Jacobian is
  evaluated at an integer point and its rank taken modulo the prime 2³¹ − 1. A
  minor non-zero mod p is non-zero over the integers, so this certifies the rank
  at that point, and the rank at a point bounds the generic rank from below.
  (Modular rather than rational because the rationals' entries grow during
  elimination: 3.4 s against 22 s at N = 6, M = 12, same answer — the tests
  check agreement where both are cheap.)
* **Upper bound, argued.** The gauge gives `M` kernel vectors everywhere; `M ≥ P`
  caps the image at `P²`; below that, every component of the span-Veronese
  intersection through a column has dimension at least `M + N − 1 − P`, and each
  column slides independently.

**The two bounds meet in all 60 cases checked** — every `(N, M)` with `N ≤ 6` and
`M ≤ P + 1` — so the count is exact there:

| N | P | gauge only for | first sliding rank | saturates at |
|---|---|---|---|---|
| 2 | 3 | M ≤ 2 | 3 (6 flat, 3 gauge) | M = 3 |
| 3 | 6 | M ≤ 4 | 5 (10 flat, 5 gauge) | M = 6 |
| 4 | 10 | M ≤ 7 | 8 (16 flat, 8 gauge) | M = 10 |
| 5 | 15 | M ≤ 11 | 12 (24 flat, 12 gauge) | M = 15 |
| 6 | 21 | M ≤ 16 | 17 (34 flat, 17 gauge) | M = 21 |

#### The consequence: past the boundary, λ is not determined by the fit

Along the gauge, λ is constant (Result 86). Along the **slides it is not** — the
exact directional derivative of λ over the rational kernel is non-zero at
N=2/M=3, N=3/M=5, N=4/M=8, and zero at N=3/M=4 and N=4/M=7, exactly as the
boundary says. So past the boundary the unpenalised fit has a **manifold of exact
minimisers along which λ — the quantity the block encoding's cost is
proportional to — varies freely**. That completes Result 86's argument from the
other side:

| flat direction | residual | λ | what fixes it |
|---|---|---|---|
| gauge (always, `M` of them) | constant | **constant** | only gauge fixing — a penalty cannot |
| slides (`M > N(N−1)/2 + 1`) | constant | **varies** | only a penalty — gauge fixing cannot |

This is the first mechanism in the repository for **why** Results 79–80's λ
penalty collapsed the restart spread to exactly 1.0 while gauge fixing alone left
1.59: the penalty is the only thing in the objective that sees the slides.

#### Where this repository's own ranks sit

| | N | Result 78's rank | gauge-only up to | flat beyond the gauge |
|---|---|---|---|---|
| H₂ | 2 | 4 | 2 | 11 — and **M ≥ P = 3 represents every tensor exactly** |
| H₄ | 4 | 8 | 7 | 8 |
| H₆ | 6 | 18 | 16 | 36 |

**All three chemical-accuracy ranks lie past the boundary.** H₂'s point is fixed
by algebra rather than chemistry — at M = 3 any generic χ reproduces the H₂ tensor
exactly — so it carries no information about THC's rank exponent, and neither
Result 78's `N^1.33` nor a re-measurement should include it. H₄ and H₆ sit one and
two ranks past the boundary, which is exactly where Results 78–80 found the fit
irreproducible. The boundary grows as `N²/2` while THC ranks grow as `O(N)`, so at
production sizes the practical regime is gauge-only and the
slides disappear (the boundary passes 8N at N = 17 and 5N at N = 11); they are a
small-molecule effect, and that is where every THC number in this repository was
measured.

#### And Result 86's table, revisited

| case | Result 86 | exact generic |
|---|---|---|
| H₂, M=4 | 15 | **15** (= 24 − P²) |
| H₄, M=4 | 4 | **4** |
| H₄, M=6 | 8 | **6** |

H₂'s 15 was right, for a sharper reason than the one given: the comparison is
with `P² = 9`, not with the 6 independent entries of an 8-fold-symmetric tensor
(which would predict 18). H₄ at M=6 is **inside** the boundary, so the model has
exactly 6. What a fitted point shows is not reproducible: two more runs of the
identical call gave 6 (residual 3.2e-4; the Jacobian's next singular value
3.8e-3) and 14 (residual 9.5e-4; next singular value 6.0e-8). The Jacobian had
exactly 6 zero singular values in both; the rest were near-flat directions at a
near-degenerate optimum — conditioning, which is Result 86's own word for it —
counted by a 1e-6 cutoff.

#### Honest scope

Identifiability modulo scaling is a classical question for CP decompositions
(Kruskal), and dimension counts against Veronese varieties are standard algebraic
geometry. I found no treatment of the THC form `X Z Xᵀ` with a free coupling
matrix, or of its consequence for λ, but did not do an exhaustive search. The
closed form is **proved for N ≤ 6** (every rank up to one past saturation) and
conjectured beyond; the upper-bound argument is general, the lower bound is one
exact computation per `(N, M)`. Under the rubric: a small **A**, extending
Result 86, and like it of narrow scope.

`experiments/exp034_thc_identifiability.py`, `tests/test_thc_identifiability.py`,
`results/exp034_thc_identifiability.json`.

---

### Result 90 — THC's λ can be lowered without moving the tensor, and the penalty's accuracy price was never necessary

Result 89 proved that past `M = N(N−1)/2 + 1` the THC fit has exactly flat
directions beyond the gauge — the rank-one columns can slide inside their span —
and that λ is **not** constant along them. That made a prediction this result
tests: at those ranks λ can be lowered along the manifold of exact minimisers
with the reconstructed tensor — hence the Hamiltonian, hence the energy —
unchanged to machine precision. Every chemical-accuracy rank this repository has
fitted (H₄ at 8, H₆ at 18) is past the boundary.

It also bears on a price this repository paid. Result 80 found that the λ penalty
collapses the restart spread but **costs 30× in energy error**, and recommended it
"only when λ must be pinned".

#### The construction

At a fitted `(χ, Z)`, keep the span `U` of the columns fixed: every column must
stay a unit-norm rank-one matrix inside `U` (`χ_mᵀ B_k χ_m = 0` for a basis
`B_k` of the complement), and `Z` is re-solved exactly as `X⁺ V₀ X⁺ᵀ`. λ is then
minimised over what is left. **The tensor change is measured on every start, not
assumed**: the largest anywhere in this result is 3.8e-15.

Rank-one matrices in `U` are the real solutions of `P − M` quadrics in
`P^(N−1)`, which splits the problem into three regimes:

| regime | H₄ rank | what the fibre is |
|---|---|---|
| strictly inside, `M < P − N + 1` | 6 | the columns only — nothing can move (**the control**) |
| on the boundary, `M = P − N + 1` | 7 | a **finite set**: `2^(N−1)` points by Bézout, enumerated completely |
| past it, `P − N + 1 < M < P` | 8 | continuous slides, minimised by SLSQP |

#### Measured — Result 80's protocol: 8 starts, seed 4242, with and without the penalty

| case | arm | median λ | λ spread | median energy error | inside chem. acc. |
|---|---|---|---|---|---|
| H₄, M=6 (inside) | unpenalised | 13.69 | 5.03 | 1.47e-2 | 0/8 |
| | **lowered** | **13.69** — unchanged on all 8 | 5.03 | 1.47e-2 | 0/8 |
| | penalised | 4.373 | 1.000 | 2.82e-2 | 0/8 |
| H₄, M=7 (boundary) | unpenalised | 22.72 | 34.0 | 2.33e-4 | 8/8 |
| | **lowered** | **13.57** | 42.1 | 2.33e-4 | 8/8 |
| | penalised | 4.373 | 1.000 | 2.03e-4 | 8/8 |
| H₄, M=8 (past) | unpenalised | 5.76 | 1.42 | 1.87e-4 | 7/8 |
| | **lowered** | **4.3735 from all 8 starts** | **1.000** | 1.87e-4 | 7/8 |
| | penalised | 4.3731 | 1.000 | 1.08e-4 | 8/8 |
| **H₆, M=18 (past)** | unpenalised | 12.68 | 1.52 | 1.59e-5 | 8/8 |
| | **lowered** | **8.2004 from all 8 starts** | **1.000** | **1.59e-5** | 8/8 |
| | penalised | 8.1995 | 1.000 | **7.45e-4** | 8/8 |

#### What it says

* **Past the boundary every start reaches the same λ, exactly.** H₆ at M=18: eight
  fits with λ from 10.24 to 15.56 all reach **8.2004**, with each fit's tensor
  and energy error untouched. The restart spread Result 80 measured (1.59;
  1.52 here) was **entirely** motion along exact minimisers.
* **The penalty's λ is the fibre's minimum.** Penalised fits land at 8.1995 —
  0.01% below the exact-fibre minimum. The penalty was selecting a point on the
  manifold of exact minimisers, plus a small step off it.
* **That small step is what costs accuracy, and it is avoidable.** On H₆ at M=18
  the penalised fits have **47× the energy error** of the lowered ones (7.45e-4
  against 1.59e-5) at the same λ to four digits. Result 80's 30× was real; it was
  never the price of a low λ. On H₄ at M=8 the step happens to cost nothing (the
  penalised energy error is even 1.7× lower), so the penalty's cost is
  case-dependent — and lowering along the fibre costs nothing in every case, by
  construction.
* **Strictly inside, nothing moves** — the control holds on all 8 starts. A
  procedure that lowered λ there would be moving the tensor.

**Revised recommendation, replacing Result 80's:** gauge-fix, fit **unpenalised**
for accuracy, then lower λ along the fibre. No hyperparameter, no trade-off,
and a reproducible λ.

#### The boundary rank is not "nothing else" — a refinement of Result 89

I first used H₄ at M=7 as the control, since Result 89 places it in the
gauge-only regime. On the first run the slide lowered λ on 3 of 8 starts with the
tensor unchanged to 1e-15. Result 89's count of *continuous* flat directions
is untouched; what it missed is that the fibre at the boundary is a **finite set**,
not a point. The `N − 1 = 3` quadrics meet in `2^(N−1) = 8` points over ℂ; seven
are the real columns and complex points pair up, so the eighth is real. Enumerated
on one fit: **exactly 8 real rank-one points, 8 exact representations of one
tensor, λ from 7.02 to 14 156.** On H₆ at its boundary rank `M = 16` the count is
32 over ℂ with no parity argument, and one fit has **24 real points and 725 739
exact representations** (16-subsets that span `U`), best λ 11.69 against the
fit's 13.75. That H₆ number is from a single start, run outside the main
experiment and not in its results file; reproduce it with
`--cases H6:16 --repeats 1 --output exp035_thc_fibre_H6_M16.json`.

#### Reproducibility, stated honestly

The first complete H₄ run (lost to a container restart before H₆ finished)
gave different *fits* — medians 6.70 / 15.34 / 5.76 at M = 6 / 7 / 8, against
13.69 / 22.72 / 5.76 here — because the fits are not bit-reproducible
across processes (Result 89 recorded the same). **The lowered values were
identical in both runs**: 4.3735 on H₄ at M=8, and 8.2004 on the two H₆ starts
that finished there. So did the regime pattern. One H₄ M=8 start in this run has
an energy error of 9.5e-3 and still lowers to the same 4.3735.

#### Not yet measured

* **Saturation, `M ≥ P`** (H₄ at 10 and 12, Result 79's configuration): `Z` is no
  longer determined by the columns, and at fixed `χ` the λ minimum is a **linear
  programme**. On one H₄ M=12 fit it gives 5.217 → 4.655 with the tensor unchanged
  to 3e-15. Moving `χ` jointly is open.
* **The rank exponent with lowered λ** (exp029): it should now be re-measured with
  unpenalised fits plus lowering, which is reproducible where the penalised
  numbers were not free.

#### Honest grading

Penalising λ during the THC fit is what published THC does (Result 79 followed
it), so the *goal* — a low λ at a given accuracy — is not new. What is new is
that past the identifiability boundary the two are **exactly decoupled**: a low
λ costs nothing in accuracy, the penalty's measured accuracy price was an
avoidable side effect, and the boundary rank has a finite, enumerable set of
exact alternatives. Same grading logic as Result 87: **B**, with the boundary
structure arguably a small structural addition to Result 89's A.

`experiments/exp035_thc_fibre.py`, `tests/test_thc_fibre.py`,
`results/exp035_thc_fibre.json`.

---

### Result 91 — IonQ's "quantum-enhanced LLM" margin is the gap between a frozen and a fine-tuned representation, and a classical pipeline closes it

IonQ's *"Quantum Large Language Model Fine-Tuning"* (Kim, Mei, Girotto, Yamada,
Roetteler; arXiv:2504.08732) reports **92.70%** on SST-2 sentiment for a
simulated 14-qubit, 886-parameter circuit head on sentence-transformer
embeddings, against **89.56%** for the best classical head — "up to 3.14%". No
seeds, error bars or significance test are given, and the quantum figure is the
best of a hyperparameter screen. The link came in as a possible research lead;
this is the check NEXT_STEPS ranked first in that direction.

#### What was and was not done

The quantum head is under-specified in the paper (how the 768-dimensional
embedding reaches the qubits is not stated), so **it is not reproduced here and
nothing below is a refutation in the rubric's A′ sense.** What is measured is the
*classical* side of the comparison, on the paper's own data (SetFit/sst2, 9 613
sentences), model (`paraphrase-mpnet-base-v2`) and protocol (256 + 256 sampled,
85/15 train/validation, model chosen on validation, accuracy on the remaining
9 101) — over many seeds rather than one.

#### Measured

| classical pipeline | test accuracy | best seed | seeds |
|---|---|---|---|
| frozen embeddings + logistic regression (769 params) | 88.96 ± 0.52% | 89.40% | 20 |
| frozen + SVC, RBF kernel | 88.77 ± 0.71% | 89.40% | 20 |
| frozen + MLP 1×192 (148k params) | 87.93 ± 0.46% | 88.76% | 20 |
| frozen + PCA-14 + MLP 48 (~870 params, matched to the quantum head) | 87.60 ± 0.91% | 88.88% | 20 |
| **SetFit fine-tuning on the same 435 sentences + logistic regression** | **92.56 ± 0.14%** | **92.80%** | 5 |
| *paper: best classical* | *89.56%* | | *1* |
| *paper: best quantum head* | *92.70%* | | *1* |

The standard error of one accuracy on 9 101 test sentences is about 0.27
percentage points.

#### What it says

* **The paper's classical number reproduces, on frozen embeddings.** 89.56% sits at
  the top of a distribution whose mean is 88.96 and whose best seed is 89.40. It
  is also the *ceiling* for classical heads on that representation: a 190×
  larger MLP does worse, and a head matched to the quantum head's parameter
  count does worse again.
* **SetFit — the few-shot method the paper's pipeline is named after — lands on
  the quantum number.** Contrastively fine-tuning the same sentence transformer
  on the same 435 sentences, then an ordinary logistic regression, gives 92.56 ±
  0.14% over five seeds, range 92.47–92.80. The paper's 92.70% is inside that
  range, half a standard error from its mean. **The whole claimed margin is the
  gap between a frozen and a fine-tuned representation, and a classical pipeline
  closes it with no quantum component.**
* **The paper does not report this baseline, and its text leaves open which
  embeddings the quantum head saw.** It says the base model's weights were kept
  frozen, and also that the embeddings were "output by SetFit". If the quantum
  head saw SetFit-tuned embeddings while the classical heads saw frozen ones, the
  comparison was not like for like, and the margin is fully explained above. If
  it saw frozen ones, a 886-parameter classically simulable circuit beat every
  classical head here — 3.3 points above the best of 20 seeds, 7σ above their mean — which
  would need the head itself reproduced before anyone believes it. **These
  measurements cannot tell the two apart; the paper's code could.**

#### Grading

Not A′: the quantum head was not reproduced, so the paper's own number was not
shown to fail in this environment. What stands is weaker but solid — the claimed
3.14% is within reach of the obvious classical baseline on the same data, and
that baseline is missing from the paper. **D**, and the same verdict the QML
results here have reached from the other direction (Results 67–68, 84): on
classical data, a simulable circuit head has to beat the best classical
*pipeline*, not the classical heads a comparison happens to include.

A cost note, for whoever extends this: SetFit is ~17 CPU-minutes per seed here,
which is why its arm has 5 seeds against the frozen arm's 20. The ML stack is
optional and imported only inside the experiment.

`experiments/exp036_quantum_llm_head.py`, `tests/test_quantum_llm_head.py`,
`results/exp036_quantum_llm_head.json`.

---

### Result 92 — the Ising Born machine on real data: a parameter-matched RBM wins every split, and the provably hard IQP setting models worse than independent bits

The lead came in on request: Coyle, Mills, Danos & Kashefi's Ising Born machine
(npj QI 2020) — Hadamards, one commuting Ising layer
`exp(i Σ J_ij z_i z_j + i Σ b_k z_k)`, final single-qubit rotations, measurement.
With every final angle at π/2 it is IQP, whose sampling is classically
intractable under standard assumptions. NEXT_STEPS planned its first measurement
before anything else: **sampling hardness only matters if the model is good, so
is it a better model of real data than classical models with the same number of
parameters?**

#### Design, fixed before any circuit was chosen

* **Data:** the UCI handwritten digits shipped with scikit-learn (1 797 images),
  pooled 8×8 → 4×4 and thresholded at half intensity — 16 bits, 235 distinct
  patterns. Real, chosen first, small enough that **every likelihood is exact**,
  quantum included (a 2¹⁶ statevector).
* **Metric:** held-out negative log-likelihood, bits per sample — the honest
  metric for a generative model, and computable exactly here.
* **The comparison that isolates the quantum ingredient:** the fully visible
  Boltzmann machine uses the **same energy** `θ(z)` with the same `J`, `b`, and
  maps it to probabilities by the Gibbs rule `e^θ/Z` instead of the Born rule.
  The RBM with 8 hidden units has **exactly the Born machine's 152 parameters**.
* **Protocol:** ten random 80/20 splits; exact L2-penalised maximum likelihood
  (L-BFGS, full batch), penalty chosen per model on a validation fifth of
  training, then refitted; best of 3 starts for non-convex models.
* **Implementation checked against Qiskit's statevector to 1e-16**, gate by gate
  (and pinned by a test).

#### Measured

| model | params | held-out bits/sample, mean ± sd | median | train |
|---|---|---|---|---|
| **RBM, 8 hidden** | **152** | **7.112 ± 0.238** | **7.052** | 6.991 |
| Ising Born machine (final angles trained) | 152 | 7.333 ± 0.369 | 7.236 | 7.298 |
| FVSBN (autoregressive) | 136 | 7.527 ± 0.791 | 7.259 | 7.208 |
| Boltzmann machine (same energy, Gibbs rule) | 136 | 7.638 ± 1.025 | 7.250 | 7.203 |
| independent bits | 16 | 7.787 ± 0.086 | 7.774 | 7.836 |
| **Ising Born machine, IQP (angles fixed at π/2)** | 136 | **8.252 ± 0.702** | **8.315** | 8.208 |

Paired, on identical splits:

| | median difference | Born better on |
|---|---|---|
| Born machine − RBM (equal parameters) | **+0.168 bits** | **0 / 10** |
| Born machine − Boltzmann machine (same energy) | −0.008 bits | 7 / 10 |
| Born machine − FVSBN | −0.019 bits | 7 / 10 |

#### What it says

* **At equal parameter count, the classical RBM is the better model on every
  split**, by 0.14–0.61 bits. Not an optimisation artefact: with 12 starts
  instead of 3 the Born machine's best test score moves from 7.144 to 7.155,
  while the RBM's stays at 6.972. The Born machine also fits *training* data
  worse (7.30 against 6.99), so this is capacity on this data, not overfitting.
* **Born rule against Gibbs rule on the same energy is a tie on typical
  splits** (median −0.008 bits). The Born machine's mean advantage (−0.31) comes
  from two splits where the Boltzmann and FVSBN fits generalise badly to rare
  test patterns. That is robustness from bounded, periodic phases, not a better
  model.
* **The setting where sampling is provably hard is a poor model of this data.**
  IQP — final angles fixed at π/2 — reaches 8.25 bits, **worse than 16
  independent bits (7.79)**. When the angles are trained, most stay within a few
  degrees of π/2, but some move by up to 63°, and that is what makes the model
  competitive. **Where the circuit models the data, it is no longer the circuit
  the hardness theorem is about.**
* **The trained couplings are sparse and partly Clifford** (one split examined):
  19 of 120 exceed 0.1 in magnitude, four sit at exactly π/2, and setting all
  `J` to zero destroys the model (124 bits). That is an observation, not a
  measurement of the trend; but structure near the classically simulable
  Clifford set is the opposite of what an advantage would need.
* **The landscape is rugged**: the Born machine's training likelihood spreads
  2.3 bits across 12 starts, the RBM's 0.03. Trainability is a cost here even
  before scale.

#### A protocol error caught on the way, and why it matters beyond this result

The first run used **unregularised** maximum likelihood, and it flattered the
Born machine. A pair of pixels that never co-occur in training drives the
Boltzmann and FVSBN couplings to infinity, so a test image with that pair costs
~10 bits. The longer the optimiser ran, the worse it got: on one split the
Boltzmann machine scored 7.32 after one L-BFGS call and 7.91 after
convergence, and on another it reached 11.2. The
Born machine's bounded phases cannot run away like that, so the unregularised
comparison showed a "quantum advantage" that was an artefact of the protocol.
The run was discarded, and L2 chosen on validation removed the effect (the
Boltzmann machine's validation score at zero penalty was 27.2 bits, against
7.27 at 1e-3). **Any Born-machine-versus-Boltzmann comparison should be read
with this in mind before it is believed.**

#### Grading and what it does to the lead

**D**, measured: one dataset, 16 bits, one Ising layer. It does not touch
sampling hardness, which is asymptotic. But hardness only matters if the hard
model is the *good* model. Here the hard setting is the worst model in the
table, and the trainable setting loses to the parameter-matched classical model
on every split. Steps 2 and 3 of the lead (the noise crossover; an exact
trainability statement) only have value if some dataset fixed in advance shows
the Born machine winning. Choosing a dataset *after* seeing which one it wins on
is exactly Result 68's trap. They are therefore downgraded, not dropped.

`experiments/exp037_ising_born_machine.py`, `tests/test_ising_born_machine.py`,
`results/exp037_ising_born_machine.json`.

---

### Result 93 — IonQ + Ansys: every partition the quantum computer was asked for is computed exactly by a classical one, faster

**The claim.** IonQ press release, 20 March 2025: "IonQ and Ansys Achieve Major
Quantum Computing Milestone – Demonstrating Quantum Outperforming Classical
Computing"; "12% faster performance over the classical computing
alternative"; "one of the first cases ever where quantum computing is
outperforming key classical methods". The paper is arXiv:2503.13128.

**What the quantum computer was given.** LS-DYNA's sparse direct solver orders
its matrix by nested dissection, which needs graph bisections. The paper coarsens
the mesh graph to **10–32 vertices**, bisects that coarse graph with VarQITE on
the QUBO `C(x) = Σ w_ij (x_i + x_j − 2x_i x_j) + λ(Σ v_i x_i − V/2)²` (their
Eq. 3), projects back, and refines with Fiduccia–Mattheyses. For the wall-clock
runs it takes "the partition which yielded the lowest WCT amongst the 10 lowest
energy partitions from the solver's optimized distribution". In noiseless
simulation "the optimal solution is found in each case". The baseline is
LS-GPart at its production setting. **No classical solver was run on the same
coarse graphs.**

So the quantum computer's whole contribution to the 12% is one of a short list of
low-energy bisections of a ≤ 32-vertex weighted graph. The question is therefore
a narrow one: can a classical computer produce that list?

#### Design

* **Meshes:** stiffness-matrix graphs of three FEA-type meshes — a 2-D quad shell
  with two openings (5 681 nodes, a roof), a 3-D hex hollow cylinder (8 288
  nodes, a pump housing), and an unstructured Delaunay plate with a hole (6 000
  nodes). The paper's own graphs are not public. The argument below does not
  depend on them, because the exact solver's cost is instance-independent.
* **Coarsening** METIS-style by heavy-edge matching to exactly 10, 12, …, 32
  vertices, two seeds per mesh: 72 instances. Vertex weights count fine vertices
  and edge weights count fine edges, so a coarse cut is the fine cut of the
  projected partition (pinned by a test).
* **λ** is not given in the paper. It is set where a 5% imbalance costs as much as
  cutting every edge, `λ = Σw / (0.05 V)²`. For VarQITE it is then halved while
  the QUBO optimum stays balanced; that choice uses the exact answer and so
  favours VarQITE on purpose.
* **Exact, two independent ways.** First, enumeration of all `2^(n−1)` bisections,
  streamed (`x ↔ 1 − x` symmetry fixes vertex 0). It returns the QUBO optimum,
  its degeneracy, **the 10 lowest-energy partitions**, and the minimum
  balanced cut. Second, an **MILP** (HiGHS, inside SciPy) for the balanced
  minimum cut, which proves optimality by bounds. Both are checked against
  brute force over every partition, and against each other.
* **Heuristics:** the paper's own FM refinement (their Algorithm 1: best-gain move
  from the heavier side), started from 20 random balanced splits; METIS
  (pymetis, ufactor for the 5% balance); spectral bisection.
* **VarQITE as written:** `G θ̇ = D` with `G_αj = Re⟨ψ|P_α ∂_jψ⟩`,
  `D_α = −½⟨{P_α, H − E}⟩`, `P_α` the Z-terms of `C`. The ansatz is two layers
  of RZY gates (HeavyNeighbors), starting from `|+⟩ⁿ` with zero angles, with
  forward Euler and 2 000 shots. `G` and `D` are exact, the best case.
  Implementation checks: the gate against `expm`, the Jacobian against finite
  differences, and `G`, `D` against exact imaginary-time evolution of the
  moments.

#### Measured

72 coarse instances (3 meshes × sizes 10, 12, …, 32 × 2 seeds). One core, shared
with five other jobs, so the times are upper bounds:

| | what it returns | instances | worst time |
|---|---|---|---|
| **enumeration** | QUBO optimum, its degeneracy, **the 10 lowest partitions**, balanced optimum | 72 / 72 exact | **87 s at n = 32** (54–87 s), 23 s at 30, 6 s at 28, < 1.5 s at ≤ 24 |
| **MILP (HiGHS)** | balanced minimum cut, proved optimal | 72 / 72, equal to enumeration in 72 / 72 | **0.59 s** |
| the paper's FM, 20 random starts | QUBO optimum | **67 / 72**, all 5 misses at n ≤ 18 (ratio ≤ 1.088); 54 / 54 at n ≥ 20 | 43 ms |
| METIS | balanced minimum cut | 50 / 72 | 5 ms |
| spectral bisection | balanced minimum cut | 13 / 72 | 0.4 ms |

* The QUBO optimum is balanced in 72/72 instances and unique up to the side swap
  in 72/72. METIS and the MILP solve the balanced-cut problem, which allows the
  5% slack the quadratic penalty charges for, so their QUBO "approximation
  ratios" (up to 10.5) measure that difference in objective, not quality.
* **Past the quantum step's limit.** The MILP proves the balanced optimum at
  64, 128 and 256 coarse vertices in at most 3.2, 16.4 and 84 s. At 256 the
  coarse balanced cut is 10%, 19% and 25% lower than at 32 (shell 195 → 175,
  housing 3 236 → 2 617, unstructured 175 → 132). That is a coarse-level number
  before any refinement, not a factorisation cost.

**VarQITE as the paper specifies it** (9 instances, 10–14 qubits, up to 1 000
Euler steps):

| | |
|---|---|
| optimum "sampled at any given iteration" in 2 000 shots (the paper's criterion) | 9 / 9 |
| … of which already at **step 0**, where the state is uniform | **5 / 9**; the other 4 at steps 1–2 |
| 2 000 *uniform* shots contain the optimum with probability | 0.98 (n = 10), 0.62 (12), 0.22 (14) |
| final probability of the optimum ≥ 0.9 | 2 / 9 (both on the housing mesh) |
| final probability, the rest | 0.000–0.496 |
| circuits spent (their count, `2m + 1` per step) | 7 225–99 000 per instance |

The reproduction depends on choices the paper does not publish: λ, the step, the
regulariser, the ansatz's `g` and gate orientation. It is therefore **not** used
as evidence against VarQITE's convergence. The argument below grants VarQITE the
optimum, as the paper reports it.

#### What it says

* **Everything the quantum computer handed to LS-DYNA is computed exactly by a
  classical computer, faster.**
  * The balanced optimum is proved in under 0.6 s.
  * The QUBO optimum together with the full list of the 10 lowest-energy
    partitions — the set the 12% run was selected from — takes at most 87 s on a
    shared core. That cost is `2^(n−1)` streamed evaluations, so it holds for
    every 32-vertex instance, including the paper's unpublished ones.
  * The paper's own FM refinement, started from random splits instead of from
    VarQITE's answer, reaches the optimum in 54 of 54 instances at n ≥ 20, in
    43 ms.

  For comparison, VarQITE spends `2m + 1` circuits per Euler step: 121 and 165
  for the paper's 60- and 82-gate hardware ansätze, at 128 shots each.
* **So the 12% is invariant under replacing the quantum solver with a classical
  one.** LS-DYNA receives the same partition. Whatever the 12% measures — the
  coarsen-to-≤32-then-solve-exactly pipeline against LS-GPart's production
  setting — it is a comparison between two pipelines that both run on classical
  computers. "Quantum outperforming classical computing" does not follow from
  it. LS-DYNA isn't available here, so the 12% itself was not re-measured. It
  does not have to be: the claim fails whatever its value.
* **A classical exact solver is not even limited to 32 vertices.** It proves
  balanced optima at 256 coarse vertices in seconds to a minute, where the
  coarse cut is 10–25% lower. Whether finer exact coarse partitions also give
  cheaper factorisations is open. The paper itself found 28 better than 32 on
  one problem, so it need not be monotone. That is the next measurement, below.
* **The paper's readout criterion is weak at its small sizes.** "The best
  solution sampled at any given iteration" in 2 000 shots is met at step 0 by
  uniform sampling with probability 0.98 at 10 qubits and 0.62 at 12. At 30–32
  qubits, where the paper reports it, uniform sampling would not meet it
  (2 000 · 2/2³² ≈ 10⁻⁶), so this does not touch their large-instance
  statement. It does mean that 10–14-qubit success under that criterion is no
  evidence of a working optimiser.
* **What the press release's numbers describe.** "2.6 million vertices and 40
  million edges" is the mesh LS-DYNA handled classically. The quantum computer
  handled the ≤ 32-vertex coarse graph. The paper does not say whether the
  wall-clock runs used partitions from simulation or from hardware; the press
  release says "on an IonQ production system". It also selects the best of ten
  runs by wall-clock time against an unrepeated baseline with no reported
  run-to-run spread. The expected minimum of ten draws is 1.54 σ below the mean,
  so timing noise alone favours the selected run. That is a caveat, not part of
  the refutation, because σ is unknown.

#### Grading

**A′ — narrow.** What it refutes is the press release's attribution, "quantum
outperforming classical computing". The script establishes that our statement
holds: an exact classical computation of every partition the quantum step
contributes, checked against brute force and by two independent exact methods,
on every instance of the paper's size. It also establishes that theirs does
not: the same pipeline with the classical solver produces identical input to
LS-DYNA, faster, so the improvement cannot be quantum. It does **not** refute
the paper's careful sentence that the VarQITE-powered pipeline "improves upon
LS-GPart in most cases". That is a pipeline-against-pipeline claim, and it
survives as one, with a classical solver in the slot. The observation is not
deep: 32 binary variables are enumerable, and anyone could have said so. What
the result adds is the concrete check, including the exact selection set the
12% was drawn from and the readout criterion's weakness at small sizes. It is
the repository's first A′.

`experiments/exp039_ionq_ansys_partitioning.py`,
`tests/test_ionq_ansys_partitioning.py`, `results/exp039_classical.json`,
`results/exp039_varqite.json`.

---

### Result 94 — THC's small-molecule rank thresholds are a locality count, 2N − 1, not the algebraic N²/2

Result 78 put THC's chemical-accuracy rank at `M = 4, 8, 18` for H₂, H₄, H₆ and
fitted `M ~ N^1.33`. That exponent carried the claim that optimised THC
"recovers the linear rank". The fits behind it were penalised, mostly
unconverged, and on a coarse rank grid, and the re-measurement Result 80 asked
for was never done. Before re-measuring an exponent, this asked what the
threshold *is*. Three candidates:

* **algebra:** a symmetric-`Z` THC model has `NM + M(M−1)/2` non-gauge parameters
  (Result 86), and the 8-fold-symmetric tensor has `P(P+1)/2` independent
  entries, with `P = N(N+1)/2`. A generic tensor is representable exactly only
  past `M = 3, 8, 17, 30, 47` for N = 2…10, which grows as `N²/2`;
* **spectrum:** no rank-`M` factorisation of any kind — THC included — can have
  a residual below the Eckart–Young bound `½ Σ_{k>M} σ_k²` of the pair matrix
  (weighted so that its metric is the fit's). The fit can only succeed where
  the spectrum lets it;
* **chemistry:** chemical accuracy reached well before either.

**Protocol.** Gauge-fixed, **unpenalised** fits (Result 90: the penalty only
moves λ along exact minimisers and costs accuracy), best of 3 starts, 150 000
iterations, one rank at a time. The energy criterion is unchanged: rebuild the
Hamiltonian and compare exact ground energies within 1.6 mHa. For H₁₀ the exact
energies come from PySCF FCI instead of the qiskit route, which needed more than
7 GB at 18 qubits. The two agree within 1.2e-12 on H₂–H₈ (pinned by a test).

#### Measured

The pair matrix's spectrum, at equilibrium:

| | H₂ | H₄ | H₆ | H₈ | H₁₀ |
|---|---|---|---|---|---|
| eigenvalues > 0.01 | 3 | 7 | 11 | 15 | 19 |
| `2N − 1` | 3 | 7 | 11 | 15 | 19 |
| gap after the last | — | 40× | 30× | 28× | 27.5× |
| their weight on the `2N − 1` local pair densities (min / mean) | 1.00 / 1.00 | 0.965 / 0.990 | 0.955 / 0.985 | 0.942 / 0.983 | 0.940 / 0.981 |

The last row is the mechanism. In Löwdin-orthogonalised atomic orbitals ordered
along the chain there are exactly `2N − 1` *local* pair densities: N on-site and
N − 1 nearest-neighbour. The dominant eigenvectors live on them, and on nothing
else.

The thresholds, on a one-step rank grid:

| | N | algebraic count | `2N − 1` | **first chemically accurate M** | first "exact" M (residual < 1e-6) | Result 78 |
|---|---|---|---|---|---|---|
| H₂ | 2 | 3 | 3 | **3** | 3 | 4 |
| H₄ | 4 | 8 | 7 | **7** | 7 | 8 |
| H₆ | 6 | 17 | 11 | **10** | 12 | 18 |
| H₈ | 8 | 30 | 15 | **16** | 20 | — |
| H₁₀ | 10 | 47 | 19 | **20** (21 at the standard budget; prediction 19 ± 1) | none to 22 | — |

And the residual against the Eckart–Young floor, which separates what the rank
forbids from what the optimiser failed at:

| | below `2N − 1` | at and above `2N − 1` |
|---|---|---|
| residual ÷ Eckart–Young bound | **1.07–2.06** for every fit with 2 ≤ M < 2N − 1 (H₄ M=4–6, H₆ M=6–10, H₈ M=12–14, H₁₀ M=17–18) | 1.7 (H₄ M=7), then 11–22 000; mostly unconverged |

**H₁₀, against a prediction recorded before measuring (19 ± 1): met at its upper edge, once the fit converges.**

| M | residual | Eckart–Young | ratio | energy error | chemically accurate |
|---|---|---|---|---|---|
| 17 | 8.1e-4 | 5.9e-4 | 1.4 | 1.1e-2 | no |
| 18 | 4.1e-4 | 2.9e-4 | 1.4 | 7.3e-3 | no |
| 19 | 5.9e-5 | 1.05e-6 | **56** | 1.0e-2 | no |
| 19, 600 000 cap | 5.9e-5 | 1.05e-6 | **56** | 9.9e-3 | no — stalled at 163 000 iterations |
| 20 | 1.6e-5 | 6.7e-7 | **24** | 1.69e-3 | no, by 6% |
| 20, 600 000 cap | 1.35e-5 | 6.7e-7 | 20 | 5.1e-4 | **yes** — all starts converged |
| 21 | 4.0e-6 | 3.8e-7 | 10 | 6.1e-4 | yes |
| 22 | 3.0e-6 | 1.8e-7 | 17 | 7.7e-4 | yes |

At the 150 000-iteration budget every fit hits the cap, and the first
chemically accurate rank is 21: the prediction missed by one. With a 600 000
cap, M = 20 converges from every start at 230 000 iterations and lands at
5.1e-4, inside chemical accuracy. **So H₁₀'s threshold is 20, the upper edge of
19 ± 1.**

What the reruns separate is more useful than the number:

* **At M = 17 and 18 the rank is what fails.** The fits sit 1.4× above the
  floor.
* **At M = 20 it was the budget**, and only partly. The residual barely moves
  (1.6e-5 → 1.35e-5), still 20× above the floor, but the energy error drops
  3.3×. The converged minimum is a different one, not a deeper one.
* **At M = 19, the spectral count itself, it is the landscape.** With four times
  the budget, the fit stalls at the same 5.9e-5, 56× above a floor that has just
  dropped 276×, with error 1e-2. H₈ does the same at its count, M = 15 (42×,
  error 4.8e-3), and it too needs one more rank (16).

The prediction was about the spectrum, and the spectrum held: exactly 19
significant eigenvalues. What it did not anticipate is that **the fit cannot
follow the floor down at the count itself**. On the two largest chains the
threshold is `2N`, not `2N − 1`.

#### What it says

* **The thresholds are not algebraic.** From H₆ on they sit far below the
  dimension count (10 against 17, 16 against 30). The fit is chemically
  accurate long before it could represent a generic tensor, because this
  tensor is not generic.
* **They are spectral, to within ±1: `M ≈ 2N − 1`, the number of local pair
  densities.** Below that count every fit sits within about 2× of the best
  residual any rank-`M` factorisation can reach. So missing chemical accuracy
  there is the rank's fault, not the optimiser's, and THC is nearly optimal
  among all rank-`M` factorisations. At the count, the floor drops by 100–300×
  and the fits stop following it.
* **±1, not exact, for two reasons.** First, energy error is not monotone in
  the residual. H₆ is chemically accurate at M = 10 with a residual of 3.5e-4
  (error 1.7e-4), and has a *larger* error (1.2e-3) at M = 11, where the
  residual is 66× smaller. Errors partly cancel in the ground energy. Second, at
  the count itself the fits stall far above the floor (H₈ M = 15; H₁₀ M = 19,
  even at four times the budget), so the largest chains need `2N`. Close to
  the count the budget matters too (H₁₀ M = 20: 1.69e-3 at 150 000 iterations,
  5.1e-4 at 600 000). An exponent fitted to single-rank thresholds inherits all
  of this.
* **For Result 78: the thresholds 4, 8, 18 and `N^1.33` are superseded** by
  3, 7, 10, 16, 20. On these chains the chemical-accuracy rank is linear,
  `≈ 2N − 1` — consistent
  with Result 78's "consistent with linear" reading. But the reason is the
  locality of STO-3G hydrogen chains (two significant pair densities per atom),
  not a property of THC. **It does not transfer.** FeMoco's published `M ≈ 8N`
  is a different chemistry, and nothing here predicts it.

#### Grading

**D**, with a correction. It replaces one of this repository's own numbers with
a better-measured one, and it names the mechanism. Eckart–Young is a theorem,
but it bounds every rank-`M` factorisation. The THC-specific content is
empirical: thresholds within ±1 of the spectral count on five chains, and a
prediction from it (H₁₀ at 19 ± 1) that held at its upper edge, 20, once the
fits could converge — after missing by one at the standard budget. It is not
an exponent anyone has claimed wrongly — the published THC scaling is about
other systems.

`experiments/exp038_thc_rank_regime.py`, `tests/test_thc_rank_regime.py`,
`results/exp038_thc_rank_regime.json`.

---

### Result 95 — the quantum step's best case does not beat METIS where the paper measures it

Result 93 showed that every partition VarQITE handed LS-DYNA is computed exactly
by a classical solver, so the 12% compares two pipelines. This asks the
remaining question: **is "coarsen to ≤ 32 vertices and solve exactly" a better
pipeline than a standard open-source one?** The paper compared it only with
LS-GPart, which is not available here. METIS is. The merit metrics are the
paper's own: the Cholesky factor's non-zeros and the flops to compute it.

#### Design

* **Meshes:** the three types of Result 93, about four times larger: a quad
  shell (24 273 vertices), a hex housing (31 200), and an unstructured mesh
  (24 000).
* **Top-level bisections compared:**
  * `exact32`: the exact optimum of the paper's QUBO on the 32-vertex coarse
    graph, which is the best VarQITE can return.
  * `exact32_best_of_10`: the cheapest ordering among the 10 lowest-energy
    coarse partitions. This is the paper's selection, with flops standing in
    for wall clock.
  * `exact256`: the MILP-exact balanced bisection at 256 vertices.
  * `metis_top`: METIS's own bisection.

  The coarse ones are refined multilevel by FM, in the paper's rule. Below the
  top level all four share one construction: a minimum vertex separator of the
  cut (Kőnig), each half ordered by METIS nested dissection, separator last.
  So they differ only in the part the quantum computer supplied.
* **Reference:** METIS nested dissection end to end, which builds and refines
  vertex separators directly.
* **Fill** by symbolic Cholesky (elimination tree, row subtrees). It is checked
  against numeric factorisations, and the separator against brute-force minimum
  covers. Three coarsening/METIS seeds per mesh: 9 instances.

#### Measured

Flops relative to METIS nested dissection (non-zeros in brackets):

| | min | median | max |
|---|---|---|---|
| `metis_top` | 0.999 | 1.082 (1.014) | 1.091 |
| **`exact32`** — the quantum step's best case | **1.000** | **1.067** (1.017) | **1.118** |
| `exact32_best_of_10` — the paper's selection rule | 1.000 | 1.038 (1.006) | 1.118 |
| `exact256` | 1.008 | 1.076 (1.023) | 1.172 |

* **METIS nested dissection is the cheapest ordering on every instance.** No
  variant beats it by more than 0.12% (`metis_top` on two shell seeds); the
  exact-32 variant never beats it (its best is 0.9998).
* **Against METIS's bisection, through the same construction, the exact coarse
  solve is a tie.** `exact32 / metis_top` has a median of 1.001 and ranges
  0.92–1.05; it is better on 4 instances of 9 and worse on 5. Solving the
  coarse problem *exactly* buys nothing over a heuristic bisection, on average.
* **The 10 lowest-energy partitions collapse under refinement.** They give only
  1–3 distinct fine orderings per instance, and the best of them improves on
  the optimum in 1 instance of 9. The selection the 12% came from is mostly a
  choice among near-identical refined partitions.
* **More exactness at finer resolution does not help either.** `exact256` has a
  lower coarse cut (Result 93) but a larger median cost. It optimises cut
  *edges* with 5% balance slack, and nested dissection pays for separator
  *vertices* and imbalance. A sharper solution of the wrong objective is not a
  better ordering.

#### What it says, with its limits

On these meshes, the pipeline the quantum step sits in does not beat METIS on
the paper's own merit metric. At its best it ties it, and in median it costs
4–7% more flops. Combined with Result 93: the quantum step's output is
classically computable, and the pipeline built around it is not better than a
standard classical tool. So the press release's "outperforming classical
computing" fails against classical computing in general, not just against an
exact solver in the same slot.

The limits are real. These are not the paper's meshes. The refinement and
separator construction are mine, not LS-DYNA's, and they cost about 8%
against METIS's integrated nested dissection (`metis_top` against the
reference). LS-GPart is not available, so the paper's own comparison is not
repeated: if LS-GPart is weaker than METIS here, a pipeline can beat LS-GPart
and still not beat METIS. That is the reading these numbers support.

#### Grading

**D**, measured: nine instances, three synthetic meshes, my own refinement. It
supports Result 93's A′, extending it from the solver to the pipeline, but it is
not a proof of anything, and LS-DYNA's own orderings were not measured.

`experiments/exp040_nested_dissection_fill.py`,
`tests/test_nested_dissection_fill.py`,
`results/exp040_nested_dissection_fill.json`.

---

### Result 96 — D-Wave/USC's "algorithmic quantum speedup in approximate optimization": classical annealers scale as well or better

**The claim.** Munoz-Bauza & Lidar, *Scaling advantage in approximate
optimization with quantum annealing*, PRL 134, 160601 (2025), arXiv:2401.07184.
It is promoted as "the first demonstration of an algorithmic quantum speedup in
approximate optimization", and a USC press release ran under "Quantum computer
outperforms supercomputers in approximate optimization tasks". The paper used
quantum annealing correction (QAC) on D-Wave Advantage 4.1, Sidon-28 spin
glasses on QAC's degree-5 logical graph, and N = 142–1322. The median
time-to-ε at a 1% optimality gap scales as **`N^1.69 ± 0.12`**, against
**`N^1.93 ± 0.03`** for PT-ICM, called "the top classical heuristic". Simulated
annealing "was not competitive at large problem sizes" and is not shown. No
other classical method was run.

**The test.** If a classical heuristic scales no worse than QAC on the same
instances, by the same metric, there is no scaling advantage over the best
classical heuristic.

#### Design

* **Instances, rebuilt from the paper's description.** QAC's `[[3,1,3]]` code
  applied cell by cell to Pegasus P16 (dwave_networkx, nice coordinates). A
  logical bond exists wherever at least two physical couplers join the data
  qubits. The result matches every property the paper states: 6L² logical
  qubits (1350 at L = 15; the chip's 1322 lacks dead qubits), bulk degree 5,
  native 5-loops, and a non-planar honeycomb. Sidon-28 couplings
  `±{8,13,19,28}/28`, no fields, L = 5…15, 30 instances per size.
* **Metric, as theirs.** `TTε = t · log(0.01)/log(1 − p_ε)`, with R clipped at
  1. The per-run effort is optimised per size to minimise the median, as they
  optimise QA's annealing time, and a power law is fitted to the medians.
  Classical time is counted in serial spin updates. That is their own
  convention: they charge QA `N/N_max` for unused qubits (Rønnow et al. 2014),
  which was checked before anything else.
* **Reference energies.** Two stages of PT-ICM plus SA. The first stage left
  PT-ICM and SA disagreeing from L = 8 up. A second stage of two 50 000-sweep
  PT-ICM runs per instance for L ≥ 8 improved 53 of 240 references, by at most
  2.8e-4 relative, and the two long runs never disagree by more than that. The
  solvers store raw final energies, so every target is evaluated against the
  final references. Results are also reported at ε = 0.97%, the 1% target
  tightened by the worst observed uncertainty.
* **Solvers** (numba, exact integer energies):
  * PT-ICM with the paper's temperature set 1, as **calibration**.
  * **SA** with a geometric β schedule from 1 to 8, chosen once among six
    ranges on held-out instances (L = 10, seeds 1000–1003), then frozen.
  * Path-integral **SQA** (16 slices; β and Γ chosen on the same held-out
    instances), reported with the best-of-slices readout and with the
    single-slice readout that Heim, Rønnow, Isakov & Troyer (Science 2015)
    showed is the only one a physical annealer can match.

#### Measured

Exponent α of the median time-to-ε (`TTε ∝ N^α`), N = 150–1350, 30 instances
per size. Bootstrap 95% intervals resample instances within each size and
re-optimise the effort in every resample:

| method | ε = 1% | N ≥ 600 only | ε = 1.25% | ε = 1.5% |
|---|---|---|---|---|
| *QAC on D-Wave (paper)* | *1.69 ± 0.12* | — | *1.15 ± 0.22 (3 sizes)* | *not determinable* |
| *U3, unprotected QA (paper)* | *worse than PT-ICM* | — | *1.76 ± 0.06* | *1.60 ± 0.07* |
| *PT-ICM (paper)* | *1.93 ± 0.03* | — | *1.87 ± 0.02* | *1.86 ± 0.04* |
| PT-ICM, here (calibration) | **1.91** [1.87, 2.00] | 2.11 ± 0.30 | 1.91 | 1.84 |
| SA, here | **1.74** [1.67, 1.84] | **1.42** ± 0.17 | 1.54 | 1.38 |
| SQA, best of slices | **1.30** [1.21, 1.37] | 0.84 ± 0.23 | 1.16 | 1.19 |
| **SQA, single slice** (Heim et al.'s physical readout) | **1.09** [1.03, 1.16] | **0.62** ± 0.28 | **0.94** | **0.96** |

* **The calibration holds.** PT-ICM reproduces the paper's exponent: 1.91
  against 1.93 at 1%, and 1.84–1.91 against 1.86–1.87 at the wider gaps. So
  the rebuilt instances, reference energies, metric and fit measure the same
  thing the paper measured.
* **Simulated annealing, the method the paper dropped, matches QAC.** It scales
  as 1.74 against 1.69 ± 0.12 over the full range, and 1.42 over the upper
  half, where the paper's QAC fit also lives. It is also faster than PT-ICM in
  absolute terms at the largest size: 2.5e7 against 4.4e7 spin updates.
* **Classical SQA scales as N^1.09**, against QAC's N^1.69 — intervals
  [1.03, 1.16] and [1.57, 1.81], far apart. The mechanism is visible directly:
  at a fixed 1024 sweeps, the single-slice success probability at the 1% gap
  is 0.86–0.94 at every size from L = 5 to 15. Success per run does not decay
  with N, so TTε grows only as the cost of one run, ∝ N. That is the
  self-averaging the design was built to test, and it arrives at 1% here.
* **Robust to the reference energies.** With the target tightened to 0.97%,
  which covers the worst observed reference uncertainty, the exponents become
  SA 1.76, SQA 1.28 and SQA single-slice 1.12.
* **Absolute cost is not where the classical side wins.** At N = 1350 the
  median TTε is 2.5e7 (SA), 3.7e7 (SQA) and 4.4e7 (PT-ICM) spin updates, which
  is 0.3–0.7 s for this numba code. Isakov et al.'s optimised codes run about
  100× faster. The paper reports QAC about 10⁴× ahead of its PT-ICM in raw
  annealing time, but excludes a readout of up to 200 μs per sample, about
  200× the annealing time. No absolute comparison is claimed here.

#### What it says

* **There is no scaling advantage over the best classical heuristic.** PT-ICM
  is not the best classical heuristic for approximate optimisation on these
  instances. It is an equilibrium sampler built to find ground states, and at a
  1% gap it is beaten in exponent by plain SA and by a wide margin by SQA. QAC's
  1.69 is better than PT-ICM's 1.93, as the paper says, and worse than
  classical SQA's 1.09. "The first demonstration of an algorithmic quantum
  speedup in approximate optimization" therefore does not hold. The quantum
  device beat one classical algorithm, not classical computation.
* **The reason is the one the design predicted.** At a fixed *relative* gap the
  target is an energy density, and an annealer's final energy density
  self-averages. Once a fixed number of sweeps reaches it, success stops
  depending on N, and TTε grows as one run's cost. The paper itself calls this
  "unsurprising" at large gaps. The measurement shows it already holds at 1%.
* **Heim, Rønnow, Isakov & Troyer apply, and they do not rescue the claim.**
  They showed that discrete-time SQA, especially with best-of-slices readout,
  can scale better than a physical annealer could. So the SQA rows are *not*
  evidence about how D-Wave's hardware ought to scale, and they are not offered
  as such. They are what a classical computer does with a classical algorithm.
  That is all a refutation of "advantage over classical heuristics" needs.
  SA, which involves no quantum-inspired step at all, already erases the gap.
* **The Hoefler–Häner–Troyer filter would have flagged it first.** Even taken
  at face value, a polynomial gap of `N^0.24` against one baseline, with a
  per-sample readout excluded that is 200× the annealing time and grows with
  N, is not the kind of speedup that becomes practical.

#### Grading

**A′ — the repository's second.** The script establishes our statement: on the
paper's instance class, rebuilt from its description, a classical heuristic
scales strictly better than QAC's reported exponent at the paper's headline
gap. Its intervals do not overlap QAC's, and the result survives a stricter
target. The calibration arm establishes that the setup reproduces the paper's
own classical exponent. Together they show the paper's statement — a scaling
advantage over the best available classical heuristic — does not hold.

**Limits:**
* QAC itself was not re-run; its exponent is the paper's.
* The rebuilt graph lacks the chip's 28 dead qubits.
* Reference energies come from PT-ICM, not a proof of optimality. Two
  independent 50 000-sweep runs agree to 2.8e-4 relative, and 53 of 240
  references moved by at most that much in the second stage.
* SA's and SQA's schedules were each chosen once on held-out instances and
  frozen; all four arms are reported.
* What is *not* refuted is the paper's narrower comparison, QAC against PT-ICM.

`experiments/exp041_dwave_qac_scaling.py`, `tests/test_dwave_qac_scaling.py`,
`results/exp041_dwave_qac_scaling.json`, `results/exp041_qac_logical_graph.json`.

---

### Result 97 — the Kelvin problem: the densest-packing foam is not a soap foam, and when it is allowed to become one it turns into Kelvin's

**In plain words.** The question was whether the cell around each ball in the densest
stack of cannonballs, the rhombic dodecahedron, is also the best foam cell. It is not,
and for a concrete reason: at some corners six cells meet at one point, which a soap
film never allows (a film on a cube-shaped wire frame grows a small square in the
middle instead). Let the cells open up that way and settle, and they turn into
Kelvin's foam, which Weaire and Phelan's foam of 1993 in turn beats. The exact surface
costs were worked out and the published values for the curved foams reproduced. The
mechanism, the cannonball foam decaying into Kelvin's, is the new part; I did not find
it written down, though foam physicists probably know it. The Kelvin problem itself,
whether anything beats Weaire–Phelan, is untouched.

**The question** (Math StackExchange 1494037, 2015, asked by the person who
requested this programme): is the 3-D analogue of the hexagonal honeycomb the
rhombic dodecahedral honeycomb? In 2-D, the honeycomb is both the optimal
equal-area partition (Hales 1999) and the Voronoi diagram of the densest circle
packing. The question asked whether the same holds in 3-D with FCC, the densest
sphere packing, whose Voronoi cell is the rhombic dodecahedron. Its asker had
the ABAB stacking (HCP) in mind as well, whose Voronoi cell is the
trapezo-rhombic dodecahedron. The underlying problem is Kelvin's: equal-volume
cells, least interface area.

**Status of the field, checked October 2026:**
* Kelvin (1887): curved truncated octahedra, the BCC Voronoi cells.
* Weaire & Phelan (1993): two cell types (A15), 0.3% better. Still the record.
* Optimality of Weaire–Phelan: open.
* Hales & Song (arXiv:2609.00997, September 2026) claim a computer-assisted
  proof that the truncated octahedron is optimal among *parallelohedra* (one
  flat-faced cell tiling by translations), Bezdek's conjecture.
* Cesaroni & Novaga (arXiv:2603.27221) prove local minimality among lattice
  Voronoi cells, and that FCC is *not* a local minimiser.

#### Built

`experiments/exp042_kelvin_problem.py`, 12 tests:
* **Exact costs** (SymPy). Every Voronoi cell is computed as an exact
  intersection of half-spaces. The cost is cell surface / volume^(2/3).
* **Periodic Voronoi foams** with a Plateau census: cells per vertex, faces per
  edge, angles.
* **A Surface-Evolver stand-in.** Building Brakke's Evolver from source was not
  permitted in this environment. Instead: triangulated periodic foams, area
  minimised at exactly equal cell volumes (augmented Lagrangian with L-BFGS),
  optionally with the periodic box free. Refinement levels 1–3 are
  extrapolated as O(h²).
* **Vertex opening:** a six-cell vertex is replaced by a small square face, as
  a soap film does in Plateau's cubic wire frame.

#### Measured and proved

| structure | cost | how |
|---|---|---|
| sphere (lower bound) | 4.8360 | `(36π)^(1/3)` |
| **Weaire–Phelan** (A15), relaxed | **5.28834** | levels 1–3 extrapolated; published 5.288 |
| **Kelvin** (BCC), relaxed | **5.30626** | levels 1–3 extrapolated; published 5.306 |
| truncated octahedron, flat | 5.314740 | exact: `3·2^(2/3)(1+2√3)/4` |
| **rhombic dodecahedron (FCC)** | **5.345392** | exact: **`3·2^(5/6)`** |
| **trapezo-rhombic dodecahedron (HCP)** | **5.345392** | exact: **`3·2^(5/6)`**, identical |
| hexagonal prism, best height | 5.719106 | exact: `3·2^(2/3)·3^(1/6)` |
| cube | 6 | exact |

* **The two densest packings give exactly the same cost, `3·2^(5/6)`.** Both are
  0.74% worse than Kelvin's flat cell and 1.08% worse than Weaire–Phelan.
* **Why they cannot be optimal, rigorously.** Their faces meet at exactly 120°
  along every edge, so they pass Plateau's first law, and with equal pressures
  and flat faces they are stationary. But the census finds vertices where
  **six cells, eight edges and twelve faces** meet: four per cubic cell in FCC,
  two per hexagonal cell in HCP, at the octahedral holes of the packing. That
  is the cone over a cube's edges. Taylor's theorem (Ann. Math. 1976) says an
  area-minimising foam has only four-cell vertices, so such a vertex can always
  be locally improved. It is exactly the configuration a soap film refuses in
  Plateau's cube-frame experiment, where a small square appears in the middle.
  BCC and A15 have only four-cell vertices. Their flat faces miss 120° by up to
  10.5° and 11.8°, which is why they curve.
* **What the densest-packing foam becomes when allowed to be a soap foam.**
  Open every six-cell vertex into a small square, as the cube frame does. Every
  cell then has 14 faces, and every vertex has four cells. Then relax at equal
  volumes with the box free:
  * **FCC**, all squares perpendicular to one axis: the box deforms to edge
    lengths `2^(1/6), 2^(1/6), 2^(-1/3)`, i.e. `c/a = 1/√2`. That is the Bain
    transformation from FCC to BCC. The cost lands at **5.306876**, Kelvin's
    value at the same refinement (5.30690).
  * **HCP**: the box shears and the cost lands at **5.306877**, Kelvin again.
  * Mixed square orientations in FCC (12–18 faces per cell) stall at
    5.342–5.345, worse.

  So the densest-packing foam is not a foam at all in the soap-film sense. When
  allowed to become one, it decays into Kelvin's, and Kelvin's is beaten by
  Weaire–Phelan.
* **The physical reading, which is the asker's intuition put in its right
  place.** In wet foams the bubbles are nearly spherical and *do* pack like
  spheres: FCC is observed at the wet bottom of a foam, turning into Kelvin's
  BCC at the dry top (van der Net et al., Colloids Surf. A 2007). In 2-D the wet and dry limits share
  one structure, the triangular packing and its hexagonal dual. In 3-D they
  split. The rhombic dodecahedron belongs to the wet limit, and the Kelvin
  problem is the dry one.

#### Grading

**D**, by this repository's rubric. Each statement is either classical (the
exact costs, Taylor's theorem, Weaire–Phelan's record) or a reproduction (the
Kelvin and Weaire–Phelan costs). The decay of the opened densest-packing foams
into Kelvin's along the Bain path is computed here. It is probably folklore in
foam physics, but it was not found written down in this form. What the result
adds is a validated toolkit, an exact answer to the 2015 question, and a
mechanism rather than a counterexample. The open problem — is Weaire–Phelan
optimal? — is untouched, and NEXT_STEPS ranks the realistic ways to push on it.

`experiments/exp042_kelvin_problem.py`, `tests/test_kelvin_problem.py`,
`results/exp042_kelvin_problem.json`, `results/figures/exp042_kelvin_cells.png`,
`results/figures/exp042_fcc_decays_to_kelvin.png`.

### Result 98 — Hales & Song's proof of Bezdek's conjecture: the computer-assisted step re-derived independently, and it holds

**In plain words.** A 2026 paper proves that among cells that tile space by sliding
copies of one flat shape, Kelvin's truncated octahedron has the least surface. Almost
all of the proof is on paper, but one step, an inequality in six variables, was checked
by a computer program that, the paper says, an AI wrote, and nobody else had run it. I
rebuilt that check from scratch by a different route, without reading or running
theirs, and it reaches the same certificate down to the exact count (1,027,628 numbers
examined, none negative). So that step is right. This is a confirmation, not new
mathematics, and the paper's pen-and-paper parts were not re-proved here. The last part
of the entry is numerical evidence on a four-dimensional question, not a proof.

**The claim.** Hales & Song, *The Truncated Octahedral Conjecture*
(arXiv:2609.00997v2, September 2026), prove K. Bezdek's 2006 conjecture: among
parallelohedra of fixed volume, the Archimedean truncated octahedron has the
least surface area. Parallelohedra are the convex cells that tile space by
translations. The theorem is the flat, one-cell-type case of the Kelvin problem
of Result 97, and the first optimality theorem in that family.

The proof is analytic except for one inequality in six zone weights:

    f = φ³ − κ²ψ ≥ 0,   κ = (1+2√3)³/128,

where f has degree 18 and coefficients in Q(√3). That inequality is proved by
an exact Bernstein certificate on 54 rectangles. The paper's acknowledgements
say the verification package was written by an AI model.

**Why check it.**
* The certificate is a month old, and its own package is the only thing that
  has run it.
* Rebuilding the polynomial means assembling definitions spread over four
  sections, which is where a transcription error would hide.
* The theorem already has a second, announced proof (Cesaroni–Novaga,
  arXiv:2609.02384). The certificate does not have a second check.

#### Built — `experiments/exp044_hales_song_certificate.py`, 9 tests

Their package was neither read nor run. Only its two-line summary of
coefficient counts was compared at the end.

1. **The polynomial, by a different route.** φ and ψ come straight from the
   determinant definitions of Section 5:
   * `φ = det Σ_b (γ_b/|n_b|) n_b n_bᵀ`;
   * `ψ = d³ det Σ_b (γ_b r_b/|n_b|³) n_b n_bᵀ`.

   The inputs are those of the six-zone model of Section 6.1: the regular
   tetrahedral frame, the seven cuts, the tree weights γ_b, the cut weights
   r_b, and d = τ(β) from the matrix-tree theorem. Their verifier assembles the
   same polynomial from the Cauchy–Binet sums over the 29 normal bases
   (eqs. 51–52). The work is in SymPy, exact in Q(√3).
2. **Every fact Appendix A states is reproduced.**
   * 6083 monomials, multidegree 6 in every variable, homogeneous of degree 18.
   * `f(1,…,1) = 0`.
   * Invariance under all 24 relabellings of the frame, which is what licenses
     normalising the largest weight to `β₃₄ = 1`.
   * After that normalisation: 6083 monomials, total degrees 12–18.
   * The factorisations `t¹²` at the all-small corner and `t²` at the all-large
     corner.
3. **The cover of Appendix A.3, coefficient by coefficient.**
   * The rectangles: 28 macro-boxes, 16 opposite-pair subboxes, and 5 + 5
     corner charts.
   * The arithmetic: exact tensor-product Bernstein coefficients, from my own
     Taylor shifts and Bernstein conversion in integers.
   * The signs: every one decided exactly in ℤ[√3].

#### Measured

| | their package's record | this check |
|---|---|---|
| rectangles | 54 | 54 |
| Bernstein coefficients | 1,027,628 | 1,027,628 |
| negative | 0 | **0** |
| zero | 29,204 | 29,204 |

* **The checker can fail.** A κ only 0.1% larger breaks the `t²` factorisation
  at the all-large corner. A dent that makes g negative inside one ordinary box
  yields negative coefficients in that box.
* **The polynomial certified is the one the geometry needs.** 300 random
  zonotopes Z(β, M) were built as convex hulls:
  * volume = d(β) to 4e-12;
  * `ι − 6(φ³/ψ)^(1/6) ≥ 0.053`;
  * `6(φ³/ψ)^(1/6) − ι(truncated octahedron) ≥ 0.012`;
  * the exact f agrees with the floating-point definitions to 6e-15.
* **The theorem itself, numerically.** ι was minimised over all eleven
  parameters (six weights, M ∈ SL(3)) from 20 random starts:
  * 19 end at **5.314739699972** = `3(1+2√3)/4^(2/3)`, with equal weights;
  * one ends at 5.345392 = `3·2^(5/6)`, Kepler's rhombic dodecahedron, on the
    edge of the family where zones vanish. It is a minimiser within its own
    class, as the paper's Corollary 6.3 also says;
  * none goes lower.

#### Four dimensions: Cesaroni–Novaga's second open problem

Sections 2–5 of the paper hold in every dimension n. Only the polynomial
inequality `f_n ≥ 0` is proved, and only for n = 3.

The independent proof of Cesaroni & Novaga (arXiv:2609.02384) ends with open
problems. Their second asks: among lattices of *Voronoi's first kind*, whose
Voronoi cells are the K_{n+1}-graphical zonotopes, for which n is A_n*
optimal? For n = 4 the Hales–Song chain reduces that question, for every affine
image as well, to `f₄ ≥ 0`. Checked numerically (exp044):

* **Every stratum.** The bound `8(φ³/ψ)^(1/8)` was minimised on all 21 strata
  of the ten-weight orthant, which are the connected support graphs on five
  vertices; a zero weight is a deleted zone.
  * The lowest value is A₄*'s own `20(16+3√6)/5^(21/8)` =
    **6.8311236556**, at equal weights.
  * The next stratum, zones on a 5-cycle, gives 6.8334.
* **A strict local minimum.** At equal weights, the Hessian of the bound in
  log-weights has the scale as its only null direction. The other eigenvalues
  are 0.0130 (×5) and 0.0677 (×4), one block for each non-trivial irreducible
  piece of S₅ acting on the edges.
* **The quotient itself.** Minimising ι over the weights and M ∈ SL(4) ends at
  A₄* from every start.

So, numerically, **A₄* answers their question for n = 4: it is optimal among
four-dimensional lattices of Voronoi's first kind**, and among all
K₅-graphical zonotopes and their affine images. This is evidence, not a proof.
`f₄` has degree 36 in ten variables, beyond a brute-force Bernstein cover.

Outside that class A₄* loses. Their own paper notes the 24-cell, Vor(D₄), at
`2^(11/4)` = 6.727. Their first open problem, the full four-dimensional case,
is Result 99's subject.

#### What it says

The computer-assisted step of the Hales–Song proof is correct. The independent
reconstruction shares no code with theirs and builds the polynomial through a
different formula. It reaches the identical certificate, down to the count of
zero coefficients.

Not re-proved here: the analytic Sections 2–5 (the weighted simplex inequality,
the affine reduction, the Jensen step). The sampled chain inequalities are
consistent with them, which is evidence and not a proof.

#### Grading

**D** by the rubric: a confirmation, with no new mathematics. It is the check a
computer-assisted proof written with AI help most needs, and Result 97 reported
the theorem as "claimed". The four-dimensional part is numerical evidence on a
published open problem (Cesaroni–Novaga's second, at n = 4), not a proof.
Proving `f₄ ≥ 0` would settle that case and would be tier A; NEXT_STEPS says
what it would take.

`experiments/exp044_hales_song_certificate.py`,
`tests/test_hales_song_certificate.py`,
`results/exp044_hales_song_certificate.json`.


### Result 99 — the four-dimensional parallelohedron problem (Cesaroni–Novaga's first open problem): a random search finds the 24-cell, and a zonotope outside the graphical family lies between it and A₄*

**In plain words.** Four dimensions is where the 3-D proof method stops working, and
the 2026 Cesaroni–Novaga paper lists the 4-D question as open: is the 24-cell, a
symmetric four-dimensional shape with 24 faces, the best cell for tiling? I started a
computer from 84 random shapes and let each reshape itself to cut its surface. 76 ended
at the 24-cell, 8 stuck on a slightly worse shape, and none went lower. That supports
the guess and does not prove it: a small set of starting shapes leading somewhere else
could be missed.

**The question.** Cesaroni & Novaga (arXiv:2609.02384, §7, Open problem 7.1). Let

    γ₄ = inf over lattices Λ ⊂ ℝ⁴ of  Iso₄(Vor Λ) = (boundary measure) / volume^(3/4).

What is γ₄, and is the regular 24-cell, Vor(D₄), at `2^(11/4)` = 6.72717, the
unique minimiser? In three dimensions the answer is the truncated octahedron
(Hales–Song; Cesaroni–Novaga; Result 98). In four dimensions that proof
technique breaks: not every lattice is of Voronoi's first kind, and there are
52 combinatorial types of parallelohedra.

#### Built — `experiments/exp045_four_dimensional_cells.py`, 7 tests

1. **Exact values** (SymPy), from Gram determinants of each cell's generators or
   facets, each checked against a numerical Voronoi computation (convex hull,
   agreement to 1e-14):
   * the 24-cell, Vor(D₄);
   * the permutohedron, Vor(A₄*);
   * the zonotope of the cographic matroid of K₃,₃ in its symmetric embedding
     (the edge basis projected onto the cycle space). Every 4×4 minor of that
     configuration has the same absolute value, so it is unimodular and the
     zonotope tiles ℝ⁴. It is the one zonotopal four-dimensional parallelohedron
     outside the graphical family. A direct minimisation over its nine zone
     weights and SL(4) lands on exactly this value from every start.
2. **A random-start search over all four-dimensional lattices.** Each lattice is
   a lower-triangular basis, LLL-reduced, with its Voronoi cell computed by
   half-space intersection over all vectors with coefficients up to ±2. Iso₄ is
   minimised by Nelder–Mead over the nine shape parameters.
3. **The same over all four-dimensional parallelohedra.** By Voronoi's
   conjecture, proved through dimension five (Garber 2025), every parallelohedron
   is an affine image `A·Vor(Λ)`. For a fixed cell the surface area after
   `A ∈ SL(4)` is `Σ_k a_k |A^{-T} u_k|`, computed from the facet data alone, and
   the search minimises over A as well.

#### Measured

| cell | Iso₄ | exact | above the 24-cell |
|---|---|---|---|
| 24-cell, Vor(D₄) | 6.727171322 | `2^(11/4)` | — |
| **cographic K₃,₃ zonotope** | **6.786942232** | **`(32√3 + 4√2)/9`** | +0.89% |
| permutohedron, Vor(A₄*) | 6.831123656 | `20(16+3√6)/5^(21/8)` | +1.54% |
| Vor(A₄), the root lattice | 6.917453361 | | +2.83% |
| tesseract, Vor(ℤ⁴) | 8 | 8 | +18.9% |

* **Lattices: 76 random starts** (16 in the first run, 60 more later with other seeds,
  `results/exp045_extra_lattice_starts.json`), 25 to 80 s each.
  * 68 end at the 24-cell: 24 facets, 6.727171322.
  * 8 end at the A₄* permutohedron: 30 facets, 6.831123656. So A₄* is a genuine
    local minimum among *all* lattices, not only those of the first kind.
  * Nothing else, and nothing lower.
* **Parallelohedra (affine images): 8 starts, about 62 s each.** All 8 end at a
  24-facet cell within 5e-8 of `2^(11/4)` (1.3e-8 to 4.7e-8 above it); the
  residual is the optimiser's tolerance. The 12 lattice runs agree with
  `2^(11/4)` to 3e-14.
* **Products and sums, affinely optimised:** A₃*+ℤ (truncated-octahedron prism)
  7.3126 → 7.3045; A₃+ℤ (rhombic-dodecahedron prism) 7.4238 → 7.3360; A₂+A₂ 7.4448
  (no gain); A₂+ℤ+ℤ 7.8336 → 7.7174. All well above.

#### What it says

* The data are consistent with γ₄ = `2^(11/4)`, attained by the 24-cell. All 76
  runs that did not stop at A₄* (68 lattice, 8 affine) ended at its value, with its
  facet count and none lower, and no third local minimum appeared.
* Candidates that the graphical-zonotope viewpoint cannot see do not beat it. The
  cographic K₃,₃ zonotope is better than A₄*, so restricting to first-kind
  lattices (Open problem 2, Result 98) hides a better four-dimensional
  parallelohedron, but it still sits 0.89% above the 24-cell.
* The search is modest: 84 starts in a nine-dimensional shape space, so a basin
  that holds a few percent of the space could be missed. The random lattice
  starts never landed on the K₃,₃ zonotope, which is a critical point within its
  own affine class; whether it is a local minimum over all lattices was not tested.
* Uniqueness is not tested beyond the value and the facet count.

#### Grading

**D** by the rubric: a measured search consistent with a conjecture, no proof. The
closed form `(32√3 + 4√2)/9` for the cographic zonotope is, as far as I could
find, not in the literature, but it is a short computation, not a theorem.
Proving `γ₄ = 2^(11/4)` would be tier A and would need all 52 combinatorial types
of parallelohedra handled, with an inequality of the Hales–Song kind for each.

`experiments/exp045_four_dimensional_cells.py`,
`tests/test_four_dimensional_cells.py`,
`results/exp045_four_dimensional_cells.json`.


### Result 100 — A_n* is not the best lattice of the first kind for any n from 7 to 200, and not even a local minimum from n = 15 (Cesaroni–Novaga's second open problem, in part)

**In plain words.** The best cell in 3-D comes from a pattern, written A_n*, that exists
in every dimension n. The Cesaroni–Novaga paper asked, within a natural class of cells
(those described by one weight for each pair among n+1 points), for which n that
pattern is still the best. Searches say it is best up to n = 6 and **not from n = 7
on**: a cell built from a complete bipartite graph (two groups of points, every point
of one group linked to every point of the other) has up to 0.22% less surface, certified
in exact arithmetic for every dimension from 7 to 200 and at a few larger ones. From
n = 15 the pattern is not even a local optimum. How sure: the formula behind the
computation was checked against several independent computations, including a cell
built numerically in dimension 7, but it is not proved for all n. The gains are tiny,
cells outside this class do better still (about 6.5% in dimension 7), and nobody
outside this project has reviewed it. A strong lead, not a theorem.

**The question.** Cesaroni & Novaga (arXiv:2609.02384, §7), Open problem 7.2: "For general
n, restrict to lattices admitting an obtuse superbase. Their Voronoi-relevant vectors
are indexed by the 2^n − 1 nontrivial cuts of K_{n+1} … Determine the minimizer of
Iso_n in this subclass. In particular, for which n's is A_n* optimal?" Here
`Iso_n = H^(n-1)(boundary) / H^n(cell)^((n-1)/n)`. They note that the 24-cell beats
A_4*, "so the sequence A_n* cannot be adopted uncritically". Result 98 found
numerically that at n = 4 the Hales–Song bound is lowest at A_n*.

**The answer found here: not for n ≥ 7.** The path there matters, because the first
half is what made the second half findable.

#### Built — `exp047_an_star_local_optimality.py` (22 tests), `exp048_first_kind_global_search.py` (8) and `exp049_known_lattices_voronoi.py` (7)

1. **The quotient of a first-kind lattice in one formula.** Let `b_0 .. b_n` be an
   obtuse superbase (`sum b_i = 0`) with Selling parameters `rho_ij = -b_i . b_j >= 0`.
   By Voronoi, the vectors `v_S = sum_{i in S} b_i` are the relevant vectors and the
   cell is a zonotope; facet `F_S` is a sum of two graphical zonotopes in orthogonal
   subspaces. Hence

       Iso = C_n · U(rho) / d(rho)^(1 - 1/(2n)),      U = sum_S tau(S) tau(S^c) sqrt(r(S)),

   where `tau` is the weighted spanning-tree count of the complete graph on a
   subset, `r(S) = |v_S|^2` the weight of the cut `(S, S^c)`, and `d = det(Gram)` the
   count for all vertices; `C_n` is fixed by A_n* itself. For n = 3 it has the shape
   of the closed formula Cesaroni–Novaga write in the six Selling parameters (area
   `2N(rho)/sqrt(D(rho))`, as I read their summary). It is a function of the
   `n(n+1)/2` Selling parameters alone: no frames, no matrices. Their Propositions
   3.2 and 3.3 state the structure for n = 3, degenerate lattices included: the cell is
   `A(rho)^(-1/2) Z_rho` when the active graph is connected (`D(rho) > 0`), and its facets
   are the bipartitions with both sides connected.
2. **Checked independently before it was used.**
   * Against the determinant-and-cofactor formulas for zonotopes (exp044), for
     random weights and frames: n = 3, 4, 5, 6, to 1e-14.
   * Against numerically computed Voronoi cells (half-space intersection) of the
     lattices `A·A_n*`: n = 3, 4, 5, to 1e-13.
   * The second variation against brute-force zonotopes: n = 5, 6, 7, to 1e-5.
3. **Local analysis at A_n*.** By `S_{n+1}` symmetry the Hessian has two eigenvalues,
   one per irreducible piece of the symmetric traceless matrices: the standard piece
   and `(n-1, 2)`. Near A_n* every lattice is of the first kind. Sums over the `2^n`
   subsets are reduced to classes (n up to 100); a 14 x 14 full Hessian at n = 5
   confirms the two eigenvalues and the zero gradient.
4. **Global search, analytic gradient.** `d log tau / d rho_ij` is an effective
   resistance, so `grad f` costs about three evaluations. Random-start L-BFGS over
   the `n(n+1)/2` log-parameters, 40 to 200 starts per n, spreads 0.1 to 2.5.
5. **What the optimiser found, and an exact certificate for it.** At n = 7, 8, 9, from
   14% to 48% of the starts end at a lattice with most Selling parameters at their
   lower bound: equal on the edges of **K(4,4)** at n = 7, on **K(5,5)** at n = 9, and at
   n = 8 on a cone over K(4,4) whose apex has weight ≈ 0.54. These are the first members
   of two families, K_{m,m} (odd n = 2m − 1) and the cone K_{1,m,m} with apex weight ≈ 0.5
   (even n = 2m). Selling parameters 0 or 1 on the edges of a graph G give the *cut
   lattice* of G; A_n* is the case G = K_{n+1}. For both families the class sums are closed-form
   (`tau(K_{x,y}) = x^(y-1) y^(x-1)`; for the cone, the eigenvalues of a 3 x 3 quotient
   matrix), so the comparison with A_n* is exact integers or rationals, with
   interval arithmetic (60 digits) only for the square roots and the test
   `(U/U_0)^(2n) < (d/d_0)^(2n-1)`.

![the cut lattices of complete bipartite graphs against A_n*](results/figures/exp048_first_kind_beats_a_n_star.png)

#### Measured

Global search (random-start L-BFGS):

| n | starts | at A_n* | below A_n* | lowest, log(Iso / Iso A_n*) |
|---|---|---|---|---|
| 4 | 200 | 200 | 0 | 0 |
| 5 | 200 | 171 | 0 | 0 (others end at +1.285e-3, K(3,3), a local minimum) |
| 6 | 200 | 154 | 0 | 0 |
| 7 | 80 | 56 | 11 | −6.193e-4 |
| 8 | 40 | 25 | 7 | −5.911e-4 |
| 9 | 40 | 19 | 19 | −1.488e-3 |

A further 300 starts at n = 4, 5, 6 and 120 at n = 7 (spreads up to 3.5) gave the same.

Exact certificates, the family and `log(Iso of the lattice / Iso of A_n*)` in units of 10⁻³:

| n | lattice | log ratio, ×10⁻³ | below A_n*? |
|---|---|---|---|
| 3 | K(2,2) = FCC | +5.751 | no |
| 4 | cone K(1,2,2) | +3.220 | no |
| 5 | K(3,3) | +1.285 | no |
| 6 | cone K(1,3,3) | +0.660 | no |
| **7** | **K(4,4)** | **−0.619** | **yes** |
| 8 | cone K(1,4,4), apex 11/20 | −0.583 | yes |
| 9 | K(5,5) | −1.488 | yes |
| 10 | cone K(1,5,5), apex 21/40 | −1.255 | yes |
| 11 | K(6,6) | −1.903 | yes |
| 12 | cone K(1,6,6), apex 21/40 | −1.616 | yes |
| 14 | cone K(1,7,7), apex 21/40 | −1.806 | yes |
| 16 | cone K(1,8,8), apex 21/40 | −1.898 | yes |
| 17 | K(9,9) | −2.197 | yes |
| 20 | cone K(1,10,10), apex 1/2 | −1.939 | yes |
| 30 | cone K(1,15,15), apex 1/2 | −1.782 | yes |
| 50 | cone K(1,25,25), apex 1/2 | −1.385 | yes |
| 100 | cone K(1,50,50), apex 1/2 | −0.853 | yes |
| 200 | cone K(1,100,100), apex 1/2 | −0.479 | yes |

**194 of the 198 dimensions from n = 3 to 200 are beaten; the four that are not are
n = 3, 4, 5, 6.** The best gain is 0.22% of the quotient, near n = 17; it then shrinks
slowly (0.048% at n = 200) but stays negative at every n computed. It is certified
again at n = 399, 600, 799, 1000 and 1599 (`results/exp048_large_n_certificates.json`):
`n × log ratio` = −0.103, −0.105, −0.106, −0.107, −0.108, so the gain decays like
0.11/n.

* **n = 7, independently.** The numerically computed Voronoi cell of the K(4,4)
  lattice (half-space intersection over all lattice vectors with coefficients in
  {−1, 0, 1}; 6902 vertices; volume 64.000000 = √det Gram) has `Iso =
  11.1277494067`, against 11.1346434054 for A_7*. The formula gives
  11.127749406634. The same at the degenerate cells of n = 3 (FCC, `3·2^(5/6)`), 5
  (K(3,3)) and 6 (K(3,4)), to 1e-9 or better. Brute-force zonotopes (determinants and
  cofactors, no tree counts): n = 7 K(4,4), n = 9 K(5,5), log ratios identical to
  seven digits.
* **Context: lattices of the second kind** (exp049, Voronoi cells computed numerically from
  the lattice, volume checked against the covolume). At n = 7: E₇ 10.4020, E₇* 10.4871,
  D₇ 10.9299, D₇* 11.0986, then the K(4,4) cut lattice 11.1277, A₇* 11.1346, ℤ⁷ 14. The
  best first-kind lattices found are far from the best lattices overall, and even D₇*
  is below them. What was settled is the first-kind question; the isoperimetric problem
  over all lattices (Open problem 7.1, for general n) is a different one.
* **The local picture** (second variation of Iso at A_n*, per unit perturbation, lattice
  class; 40 digits near the change):

  | n | standard piece | (n−1, 2) piece |
  |---|---|---|
  | 3 | 3.1178 | +1.67287 |
  | 4 | 3.3670 | +1.39893 |
  | 8 | 3.9851 | +0.65943 |
  | 12 | 4.3296 | +0.22536 |
  | **14** | 4.4531 | **+0.06752** |
  | **15** | 4.5068 | **−0.00135** |
  | 16 | 4.5560 | −0.06468 |
  | 20 | 4.7186 | −0.27471 |
  | 50 | 5.2520 | −0.97070 |
  | 100 | 5.5184 | −1.32123 |

  So A_n* is a strict local minimum for 3 ≤ n ≤ 14, and for n ≥ 15 an explicit lattice
  arbitrarily close to it does better (exact certificates: rational Selling
  parameters, `rho_01 = rho_23 = 2001/2000`, `rho_02 = rho_13 = 1999/2000`, others 1;
  54 dimensions from 15 to 1000). The affine class (weights and frame both free) loses
  its minimum at n = 14. The Hales–Song bound's own Hessian turns negative at n = 10
  (+0.00019 at n = 9, −0.00027 at n = 10), which is where Result 98's method runs out.

#### What it says

* **A_n* is not optimal among lattices of Voronoi's first kind for any n from 7 to
  200.** An explicit cut lattice of K_{m,m} (odd n) or of the weighted cone over
  K_{m,m} (even n) has a strictly smaller isoperimetric quotient, by exact
  arithmetic.
* For n ≤ 6 no start of the search ever went below A_n*. With n = 3 proved
  (Hales–Song, Cesaroni–Novaga), the answer to the second half of Open problem 7.2,
  "for which n is A_n* optimal", is conjecturally **n ≤ 6**. The first half, the
  minimiser itself, is untouched.
* A_n* is a strict local minimum up to n = 14. The better lattices are far away, on
  the boundary of the first-kind cone, which is why a local test could not see them
  before n = 15.
* The gains are small (at most 0.22%). The structure is not: the best first-kind
  lattices found are cut lattices of bipartite graphs, not the complete graph.

#### What it does not say

* Not every n > 200: certified at every n to 200 and at 399, 600, 799, 1000 and 1599; the
  gain shrinks like 0.11/n but was negative at every n computed. No proof for all n.
* For n = 4, 5, 6 the optimality of A_n* rests on 200 to 500 random starts per
  dimension, not on a proof.
* The families are certificates, not minimisers. At n = 10 and 11 (12 and 8 starts) the
  search found lattices below them: −1.44e-3 against −1.26e-3 for the cone at n = 10,
  and −2.27e-3 against −1.90e-3 for K(6,6) at n = 11, the latter a weighted 4-regular
  graph on 12 vertices that is not the cuboctahedron (+2.9e-3). The true minimisers of
  the first-kind class are unknown for every n ≥ 7, and the class is not the whole
  story: D₄ beats everything at n = 4 (Result 99), E₇ everything at n = 7.
* The certificates for n ≥ 8 rest on the Selling-parameter formula, validated here
  against independent computations for n ≤ 7 and at the degenerate (zero-parameter)
  cells of n = 3, 5, 6, 7, but not re-proved for all n.
* My search of the literature was shallow (a few web searches and the
  Cesaroni–Novaga paper's open-problem list). I found nothing stating this, which is
  not the same as it being new.

#### Grading

**A, provisional.** A statement about a published open problem that the scripts
establish for each stated n by exact arithmetic, backed at n = 7 by a Voronoi cell
computed numerically from the lattice itself. It stays provisional because the
formula is validated rather than proved for all n and the literature check was
shallow. The "strict local minimum for n ≤ 14" and "none below A_n* for n ≤ 6" halves
are numerics (**D**). A proof for all n, and the true minimisers, are what would make
it more.

`experiments/exp047_an_star_local_optimality.py`,
`experiments/exp048_first_kind_global_search.py`, `experiments/exp049_known_lattices_voronoi.py`,
`tests/test_an_star_local_optimality.py`, `tests/test_first_kind_global_search.py`,
`tests/test_known_lattices_voronoi.py`, `results/exp047_an_star_local_optimality.json`,
`results/exp048_first_kind_global_search.json`,
`results/figures/exp047_an_star_curvature.png`,
`results/figures/exp048_first_kind_beats_a_n_star.png`.


### Result 101 — the Frank–Kasper rivals of Weaire–Phelan, relaxed with the cell free: none beats it, and among the Frank–Kasper phases the cost rises as the mean face count falls

**In plain words.** The best known foam, Weaire–Phelan, has the geometry of a real
crystal structure called A15, the structure of the superconductor Nb₃Sn: each of its
eight cells per cube surrounds one atom of the crystal. A15 belongs to a family of
metal crystal structures (Frank–Kasper), so ten structures, A15 itself and nine
rivals, were turned into foams, each allowed to settle to its least surface with the
cell shape free, and compared. None of the nine beats Weaire–Phelan, and the order
matches the published one. That is support for Weaire–Phelan being the best, not a
proof, and it surveys known structures rather than searching for new ones.

**The question.** Weaire–Phelan is the soap-film version of one crystal structure,
A15, a member of the *Frank–Kasper* family: the tetrahedrally close-packed structures
of metallurgy, whose Voronoi cells have 12, 14, 15 or 16 faces, all pentagons and
hexagons, with four cells at every vertex. They are the natural place to look for
something better.

What the literature has:
* Phelan: σ and H beat Kelvin but lose to Weaire–Phelan.
* Reddy et al., PNAS 2018: P also beats Kelvin; Z, μ, δ, pσ, M, C14 and C15 do not.
  They fixed the periodic cell at the crystal's lattice ratios.
* Cox et al., J. Phys. Condens. Matter 2017: quasiperiodic Frank–Kasper approximants
  come close to Weaire–Phelan from above.
* Oudet (Exp. Math. 2011): a Γ-convergence search with no initial guess, in a periodic
  *cube* with 8–20 cells, finds Weaire–Phelan best.

#### Built — `experiments/exp043_kelvin_search.py`, 22 tests

* **Structures from crystal data.** Ten: A15, σ, Z, μ, P, δ, the Laves polytypes C14,
  C15 and C36, and α-Mn (χ), which is not Frank–Kasper and serves as a control. Each is
  generated from space-group generators and its asymmetric unit, with coordinates from
  the AFLOW prototype library and the Crystallography Open Database; group closures and
  Wyckoff multiplicities are checked and centred cells are reduced to primitive ones.
* **A census before relaxing.** Every Frank–Kasper foam has only pentagons and hexagons,
  the expected 12/14/15/16 face counts, and four cells at every vertex.
  * **One database error found.** COD 2310313 (the P phase) lists its cell edges in an
    order that does not fit its own coordinates: the foam then has 9- to 20-face
    cells. The paper's order (9.070, 16.983, 4.752 Å) gives the Frank–Kasper foam.
  * **The R phase was dropped.** Its refined, disordered coordinates give 21
    quadrilateral faces, so it is not the Frank–Kasper foam.
* **Relaxation.** The exp042 relaxer with equal volumes and the periodic box free,
  at three mesh levels, Richardson-extrapolated; the cost is normalised by the cells'
  actual mean volume, which removes the first-order bias of residual volume errors.
  Against the published Kelvin and Weaire–Phelan values: 2e-5 or better; the scatter
  between two orderings of the same cells is 4e-6.
* **A scan of single-cell foams.** 24 random lattices, each giving the Voronoi foam with
  one cell per lattice point (generically the 14-faced truncated-octahedron type), relaxed
  with the box free.

#### Measured

| structure | faces per cell | cost | vs Weaire–Phelan | vs Kelvin | levels |
|---|---|---|---|---|---|
| **A15 (Weaire–Phelan)** | 13.5000 | **5.28834** | 0 | −0.338% | 1–3 |
| σ | 13.4667 | 5.29420 | +0.111% | −0.227% | 1–3 |
| P | 13.4286 | 5.30397 | +0.296% | −0.043% | 1–3 |
| Kelvin (BCC) | 14.0000 | 5.30626 | +0.339% | 0 | 1–3 |
| Z | 13.4286 | 5.30669 | +0.347% | +0.008% | 1–3 |
| δ | 13.4286 | 5.30847 | +0.381% | +0.042% | 1–3 |
| χ (α-Mn, control) | 13.5172 | 5.31195 | +0.446% | +0.107% | 1–3 |
| μ | 13.3846 | 5.31394 | +0.484% | +0.145% | 1–3 |
| C15 | 13.3333 | 5.32420 | +0.678% | +0.338% | 1–3 |
| C14 | 13.3333 | 5.32420 | +0.678% | +0.338% | 1–3 |
| C36 | 13.3333 | 5.32421 | +0.678% | +0.338% | 1–3 |

(The sphere is 4.83598. All ten are extrapolated from three mesh levels. The third level
of P took 2 hours on one core and that of χ 51 minutes; neither moved the cost by more
than 1e-5.)

![Frank–Kasper foams](results/figures/exp043_frank_kasper_costs.png)

* **Single-cell foams.** All 24 relaxations end at cost 5.306875–5.306881 (level 2), with
  the final lattice within 5.5e-5 of body-centred cubic: every one-cell foam flows to
  Kelvin's curved foam.
* **Published values reproduced.** A15 and Kelvin to 1e-6 relative, σ to 7e-6, P to 2e-5.

#### What it says

* **No Frank–Kasper foam among the ten beats Weaire–Phelan**, and the ranking is the
  published one: A15 < σ < P < Kelvin < Z < δ < μ < the Laves phases.
* **Among the Frank–Kasper phases the cost rises as the mean face count falls**
  (A15 13.5, σ 13.467, P/Z/δ 13.429, μ 13.385, Laves 13.333). Kelvin (14 faces) and
  χ (not Frank–Kasper) do not follow that line.
* **The three Laves polytypes cost the same to 1e-5** (5.32420, 5.32420, 5.32421).
* **Kelvin's foam is the attractor of the one-cell foams** in this scan: 24 of 24
  random starts. That is numerical evidence for the curved companion of Hales–Song's
  theorem, not a proof, and the starts share one combinatorial type.

#### Grading

**D** by the rubric: a confirmation of published rankings with a free box and a
careful census, plus three small extras (the Laves polytype C36, the α-Mn control, and
the P-phase database inconsistency). It does not touch the open question; it
narrows where an answer would not be.

`experiments/exp043_kelvin_search.py`, `tests/test_kelvin_search.py`,
`results/exp043_kelvin_search.json`, `results/figures/exp043_frank_kasper_costs.png`.


### Result 102 — a random search for foams below Weaire–Phelan: 96 starts, 48 relaxed with the cell free, nothing below 5.2883

**In plain words.** Result 101 took known crystal structures and asked which makes the
best foam. This one asks the other question: if we do not tell the computer any crystal
structure, but start from random arrangements of 2 to 14 cells in a repeating box (and
from slightly shaken copies of Weaire–Phelan, in boxes of 8, 16 and 32 cells), and let
each one settle to the least surface with equal cell volumes, does anything beat
Weaire–Phelan? No. Every start that settled cleanly ended at Kelvin's foam, at
Weaire–Phelan, or at something worse. Random starts find Weaire–Phelan unaided, which
is a mild confirmation that it is a strong attractor, but the search is small and weak
beyond about 9 cells, so this narrows nothing in a way the literature has not already.

**The question.** Item 1(b) and (c) of the Kelvin list: random equal-volume starts in
periodic boxes of 2 to 14 cells, and decorations (here: supercells) of Weaire–Phelan.
Oudet (Exp. Math. 2011) ran a much stronger search of this kind (8 to 20 cells, a
Γ-convergence method, no initial guess) and found Weaire–Phelan best; this is a small,
fully reproducible version that uses the exp042 relaxer, so that the coverage is stated
with the same machinery that produced Result 101.

#### Built — `experiments/exp050_random_foam_search.py`, 3 tests

* **Screen.** For each cell count n from 2 to 14, six random starts (seeds in a random
  box); and for the supercells 1×1×1, 2×1×1 and 2×2×1 of the Weaire–Phelan point set (8,
  16, 32 cells), six starts each with Gaussian noise of 0.03 lattice units. Each is
  hill-climbed for 1500 steps (single-seed moves, whole-set jitter, box shears) on the
  flat periodic-Voronoi cost `2A/(n V^(2/3))` times `(1 + 4 CV²)`, where CV is the
  coefficient of variation of the cell volumes. The penalty matters: the relaxation that
  follows forces equal volumes, so a start whose Voronoi cells already have nearly equal
  volumes is the right one to hand it. 96 climbs in all.
* **Relax.** The three best screened starts per group (48 in all) are triangulated at
  mesh levels 1 and 2, relaxed with every cell at the same volume and the box free
  (exp042), the cost taken against the actual mean volume as in Result 101, and
  Richardson-extrapolated.
* **A bug found on the way, and fixed.** The relaxer's volume penalty is absolute, so a
  foam with small cells collapsed (cost 1e-23, volume error 1.0) when the A15 point set
  was handed over in a unit cube of 8 cells. The script now rescales every start to unit
  mean cell volume first; a test covers it. Weaire–Phelan then returns 5.28884 at
  level 1, as in Result 101.
* **Running it.** Every job is cached in `results/raw/exp050/` (gitignored), because the
  cloud container restarted twice during the run; each job is deterministic in its seed, so the numbers below do not depend
  on where the restarts fell. Worker processes must be started with
  `OMP_NUM_THREADS=1`: with the default thread pools the load average was 15 on 4 cores.

#### Measured (`results/exp050_random_foam_search.json`, figure `results/figures/exp050_random_foam_costs.png`)

| outcome | cost (extrapolated) | starts | where |
|---|---|---|---|
| **Weaire–Phelan** (faces per cell 12:2, 14:6 per 8 cells, all vertices four-fold) | 5.28832–5.28834 | **11** | 5 of 6 at n = 8 (3 perturbed, 2 random); 3 of 3 at 16 cells; 3 of 3 at 32 cells |
| **Kelvin** (all cells 14-faced) | 5.30625–5.30626 | 23 | all 18 at n = 2 to 7; 1 of 3 at n = 8; 3 of 3 at n = 9; 1 of 3 at n = 12 |
| neither | 5.3115–5.3450 | 14 | all at n = 10 to 14 |
| **below Weaire–Phelan** | | **0** | |

* The two known values are reproduced: Weaire–Phelan 5.28832 against the published 5.2883
  and Result 101's 5.28834; Kelvin 5.30625 against 5.30626. The spread between starts
  that reach the same foam is 1.5e-5 (Weaire–Phelan, all sizes) and 4e-6 (Kelvin).
* **Random starts find Weaire–Phelan unaided**: two of the three best-screened random
  starts with 8 cells, which end with the A15 face counts 12:2, 14:6.
* **The perturbed Weaire–Phelan supercells all return to it**, at 16 and at 32 cells:
  the noise of 0.03 lattice units, plus a free box, does not take it anywhere cheaper.
* **From 10 cells on the search stops finding crystals.** The 14 starts that reached
  neither foam are higher-cost local optima: 5.3186 (twice, n = 10, all cells 14-faced,
  so a rival Kelvin-type arrangement that is not body-centred cubic, +0.23% above
  Kelvin), 5.3115 to 5.3450 elsewhere, with 12- to 16-faced cells. All of them have four
  cells at every vertex in the screened Voronoi foam, as Plateau asks.
* The relaxations that count: volume errors at the final level are at most 2.6e-4 for
  the Weaire–Phelan group and 4.8e-4 overall (one n = 13 start, cost 5.328); the cost is
  normalised by the actual mean volume, so the effect on the extrapolated values is
  second order and does not touch any statement above.

#### What it does not say

* **Coverage is small and uneven.** Six starts per size, three relaxed; 1500 climbing
  steps. Sizes 2 to 9 are exhausted in the sense that everything ends at Kelvin or
  Weaire–Phelan; sizes 10 to 14 are not: there the search finds worse minima, so it
  would not find a rare good structure if one lived there.
* **No topology changes.** The relaxer moves vertices but never flips an edge, so a start
  stays in the basin of its Voronoi topology. A foam that is not a Voronoi foam of any
  seeds, or that needs a T1 move to reach, is outside this search.
* **Known cheap-looking crystals were not found:** the C15 foam (6 cells per primitive
  cell), Z (7) and C14 (12) never appeared. All three cost more than Kelvin (Result 101,
  5.3067 to 5.3242), so a search that ranks starts by flat cost would not prefer them.
  That is a statement about this screen, not about their basins.
* **Oudet's search is stronger**: 8 to 20 cells with a method designed for the global
  problem, in a cube rather than a free box. This result supports his conclusion for
  small n and a different method; it does not extend it.

#### Grading

**D** by the rubric: a negative search with stated coverage, reproducing two known
values and finding Weaire–Phelan from random starts. It does not touch the open
question. The one concrete by-product is the scale bug in the relaxer, now documented
and tested; any caller passing a small cell to `exp042.relax` should rescale first.

`experiments/exp050_random_foam_search.py`, `tests/test_random_foam_search.py`,
`results/exp050_random_foam_search.json`, `results/figures/exp050_random_foam_costs.png`.


### Result 103 — the crystal foams of Result 101 are not saddles: shaken by noise, in the cell and in the doubled cell, all seven relax back to their symmetric cost

**In plain words.** Result 101 relaxed every crystal foam from its perfectly symmetric
shape. A gradient method that starts on a symmetric configuration stays symmetric, so a
foam that is really a saddle (balanced like a pencil on its tip, with a lower foam one
tiny push away) would still come out at its symmetric value and look like a minimum.
Here each foam is shaken (every seed moved at random by 3% of the cell size), once in its
own repeating cell and once in a cell doubled along one direction, and allowed to settle
again with the box free. All seven come back to the symmetric cost to within 1e-5 or
better, and none comes back lower than 2.5e-6, which is the size of the relaxer's own
convergence error. Shaking harder (two larger noise amplitudes, 112 shaken runs in all)
changes nothing: no run ends below the symmetric foam, and the runs whose starting
topology was altered by the noise all end *higher*. So the costs of Result 101 are costs of
local minima, at least for every deformation that repeats on the cell or on twice the cell.
It narrows nothing about
whether Weaire–Phelan is optimal; it removes one way in which the ranking of Result 101
could have been wrong.

**The question.** Is each of A15 (Weaire–Phelan), Kelvin, C15, Z, δ, C14 and μ a minimum of
the relaxed area at equal volumes, or a saddle that the symmetric start could not leave?

#### Built — `experiments/exp051_foam_stability.py`, 2 tests

* Each foam's seeds are shaken by independent Gaussian noise of standard deviation
  0.03 × (cell volume)^(1/3) per coordinate (rms displacement 0.05 cell lengths), in the
  primitive cell and in the cell doubled along the first box vector (twice the cells), two
  seeds each: 4 shaken runs per structure, plus the unshaken run. Every run is relaxed at
  mesh level 1 with the box free, and the cost is taken against the actual mean volume as
  in Results 101 and 102.
* **The topology is preserved by this noise**, which is what makes the comparison a
  stability test: for all 28 shaken starts the census of faces per cell and the vertex
  valence equal those of the unshaken foam (times 2 for the doubled cells), all vertices
  four-fold. The relaxer never flips an edge, so this is stability against smooth
  deformations of the foam, which is the relevant notion because no edge is anywhere
  near zero length.
* `lower_by` = (unshaken cost) − (shaken cost). A saddle would show a positive `lower_by`
  well above the convergence error; the threshold used is 5e-6 (relative 1e-6).

#### Measured (`results/exp051_foam_stability.json`)

| foam | cells in primitive cell | unshaken cost (level 1) | shaken runs end lower by at most | shaken runs end higher by at most |
|---|---|---|---|---|
| A15 (Weaire–Phelan) | 8 | 5.288845 | 1.8e-6 | 9.0e-6 (doubled cell; volume error 3.3e-4, not fully settled) |
| Kelvin | 2 | 5.308741 | 0 | 7e-12 |
| C15 | 6 | 5.324454 | 0 | 9e-10 |
| Z | 7 | 5.307079 | 3.6e-7 | 1.0e-7 |
| δ | 56 | 5.308901 | 0 | 5.4e-6 |
| C14 | 12 | 5.324454 | 0 | 6e-10 |
| μ | 13 | 5.314236 | 2.5e-6 | 5.3e-6 |

* **No foam ends lower by more than 2.5e-6**, half the threshold, and the shaken runs
  differ from the unshaken one in both directions (A15, Z and μ end slightly lower in the
  primitive cell and slightly higher in the doubled cell), as convergence noise does. The
  volume errors of these relaxations are 1e-9 to 2e-5, and 3.3e-4 for the one A15 run that
  ends 9e-6 higher. No run failed or stalled.
* **Kelvin, C15 and C14 return to the same cost to 1e-9 or better**, from both cells and
  both seeds. A15, Z, δ and μ return to 1e-6 to 1e-5; these are the foams with more
  internal freedom (free coordinates), and the spread is the relaxer's tolerance, not
  a second minimum.
* Among these seven foams, the smallest gap in the ranking of Result 101 (Kelvin below Z
  by 0.0004, extrapolated) is 40 times the largest difference seen here, and A15 below
  the next foam in this list by 0.018 is 2000 times it.

#### Shaken harder (`results/exp051_noise0.08.json`, `results/exp051_noise0.15.json`)

The same test with noise 0.08 and 0.15 (rms displacement 0.14 and 0.26 cell lengths), three
seeds per cell. At these amplitudes the Voronoi start can change topology (an edge shrinks
and flips, which shows as a 13-faced cell where the foam had none), and the relaxer cannot
flip it back. Each run is classified by whether its start has the faces-per-cell census of
the unshaken foam (times 2 in the doubled cell).

| noise | shaken runs | start keeps the topology | lowest cost vs the symmetric foam (topology kept) | highest (topology kept) | start changes topology | their cost above the symmetric foam |
|---|---|---|---|---|---|---|
| 0.03 | 28 | 28 | 2.5e-6 below | 9.0e-6 above | 0 | n/a |
| 0.08 | 42 | 33 | 1.7e-6 below | 2.2e-5 above | 9 (A15 3, C15 1, δ 5) | 4.5e-4 to 6.0e-3 |
| 0.15 | 42 | 12 | 1.5e-6 below | 2.0e-5 above | 30 | 5.4e-3 to 6.7e-2 |

* **None of the 112 shaken runs ends below its symmetric foam by more than 2.5e-6.**
* **Every run whose topology the noise altered ends higher**, by 4.5e-4 at least; nothing
  better than the symmetric foam lives next door in the sense that this relaxer can reach.
* **Kelvin keeps its topology at every amplitude** (12 of 12 runs at 0.08 and 0.15) and returns
  to the same cost to 1e-11; Z, C14 and μ keep it at 0.08 (C15 in 5 of 6 runs); A15 and δ lose it first.
  The last observation is a statement about how soft the Voronoi topology is, not about cost.

#### What it does not say

* **Only two kinds of mode were excited**: those that repeat on the primitive cell, and
  those that repeat on the cell doubled along the first box vector. An instability with a
  longer wavelength (period 3 or more, doubling along the other two axes, or incommensurate)
  would not show. The complete test is the Hessian at every Bloch wave vector of the
  Brillouin zone; it needs a second-derivative relaxer that this repository does not
  have.
* **Weak instabilities could hide.** A mode with curvature so small that the descent is
  slower than the stopping tolerance leaves the cost within the 5e-6 band. The test
  excludes saddles with a descent of at least that size for the noise used.
* **Few seeds**: two per cell at noise 0.03, three at 0.08 and 0.15. It is a stability test,
  not a search: it does not look for other minima.
* **σ, P, χ and C36 were not tested** (24 to 58 cells in the primitive cell, so 48 to 116
  in the doubled cell, which was not worth the time at mesh level 1); their costs in
  Result 101 are untouched by this check.
* The cost is level 1 (no Richardson extrapolation), compared with the level-1 cost
  of the unshaken foam, so the discretisation error cancels to first order in the
  comparison.

#### Grading

**D**: a confirmation with a stated resolution, removing one way in which Result 101's
ranking could have been artefactual. Nothing about the open question.

`experiments/exp051_foam_stability.py`, `tests/test_foam_stability.py`,
`results/exp051_foam_stability.json`, `results/exp051_noise0.08.json`, `results/exp051_noise0.15.json`.


### Result 104 — one cell per lattice point: 402 random lattices relaxed with curved faces all end at Kelvin's foam, none below it

**In plain words.** Hales and Song proved that among flat-faced cells that tile space by
translation, the truncated octahedron is the best. Whether Kelvin's foam, whose faces are
slightly curved, is still the best among *curved* foams with one cell per lattice point is
open. This is the numerical companion. 402 lattices were drawn at random, from round ones
to extremely skewed ones (Selling parameters up to 96,000 times apart); each one's cell
was relaxed with curved faces and the lattice free to change. Every one ended at Kelvin's
foam, 5.30626: 377 in a single pass, and the other 25 after a restart from the relaxed
lattice, because their first finer-mesh relaxation stalled from the skewed start. None
went lower. That is evidence for the curved Kelvin conjecture in this class, not a proof.

**The question.** Item 2 of the Kelvin list: take lattices of Voronoi's first kind (in three
dimensions every lattice is one) with random Selling parameters, relax the one-cell
Voronoi foam with curved faces and the lattice free, and check that everything lands at or
above 5.3063.

#### Built — `experiments/exp052_single_cell_foams.py`

* A lattice is given by six Selling parameters `ρ_ij ≥ 0` (i < j in 0..3) of an obtuse
  superbase `b_0 + b_1 + b_2 + b_3 = 0`, `b_i · b_j = −ρ_ij`; the basis is the Cholesky factor
  of the Gram matrix of `b_1, b_2, b_3`. Parameters `ρ_ij = exp(σ z)` with z standard normal,
  100 lattices at each spread σ = 0.4, 1.0, 1.8, 2.6, plus the body-centred lattice (all
  `ρ = 1`) and a near-face-centred one (`ρ = 1, 1, 1, 1, 0.02, 0.02`).
* The one-cell periodic Voronoi foam of each lattice, relaxed with exp042's relaxer
  (curved faces, box free, mesh levels 1 and 2, Richardson extrapolation `(4c₂ − c₁)/3`)
  through exp050's `relax_start`, so the scale is fixed as in Result 102.

#### Measured (`results/exp052_single_cell_foams.json`, `results/exp052_restarted_outliers.json`)

| spread σ | lattices | Kelvin in one pass (±2e-4) | stalled at level 2, ended higher | highest extrapolated cost |
|---|---|---|---|---|
| body- and face-centred | 2 | 2 | 0 | 5.3063 |
| 0.4 | 100 | 100 | 0 | 5.3063 |
| 1.0 | 100 | 99 | 1 | 5.3125 |
| 1.8 | 100 | 93 | 7 | 5.3514 |
| 2.6 | 100 | 83 | 17 | 5.3508 |
| **all** | **402** | **377** | **25** | |

* **The lowest cost is 5.306251** against Kelvin's 5.30626: no lattice ends below it (the
  threshold was 2e-5).
* **All 402 runs have the same level-1 cost, 5.308741190855 to 5.308741190896** (spread 4e-11),
  the Kelvin value of Results 101 and 103 on the same mesh. So at level 1 every start,
  skewed or not, relaxes to the one foam.
* **The 25 that ended higher are an artefact of the finer mesh, not other minima.** Their
  level-2 relaxation stalled (volume errors up to 1.7e-4, extrapolated costs 5.3066 to
  5.3514), all from lattices with Selling ratios of at least 49 (median 940). Restarted
  from the relaxed level-1 lattice instead of the skewed one, all 25 converge to 5.306256 to
  5.306258, within 1.5e-6 of each other. (The same restart was not needed for the other 377.)

#### What it does not say

* **It is not a proof, and only deformations of Voronoi cells are sampled.** Every start is
  the Voronoi cell of a lattice, a truncated octahedron combinatorially, and the relaxer
  cannot change topology (no T1 moves). A curved-face cell of another combinatorial type
  that tiles by translation is not covered. Degenerate Voronoi cells (rhombic dodecahedron,
  hexagonal prism, cube) have vertices where more than four cells meet and are limits of
  this family; a curved foam of one of those types would need vertex opening, which this
  run does not do.
* Selling parameters beyond a ratio of about 1e5 were not sampled; the sampling is log-normal,
  not exhaustive.
* The statement is about one cell per lattice point. Two or more cells per lattice point is
  the whole of Results 101 to 103 and the search below.

#### Grading

**D**: a numerical confirmation of an expected statement (every lattice relaxes to Kelvin),
the curved companion to Hales and Song. The one point of substance is the diagnosis of the
25 outliers; nothing here touches the open question about Weaire–Phelan.

`experiments/exp052_single_cell_foams.py`, `results/exp052_single_cell_foams.json`,
`results/exp052_restarted_outliers.json`.


### Result 105 — a census of crystal-symmetric foams: every combination of up to three Wyckoff orbits (at most 16 cells) in all 230 space groups, run twice, nothing below Weaire–Phelan

**In plain words.** Result 102's random starts stop finding crystals from about ten cells.
This result searches the other way, with symmetry, as crystal-structure prediction does:
pick a space group, put the cell centres on a few of its Wyckoff orbits (the families of
positions the symmetry allows), choose the cell sizes so that every cell has exactly the
same volume, and optimise only the few free numbers (lattice parameters and free
coordinates). All 38,246 combinations of up to three orbits with at most 16 cells per
primitive cell, in all 230 space groups, were run (45.7 CPU-hours), and then run again with
other random numbers, to measure what one pass misses. The census finds Weaire–Phelan,
Kelvin, Z and the Laves C14 and C15 foams without being told, ranks Weaire–Phelan first,
and relaxes every distinct structure under flat cost 5.33 with curved faces: nothing goes
below Weaire–Phelan's 5.2883. One family sits between Kelvin and the σ phase: 14 cells per
period, 13- and 14-faced, curved cost about 5.3035. A literature search says it is very
probably the foam Gabbrielli found in 2009; it is not claimed as new.

**Correction, added the same day (18 Dec, evening).** This census could not represent a
structure whose lattice has an axis ratio beyond 3 : 1 in the conventional cell of its space
group: the lattice parameters were squashed to ratios between 1/3 and 3 (the `tanh` clip in
`build_box`). Result 106 found this when calibrating the optimiser on the Frank–Kasper
phases with more than three orbits: μ (hexagonal axes, c/a = 5.4) and the Laves phase C36
(c/a = 3.3) were never reached, in 202 restarts; with the range widened to 1 : 20 they are
(C36 in 82 of 118 restarts, μ in 15 of 86). In this census, 22–25% of the best structures in
the orthorhombic, tetragonal and hexagonal/trigonal groups, and 17% in the monoclinic,
sit at the old boundary (the best record of 8,328 of the first-pass combinations), including
costs that occur only there (5.3277, 5.3284, 5.3310, 5.3332, 5.3519). So the statements
below that depend on coverage ("one pass finds about 94%", "about 6 of an estimated 1,637
remain undiscovered") hold for structures inside that range only: two passes with the same
limit miss the same structures, so capture–recapture could not see them. The cubic groups
(no lattice parameter) are not affected. The affected combinations were run again
with the range widened (Result 106, 19 Dec): the first pass had found 83%, not 94%, of the
combinations under flat cost 5.32 (1,843 in the union of all passes, not 1,631); the re-run
added 210 descriptions of Kelvin and 2 of Weaire–Phelan and no other structure; nothing is
below Weaire–Phelan. So the claim "no structure below Weaire–Phelan in this region" stands
for the non-cubic groups within the new limits (axis ratio 20 : 1, angles 30°–150°).

**The question.** Item 1 of the Kelvin list, done with symmetry instead of random starts,
and with the coverage stated, including how much of the census a second pass would have
changed. Oudet (2011) and Result 102 search without symmetry; this searches the crystal-
symmetric foams, where all the known good foams live (Kelvin, Weaire–Phelan, the Frank–Kasper
phases).

#### Built — `experiments/exp053_symmetric_foam_search.py`, `experiments/exp054_resolution_scan.py`, 8 tests

* **The census.** Space-group operations from spglib (Hall settings), Wyckoff positions from
  pyxtal, centred groups reduced to the primitive cell. For each of the 230 groups, every
  multiset of at most three Wyckoff positions with at most 16 cells per primitive cell (a
  position with no free coordinate at most once): 1,672 combinations of one orbit, 7,884 of
  two, 28,690 of three, **38,246** in all. An orbit is accepted only if it has the tabulated
  multiplicity and number of free parameters.
* **The cells.** Laguerre (power-diagram) cells with one weight per orbit. The weights are solved
  by a damped Newton iteration until every orbit has exactly the mean volume (volume error
  below 1e-7, else the structure is not ranked). The cost is mean cell surface over mean volume to
  the 2/3, the normalisation of Results 97–104. Faces are flat, so this is an upper bound for
  the curved foam of the same topology. Only one cell per orbit is built, so an evaluation
  takes milliseconds.
* **The search.** Nelder–Mead over the lattice parameters and free coordinates (700
  evaluations at most; a 250-evaluation prescreen drops starts above 5.6), random restarts
  until the two best agree within 1e-3, at most four. Each combination has its own seed and its
  own cache file, so a container restart only repeats the job in flight.
* **The second pass** (`--replicate`): other seeds, same method, on all 9,556 combinations of
  one or two orbits, all 28,215 three-orbit combinations that had a structure, and a
  rescue run (300 start attempts, 3 restarts) for the 491 combinations that had no valid start
  the first time. `--census-compare` compares the two passes combination by combination and
  does the capture–recapture count below.
* **Curved relaxation of the survivors** (`--refine`): each distinct structure under flat
  cost 5.33 (distinct = same flat cost to 2e-5, same face counts, same cell count) is turned
  into a foam, triangulated at mesh levels 1 and 2, relaxed with equal cell volumes and the cell
  free (exp042's relaxer), and Richardson-extrapolated. A symmetric Laguerre optimum can have
  vertices where six cells meet; the relaxer cannot start from those, so the sites are
  shaken (noise 2e-3, four shakes, lowest kept).
* **One structure looked at in detail** (`exp054_resolution_scan.py`): 200 shakes of the
  14-cell family below, each relaxed, grouped by combinatorial type.

#### Measured

**Coverage and calibration** (first pass; `results/exp053_census_report.json`).

| orbits | combinations | structure found | flat cost below 5.32 | below 5.40 | below 5.60 |
|---|---|---|---|---|---|
| 1 | 1,672 | 1,672 | 281 | 366 | 499 |
| 2 | 7,884 | 7,868 | 627 | 1,058 | 2,431 |
| 3 | 28,690 | 28,215 | 623 | 1,729 | 7,089 |
| **all** | **38,246** | **37,755** | **1,531** | **3,153** | **10,019** |

The 491 without a structure had no start with converged weights in 40 attempts times up to
four restarts (63 groups; 118 of the 1,725 combinations in cubic groups). The rescue pass
found a structure for 253, all at cost 5.683 or above; 238 (0.6%) stay without. A further
205 have a structure with volume error above 1e-7 (all costs 6.47 or more) and are not
ranked. No error occurred in any job.

| known foam | space group, orbits, cells | flat cost | combinations (both passes) | groups | restarts that reach the best |
|---|---|---|---|---|---|
| Kelvin (bcc) | Im-3m, 1, 2 | 5.31474 | 1,518 | 194 | 0.80 |
| Weaire–Phelan (A15) | Pm-3n, 2, 8 | **5.29695** | 63 | 28 | 0.76 |
| Z | P6/mmm, 3, 7 | 5.31229 | 27 | 16 | 0.85 |
| Laves C14, C15 | P6₃/mmc 3, 12; Fd-3m 2, 6 | 5.32790 | 63 (first pass) | 35 | 0.68 |

All five foams of the Result 101 list that fit inside the census (at most three orbits, at
most 16 cells) were found without being given. The other six do not fit: σ (P4₂/mnm, 5
orbits, 30 cells), μ (R-3m, 5, 13), χ (I-43m, 4, 29), C36 (P6₃/mmc, 5, 24), P (Pnma, 12, 56)
and δ (P2₁2₁2₁, 14, 56).

**What a second pass changes** (`results/exp053_replicate_e2k2.json`, `_e2k3.json`; the
same combinations run with other seeds; capture–recapture: if one pass finds n₁ of the
combinations below a cost, the other n₂, and both m, then n₁n₂/m estimates how many there are).

| combinations with minimum flat cost below | first pass | second pass | both | estimated total | found by at least one | missed by both |
|---|---|---|---|---|---|---|
| 5.30 (Weaire–Phelan) | 60 | 60 | 57 | 63.2 | 63 | 0.2 |
| 5.32 | 1,531 | 1,539 | 1,439 | 1,637 | 1,631 | **6** |
| 5.40 | 3,153 | 3,119 | 2,932 | 3,354 | 3,340 | 14 |
| 5.60 | 10,019 | 10,041 | 9,386 | 10,718 | 10,674 | 44 |

(37,771 combinations run twice.) One pass alone finds about 94% of the combinations in every
band from 5.30 to 5.60. Across all combinations the agreement is much lower: the two
passes give the same minimum (within 1e-3) for 81% of the combinations of one or two orbits
and 59% of those of three, and the second pass gives a lower minimum in 9.5% and 19.8%
respectively; the disagreement is almost all in the rugged, high-cost combinations, which
the question does not need.
* **The second pass found nothing new under 5.32.** It reached a cost under 5.32 in 100
  combinations where the first pass was above or without a structure: 3 Weaire–Phelan, 94
  Kelvin (5.3147–5.3148) and 3 at 5.3151 (the 14-cell family or sg 166 `129`, both below); and the first pass reached it
  where the second did not in 92 (3 Weaire–Phelan, 1 Z, the rest Kelvin). No distinct
  structure appeared that was not already in the first pass.
* The same combination often gives different minima. A likely cause is the stopping rule: two
  restarts that agree within 1e-3 end the search, even at a local minimum.

**Which structures** (flat cost → curved after relaxation; `results/exp053_census_refined.json`,
figure `results/figures/exp053_census_flat_vs_curved.png`). 64 distinct structures lie under
flat cost 5.33. 60 relaxed cleanly; 3 gave an invalid mesh (extrapolated cost 0.85, 3.6, 4.4,
vertices of valence 2, 3 or 5: sg 2 `s2`, sg 11 `s14`, sg 43 `s0`; each has flat cost equal to
that of a Kelvin copy or sibling that relaxed correctly) and one failed (sg 59 `74`, singular
matrix). Mesh construction failures are not results and are excluded. (Result 111: the cause was in
my code and the five are redone: the three invalid meshes give Kelvin's 5.30625 and the failed one
5.31143.)

| structure | flat | curved | cells | structures |
|---|---|---|---|---|
| **Weaire–Phelan** (A15) | 5.29695 | **5.28832–5.28833** | 8, 16 | 5 |
| the 14-cell family below | 5.31505 | 5.30461 – 5.30493 (levels 1–2, four shakes); **5.3035** after the 200-shake scan and a third level, below | 14 | 3 |
| Z | 5.31229 | 5.30669 | 7, 14 | 2 |
| Kelvin, and structures that relax to it | 5.31474 – 5.32774 | 5.30625 – 5.30629 | 1 – 16 | 40 |
| new local structure types | 5.32699 – 5.32845 | 5.31434, 5.31526, 5.31598, 5.31599 | 12, 6, 16, 8 | 4 |
| Laves C14/C15 | 5.32790 | 5.32420 – 5.32421 | 6, 12 | 6 |

* **Reproduced.** Weaire–Phelan 5.28832–5.28833 against Result 101's 5.28834, Kelvin
  5.30625–5.30629 against 5.30626, Z 5.30669 against 5.30669, Laves 5.32420 against 5.32420.
* **Eight structures with a flat cost above Kelvin's relax to Kelvin** (flat 5.31511 to 5.32774:
  sg 166 `129`, sg 15 `24`, sg 10 `546`, sg 2 `50` and `61`, sg 5 `10`, sg 66 `247`, sg 22
  `232`). The flat ranking is a screen, not the answer; the relaxation decides.
* **Nothing is below Weaire–Phelan in the flat ranking either**: the lowest flat cost over both
  passes is Weaire–Phelan's 5.29695, 0.0153 below the next structure (Z).

**The 14-cell family** (`results/exp054_scan_159_10.json`, `results/exp053_variant_sg159.json`).
Flat cost 5.31505, found in 14 combinations of 10 space groups (158, 159, 163, 165, 175,
177, 184, 188, 190, 192; one structure, seen through different subgroup settings), 14
cells per primitive cell, cells of 13 and 14 faces before resolution. Its symmetric
Laguerre optimum has four vertices where six cells meet.
* 200 random shakes of the sites (noise 2e-3) gave 200 four-valent foams of **13
  combinatorial types**; the up-to-81 ways to open the four six-fold vertices that exist were
  sampled, not enumerated. Level-1 costs of the types: 5.304498 (43 of the 200 shakes),
  5.305840 (62), 5.305895 (7), 5.306029 (22), …, up to 5.307812.
* The best type, relaxed at levels 1, 2 and 3: 5.304498, 5.303643, 5.303516; Richardson 5.303358
  (levels 1–2) and 5.303473 (levels 2–3). **Curved cost 5.3035 ± 0.0001**: below Kelvin
  (5.30626) and Z (5.30669), about 5e-4 below P (5.30397, a difference of a few extrapolation
  errors), above σ (5.29420) and Weaire–Phelan (5.28834).
* Its cells: 82 vertices and 96 faces, 14 cells of which 4 have 13 faces and 10 have 14
  (mean 13.71); 8 quadrilateral, 68 pentagonal and 20 hexagonal faces; **four distinct cell
  shapes** (pentagons, hexagons, quadrilaterals per cell: 4 cells with 13 faces: 10, 2, 1; 4
  with 14 faces: 8, 4, 2; 4 with 14: 10, 3, 1; 2 with 14: 12, 2, 0). The smallest face has
  area 0.076 against a median of 0.38 and the shortest edge 0.23 against 0.46, so no edge is
  about to collapse in the relaxer's fixed topology.
* **Literature.** Gabbrielli, *A new counter-example to Kelvin's conjecture on minimal
  surfaces*, Phil. Mag. Lett. **89** (2009) 483–491, found with a Swift–Hohenberg method
  a periodic foam of polyhedra with 13 and 14 faces, four different shapes, with
  quadrilateral, pentagonal and hexagonal faces, with less area than Kelvin's and not less
  than Weaire–Phelan's. The structure above matches that description in every feature the
  abstract states. The pages I could read give no cell count, area or space group, so the
  identification is **qualitative**; the likely reading is that the symmetric census
  rediscovered Gabbrielli's foam. It is a calibration success, not a discovery.
* The quasi-crystalline foams of Cox, Graner, Mosseri and Sadoc (arXiv:1610.09286) are
  built from dodecagonal tilings, are periodic in one direction only, and "failed to find
  a quasicrystalline foam with a lower surface area than W-P"; their cost values (Kelvin
  about 5.306, Weaire–Phelan 5.288) agree with ours. They give no unit cell, so approximants
  were not tested.

#### What it does not say

* **The census is small in the dimensions that matter for Frank–Kasper phases.** At most three
  orbits and 16 cells leaves out σ, μ, χ, C36, P and δ, the very structures that sit between
  Kelvin and Weaire–Phelan in Result 101 (σ 5.2942, P 5.3040). A winner would most likely
  be a larger Frank–Kasper-like structure, so "nothing below Weaire–Phelan" is a statement
  about small crystal-symmetric foams.
* **The relaxer cannot change topology.** A foam whose best cells need a T1 move from the
  Laguerre topology, or that is not a Laguerre foam of any symmetric point set at all, is
  not reached. Both Kelvin's foam and Weaire–Phelan are Voronoi foams; nothing says the
  optimum must be.
* **Two passes are not a proof of exhaustiveness.** The capture–recapture count assumes the
  passes are independent. Combinations that are hard for one seed are probably hard for the
  other, so the 6 missed combinations under 5.32 is a lower bound. A structure found in one
  combination only could be missed in both passes (the known ones appear in 14 to 1,518
  combinations each, so they would not be). 238 combinations (0.6%) never produced a start.
* **The flat cost is only a screen.** Structures above flat 5.33 were not relaxed. The largest
  drop from flat to curved cost among the known foams is 0.0164 (P), so a structure beating
  5.2883 would need flat cost under about 5.305 with that drop; 5.33 leaves a margin of more
  than twice that, but it is a margin, not a theorem.
* **The 14-cell family:** the best type is the lowest of 200 random shakes, not the lowest of all
  topologies; the level-3 relaxation was done for one shake of the best type; the extrapolation
  error is read from two consecutive pairs of levels (about 1e-4).
* Cells on the same Wyckoff orbit are congruent by construction, so structures whose cells in
  one orbit differ (symmetry breaking in the relaxed foam) are outside the search, as is
  everything where a cell centre is not a Wyckoff point of a space group of the foam.

#### Grading

**D** by the rubric: a negative search with stated and measured coverage, a calibration
against five known foams, one rediscovery. It does not touch the open question beyond adding
the statement that no crystal-symmetric foam with at most three Wyckoff orbits and 16 cells
per primitive cell is below Weaire–Phelan, in either of two independent passes. The one
concrete by-product is the coverage measure (capture–recapture by a second pass), which
shows that a single census pass of this kind misses some of the cheap combinations (about
6% by this estimate; about 17% once the lattice range was widened, Result 106).

`experiments/exp053_symmetric_foam_search.py`, `experiments/exp054_resolution_scan.py`,
`tests/test_symmetric_foam_search.py`, `results/exp053_census_report.json`,
`results/exp053_census_refined.json`, `results/exp053_replicate_e2i.json`,
`results/exp053_replicate_e2k2.json`, `results/exp053_replicate_e2k3.json`,
`results/exp053_variant_sg159.json`, `results/exp054_scan_159_10.json`,
`results/figures/exp053_census_flat_vs_curved.png`.


### Result 106 — calibrating the census on the Frank–Kasper phases finds a flaw in it (axis ratios beyond 3 : 1 were out of reach); the corrected re-run adds 212 descriptions of Kelvin and Weaire–Phelan and nothing else

**In plain words.** Result 105 could not say whether its optimiser would find a structure
like σ, μ or the Laves phases if one were there, because those need more than three
orbits or more than 16 cells. This result tests it directly: take each known foam, give the
optimiser the space group and the orbit types that describe it, start from random numbers,
and count how often it reaches the known cost. Two of the structures, μ and the Laves
phase C36, were never reached in 202 restarts. The cause was a limit in my code, not in the
optimiser: the lattice parameters were squashed so that no axis ratio could exceed 3 : 1, and both
phases need a hexagonal c/a above 3 (μ 5.4, C36 3.3). With the limit lifted to 20 : 1 both
are found. About a quarter of the best structures of Result 105 outside the cubic groups sat
at the old limit, so those 10,596 combinations, and all 1,387 of the triclinic and monoclinic
groups, were run again. The first pass had found 83% of the combinations whose flat cost
is below 5.32, not the 94% that Result 105 estimated from two passes with the same limit. The
re-run adds 212 combinations under 5.32, 210 of them Kelvin and 2 Weaire–Phelan, and **no new
structure**: the only structures under flat cost 5.3215 anywhere in the census are still
Weaire–Phelan, Z, Kelvin and the 14-cell family. Nothing is below Weaire–Phelan.

**The question.** Does the census find what it is looking for, and how much does it miss?
Result 105 answered with capture–recapture between two passes. That count is only as good as
the independence of the passes, and two passes of one optimiser with one range of lattice
parameters share their blind spots.

#### Built — `experiments/exp055_orbit_calibration.py`, `experiments/exp055_restart_efficiency.py`, 13 tests

* **The calibration.** For bcc (Kelvin), A15, Z, C15, C14, μ, χ, C36 and σ the space group
  and Wyckoff orbit letters are read from the Result 101 coordinates with spglib (C14 needs
  a tolerance of 1e-4); the census's own job function runs the combination with random
  starts and no stopping rule. It reports the share of restarts that end within 1e-4 of the
  structure's flat cost (the hit rate), the recovery of simulated passes of four restarts with
  the census's stopping rule, the best cost reached, and whether the face histogram matches. P
  (Pnma, 12 orbits, 56 cells) and δ (14 orbits, 56 cells) were not attempted.
* **Settings as options.** The axis-ratio limit (`--clip`, default still the old 1.1 so the
  first pass can be reproduced), the monoclinic and triclinic angle range (`--angle`), the
  prescreen (`--prescreen-evals`, `--polish-above`), the start (`--best-of N`: the cheapest of
  N random starts; `--redraw`), and per-record storage of the settings. `--only trapped`
  selects the combinations whose best record sits at the old limit, `--union` takes the best
  cost per combination over several passes, `--refine --skip-refined` relaxes only
  structures not relaxed before.

#### Measured

**The calibration** (about 128 restarts per structure and setting, in four jobs; hit = within 1e-4 of the
flat cost of the known structure; "pass" = share of simulated four-restart passes that hit).

| structure (orbits, cells) | old limit 3 : 1 | limit 20 : 1 | 20 : 1, start from best of 150 |
|---|---|---|---|
| bcc, A15, Z, C15 (1–2 orbits, ≤ 8 cells) | 1.00 | 1.00 | 1.00 |
| C14 (3, 12) | 0.77 (pass 0.94) | 0.77 (0.94) | 1.00 (1.00) |
| **μ** (5, 13) | **0 of 84** | 0.17 (0.34) | 0.23 (0.59) |
| χ (4, 29) | 0.53 (0.91) | 0.53 (0.91) | 0.95 (1.00) |
| **C36** (5, 24) | **0 of 118** | 0.69 (0.97) | 0.96 (1.00) |
| σ (5, 30) | 0.33 (0.75) | 0.41 (0.84) | 0.76 (0.94) |

(`results/exp055_calibration_v1.json`, `_v2.json`, `_v2_best150.json`.) The calibration also
finds structures lower than the baselines built from the published coordinates: μ at flat 5.31847
(builder 5.32296), σ 5.30133 (5.30296), χ 5.32161 (5.32448), Z 5.31229 (5.31296), which are the
symmetric optima of the same orbits.

**The flaw's size.** Of 35,948 valid first-pass best records in the non-cubic groups, 8,510
(23.7%) have a lattice parameter at the edge of the allowed range (axis ratio of at least
2.7, the limit being 3): orthorhombic 24.6%, tetragonal 22.7%, hexagonal and trigonal 25.1%,
monoclinic 17.2%, triclinic 0.7% (the cubic groups have no lattice parameter). Costs 5.3277, 5.3284, 5.3310,
5.3332 and 5.3519 occurred only at the boundary. In the monoclinic and triclinic groups
257 of 1,243 monoclinic and 24 of 142 triclinic best records also had an angle at the
edge of the old 55°–125° range.

**The re-run** (`results/exp053_replicate_v2b.json`, `_v2c.json`, `exp053_union_v2.json`):
* **v2b**: all 10,596 combinations (at most three orbits, at most 16 cells, groups 1–194)
  whose best record in the first pass or either second pass sat at the old limit; limit 20 : 1,
  best of 150 starts, four restarts. Against the first pass: lower in 6,768, the same within
  1e-3 in 2,863, higher in 675; a structure only the re-run found: 264 (one only the first pass: 9).
  Below flat 5.32: 443 combinations against 260 in the first pass. At the new limit, one record
  of 10,570 (none of the 821 under 5.40).
* **v2c**: every combination of groups 1–15 (1,387), angle range 30°–150°, otherwise the same.
  Lower in 579, the same in 730, higher in 76. Below 5.32: 296 against 250.
* **v2a**: the first 2,965 of the 10,596 with plain starts (a partial pass, kept in the union).
* **Union over all passes** (38,246 combinations; v2b and v2c cover their own part only):

| flat cost below | combinations in the union | first pass alone | v2b (its part) | v2c (its part) |
|---|---|---|---|---|
| 5.30 | 66 | 60 (0.91) | 4 of 4 | 3 of 3 |
| **5.32** | **1,843** (was 1,631) | **1,531 (0.83)** | 443 of 482 (0.92) | 296 of 306 (0.97) |
| 5.35 | 2,458 | 2,095 (0.85) | 632 of 679 | 338 of 355 |
| 5.40 | 3,547 | 3,153 (0.89) | 821 of 897 | 457 of 465 |
| 5.60 | 11,508 | 10,019 (0.87) | 3,088 of 3,225 | 859 of 881 |

* **What the 212 added combinations are**: 210 at Kelvin's 5.3147 and 2 at Weaire–Phelan's
  5.297 (orthorhombic 92, tetragonal 84, monoclinic 32, trigonal 4; none lost). The
  structures under flat cost 5.3215 are Weaire–Phelan (66 combinations), Z (27), Kelvin (1,734) and
  the 14-cell family (16), as before.
* **Curved relaxation of the new structures** (`results/exp053_census_refined_v2.json`): 60 distinct
  structures under flat cost 5.335 in the re-runs, 30 not relaxed in Result 105 (flat 5.3148 to
  5.3349). Two failed (singular matrix), 4 gave an invalid mesh (extrapolated cost 1.7 to
  3.8, vertices of valence 2 or 3; excluded as in Result 105; redone in Result 111: 5.30625, 5.3209,
5.3186 and 5.3174; the two failures give 5.30625 and 5.32209), 24 relaxed: 2 to Kelvin
  (5.3063), 1 to 5.3143 (the "new local structure" of Result 105), 21 to 5.3165–5.3221. None is below Kelvin
  and all are far above Weaire–Phelan.

**What a restart costs.** For the re-run I chose the start as the best of 150 random
starts, because it raises the hit rate per restart. The cost was not measured against the
gain until now: `results/exp055_restart_efficiency.json` (24 restarts per structure and setting,
CPU time including the 150 starts):

| CPU seconds per hit | best of 1 | best of 20 | best of 150 |
|---|---|---|---|
| μ | 15.1 | 32.3 | 111.4 |
| σ | 12.5 | 16.2 | 31.2 |
| χ | 6.7 | 6.3 | 20.7 |
| C36 | 5.2 | 6.3 | 15.2 |

A good start is no longer abandoned at the prescreen, so every restart runs to the end:
plain restarts are 2 to 7 times cheaper per hit. v2b and v2c are valid, only about
twice as expensive as they need to have been (8.8 s per combination against 4.5 s for plain
starts on the first 46 combinations of v2b). The four-orbit tiers use plain starts and up to eight restarts.

#### What this does not say

* **Coverage after the correction is not known to the percent.** The 0.92 and 0.97 shares
  are of the union, which includes the re-runs themselves; the capture–recapture of Result 105 is
  not valid for the first pass (its blind spot is shared by the other first-limit passes). The
  best evidence for the optimiser's recall is the calibration: a four-restart pass recovers
  σ with probability 0.84 (0.94 with the best-of-150 start), χ 0.91, C36 0.97, C14 0.94, μ 0.34;
  structures of the μ kind (five orbits, 13 cells, a trigonal group) are the
  hardest and would be missed by a single pass about two times in three. Whether
  the census would find an unknown structure of that kind cannot be measured.
* **The new limits are limits too**: axis ratios to 20 : 1 and angles 30°–150° are wide
  enough for every known foam, and almost no record sits at them (1 of 10,570), but a structure
  needing more would still be missed.
* **Everything of Result 105's "does not say" remains**: flat cost as a screen, at most three
  orbits and 16 cells in the non-cubic groups, congruent cells per orbit, no topology changes.
* **The first-pass numbers of Result 105 are corrected, not replaced**: 83% where it said 94%,
  1,843 where it said 1,631. The ranking of structures is unchanged.

#### Grading

**D**: a calibration with a finding about the search itself (an unreachable region of its own
making, found by testing on structures whose answer is known), a corrected coverage claim, and
a re-run that confirms the list of structures under flat cost 5.3215. It does not touch the open
question. The by-products are the calibration set (nine known structures with orbit
combinations) and the cost-per-hit measurement, which decides the settings of the later tiers.
Four-orbit hexagonal and trigonal groups and a second cubic pass follow in Result 107.

`experiments/exp055_orbit_calibration.py`, `experiments/exp055_restart_efficiency.py`,
`experiments/exp053_symmetric_foam_search.py` (options), `tests/test_orbit_calibration.py`,
`tests/test_symmetric_foam_search.py`, `results/exp055_calibration_v1.json`,
`results/exp055_calibration_v2.json`, `results/exp055_calibration_v2_best150.json`,
`results/exp055_restart_efficiency.json`, `results/exp053_replicate_v2b.json`,
`results/exp053_replicate_v2c.json`, `results/exp053_union_v2.json`,
`results/exp053_census_refined_v2.json`, `results/exp053_census_report_c5.json`.

### Result 107 — four Wyckoff orbits in the trigonal and hexagonal groups, and a second cubic pass: 30,396 more combinations, the same structures below flat cost 5.32, nothing below Weaire–Phelan

**In plain words.** Results 105 and 106 stopped at three orbits and 16 cells outside the cubic
groups. This result goes further where the Frank–Kasper-type phases of the hexagonal and
trigonal families would sit: every combination of up to four Wyckoff orbits and up to 30
cells per primitive cell in the space groups 143–194 that the earlier passes had not run
(20,471 combinations, 49 CPU hours), and the cubic groups a second time with the corrected
optimiser (9,925 combinations, 16 CPU hours). In the hexagonal and trigonal region 79
combinations come out below flat cost 5.32, and all 79 are structures already known: Weaire–Phelan (2
combinations, flat 5.29695), Z (33, 5.31229), Kelvin (37, 5.31474) and the 14-cell family (7,
5.31505). The second cubic pass finds the same 16 combinations below 5.32 as the first
(Weaire–Phelan 2, Kelvin 14) and agrees with it on every one of them. One structure that I had
not met appears just above, at flat 5.32561 (cells with 14 faces only, 12 cells, group 164); relaxed with
curved faces it ends at 5.3132, above Kelvin's 5.3063. The seven structures not relaxed before (eight relaxations,
one structure appears in two groups) end between 5.3132 and 5.3216, none below Kelvin and none near
Weaire–Phelan's 5.2883. **Nothing below
Weaire–Phelan.**

**The question.** Do the trigonal and hexagonal groups hide a structure with four orbits
that the three-orbit passes could not describe, and does a second cubic pass, with the
Result 106 optimiser, another seed and more restarts, change the cubic list?

#### Built — nothing new in the code

The census of Result 106 with its corrected settings (lattice axis ratios to 20 : 1, plain
starts, at most eight restarts, stopped early once the two best costs agree within 1e-3):

```
exp053_symmetric_foam_search.py --census --kmax 4 --nprim-max 30 --beyond 3 16 --groups 143..194
    --replicate h4b --only all --rep-seed 22 --restarts 8 --tries 40 --clip 3.0 --workers 4
exp053_symmetric_foam_search.py --census --kmax 5 --nprim-max 30 --beyond 3 16 --groups 195..230
    --replicate c5b --only all --rep-seed 12 --restarts 8 --tries 40 --clip 3.0 --workers 4
```

`--beyond 3 16` runs only the combinations outside "at most three orbits and 16 cells", which the
first pass had done. The hexagonal and trigonal region is therefore new coverage, not a replicate; the cubic pass
runs the same 9,925 combinations as the first cubic pass `c5` (at most five orbits, 30 cells).

#### Measured

**Hexagonal and trigonal groups 143–194** (`results/exp053_census_report_h4b.json`; 20,471
combinations, 12 hours on four cores; 8.6 CPU seconds per combination):

| orbits | combinations | with a cost | below 5.32 | below 5.40 | below 5.60 |
|---|---|---|---|---|---|
| 1 | 4 | 4 | 0 | 0 | 0 |
| 2 | 194 | 194 | 0 | 7 | 39 |
| 3 | 2,024 | 1,981 | 3 | 86 | 457 |
| 4 | 18,249 | 17,213 | 76 | 717 | 4,056 |
| all | 20,471 | 19,392 | **79** | 810 | 4,552 |

1,079 combinations had no valid start or solution (the cells cannot be made equal in volume, or
no start was admissible); 304 more reached a cost but not equal volume and are not counted as
structures (19,088 structures). Restarts used: 2 in 4,139 combinations, 3 in 6,874, 4 in 2,456,
5 to 7 in 2,930, all 8 in 4,072.

The distinct flat costs below 5.335, with the number of combinations that reach them:

| flat cost | combinations | what it is |
|---|---|---|
| 5.29695 | 2 | Weaire–Phelan (groups 146 and 165, 8 and 24 cells) |
| 5.31229 | 33 | Z |
| 5.31474 | 37 | Kelvin |
| 5.31505 | 7 | the 14-cell family of Result 105 |
| **5.32561** | 4 | 14-faced cells only, 12 cells in group 164 (24 in the supercell description of group 165) |
| 5.32669 | 1 | 27 cells, faces 15, 15, 12, 12 |
| 5.32790 | 5 | Laves C14 |
| 5.33089 | 3 | 26 cells |
| 5.33111, 5.33494 | 6, 31 | flat costs of structures relaxed in Results 105 and 106 |

Of the 41 distinct structures below 5.335 in this pass, 36 had the flat cost of a structure relaxed
earlier (matched to 3e-5) and 5 were new. Known structures were found at these rates per
restart: Z 0.77, A15 0.67, Laves 0.56, Kelvin 0.53 (a Kelvin description with four orbits and many
cells is a harder target than the one-orbit bcc). Of the 79 combinations under 5.32, 71 were reached by two or more
restarts and 8 by one (all Z or Kelvin).

**The second cubic pass against the first** (`results/exp053_replicate_c5b.json`,
`exp053_census_report_c5b.json`, `exp053_union_c5.json`): 9,925 combinations, first pass `c5`
five restarts with the Result 105 optimiser, second pass `c5b` eight restarts, another seed. Cubic
groups have no free axis ratio, so the lattice limit of Result 106 does not touch them.

| flat cost below | first pass | second pass | both | union | Lincoln–Petersen estimate |
|---|---|---|---|---|---|
| 5.30 | 2 | 2 | 2 | 2 | 2.0 |
| **5.32** | 16 | 16 | 16 | **16** | 16.0 |
| 5.35 | 32 | 38 | 31 | 39 | 39.2 |
| 5.40 | 125 | 126 | 105 | 146 | 150 |
| 5.60 | 1,269 | 1,292 | 1,171 | 1,390 | 1,400 |

Combination by combination: the same within 1e-3 in 5,537; the second pass lower in 926; the first
lower in 732; a structure only the second pass found in 347 (only the first: 144); none in either pass
in 2,239 (22.6%, the cubic orbits often cannot be made equal in volume at all). The structures below flat 5.335 are
Weaire–Phelan (2 combinations), Kelvin (14), χ (5.32161, 2), the Laves phases (5.32790, 8), and two
two structures not met before: 5.33253 (3 combinations, 20 cells) and 5.33302 (1, 26 cells). The second pass
finds Kelvin at 0.97 of its restarts, A15 at 1.00, χ at 0.67 and Laves at 0.52.
The capture–recapture estimate is only as independent as the two passes, which share a model
(Laguerre cells, one weight per orbit) and an optimiser family; read it as a repeatability check.

**Curved relaxation of the structures not relaxed before** (eight relaxations) (`results/exp053_census_refined_v3.json`, mesh levels
extrapolated as in Result 105; the ninth candidate, χ itself with 29 cells, was left out):

| group, cells | flat cost | extrapolated curved cost | drop |
|---|---|---|---|
| 164 (12), 165 (24): the same structure | 5.32561 | 5.31324 | 0.0124 |
| 198 (20) | 5.33253 | 5.31854 | 0.0140 |
| 184 (26) | 5.33089 | 5.31931 | 0.0116 |
| 177 (26) | 5.33089 | 5.31961 | 0.0113 |
| 213 (20) | 5.33253 | 5.32083 | 0.0117 |
| 197 (26) | 5.33302 | 5.32108 | 0.0119 |
| 181 (27) | 5.32669 | 5.32164 | 0.0050 |

None failed. The drops (0.005 to 0.014) are inside the range seen before (largest 0.0164, for P).

#### What this does not say

* **Four orbits only, in the trigonal and hexagonal groups.** C36 and μ need five orbits and sit in
  groups 194 and 166; they are the target of a later tier, and σ (five orbits, tetragonal) of another. A
  four-orbit structure as hard to reach as μ (0.17 of the restarts in the calibration of Result 106) would
  have been missed in more than half of the passes; the known phases the pass can reach (Z, C14) were found.
* **Combinations without an accepted structure** are 6.8% of the hexagonal and trigonal region
  (1,383) and 24% of the cubic one (2,383 in the second pass, 2,239 in both passes); they were not
  examined (most probably cells that cannot be made equal in volume with the free parameters of that
  combination).
* **The cubic pass repeats a method.** Its agreement with the first pass shows that the result does
  not depend on seed, restart count or optimiser version; it cannot show that a structure
  invisible to the method (one weight per orbit, congruent cells per orbit, no topology changes, flat
  cost as the screen) does not exist.
* **The 30-cell cap** excludes the larger Frank–Kasper phases (P and δ have 56 cells).
* **Everything of Result 105's and 106's "does not say" remains.**

#### Grading

**D**: a negative search, 30,396 combinations in the groups where the known phases live, with every structure under
flat cost 5.32 already known and the lowest structure not met before (flat 5.32561) ending
above Kelvin after relaxation. It does not touch the open question. The tetragonal groups at four
orbits (48,962 combinations) are running as Result 108, then the orthorhombic ones (63,153).

`results/exp053_census_report_h4b.json`, `results/exp053_census_report_c5b.json`,
`results/exp053_replicate_c5b.json`, `results/exp053_union_c5.json`,
`results/exp053_census_refined_v3.json`, `experiments/exp053_symmetric_foam_search.py`.

### Result 108 — the tetragonal groups at four orbits (48,962 combinations): nothing below Weaire–Phelan, and one new 24-cell structure that relaxes to 5.3009, below Kelvin and the 14-cell family

**In plain words.** Results 105 to 107 left the tetragonal groups 75–142 at three orbits and 16
cells. This result runs every combination of up to four Wyckoff orbits and up to 30 cells per
primitive cell in those 68 groups that the earlier passes had not run (48,962 combinations,
106 CPU hours, 26.5 hours on four cores). Below flat cost 5.32 it finds 328 combinations, and 325
of them are known: Weaire–Phelan (36 combinations in 16 groups, flat 5.29695) and Kelvin (289 in
62 groups, 5.31474). The other three are one structure I had not met: 24 cells, found in the
groups 94, 117 and 135 as the same Laguerre diagram (box 3.4255 × 3.4255 × 2.0453), flat cost
5.31545. It has cells with 13 and 14 faces only, faces with 4, 5 and 6 sides (12 quadrilaterals,
120 pentagons and 32 hexagons per 24 cells) and eight vertices where five cells meet. Opening
those vertices in the ways that 200 random shakes find gives 7 combinatorial types; the lowest
relaxes with curved faces to **5.3009** (±0.0001; mesh levels 1 to 3: 5.301843, 5.301077,
5.300962). That is 0.0054 below Kelvin (5.30626), 0.0026 below the 14-cell family of Result 105
(5.3035, scanned with the same 200-shake protocol), 0.0067 above σ (5.29420) and 0.0126 above
Weaire–Phelan (5.28834). The five other new structures (flat 5.3312–5.3343, 16 to 22 cells)
relax to 5.3163–5.3211. **Nothing below Weaire–Phelan.**

**The question.** Do the tetragonal groups hide a structure with up to four orbits that the
three-orbit passes could not describe, and where do the lowest new ones end after relaxation?

#### Built — a change to one script

The census of Result 106 with its corrected settings, as in Result 107:

```
exp053_symmetric_foam_search.py --census --kmax 4 --nprim-max 30 --beyond 3 16 --groups 75..142
    --replicate t4 --only all --rep-seed 32 --restarts 8 --tries 40 --clip 3.0 --workers 4
exp053_symmetric_foam_search.py --refine --source tag --source-tag t4 --threshold 5.335 --max-cells 30
    --skip-refined exp053_census_refined.json,exp053_census_refined_v2.json,exp053_census_refined_v3.json
    --workers 2 --out exp053_census_refined_v4.json
exp054_resolution_scan.py --record t4/94:110 --first 0 --last 200 --workers 2
exp054_resolution_scan.py --record t4/94:110 --finer 5 --levels 1 2 --workers 2
```

`exp054_resolution_scan.py` (Result 105) now reads a census record of any pass, `--record t4/94:110`
(raw/exp053t4/sg094_c110.json), or a record kept in `results/`, `--record
results/exp056_p42mbc_24cell_record.json` (a copy of that file). It shakes the sites of the
foam by Gaussian noise of 0.002 (cell volume 1) and builds the Laguerre diagram of each copy; that
diagram is generic, so all its vertices are four-valent, and the noise decides how each vertex
where five cells met is opened. It relaxes each copy at mesh level 1 and groups the copies by
combinatorial type. The 24 first shaken copies (three amplitudes) and the
level-3 run were made earlier with a first version of this scan, `exp056_vertex_resolutions.py`
(commit eee5908, removed once `exp054_resolution_scan.py` could do the same);
`results/exp056_vertex_resolutions.json` holds them.

#### Measured

**Tetragonal groups 75–142** (`results/exp053_census_report_t4.json`; 48,962 combinations in 26.5
hours, 7.8 CPU seconds per combination):

| orbits | combinations | with a cost | below 5.32 | below 5.40 | below 5.60 |
|---|---|---|---|---|---|
| 2 | 220 | 220 | 4 | 5 | 40 |
| 3 | 3,470 | 3,443 | 26 | 74 | 682 |
| 4 | 45,272 | 42,435 | 298 | 817 | 7,929 |
| all | 48,962 | 46,098 | **328** | 896 | 8,651 |

2,864 combinations had no valid start or solution (5.8%); 565 more reached a cost but not equal
volume and are not counted (45,533 structures). Restarts used: 2 in 10,968 combinations, 3 in
17,758, 4 in 5,684, 5 in 2,960, 6 in 1,898, 7 in 1,303, all 8 in 8,391. Of the 328 combinations
below 5.32, 307 were reached by two or more restarts and 21 by one (all Kelvin). Per restart,
the share reaching the best cost of the combination was 0.79 for Weaire–Phelan, 0.60 for Kelvin and
0.35 for the new structure (6 of 17 restarts in its three descriptions).

The distinct flat costs below 5.335, with the number of combinations that reach them:

| flat cost | combinations | what it is |
|---|---|---|
| 5.29695 | 36 | Weaire–Phelan (16 groups) |
| 5.31474, 5.31477 | 288, 1 | Kelvin (61 and 1 groups) |
| **5.31545** | 3 | the 24-cell structure (groups 94, 117, 135; 24 cells; faces 13, 13, 13, 14) |
| 5.32790 | 2 | Laves C14 (groups 96, 122) |
| 5.33121 | 1 | 18 cells (group 88) |
| 5.33200 | 6 | 18 cells (groups 94, 102, 113, 136) |
| 5.33244 | 2 | 20 cells, relaxed in an earlier result |
| 5.33249 | 6 | 18 cells (groups 86, 94, 114, 137) |
| 5.33327 | 3 | 16 cells (groups 77, 82, 84) |
| 5.33434 | 1 | 22 cells (group 114) |

There are 32 distinct descriptions under 5.335 (same flat cost to 2e-5, face counts and cell
count); seven had a flat cost not relaxed in Results 105 to 107: the 24-cell structure twice (groups
94 and 135) and five others.

**Curved relaxation of the seven** (`results/exp053_census_refined_v4.json`, mesh levels 1 and 2
extrapolated as in Result 105; the structure of group 94 is the best of four shakes):

| group, cells | flat cost | extrapolated curved cost | drop |
|---|---|---|---|
| 94 (24), also 117 and 135 | 5.31545 | 5.30172 (four shakes) | 0.0137 |
| 86 (18) | 5.33249 | 5.31625 | 0.0162 |
| 88 (18) | 5.33121 | 5.31655 | 0.0147 |
| 77 (16) | 5.33327 | 5.31893 | 0.0143 |
| 102 (18) | 5.33200 | 5.31995 | 0.0121 |
| 114 (22) | 5.33434 | 5.32108 | 0.0133 |

The relaxation of the second description of the 24-cell structure (group 135) stopped with a
singular matrix (Result 111: a singular diagram of the unshaken sites, not the relaxer; the structure's
relaxed value is that of the first description); its first description (group 94) relaxed. None of the others is near Kelvin's
5.30626 or below it; the drops (0.012 to 0.016) are inside the range of earlier results (largest
0.0164, for P).

**The 24-cell structure** (`results/exp056_p42mbc_24cell_record.json`, flat cost 5.31545).
The three descriptions have the same box and the same cost. In group 94 (P4₂2₁2) the orbits are
8g, 8g, 4f, 4e; in group 117 (P-4b2) 8i, 8i, 4h, 4g; in group 135 (P4₂/mbc) 8h, 8h, 8g. The weights
of the 4f and 4e orbits agree to 3e-7, so the structure has three orbits of eight cells, with the
symmetry of group 135. The Laguerre diagram has 132 vertices: 124 where four cells meet and 8
where five cells meet. The five-cell vertices make the foam non-Plateau; each can be opened
in more than one way, and every way is a different foam with its own cost.

*200 shakes* (`results/exp054_scan_t4_94_110.json`, noise 0.002, mesh level 1; 198 of the 200
copies had only four-valent vertices): seven combinatorial types.

| type (seed of lowest copy) | copies | vertices | cells by face-count signature | level 1 | level 2 | extrapolated (1–2) |
|---|---|---|---|---|---|---|
| 1 (33) | 33 | 140 | 8 + 8 + 8 | 5.301843 | 5.301078 | **5.300823** |
| 2 (113) | 87 | 140 | 8, 8, 4, 2, 2 | 5.302750 | 5.301977 | 5.301720 |
| 3 (117) | 11 | 141 | 8, 8, 4, 1, 1, 1, 1 | 5.303281 | 5.302631 | 5.302415 |
| 4 (23) | 43 | 140 | 8, 8, 4, 4 | 5.303672 | 5.302881 | 5.302618 |
| 5 (156) | 19 | 141 | 8, 8, 2, 2, 1, 1, 1, 1 | 5.304144 | 5.303323 | 5.303049 |
| 6 (171) | 3 | 142 | | 5.304523 | | |
| 7 (18) | 2 | 142 | | 5.304883 | | |

The order of the types at level 1 is the order at level 2 (types 6 and 7 were not relaxed further).
Type 1 is the only one that keeps the three classes of eight cells; its cells are 8 with 14 faces
(two quadrilaterals, eight pentagons, four hexagons), 8 with 13 faces (one quadrilateral, ten
pentagons, two hexagons) and 8 with 14 faces (twelve pentagons, two hexagons). The 24 earlier
shaken copies (amplitudes 0.001, 0.002, 0.005, seeds 4 to 11, levels 1 and 2) gave three of these
types, with extrapolated values 5.3008 (3 copies), 5.3017 (9) and 5.3026 (12), set by the seed and
not by the amplitude.

*Three mesh levels of type 1* (amplitude 0.001, seed 7; one relaxation of 1,969 s at level 3):
5.301843, 5.301077, 5.300962 (volume errors 1e-6 to 7e-6). The differences fall by 6.7 from one
level to the next, not by 4, so the h² extrapolation of the pipeline overshoots a little: levels
1 and 2 give 5.30082, levels 2 and 3 with h² give 5.30092, and levels 2 and 3 with the observed
ratio 6.7 give 5.30094. I quote **5.3009 ± 0.0001**. The 14-cell family has the same behaviour
(levels 5.304498, 5.303643, 5.303516; ratio 6.7; 5.3035 with the observed ratio). The relaxed box
is 3.434 × 3.435 × 2.035 (c/a 0.59, flat 0.60).

*The resolved foam* (type 1): 140 vertices, 280 edges, 164 faces, 24 cells (Euler characteristic
140 − 280 + 164 − 24 = 0); faces: 12 quadrilaterals, 120 pentagons, 32 hexagons (mean 5.12 sides);
cells: 8 with 13 faces and 16 with 14. It is not Frank–Kasper (no 12-faced cells, quadrilateral faces).

*The same protocol on the 14-cell family* (record 159:10 of Result 105, 200 shakes, noise 0.002,
level 1; 13 types): best type 5.304498 at level 1, against 5.301843 here. That type has 96 faces
(8 quadrilaterals, 68 pentagons, 20 hexagons) and four classes of cells: 4 × [4²5⁸6⁴], 4 × [4¹5¹⁰6²],
4 × [4¹5¹⁰6³] and 2 × [5¹²6²], where [4²5⁸6⁴] is a cell with two quadrilateral, eight pentagonal and
four hexagonal faces. The three classes of the 24-cell foam are [4²5⁸6⁴], [4¹5¹⁰6²] and [5¹²6²]:
**three of the four cell classes of the 14-cell family**, and the flat costs differ by 0.0004 (5.31505
against 5.31545). The neighbourhoods of the classes are alike but not equal
(`experiments/exp057_family_comparison.py`, `results/exp057_family_comparison.json`). In both foams a
[4²5⁸6⁴] cell touches three cells of its own class through hexagons. A [5¹²6²] cell (the 14-faced cell of
Weaire–Phelan) touches cells of its own class through both of its hexagons in the 14-cell family and through one
in the 24-cell foam, where the other hexagon faces a [4¹5¹⁰6²] cell. The 14-cell family has a class
[4¹5¹⁰6³] that is a [4¹5¹⁰6²] cell with one more hexagon, and the 24-cell foam has none. So the two are
structures built of related cells, not one structure; nothing here says whether more structures of
this kind exist.

| structure (same pipeline) | extrapolated curved cost |
|---|---|
| Weaire–Phelan | 5.28834 |
| σ | 5.29420 |
| **24-cell structure** | **5.3009** |
| 14-cell family | 5.3035 |
| P | 5.30397 |
| Kelvin | 5.30626 |
| Z | 5.30669 |

#### What this does not say

* **Novelty.** Gabbrielli's counter-example to Kelvin's conjecture (Philosophical Magazine Letters
  89, 2009, 483) is described, in the abstract and press coverage that I could read through a search
  engine (not the paper), as a foam with quadrilateral, pentagonal and hexagonal faces, with cells
  of 13 and 14 faces, "four different shapes", lower area than Kelvin's and above Weaire–Phelan's.
  The number of cells per period and the area were not available to me. The 14-cell family
  fits (four classes of cells); so does the 24-cell structure except for the count of shapes (three in
  its lowest resolution, up to eight in the others). Result 105's identification of the 14-cell
  family with Gabbrielli's foam rested on the qualitative description alone and is no stronger than
  that; the 24-cell structure is not excluded from the literature either.
* **A local minimum among resolutions found by shaking.** The relaxer cannot change topology (no T1
  moves). The 7 types are the ways of opening the eight five-cell vertices that 198 random shakes
  reach; other topologies, and foams that are not a resolution of this Laguerre diagram, can lie
  lower. The type found most often is not the lowest in general (type 2 has 87 copies, type 1 has 33).
* **Extrapolation from three levels** with a convergence that is not h² (ratio 6.7): the quoted
  ±0.0001 is the spread between three estimates, not a bound.
* **Stability was not tested.** The shaken copies were in the primitive cell only; modes of
  longer period (a doubled cell, as in Result 103) were not tried for this structure.
* **Four orbits, tetragonal groups only; 5.8% of the combinations without a valid start;**
  σ itself needs five orbits and sits in this region (group 136), so the census at four orbits cannot
  reach it. Everything of Result 105's, 106's and 107's "does not say" remains.
* **The relation to the 14-cell family** is a likeness of face counts and of some neighbourhoods
  (see above); it does not show a common family or a way to build other members.

#### Grading

**D**: a negative search over 48,962 combinations, with the numerical by-product of a foam at
5.3009 whose novelty I could not establish; among the structures I have computed it is the third
lowest, after Weaire–Phelan and σ. It does not touch the open question, because it is 0.0126
above Weaire–Phelan. The orthorhombic groups at four orbits (63,153 combinations) run as Result 109.

`results/exp053_census_report_t4.json`, `results/exp053_census_refined_v4.json`,
`results/exp054_scan_t4_94_110.json`, `results/exp054_finer_t4_94_110.json`,
`results/exp056_p42mbc_24cell_record.json`, `results/exp056_vertex_resolutions.json`,
`results/exp057_family_comparison.json`, `experiments/exp053_symmetric_foam_search.py`,
`experiments/exp054_resolution_scan.py`, `experiments/exp057_family_comparison.py`.


### Result 109 — the orthorhombic groups at four orbits (63,153 combinations): nothing below Weaire–Phelan and nothing new below Kelvin; one 16-cell structure at flat cost 5.3112 is Weaire–Phelan in a distorted cell

**In plain words.** The orthorhombic groups 16–74 were still at three orbits and 16 cells. This
result runs every combination of up to four Wyckoff orbits and up to 30 cells per primitive cell
in the 59 groups that the earlier passes had not run (63,153 combinations; 135 CPU hours, about
34 hours on four cores). Below flat cost 5.32 it finds 564 combinations: Weaire–Phelan (16
combinations in 3 groups, flat 5.29695), Z (52 in 12 groups, 5.31229), Kelvin (485 in 52 groups,
5.31474 to 5.31492, and 6 more in doubled or distorted cells at 5.31495–5.31808), the 14-cell
family of Result 105 (2, flat 5.31505), one 14-cell structure that relaxes to 5.3127 (2, flat
5.31985), and one flat cost I had not met, **5.31120 (16 cells, group 33), which lies below Z and
Kelvin** and relaxes with curved faces to **5.28833, the Weaire–Phelan value**: its cells are four
[5¹²] and twelve [5¹²6²], with the same neighbours as Weaire–Phelan's own 16-cell description, so
it is Weaire–Phelan in a distorted cell, not a new foam. Of the other 32 new structures below flat
5.335, 30 relax (two could not be started; Result 111 relaxes them: 5.31557 and 5.32115): seven to Kelvin's 5.30625 (every cell has the face
counts of a truncated octahedron), the rest higher; the lowest that is not Kelvin is a 14-cell
structure with four five-cell vertices at 5.3077, above Kelvin. Relaxing everything between flat cost 5.335 and 5.36 as well (the
orthorhombic and the tetragonal groups, 155 structures, 100 relaxed and 55 that the relaxer could
not start) finds nothing below 5.3176. **Nothing below Weaire–Phelan, nothing new below Kelvin.**

**The question.** Do the orthorhombic groups hide a structure with up to four orbits that the
three-orbit passes could not describe, and where do the lowest new ones end after relaxation?

#### Built — one fix to a script

The census of Results 106 to 108 with the same settings:

```
exp053_symmetric_foam_search.py --census --kmax 4 --nprim-max 30 --beyond 3 16 --groups 16..74
    --replicate o4 --only all --rep-seed 42 --restarts 8 --tries 40 --clip 3.0 --workers 4
exp053_symmetric_foam_search.py --refine --source tag --source-tag o4 --threshold 5.335 --max-cells 30
    --skip-refined exp053_census_refined.json,..._v2.json,..._v3.json,..._v4.json
    --workers 4 --out exp053_census_refined_v5.json
exp053_symmetric_foam_search.py --refine --source tag --source-tag o4 --threshold 5.36 ...
    --out exp053_census_refined_v6_o4.json            (the same with --source-tag t4: ..._v6_t4.json)
exp054_resolution_scan.py --record o4/66:896 --first 0 --last 200 --workers 4
exp054_resolution_scan.py --record o4/66:896 --finer 5 --levels 1 2 --workers 4
```

**A fix, found while doing this.** The relaxation of a screened structure is stored under a name
that holds the group and the seed only (`raw/exp053r/sg060_c14.json`), and every census pass
numbers its combinations the same way, so a pass with another tag can find a stored result for a
different structure of the same combination and use it. Four such files were present here (groups
56 (two), 60 and 62: stored results of other structures with flat costs 5.3319, 5.29695 (the
Weaire–Phelan structure) and 5.3275, and one stored error); they were moved aside and the
structures relaxed afresh. `refine_job` now keeps a stored
result only if its screen cost equals that of the structure in hand and otherwise renames it
(`..._screen<cost>.json`), and an error record carries its screen cost; one test
(`test_refine_cache_is_used_only_for_the_same_structure`) was added, the 14 tests of the two test
files pass. The refined files of Results 105 to 108 (v1 to v4) and this result's v5 and v6 were
checked: every record's screen cost equals the cost of the census record with the same group and
seed (v4, v5 and v6 in the tag they were drawn from; v1 to v3 in some tag), and no group and seed
pair carries two different structures. Two pairs occur twice with identical numbers (a structure
refined in both v1 and v2) and three are the collisions above, now recomputed.

#### Measured

**Orthorhombic groups 16–74** (`results/exp053_census_report_o4.json`; 63,153 combinations, 135.3
CPU hours, 7.7 CPU seconds per combination, one container restart that cost 14 minutes):

| orbits | combinations | with a cost | below 5.32 | below 5.40 | below 5.60 |
|---|---|---|---|---|---|
| 3 (more than 16 cells) | 284 | 284 | 12 | 43 | 103 |
| 4 | 62,869 | 61,780 | 552 | 2,092 | 12,538 |
| all | 63,153 | 62,064 | **564** | 2,135 | 12,641 |

1,089 combinations had no valid start or solution (1.7%); 171 more reached a cost but not equal
volume and are not counted (61,893 structures). Restarts used: 2 in 8,749 combinations, 3 in
30,292, 4 in 8,249, 5 in 4,095, 6 in 2,434, 7 in 1,596, all 8 in 7,738. Per restart, the share
reaching the best cost of the combination was 0.68 for Weaire–Phelan, 0.59 for Z, 0.50 for Kelvin
and 0.31 for Laves C14 (the report's own figures).

86 distinct structures lie below flat cost 5.335 (one per screen cost to 2·10⁻⁵, face counts and
number of cells); 33 had not been relaxed before. Their relaxation (mesh levels 1 and 2, lattice
free, Richardson extrapolation; `results/exp053_census_refined_v5.json`; 31 relaxed, 2 not started):

| relaxed cost | structures | cells | flat cost | what it is |
|---|---|---|---|---|
| **5.28833** | 1 | 16 | 5.3112 | Weaire–Phelan (group 33; see below) |
| 5.30625 – 5.30635 | 7 | 12–24 | 5.31495 – 5.32928 | Kelvin: every cell has 6 four-sided and 8 six-sided faces (groups 20, 22, 61, 63, 63, 64, 72) |
| 5.30765 | 1 | 14 | 5.32482 | new, four five-cell vertices (group 66); scanned below |
| 5.31135 | 1 | 12 | 5.32012 | cells of 12, 13, 14 and 15 faces (group 74) |
| 5.31274 | 2 | 14, 28 | 5.31985, 5.32282 | cells [5¹²] ×6, [5¹²6²] ×4, [5¹²6³] ×4 per 14 (groups 64, 61) |
| 5.31286 | 2 | 14, 28 | 5.32481 | (groups 37, 56) |
| 5.3138 – 5.3164 | 7 | 7–18 | 5.3247 – 5.3302 | |
| 5.3181 – 5.3207 | 10 | 7–20 | 5.3255 – 5.3348 | |

**The structure at flat 5.3112.** Group 33 (Pna2₁), four orbits of four cells in the general
position, 16 cells, 92 four-valent vertices. Its cells have the face-size signatures [5¹²] (4 cells)
and [5¹²6²] (12 cells), and in both foams the same neighbours: a [5¹²] cell touches twelve [5¹²6²]
cells through pentagons, and a [5¹²6²] cell touches four [5¹²] and eight [5¹²6²] cells through
pentagons and two [5¹²6²] cells through its hexagons. This is identical, class for class, to the
16-cell description of Weaire–Phelan in group 48 (flat 5.29695). The curved cost agrees: levels 1
and 2 give 5.288846 and 5.288458, extrapolated 5.288329, against 5.288326 and 5.288330 for the two
16-cell descriptions of Weaire–Phelan in Result 105 (5.288319 for the 8-cell one). The census
optimum of this combination is a distorted realisation of the same foam, 0.0143 above the flat
cost of its best realisation (5.29695), and relaxing it drops 0.0229, against 0.0086 for
Weaire–Phelan itself. A second case: group 63 seed 298, 14 cells, flat 5.32928, relaxes to Kelvin's
5.30626 (drop 0.0230; Kelvin itself drops 0.0085). The flat-to-curved drops I had seen before
(Results 101 to 108) ranged from 0.0056 to 0.0164; this is a distortion of a known foam, not a
new foam, but it shows that the flat cost of a combination's optimum can sit 0.023 above the
curved cost of its topology.

**Flat cost 5.335 to 5.36** (`results/exp053_census_refined_v6_o4.json`, `..._v6_t4.json`; 125
orthorhombic and 30 tetragonal structures not relaxed before): 100 relaxed (75 and 25) and 55 gave
a singular matrix in the relaxer's Newton step (50 and 5; 40% of the orthorhombic ones; Result 111: the error
is in the first step, the power diagram of the unshaken sites, and all 55 are relaxed there, 5.31379 to 5.33903). The
lowest relaxed costs are 5.3176 (group 81, 8 cells) and 5.3178 (group 54, 24 cells, with a
degenerate start); for four of the 100 the flat cost of the rebuilt, unshaken foam differs from the
census cost by more than 0.003, because the unshaken foam has vertices of more than four cells and
the flat-cost routine is not reliable there (checked in Result 110: with a shake of 1e-4 the flat
costs reproduce the census costs to 5e-5 and the volumes are equal), so their relaxed values
(5.33498, 5.31799, 5.32296, 5.32702) are valid and are among the 100. Nothing is below 5.3176,
0.011 above Kelvin.

**The 14-cell structure at 5.3077** (record `o4/66:896`: flat 5.32482, 14 cells, four five-cell
vertices; cell classes [4³5⁶6⁵] ×4, [4²5⁸6⁴] ×4, [5¹²6²] ×4 and [5¹²] ×2). 200 shakes of its sites
(noise 0.002, as in Result 108) all gave four-valent diagrams, in 4 combinatorial types
(`results/exp054_scan_o4_66_896.json`, `results/exp054_finer_o4_66_896.json`):

| copies | level 1 | level 2 | extrapolated |
|---|---|---|---|
| 68 | 5.308914 | 5.307968 | **5.307653** |
| 26 | 5.311891 | 5.309304 | 5.308442 |
| 104 | 5.311322 | 5.310349 | 5.310025 |
| 2 | 5.314175 | 5.312947 | 5.312537 |

(the second and third types change places between level 1 and the extrapolation). The best is
0.0014 above Kelvin.

| structure (same pipeline) | extrapolated curved cost |
|---|---|
| Weaire–Phelan | 5.28834 |
| σ | 5.29420 |
| 24-cell structure (Result 108) | 5.3009 |
| 14-cell family (Result 105) | 5.3035 |
| P | 5.30397 |
| Kelvin | 5.30626 |
| Z | 5.30669 |
| **14-cell structure, group 66 (this result)** | **5.3077** |
| δ | 5.30847 |

#### What this does not say

* **Identity of the 5.3112 structure.** It is Weaire–Phelan by cell classes, neighbour counts,
  vertex count (92 = 2 · 46) and a cost equal to 10⁻⁵; I did not test that the two periodic
  cell-adjacency graphs are isomorphic.
* **Fifty-five structures between flat 5.335 and 5.36 were not relaxed** (singular Newton matrix on
  a degenerate start; a larger shake or another amplitude may start them; **Result 111: relaxed, 5.31379 to 5.33903** (19 of the 60 by flat cost only: Result 112)). With the largest drop
  seen so far (0.0230) none of them can be expected below 5.312, but that is an observed range, not a
  bound: above 5.36, and the structures that never reach a cost, are not covered.
* **Four orbits, orthorhombic groups only; 1.7% of the combinations without a valid start.** The
  monoclinic and triclinic groups (1–15) are still at three orbits and 16 cells. σ and μ need five
  orbits and are not reachable here. Everything of Results 105 to 108's "does not say" remains.
* **The relaxer cannot change topology.** The 4 types of the group-66 structure are what 200 shakes
  reach; other resolutions and other topologies can lie lower.
* **Gabbrielli.** The Taylor & Francis, Bath and Semantic Scholar pages of his paper answered 403 to
  the fetch tool; the one press article that loaded (phys.org, 2 September 2009) says "four
  different shapes" and gives no numbers. The novelty of the 24-cell structure of Result 108 and the
  identification of the 14-cell family are as unestablished as before.

#### Grading

**D**: a negative search over 63,153 combinations, with two by-products: Weaire–Phelan and Kelvin
reappear in cells of 12 to 24 cells and in distorted realisations whose flat cost lies up to 0.023
above their best realisation, and one 14-cell structure at 5.3077 sits between P/Kelvin and δ. It
does not touch the open question: nothing is below Weaire–Phelan, and the fix to the refinement
cache removes a way for stale records to enter later passes.

`results/exp053_census_report_o4.json`, `results/exp053_census_refined_v5.json`,
`results/exp053_census_refined_v6_o4.json`, `results/exp053_census_refined_v6_t4.json`,
`results/exp054_scan_o4_66_896.json`, `results/exp054_finer_o4_66_896.json`,
`experiments/exp053_symmetric_foam_search.py`, `tests/test_symmetric_foam_search.py`.


### Result 110 — five orbits in the seven groups that host σ, μ, Z, C36 and χ (9,816 combinations): σ, Z, Kelvin and Laves reappear, μ is missed, nothing below Weaire–Phelan

**In plain words.** The passes of Results 105 to 109 stop at four orbits, so they cannot describe σ,
μ and C36, which need five. This result runs every combination of exactly five Wyckoff orbits and
at most 30 cells per primitive cell in seven groups: 136 (P4₂/mnm, where σ lives), 166 (R-3m, μ),
191 (P6/mmm, Z), 194 (P6₃/mmc, C14 and C36), 217 (I-43m, χ), 62 (Pnma) and 19 (P2₁2₁2₁): 9,816
combinations, 28.7 CPU hours, about 7 hours on four cores. Below flat cost 5.32 it finds 12
combinations, all known: **σ** (3, flat 5.30133), Z (4, 5.31229) and Kelvin (5, 5.31474); Laves
comes at 5.3279. Between 5.32 and 5.335 there are three further structures: two in group 166 that I
cannot place (20 and 23 cells; they relax to 5.31526 and 5.31717, between μ and the Laves phases)
and a Z in a doubled cell (group 62, 28 cells, flat 5.32888, relaxes to Z's 5.30669). σ relaxes to
5.29419, the value of Result 101 (5.29420). **Nothing below Weaire–Phelan; nothing below Kelvin that
is not σ or Z. The μ phase, whose combination is in the run, was missed.**

**The question.** Does a structure with five orbits, which the earlier passes could not describe,
come out below Weaire–Phelan or below the Frank–Kasper phases already known, in the groups that
host those phases?

#### Built — nothing new

The census of Results 106 to 109 with the same settings (`results/raw/exp053k5/`, one file per
combination; `--beyond 4 30` leaves out what the four-orbit passes did):

```
exp053_symmetric_foam_search.py --census --kmax 5 --nprim-max 30 --beyond 4 30
    --groups 136 166 191 194 217 62 19 --replicate k5 --only all --rep-seed 52
    --restarts 8 --tries 40 --clip 3.0 --workers 4
exp053_symmetric_foam_search.py --census-report --source-tag k5 --kmax 5 --nprim-max 30 --beyond 4 30
    --groups 136 166 191 194 217 62 19 --out exp053_census_report_k5.json
exp053_symmetric_foam_search.py --refine --source tag --source-tag k5 --threshold 5.335 --max-cells 30
    --skip-refined exp053_census_refined.json,..._v2.json,..._v3.json,..._v4.json,..._v5.json,
    ..._v6_o4.json,..._v6_t4.json --workers 4 --out exp053_census_refined_v7.json
```

The container restarted once (at 8,142 of 9,816 combinations); every cache file was readable and the
run resumed from them.

**A correction to Result 109.** There I wrote that four of the 100 structures between flat 5.335
and 5.36 were "rebuilt with unequal volumes" and that their relaxed values were not used. That was
wrong. For those four, and for one structure of this result (group 166, seed 661: 6.416 against
5.32382), the flat cost of the *unshaken* rebuilt foam differs from the census cost, because the
unshaken foam has vertices of more than four cells and the flat-cost routine is not reliable there.
I checked all five: with the sites shaken by 10⁻⁴ of the cell size the flat cost equals the census
cost to 5·10⁻⁵ (for example 5.32382 for 166/661), the census records have volume errors of 10⁻¹⁰ or
less, and the foams shaken by 0.002 as `refine` does (seeds 0 and 1 checked) have the same flat cost
to 3·10⁻⁴. The relaxed values
of the four (5.33498, 5.31799, 5.32296, 5.32702) are therefore valid and are among the 100; none is
below 5.3176, so no statement of Result 109 changes. Its text is corrected.

#### Measured

**The census** (`results/exp053_census_report_k5.json`; 10.5 CPU seconds per combination, no
errors):

| group | combinations | equal-volume structures | cost, volumes unequal | no valid start |
|---|---|---|---|---|
| 136 | 989 | 947 | 6 | 36 |
| 166 | 497 | 476 | 0 | 21 |
| 191 | 7,533 | 5,601 | 143 | 1,789 |
| 194 | 716 | 583 | 12 | 121 |
| 217 | 68 | 46 | 5 | 17 |
| 62 | 12 | 12 | 0 | 0 |
| 19 | 1 | 1 | 0 | 0 |
| all | 9,816 | 7,666 | 166 | 1,984 (20.2%) |

Below flat cost 5.32 there are 12 combinations, below 5.40 123 and below 5.60 1,142. Restarts used: 2
in 851 combinations, 3 in 1,712, 4 in 1,029, 5 in 741, 6 in 556, 7 in 418, all 8 in 4,509. Per
restart, the share reaching the best cost of the combination was 0.667 for Kelvin (5 combinations),
0.462 for σ (3), 0.8 for Z (4) and 0.8 for the Laves phases (2). 13 distinct structures lie below
flat 5.335 (one per screen cost to 2·10⁻⁵, face counts and number of cells): σ (30 cells), Z in four
descriptions (14, 14, 21 cells in group 191 and the doubled one in group 62), Kelvin in four
(8, 18, 24 and 27 cells in groups 166, 136, 136 and 217), Laves in two (C36 with 24 cells in group
194, a 12-cell one in group 166) and the two in group 166 that I cannot place. Four had not been
relaxed before.

**Relaxation** (mesh levels 1 and 2, lattice free, Richardson extrapolation;
`results/exp053_census_refined_v7.json`; 2,040 CPU seconds, none failed):

| structure | cells | flat | level 1 | level 2 | extrapolated | what it is |
|---|---|---|---|---|---|---|
| 136 / 1026 | 30 | 5.30133 | 5.294646 | 5.294302 | **5.294187** | σ (Result 101: 5.29420); drop 0.0071 |
| 62 / 40 | 28 | 5.32888 | 5.307080 | 5.306791 | 5.306694 | Z in a doubled cell (5.30669); drop 0.0222 |
| 166 / 661 | 20 | 5.32382 | 5.316700 | 5.315619 | 5.315258 | not placed; drop 0.0086 |
| 166 / 652 | 23 | 5.32673 | 5.317806 | 5.317330 | 5.317171 | not placed; drop 0.0096 |

The first two are known structures: σ matches to 1.3·10⁻⁵ and the cell classes of the group-62 one
are [5¹²] ×12, [5¹²6²] ×8 and [5¹²6³] ×8 (the Frank–Kasper cells of Z). The other two have vertices
of more than four cells in the census structure (12 five-cell vertices in 166/661, one six-cell
vertex in 166/652); four shakes of the sites (noise 0.002) all gave four-valent diagrams (118 and
132 vertices) and the extrapolated costs 5.315258, 5.315457, 5.315258, 5.315507 and 5.317171 to
5.317178. 166/661 has nine cell classes with 12 to 16 faces and many four-sided faces ([5¹²] ×1,
[4²5⁸6²] ×1, [4¹5¹⁰6²] ×6, [4³5⁶6⁴] ×1, [4³5⁶6⁵] ×4, [4⁴5⁴6⁶] ×1, [4³5⁶6⁶] ×4, [4⁴5⁴6⁷] ×1,
[4³5⁶6⁷] ×1), so it is not a Frank–Kasper foam; 166/652 has [5¹²] ×9, [4¹5¹⁰6²] ×4, [4¹5¹⁰6³] ×2,
[5¹²6³] ×6 and [5¹²6⁴] ×2. Both lie between μ (5.31394) and the Laves phases (5.32420), 0.027 and
0.029 above Weaire–Phelan. The largest flat-to-curved drop of this result (0.0222) is inside the
range seen before (0.0056 to 0.0230).

#### What this does not say

* **μ was missed.** Its combination (3a, three 6c, 18h) is in the run in both labelings (3a and 3b
  differ by an origin shift), and the best costs found were 5.6028 and 5.4705 against μ's flat cost
  5.3185 (Result 106). That agrees with the calibration of Result 106: the per-pass recovery rate was
  0.34 for μ (per restart 0.17, most restarts abandoned above the prescreen), 0.84 for σ, 0.91 for χ
  and 0.97 for C36. A structure with a basin as narrow as μ's is missed about two times in three per
  pass, so "nothing below Weaire–Phelan" here means nothing that the optimiser reaches, not nothing.
* **Seven groups, five orbits, 30 cells.** The ten other groups with five-orbit combinations
  (139: 5,697; 141: 236; 221: 273; 225: 100; 229: 59; 148: 64; 152: 21; 154: 21; 227: 15; 223: 1)
  were not run, nor six orbits anywhere, nor more than 30 cells (P and δ need 56, R 53).
  **Corrected in Result 112:** 220 groups have five-orbit combinations, not 17, and the cubic ones
  among these ten had already been run.
* **20% of the combinations (1,984) have no valid start or solution**, 24% in group 191 (1,789 of
  7,533) against 1.7% in the orthorhombic groups. I did not look into why; combinations made of
  orbits with fixed positions, which leave almost nothing to adjust, are the likely cause.
* **One pass.** There is no replicate of this tier.
* **The two group-166 structures** were shaken four times, not scanned with 200 shakes as in Result
  109, and are not identified; I did not compare them with the literature. The two structures of
  Result 109's relaxation that could not be started (groups 66 and 62; flat 5.32547 and 5.33425)
  are still not relaxed (Result 111: relaxed, 5.31557 and 5.32115).
* **The range of the flat-to-curved drop is observed, not bounded.** Everything of the "does not
  say" lists of Results 105 to 109 remains, including that the relaxer cannot change topology.

#### Grading

**D**: a negative search over 9,816 combinations in the seven groups of the Frank–Kasper phases,
with σ, Z, Kelvin and Laves recovered, μ missed and two unplaced structures at 5.3153 and 5.3172,
above Kelvin. It does not touch the open question; the correction to Result 109 changes no result.

`results/exp053_census_report_k5.json`, `results/exp053_census_refined_v7.json`.


### Result 111 — four orbits in the monoclinic and triclinic groups (3,016 combinations): nothing below Weaire–Phelan; three faults in the relaxation step found and corrected, and every structure below flat cost 5.335 is now relaxed (matched by flat cost only: Result 112)

**In plain words.** The four-orbit passes of Results 107 to 109 left out the fifteen monoclinic and
triclinic groups (1 to 15); their combinations of up to three orbits were run in Result 106. This
result runs the 3,016 combinations of four orbits that remain, at most 30 cells per primitive cell:
10.2 CPU hours, 3.8 hours on four cores, no errors. Below flat cost 5.32 it finds only known
structures: Kelvin (169 combinations in 13 groups), Z (8 in 2 groups) and a Laves phase (7 in 2
groups). Of the 38 distinct structures below flat 5.335, eight had not been relaxed: seven relax to
Kelvin's 5.30625 and one (7 cells, group 12) to 5.31578. **Nothing below Weaire–Phelan and nothing
new below Kelvin.**

The larger part of this result is about the relaxation step. Earlier results excluded some
relaxations as "mesh construction failures" (extrapolated costs of 0.85 to 4.7, below the cost of a
ball, 4.836, which no partition into equal volumes can undercut) and reported 61 others as a
"singular matrix in the relaxer". Looking for the cause I found three faults in how a foam is
rebuilt from a census record, all in my code and none in the relaxer itself, corrected them, and
redid every affected relaxation: 13 invalid meshes and the 60 failed records. Every redone
relaxation now has a valid value (a foam with four cells at every vertex), and none of the
conclusions of Results 105 to 110 changes. With the
redone ones, **every distinct structure with flat cost below 5.335 that any census pass found (327,
at most 30 cells) has a relaxed value, and so has every orthorhombic and tetragonal structure
below 5.36 (253 in these groups)** (**corrected in Result 112**: the check compared flat costs only; for 12 of the 327 and
23 of the 253 the relaxed structure has other face counts, so these are not shown to be relaxed); the lowest of this result's 68 new relaxations that is not
Kelvin is 5.31143.

**The question.** Does a structure with four orbits in the monoclinic and triclinic groups come
out below Weaire–Phelan or below Kelvin? And: is every structure the census found below flat cost
5.335 actually relaxed, with a valid foam?

#### Built

The census of Results 106 to 109 with the same settings (`results/raw/exp053m4/`, one file per
combination; `--beyond 3 16` leaves out the three-orbit combinations of Result 106, whose cells are
all at most 16; the angle range is 90° ± 60° as in the 3-orbit pass of these groups):

```
exp053_symmetric_foam_search.py --census --kmax 4 --nprim-max 30 --beyond 3 16
    --groups 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 --replicate m4 --only all --rep-seed 72
    --restarts 8 --tries 40 --clip 3.0 --angle 60 --workers 4
exp053_symmetric_foam_search.py --census-report --source-tag m4 ... --out exp053_census_report_m4.json
exp053_symmetric_foam_search.py --refine --source tag --source-tag m4 --threshold 5.335 --max-cells 30
    --skip-refined (v1 to v7) --workers 4 --out exp053_census_refined_v8.json
exp053_symmetric_foam_search.py --refine --source both --source-tag <all census tags>
    --threshold 5.335 --max-cells 30 --skip-refined (v1 to v8) --workers 4 --out ..._v9.json
exp053_symmetric_foam_search.py --refine --source tag --source-tag o4,t4 --threshold 5.36
    --max-cells 30 --skip-refined (v1 to v9) --workers 4 --out ..._v10.json
exp058_rerun_invalid_meshes.py [--cache]      (redo the invalid relaxations)
```

The container restarted once during the five-orbit pass of Result 110, not during this one.

#### The three faults

All three are in `structure_foam` and `refine` of `exp053_symmetric_foam_search.py`, which rebuild
the periodic power diagram of a census record and hand it to the relaxer.

1. **Too few images in a skewed lattice.** The periodic diagram looks at the images of the sites
   within one lattice step of the cell in the stored basis. In a needle-like or sheared lattice
   (monoclinic and triclinic cells with axis ratios of 10 : 1 or angles of 30°) a neighbour can be
   two or three steps away; the diagram then lacks faces, some "vertices" have two or three cells,
   and the relaxation of that mesh gives costs of 0.85 to 4.7. Ten relaxations of Results 105 and
   106 and of this result's first pass were like that (groups 2, 3, 11, 12, 43 and 70). `structure_foam`
   now reduces the lattice basis (`reduce_basis`, a Minkowski-style reduction with the same lattice)
   and raises the image reach from 1 to 3 until the foam reproduces the census cost.
2. **A cost check is not a completeness check.** That check was not enough. For a thin primitive
   cell (groups 70 and 74, 1.1 × 3.4 × 3.7) the faces that one lattice step of images misses are
   tiny: the flat cost is right to 10⁻⁵ (5.34434 against 5.34434 for group 74, seed 602) while
   the diagram still has vertices of three cells. The relaxations of three structures, 70/289, 74/470
   and 74/602, gave 5.102, 4.637 and 4.538, and the one above the ball's cost (5.102) would not have
   been noticed by its value. A reach is now accepted only if the foam also has vertices of four
   cells only; `refine` skips shaken foams that do not, and an audit over all 326 cached relaxations
   (`exp058_rerun_invalid_meshes.py --cache`) finds exactly these three and no other chosen foam
   with vertices of one to three cells (the unshaken ones, and the committed JSON files
   v1 to v9, contain no others).
3. **"Singular matrix" is not the relaxer.** 61 entries of the earlier refinement files (v1: 1, v2:
   2, v4: 1, v5: 2, v6: 55; 60 distinct records, since 62/31 failed in v5 and again in v6) were
   reported as failures of the relaxer's Newton step. They come from
   the first step: the power diagram of the *unshaken* sites of a census structure, whose sites
   are often exactly cospherical, raises a linear-algebra error in the diagram's own 4 × 4
   solves. `refine` now catches it and goes on with the shaken foams (four shakes of 0.002 of the
   cell size, the lowest result is kept), as it already did for foams with vertices of more than
   four cells. Shaken foams of the failing records build, have four-valent vertices and the census
   cost to 3·10⁻⁴.

Tests: `tests/test_symmetric_foam_search.py` (18 pass with the calibration tests) covers the basis
reduction, a sheared body-centred lattice that must give Kelvin's truncated octahedron, a thin
lattice record (group 74, seed 602) that must have four cells at every vertex and must be refused
when only one lattice step of images is used, and the singular fallback.

**Redone relaxations** (`results/exp058_rerun_invalid_meshes.json`, `results/exp058b_rerun_thin_lattices.json`;
mesh levels 1 and 2, lattice free, Richardson extrapolation; 754 and 3,337 CPU seconds):

| structure | cells | flat | extrapolated before | extrapolated now | what it is |
|---|---|---|---|---|---|
| 2/2 | 1 | 5.31479 | 0.852 | 5.306253 | Kelvin |
| 11/14 | 4 | 5.32098 | 3.625 | 5.306258 | Kelvin |
| 43/0 | 4 | 5.31474 | 4.378 | 5.306255 | Kelvin |
| 2/46 | 6 | 5.31485 | 3.797 | 5.306253 | Kelvin |
| 2/143 | 7 | 5.31653 | 2.702 | 5.306254 | Kelvin |
| 2/162 | 6 | 5.31538 | 3.621 | 5.306252 | Kelvin |
| 3/49 | 3 | 5.33494 | 1.707 | 5.320938 | |
| 70/7 | 2 | 5.33186 | 1.881 | 5.318566 | |
| 12/181 | 5 | 5.33125 | 2.960 | 5.317435 | |
| 12/497 | 7 | 5.32900 | 4.669 | 5.315784 | [4⁴5⁴6⁶] ×2, [4⁶6⁸] ×5 |
| 70/289 | 16 | 5.35608 | 5.102 | 5.330213 | |
| 74/470 | 16 | 5.33532 | 4.637 | 5.315796 | |
| 74/602 | 12 | 5.34434 | 4.538 | 5.320110 | |

Six are Kelvin (every cell a truncated octahedron: level costs 5.308741 and 5.306875), seven lie
above it (5.3157 to 5.3302). **All 60 failed records are covered**: for the 55 of v6 (flat 5.334 to
5.360; 50 orthorhombic and 5 tetragonal) the structure has a relaxed value of 5.31379 to 5.33903 (39
distinct values), for the other five 5.30625 (5/11, Kelvin), 5.30172 (135/72, the 24-cell structure of
Result 108, from its second description), 5.31143 (59/74), 5.31557 (66/603) and 5.32209 (11/32).
(The match is by screen cost to 3·10⁻⁵, which is how the skip lists work; 34 of the 60 have a
relaxed record of their own group and seed.) Result 112: for 19 of the 60 only the cost matches. The statement of Result 109 that "none of them can be
expected below 5.312" is replaced by the measured lowest, 5.31379.

#### Measured

**The census** (`results/exp053_census_report_m4.json`; 12.2 CPU seconds per combination, no errors):
3,016 combinations (group 1: 1, 2: 163, 3: 70, 4: 1, 5: 15, 6: 15, 7: 1, 8: 5, 9: 1, 10: 2,128, 11: 48,
12: 400, 13: 104, 14: 16, 15: 48); 3,008 have a cost (2,844 monoclinic, 164 triclinic), 3,006 with
equal volumes; 8 have no valid start (all in group 10). Below flat cost 5.32 there are 183
combinations, below 5.40 607 and below 5.60 1,543. Restarts used: 2 in 492 combinations, 3 in 1,414, 4
in 246, 5 in 148, 6 in 113, 7 in 90, all 8 in 513. Per restart, the share reaching the best cost of
the combination was 0.439 for Kelvin (169 combinations), 0.341 for Z (8; flat 5.31229) and 0.5 for
the Laves phases (7; flat 5.32790). Weaire–Phelan and the 14-cell family do not appear: both need at
most three orbits in these groups (Weaire–Phelan came up in group 15 in Result 106), so their
absence at four orbits is not a miss. 38 distinct structures lie below flat 5.335 (one per screen
cost to 2·10⁻⁵, face counts and number of cells); 8 had not been relaxed before.

**Relaxation of the eight** (`results/exp053_census_refined_v8.json`; 1,164 CPU seconds, none failed;
the first pass had given invalid meshes for 2/143, 2/162 and 12/497 and is redone as above):

| structure | cells | flat | level 1 | level 2 | extrapolated |
|---|---|---|---|---|---|
| 5/19 | 8 | 5.31559 | 5.308741 | 5.306874 | 5.306251 |
| 2/162 | 6 | 5.31538 | 5.308741 | 5.306874 | 5.306252 |
| 13/89 | 14 | 5.31572 | 5.308741 | 5.306874 | 5.306252 |
| 13/87 | 16 | 5.31920 | 5.308741 | 5.306875 | 5.306253 |
| 2/143 | 7 | 5.31653 | 5.308741 | 5.306876 | 5.306254 |
| 2/145 | 7 | 5.32230 | 5.308741 | 5.306876 | 5.306254 |
| 13/155 | 8 | 5.33216 | 5.308741 | 5.306880 | 5.306259 |
| 12/497 | 7 | 5.32900 | 5.318233 | 5.316396 | **5.315784** |

Seven are Kelvin (5.30626 in Result 101); the eighth, 12/497, is a mixture of the truncated octahedron
and a 14-faced cell with four squares ([4⁴5⁴6⁶] ×2, [4⁶6⁸] ×5), above Kelvin.

**Closing the gap below flat 5.335.** The structures of all census passes that had never been relaxed
(27 distinct below flat 5.335, all tags and the random-start trials, `results/exp053_census_refined_v9.json`;
5,209 CPU seconds, none failed): sixteen relax to Kelvin (5.30625 to 5.30626), one to **χ**
(217/99, 29 cells, 5.311947; Result 101: 5.31195), and ten to 5.3114 to 5.3212. The ten (seven
distinct structures plus three copies of one in groups 41, 20 and 56) are all arrangements of the two
Kelvin-family cells, the truncated octahedron [4⁶6⁸] and the four-square 14-hedron [4⁴5⁴6⁶], except
19/17, which has three cell classes ([4⁴5⁴6⁶] ×4, [4⁵5²6⁶] ×4, [4⁵5²6⁸] ×4):

| structure | cells | flat | extrapolated | cell classes |
|---|---|---|---|---|
| 18/0 | 10 | 5.32863 | 5.311427 | [4⁴5⁴6⁶] ×4, [4⁶6⁸] ×6 |
| 11/33 | 8 | 5.33321 | 5.312947 | [4⁴5⁴6⁶] ×4, [4⁶6⁸] ×4 |
| 148/25 | 14 | 5.33130 | 5.317342 | [4⁴5⁴6⁶] ×12, [4⁶6⁸] ×2 |
| 14/16 | 12 | 5.33190 | 5.317647 | [4⁴5⁴6⁶] ×12 |
| 10/617 | 4 | 5.33324 | 5.317971 | [4⁴5⁴6⁶] ×2, [4⁶6⁸] ×2 |
| 41/2 (= 20/14, 56/10) | 8 | 5.33368 | 5.319556 | [4⁴5⁴6⁶] ×8 |
| 19/17 | 12 | 5.33238 | 5.319945 | see above |
| 62/31 | 20 | 5.33425 | 5.321149 | |

The orthorhombic and tetragonal structures between flat 5.335 and 5.36 that were not relaxed yet
(33 distinct, including the failures; `results/exp053_census_refined_v10.json`; 36,249 CPU seconds,
none failed, three redone as above) relax to 5.31379 (35/142, 7 cells, flat 5.34391, [4⁴5⁴6⁶] ×4
and [4⁶6⁸] ×3) and above: six below 5.32, 28 below 5.33, the highest 5.34597 (141/236, 24 cells,
flat 5.35262). Nothing is below Kelvin's 5.30626 among the 68 relaxations of v8 to v10 and the
redone ones.

After this, a run of `--refine --list-only` over all census tags and the trials gives: 0 distinct
structures below flat 5.335 not relaxed (327 relaxed, matched by flat cost: Result 112), 24 between 5.335 and 5.34, and 200 below 5.36
(of 769), none of them from the orthorhombic and tetragonal passes.

**The flat-to-curved drop.** Over the 306 relaxed records (distinct by group, seed and flat cost; with the
redone values) the drop runs from 0.0037 (the Laves phases, 5.3279 → 5.3242) to **0.0390** (35/111,
9 cells, flat 5.35728 → 5.31831), with a median of 0.0140. The "0.0056 to 0.0230" of the earlier
results was a range over the subsets then relaxed. The largest drops are of structures between flat
5.34 and 5.36 (35/111: 0.0390, 57/70: 0.0356, 28/56: 0.0351, 46/30: 0.0350, 51/911: 0.0341), and
Weaire–Phelan's own drop is 0.0086. A structure at flat cost 5.335 would need a drop of 0.0467 to
reach Weaire–Phelan's 5.28834, 20% more than the largest seen; one at flat cost 5.36 would need
0.072.

#### What this does not say

* **Four orbits in the monoclinic and triclinic groups, one pass.** There is no replicate. The
  hit rates are per restart (Kelvin 0.439, Z 0.341, Laves 0.5; the calibration of Result 106 gave
  per-pass recoveries of 0.84 for σ and 0.34 for μ), so a structure with a narrow basin can be
  missed; "nothing below Weaire–Phelan" means nothing that the optimiser reaches.
* **8 combinations without a valid start and 2 without equal volumes** (group 10) were not
  looked at further.
* **The closure is on flat cost** (too weak a test of "same structure": Result 112). Below 5.335 every distinct structure of at most 30 cells found by
  any pass is relaxed; between 5.335 and 5.36 only the orthorhombic and tetragonal ones; 200
  structures of the other passes between 5.335 and 5.36 are not (24 below 5.34), nor anything above
  5.36, nor structures of more than 30 cells per primitive cell (P and δ need 56, R 53). The drop
  range, 0.0037 to 0.0390, is observed, not bounded: a structure whose relaxation drops 0.05 or more
  would have escaped.
* **The relaxer cannot change topology** (no T1 moves): a relaxed value is the cost of that
  topology, an upper bound for the best foam near it. That is why the structures between Kelvin and
  5.33 relax to values between 5.3114 and 5.3212 and not to Kelvin's.
* **The audit checks vertex valences, not the foams themselves.** A foam with four cells at every
  vertex is a complete diagram of its sites, and its flat cost was compared with the census cost
  (to 10⁻³), but I did not compare the relaxed foams' cell adjacency with the census structures'. The
  old files `exp053_census_refined.json` and `_v2.json` still contain the seven invalid records as
  published; their redone values are in `exp058_rerun_invalid_meshes.json`, and
  `exp053_census_refined_v8.json` was regenerated.
* **The structures between Kelvin and 5.33 are not identified** beyond their cell classes; I did not
  compare them with the literature, and the 24-cell structure's novelty remains open (Result 108).
* **What is still not run**: five orbits in the ten other groups (139 and nine more, 6,487
  combinations; running as Result 112), a replicate of the five-orbit pass of Result 110 (μ is
  missed two times in three per pass), five orbits in groups 1 to 15 (8,149 combinations), six
  orbits anywhere. Everything of the "does not say" lists of Results 105 to 110 remains. (The
  "ten other groups" statement is corrected in Result 112.)

#### Grading

**D**: a negative search over 3,016 combinations in the monoclinic and triclinic groups (Kelvin,
Z and a Laves phase recovered, nothing below flat 5.3123), plus a correction of my own pipeline
(three faults, 13 invalid and 61 failed relaxations redone, no earlier conclusion changed) that
completes the relaxation of every structure below flat 5.335 (by flat cost: Result 112). It does
not touch the open question.

`results/exp053_census_report_m4.json`, `results/exp053_census_refined_v8.json`,
`results/exp053_census_refined_v9.json`, `results/exp053_census_refined_v10.json`,
`results/exp058_rerun_invalid_meshes.json`, `results/exp058b_rerun_thin_lattices.json`,
`experiments/exp053_symmetric_foam_search.py`, `experiments/exp042_kelvin_problem.py`,
`experiments/exp058_rerun_invalid_meshes.py`, `tests/test_symmetric_foam_search.py`.


### Result 112 — five orbits in ten more groups (6,487 combinations): no flat cost below Kelvin's, the relaxation not run; two coverage statements of Results 110 and 111 were wrong

**In plain words.** Result 110 ran every combination of exactly five Wyckoff orbits and at most 30
cells per primitive cell in seven groups. This is the same census for the ten groups that Result 110
listed as not run (139, 141, 148, 152, 154, 221, 223, 225, 227, 229): 6,487 combinations, 18.7 CPU
hours, 4 h 41 min on four cores, no errors. Below flat cost 5.32 it finds only Kelvin (10
combinations). The lowest other structures are three in group 148 (R-3) at flat cost 5.3238. **No
curved relaxation was run**: work stopped with the census, so the values here are flat-face costs,
and whether any of these structures relaxes below Weaire–Phelan is not tested.

While checking coverage for this entry I found that two statements of Results 110 and 111 were
wrong (below, "Two corrections").

**The question.** Does a structure with five orbits in these groups come out below the
Frank–Kasper phases already known?

#### Built — nothing new

The census of Result 110 with another seed (`results/raw/exp053k5b/`, one file per combination):

```
exp053_symmetric_foam_search.py --census --kmax 5 --nprim-max 30 --beyond 4 30
    --groups 139 141 148 152 154 221 223 225 227 229 --replicate k5b --only all --rep-seed 82
    --restarts 8 --tries 40 --clip 3.0 --workers 4
exp053_symmetric_foam_search.py --census-report --source-tag k5b --kmax 5 --nprim-max 30 --beyond 4 30
    --groups 139 141 148 152 154 221 223 225 227 229
```

#### Measured

`results/exp053_census_report_k5b.json`; 10.4 CPU seconds per combination:

| group | combinations | equal-volume structures | cost, volumes unequal | no valid start | lowest flat cost |
|---|---|---|---|---|---|
| 139 | 5,697 | 5,141 | 45 | 511 | 5.31474 |
| 141 | 236 | 236 | 0 | 0 | 5.31474 |
| 148 | 64 | 64 | 0 | 0 | 5.31474 |
| 152 | 21 | 21 | 0 | 0 | 5.34113 |
| 154 | 21 | 21 | 0 | 0 | 5.33835 |
| 221 | 273 | 140 | 10 | 123 | 5.31474 |
| 223 | 1 | 1 | 0 | 0 | 5.76802 |
| 225 | 100 | 68 | 5 | 27 | 5.36975 |
| 227 | 15 | 15 | 0 | 0 | 5.35546 |
| 229 | 59 | 37 | 5 | 17 | 5.45781 |
| all | 6,487 | 5,744 | 65 | 678 (10.5%) | |

Below flat cost 5.32 there are 10 combinations (all Kelvin), below 5.40 96 and below 5.60 962.
Restarts used: 2 in 712 combinations, 3 in 1,713, 4 in 1,015, 5 in 595, 6 in 383, 7 in 258, all 8 in
1,811. Known structures: Kelvin (10 combinations in 4 groups; 0.571 of restarts reach the best cost)
and a Laves phase (1, group 148, flat 5.32790). 13 distinct structures lie below flat 5.335. The
lowest:

| structure (group / combination) | cells | flat | relaxed counterpart |
|---|---|---|---|
| 221/761, 139/8504 | 16, 12 | 5.31474 | Kelvin |
| 148/117 | 21 | 5.32377 | **none** |
| 148/119 | 20 | 5.32380 | flat cost only (166/661, which relaxes to 5.315258) |
| 148/118 | 21 | 5.32382 | flat cost only (166/661) |
| 148/113, 148/110 | 23 | 5.32673, 5.32676 | 166/652, which relaxes to 5.317171 |
| 148/151 | 12 | 5.32790 | Laves |

148/117 (Wyckoff 18f ×3, 6c, 3b), rebuilt with its sites shaken by 0.002 (flat 5.32381, four cells
at every vertex), has the cells [4¹5¹⁰6²] ×6, [4¹5¹⁰6³] ×6, [4⁴5⁵6⁴7¹] ×6, [4⁶5³6⁴7³] ×2 and
[5¹²] ×1; 148/118 has the same face count per orbit.

#### Two corrections

**1. Which five-orbit combinations have not been run.** Results 110 and 111 (and `NEXT_STEPS.md`)
speak of "the ten other groups with five-orbit combinations". That is wrong by a wide margin. With
at most 30 cells, **220 of the 230 groups have five-orbit combinations, 458,647 in all** (group 47
alone has 141,387). All passes together have run **19,607 of them (4.3%), in 39 groups**: the 28
cubic groups that have any (the passes c5 and c5b) and 11 others (19, 62, 136, 139, 141, 148, 152,
154, 166, 191, 194). So 221, 223, 225, 227 and 229 had already been run twice, and of this
result's 6,487 combinations 6,039 are new and 448 are a third pass. What holds: every combination of
at most four orbits and 30 cells, in all 230 groups, is in at least one census cache (checked by
the Wyckoff letters).

**2. "Every structure below flat 5.335 is relaxed."** Result 111 says so (327 structures), and
that every orthorhombic and tetragonal one below 5.36 is (253). The check behind it, which is also
how `--skip-refined` works, compared flat costs only (to 3·10⁻⁵), and two different structures can
have the same flat cost. Asking in addition for the same fraction of cells with each number of
faces:

| | distinct | same cost and face counts | cost only | neither |
|---|---|---|---|---|
| all passes before this one, below 5.335 | 327 | 315 | **12** | 0 |
| orthorhombic and tetragonal, below 5.36 | 253 | 230 | **23** | 0 |
| all passes including this one, below 5.335 | 335 | 320 | 14 | 1 |
| all passes including this one, below 5.36 | 787 | 479 | 101 | 207 |

An example of "cost only": group 10, 6 cells all with 14 faces, flat 5.33014, was counted as relaxed because
the 7-cell structure 44/93 with 13- and 14-faced cells has that flat cost. Face counts of a flat
diagram can differ between two descriptions of one foam when the diagram is degenerate, so some of
these may be relaxed after all; none was checked by relaxing. The same applies to the 60 failed
records of Result 111: 34 were relaxed themselves, 7 are covered by a structure with the same cost
and face counts, and **19 only by cost** (flat 5.3316 to 5.3585). Their values in "5.31379 to
5.33903" are not established; the lowest, 5.31379, is a record's own (35/142).

What the correction does to the conclusions: the 12 structures below 5.335 that are cost only lie
at flat 5.3301 to 5.3350, and the 19 failed ones at 5.3316 and above. Each would need a drop of at
least 0.0418 to reach Weaire–Phelan, more than the largest drop measured (0.0390). That is an
observed range, not a bound.

#### What this does not say

* **Nothing is known about the relaxed costs of the new structures.** 148/117 is not relaxed, and
  148/118 and /119 are cost-only matches. From flat 5.3238 a drop of 0.0354 would reach
  Weaire–Phelan, which is inside the measured range (0.0037 to 0.0390), so this result does not
  exclude them. Relaxed structures of nearly the same flat cost came out at 5.306 to 5.316.
* **678 combinations have no valid start** (511 in group 139, 123 of the 273 in group 221, 27 in
  225, 17 in 229). Not looked into.
* **One pass**, and structures with narrow basins are missed (μ was, in Result 110).
* **Five orbits are 4.3% run**, six orbits and more than 30 cells not at all.
* Everything of the "does not say" lists of Results 105 to 111 remains.

#### Grading

**D**: a negative search on flat cost over 6,487 combinations, not followed by relaxation, and a
correction of two of my own coverage statements. It does not touch the open question.

`results/exp053_census_report_k5b.json`, `results/exp053_unrelaxed_below_5p36.json` (the 308
distinct structures below flat 5.36, from all passes, that are not relaxed or matched by cost only,
with their full census records: the caches under `results/raw/` are not in git).
