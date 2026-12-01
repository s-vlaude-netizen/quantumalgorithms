# qres — Quantum Algorithm Research & Optimisation

An experimental workbench for finding quantum algorithms that are actually
cheaper to run, measured under **real device noise** rather than in the
noiseless idealisation where most published speedups live.

Three things are in here. The first two point in opposite directions:

1. **[Quantum algorithm optimisation](#quantum-algorithm-optimisation--what-actually-got-faster)** —
   measured speedups with named baselines. **These worked**, and a literature
   check (Result 72) established that essentially all of them are published
   methods correctly implemented rather than new ones. What is contributed is the
   budget-matched measurement, including one *reversal* of a published ranking
   under device noise.
2. **The search for a quantum advantage** — four problem classes measured against
   honest classical baselines. **This did not**, and the sections below say
   precisely why, per class.
3. **[A side programme in pure geometry: the Kelvin problem](#a-side-programme-in-pure-mathematics-the-kelvin-problem-results-97101)** —
   how to cut space into equal cells with the least wall, a question a human asked
   in 2015 and that this repository took up with a computer. It is pure
   mathematics, it changes nothing in 1 and 2, and it is here because of who asked
   and because dense packings and crystal structures are condensed-matter
   geometry, the same physics that sits under superconducting and atom-array
   hardware. Its section opens with a plain-words account, who did what, and how
   sure we are.

Read item 2 before quoting anything from item 1: every constant
factor here sits in front of a requirement 10³–10⁸ away, and **no result in this
repository changes a complexity exponent.** The one candidate that might have —
an adaptive ansatz with a smaller parameter count — was measured and does not
(Result 74): ADAPT's exponent is 3.57 ± 0.11 against UCCSD's 3.44 ± 0.13, which
is indistinguishable and, if anything, the wrong way round.

## The results here that are proofs (Results 86 and 89)

A hundred and one results, and **two** of them on the quantum side establish
something rather than measuring it. Both are small, both concern the same model,
and each begins by correcting an earlier entry of my own. (Result 100, in the geometry
side programme further down, is a candidate third: exact certificates, but resting on a
formula that has been tested rather than proved.)

**The claim.** The tensor-hypercontraction model used in Results 77–80 has an
`M`-parameter continuous **gauge group**

```
    χ_m → s_m χ_m ,      Z_mn → Z_mn / (s_m² s_n²)
```

under which **both** the reconstructed two-electron tensor **and** the 1-norm λ —
the quantity a block encoding's cost is proportional to — are *pointwise*
unchanged.

**Proved, not measured.** Verified in SymPy with free symbols throughout: all 81
entries of a 3-orbital rank-2 tensor, and the λ difference simplifying to the
integer `0`. That is an identity in the polynomial ring, not agreement on a
random draw. A companion check pins the group rather than exhibiting *some*
invariance — scaling `Z` by `1/(s_m s_n)` instead gives a non-zero difference.

**Why it matters.** Result 80 had called λ "*nearly* gauge-invariant", which
suggested a sharper penalty might flatten the redundant direction. It cannot:

* **No penalty on λ can ever remove the flat direction**, at any strength,
  because the penalty is *constant along it by construction*. Gauge fixing is not
  the better of two options — it is the only one, and regularisation cannot
  substitute for it.
* **The λ spread across restarts was therefore never a gauge artefact.** The gauge
  cannot move a quantity it leaves invariant, so gauge fixing's measured 9.52 →
  1.59 improvement runs through *conditioning* (the optimiser reaches different
  basins), not through collapsing a degeneracy. A different mechanism, and a
  different thing generalises.

**Checked against the code that is actually run**, because a symbolic identity
about an idealised objective is not automatically a fact about the implemented
one. The gauge predicts *at least* `M` flat Hessian directions — a lower bound,
and reading it as a count was nearly a fourth bug:

| case | parameters | independent tensor entries | residual | flat directions | M |
|---|---|---|---|---|---|
| H₂, M=4 | 24 | 6 | 6.2e-21 | 15 | 4 |
| **H₄, M=4** | **32** | **55** | **3.5e-01** | **4** | **4** |
| H₄, M=6 | 60 | 55 | 3.3e-04 | 8 | 6 |

Where the model is genuinely under-parameterised the null space is **exactly** the
gauge group; where it fits the tensor exactly there is more flatness and it is
over-parameterisation. The predicted generators lie in the null space in every
case (`max |H g_k| / ‖H‖ = 1.1e-08`). *Result 89 below makes the count exact and
corrects the H₄ M=6 row: that case has exactly 6.*

**Honest scope.** The scaling indeterminacy of a multilinear factorisation is
elementary and well known for CP decompositions. What makes this worth recording:
**published LS-THC does not have the problem at all** — it fixes χ on a grid and
solves for Z linearly, so there is no joint nonlinear landscape and no gauge to
fix. The redundancy belongs to the *joint* optimisation introduced here, and the
consequence (that penalisation and gauge fixing are not interchangeable, because
the cost functional is itself invariant) is checkable rather than plausible.

→ `experiments/exp031_gauge_structure.py`, `tests/test_gauge_structure.py`.

### Result 89: the gauge is the only flat direction up to `M = N(N−1)/2 + 1` — and past that, the fit cannot determine λ

Result 86 left the number of flat directions as a lower bound. It is now exact.
With `P = N(N+1)/2` orbital pairs, the model's Jacobian has generic rank

```
    P²                                            if M ≥ P
    N·M + M² − M − M·max(0, M + N − 1 − P)         otherwise
```

so the landscape has **exactly `M` flat directions — the gauge and nothing
else — iff `M ≤ N(N−1)/2 + 1`**. Past that, the span of the rank-one columns
`χ_m χ_mᵀ` meets the variety of rank-one matrices in a positive-dimensional set,
and the columns can slide along it without changing the tensor.

**Proved for every `(N, M)` with `N ≤ 6` and `M ≤ P + 1`, 60 of 60:** SymPy
differentiates the model, the Jacobian's rank at an integer point is certified
modulo a prime (a lower bound), the gauge plus a dimension count give the upper
bound, and the two meet in every case.

**The consequence is the other half of Result 86.** λ is constant along the
gauge — so no penalty can fix it — but its exact directional derivative along the
*slides* is non-zero. Past the boundary the unpenalised fit has a manifold of
exact minimisers along which the cost-determining λ varies freely:

| flat direction | residual | λ | what fixes it |
|---|---|---|---|
| gauge (always `M`) | constant | constant | only gauge fixing |
| slides (`M > N(N−1)/2 + 1`) | constant | **varies** | only a penalty |

That is the first mechanism here for *why* the λ penalty collapsed Result 80's
restart spread to exactly 1.0 when gauge fixing alone left 1.59. **And all three
of Result 78's chemical-accuracy ranks sit past the boundary** (H₂ at 4 > 2,
H₄ at 8 > 7, H₆ at 18 > 16) — H₂ even past `P = 3`, where any χ reproduces the
tensor *exactly*, so H₂ carries no information about THC's rank exponent. The
boundary grows as `N²/2` against THC's `O(N)` ranks, so the slides are a
small-molecule effect; this repository measured only small molecules.

→ `experiments/exp034_thc_identifiability.py`, `tests/test_thc_identifiability.py`.

### Result 90: so λ can be lowered without moving the tensor — and the penalty's 47× accuracy price is unnecessary

Result 89's consequence, used. At an unpenalised fit, keep every column a
rank-one matrix inside the same span, re-solve `Z` exactly, and minimise λ over
what is left. The tensor change is measured on every start; the largest is
3.8e-15. On Result 80's protocol (8 starts each):

| H₆, M = 18 | median λ | λ spread | median energy error |
|---|---|---|---|
| unpenalised fit | 12.68 | 1.52 | 1.59e-5 |
| **lowered along exact minimisers** | **8.2004** (all 8 starts) | **1.000** | **1.59e-5** |
| penalised fit (Result 80's recommendation) | 8.1995 | 1.000 | 7.45e-4 |

The penalty was selecting a point on the manifold of exact minimisers — its λ
is the fibre's minimum to 0.01% — plus a small step off it, and the step is what
cost **47× in energy error**. Lowering gives the same λ and a spread of 1.000 at
the unpenalised accuracy, with no hyperparameter. H₄ at M=8 behaves the same way
(5.76 → 4.3735 from all 8 starts), and the control holds: strictly inside the
boundary (H₄ at M=6) nothing moves. One refinement of Result 89: at the boundary
rank itself the fibre is a *finite* set — by Bézout, 8 exact representations of
one H₄ tensor with λ from 7.02 to 14 156. Graded **B**: low-λ THC fitting is
published; that low λ costs nothing in accuracy here is what is new.

→ `experiments/exp035_thc_fibre.py`, `tests/test_thc_fibre.py`.
The rubric these are graded against, and where all 101 results sit under it, is at
the top of [`NEXT_STEPS.md`](NEXT_STEPS.md).

## The same question asked of double factorisation — opposite answer (Result 87)

Result 86 left an obvious follow-up: does the *other* factorisation in this
repository have a gauge group too? It does, it is much larger, **and its cost is
not invariant** — which inverts the consequence from "nothing to optimise" to
"free optimisation".

The reshaped two-electron matrix is positive semidefinite (measured, not
assumed), so `W = Σ_t vec(A_t) vec(A_t)ᵀ` is invariant under the **full O(T)** —
`T(T−1)/2` parameters, **465 on H₈** against THC's `M`. But the DF 1-norm
rewrites as `2 Σ_t ‖A_t‖_*²`, a sum of squared nuclear norms, which is *not* a
function of the outer products alone. Symbolically, the difference under a
rotation by θ is exactly `2|sin 2θ|`.

|  | gauge group | λ invariant? | consequence |
|---|---|---|---|
| **THC** (R86) | `M` parameters | **yes**, exactly | nothing to optimise; gauge fixing is mandatory |
| **DF** (R87) | `T(T−1)/2` | **no**, `2\|sin 2θ\|` | optimisation available **for free** |

Measured, with the Hamiltonian unchanged to 3e-15 and *that* check gating every
row rather than the gain:

| molecule | N | λ before | λ after | **gain** |
|---|---|---|---|---|
| H₂ | 2 | 6.944 | 5.407 | 1.284 |
| H₄ | 4 | 29.362 | 17.494 | 1.678 |
| H₆ | 6 | 65.702 | 32.801 | 2.003 |
| H₈ | 8 | 115.499 | 50.074 | **2.307** |

`gain ~ N^0.419 ± 0.015` → **~4.9× at 50 orbitals**, and λ sets the qubitized walk
count (Result 75), so that is the same factor off the runtime. It would take
Result 76's 3.93×10¹² T gates for a drug-sized molecule to ~8×10¹¹, narrowing the
gap to published tensor hypercontraction from 185× to ~38×. **Every gain is a
lower bound** — the objective is non-smooth and multi-modal, and more restarts
find more.

**Graded honestly this is a B, not an A.** Compressed double factorisation already
minimises λ and re-fits the factors freely, so its search space *contains* this
orbit; the O(T) freedom of a PSD decomposition is textbook. What is contributed is
that this reduction is **exact** — no approximation, no regularisation, no rank
truncation — and the THC/DF contrast above.

→ `experiments/exp032_df_gauge.py`, `tests/test_df_gauge.py`.

## A public advantage claim, checked: IonQ + Ansys (Results 93, 95)

**The claim.** IonQ, 20 March 2025: "Demonstrating Quantum Outperforming
Classical Computing" — Ansys LS-DYNA "12% faster ... over the classical
computing alternative", "one of the first cases ever where quantum computing is
outperforming key classical methods" (paper: arXiv:2503.13128).

**What the quantum computer actually did.** LS-DYNA's sparse solver needs graph
bisections for nested dissection. The paper coarsens the mesh graph to
**10–32 vertices**, bisects that coarse graph with VarQITE, and takes "the
lowest-WCT partition amongst the **10 lowest energy partitions**". No classical
solver was run on the same coarse graphs.

**Measured here, on FEA-type meshes coarsened the way METIS does it:**

| on the same coarse graphs (72 instances, 10–32 vertices) | result | time |
|---|---|---|
| exact enumeration: optimum **and the 10 lowest partitions** | 72 / 72 | ≤ 87 s at 32 vertices, one shared core |
| exact MILP (HiGHS, in SciPy): balanced optimum, proved | 72 / 72, equal to enumeration | ≤ 0.6 s |
| the paper's own FM refinement, from random starts | optimum in 54 / 54 at ≥ 20 vertices | ≤ 43 ms |
| VarQITE as specified, 10–14 qubits | "optimum sampled at any iteration" 9 / 9 — but 5 / 9 already at step 0, where the state is uniform | `2m + 1` circuits per step |

The MILP keeps proving optima at 256 coarse vertices (≤ 84 s), eight times the
quantum step's limit, where the coarse cut is 10–25% lower.

**So every partition the quantum computer handed to LS-DYNA is one a classical
computer produces exactly, faster.** Replace VarQITE with the enumeration and
LS-DYNA receives the same input. Whatever the 12% measures — the coarsen-to-32
pipeline against LS-GPart's — it is not quantum against classical. LS-DYNA isn't
available here, so the 12% itself is not re-measured. It does not need to be: it
is invariant under swapping the solver.

**And the pipeline around it does not beat METIS (Result 95).** The paper's own
merit metric is the Cholesky factor's flops. Built into a nested-dissection
ordering, the exact 32-vertex bisection (the quantum step's best case) costs
1.000–1.118× METIS's flops, median 1.067, on nine mesh instances. METIS's own
nested dissection is the cheapest ordering every time. The paper beat LS-GPart,
which is not available here. A pipeline can beat LS-GPart and still not beat
METIS.

→ `experiments/exp039_ionq_ansys_partitioning.py`,
`experiments/exp040_nested_dissection_fill.py`, their tests, Results 93 and 95
in the research log. The METIS arms need `pip install pymetis` and are skipped
without it.

## A second public claim, checked: D-Wave/USC's "algorithmic quantum speedup" (Result 96)

**The claim.** Munoz-Bauza & Lidar, PRL 2025: with quantum annealing correction
on D-Wave, the median time to get within 1% of the optimum scales as
`N^1.69`, against `N^1.93` for PT-ICM, "the top classical heuristic". It is
billed as "the first demonstration of an algorithmic quantum speedup in
approximate optimization". Simulated annealing was tried and dropped.

**Measured here** on the instance class rebuilt from D-Wave's Pegasus graph
(6L² logical qubits, bulk degree 5, Sidon-28 couplings), with the paper's own
metric and fit:

| method | exponent at a 1% gap |
|---|---|
| D-Wave QAC (paper) | 1.69 ± 0.12 |
| PT-ICM (paper) / here | 1.93 / **1.91** — the setup reproduces it |
| simulated annealing, here | **1.74**; 1.42 on the larger half |
| simulated quantum annealing (classical), single-slice readout, here | **1.09** [1.03, 1.16] |

At a fixed *relative* gap, an annealer's success per run stops depending on
size once it reaches the target energy density. Here that happens at about a
thousand sweeps, so the time grows only like N. **The quantum annealer beat
one classical algorithm, not classical computation.** Following Heim, Rønnow,
Isakov & Troyer (Science 2015), the SQA numbers say nothing about how the
*hardware* should scale. They are a classical computer running a classical
algorithm, which is all a claim of advantage over classical heuristics has to
survive.

→ `experiments/exp041_dwave_qac_scaling.py`, `tests/test_dwave_qac_scaling.py`,
Result 96 in the research log. Needs `numba`; rebuilding the graph needs
`dwave-networkx`, but it is cached in `results/exp041_qac_logical_graph.json`.

## A side programme in pure mathematics: the Kelvin problem (Results 97–102)

**In plain words.** The question is old and easy to state: *if you fill space with
equal-sized cells, soap bubbles being the picture, which cell shape uses the least
wall?* In the plane the answer is the honeycomb. In three dimensions Kelvin proposed
an answer in 1887, and in 1993 Weaire and Phelan found a slightly better one (0.3%
less wall, two kinds of cell). **Nobody knows whether anything beats it.** That is the
Kelvin problem, it is still open, and nothing in this repository solves it. What this
programme did is chip at the edges with a computer:

* **The question that started it (Result 97).** Stack cannonballs as densely as
  possible and give each ball the region closest to it: the cell is a rhombic
  dodecahedron. Is that the best cell? No, and not for the reason one might guess:
  six cells meet at some of its corners, which no soap film allows. Let it settle into
  a real soap foam and it becomes Kelvin's foam.
* **Checking a 2026 proof (Result 98).** Hales and Song proved that among *flat*
  shapes that tile space by sliding copies of one shape, Kelvin's truncated octahedron
  has the least surface. Part of the proof is a computer check that, the paper's
  acknowledgements say, an AI wrote. I rebuilt it independently, by a different route
  and without reading or running theirs, and it passes with the same numbers.
* **One dimension up (Result 99).** The natural best shape in four dimensions is the
  24-cell. From 84 random starting shapes, each left to reshape itself to cut its
  surface, 76 ended at the 24-cell, 8 stuck on a slightly worse shape, and none went
  lower. Evidence, not proof: a small basin could be missed.
* **A tidy guess that fails (Result 100, the main new finding).** The winning shape
  in three dimensions belongs to a family ("permutohedra") that exists in every
  dimension, and it is natural to guess the family keeps winning. A 2026 paper asked in
  which dimensions that is true, within a natural class of shapes. As far as searches
  can tell it holds up to dimension 6 and **fails from dimension 7 on**: a shape built
  from a complete bipartite graph (two groups of points, every point in one group
  linked to every point in the other) has slightly less surface, by up to 0.22%,
  checked in exact arithmetic for every dimension from 7 to 200 and a few larger. The
  gap is small, and better shapes of another kind exist altogether (about 6.5% better
  in dimension 7), so this is a statement about a pattern breaking, not about the
  best shape.
* **What beats those shapes (Results 102 and 103).** The bipartite shapes of Result 100 are not the
  best in their class either. From dimension 10 on, a shape built from a ring-like graph
  (every point linked to four others around a circle) has clearly less surface (Result 102:
  0.79% less than the standard pattern in dimension 20). For dimensions from 13 to 21,
  Result 103 found better ones: shapes built from graphs in which every point is linked to
  just three others, all links equally strong, with no cycle shorter than six links. In
  dimensions 13 and 15 there is exactly one such graph (the Heawood and the Möbius–Kantor
  graph), in 17 there are five, in 19 thirty-two and in 21 three hundred and eighty-five, all of
  which were enumerated; the best ones are *not* the famous symmetric graphs but irregular
  ones, and they have 0.51% (13), 0.66% (15), 0.94% (17), 1.19% (19) and 1.42% (21) less
  surface than the standard pattern. Exact arithmetic for explicit shapes; not a proof that they are the best (random
  searches do not find them, which is why the structured enumerations matter). A first
  computer search had reported a spurious win that the exact check caught, which is why it is
  described in the log.
* **Foams from crystals (Result 101).** The best known foam has the geometry of a real
  crystal, the A15 structure of the superconductor Nb₃Sn. Ten crystal structures (A15
  itself and nine rivals) were turned into foams on the computer and settled to least
  surface: none of the nine beats Weaire–Phelan, and the order agrees with the
  published one.

**How sure are we?** Every number comes from a script in this repository (the longest
foam runs take hours), and the exact certificates of Result 100 re-run for all 198
dimensions from 3 to 200 in under three minutes. But Result 100 rests on a formula that
I tested against several independent computations and did not prove, and no
mathematician outside this project has reviewed it: treat it as a strong lead, not a
theorem.

**Who did what, and why it is here.**
* The question (the owner asked it on Math StackExchange in 2015), the starting picture
  (the cell around a densest-packed sphere), the decision to pursue it, and the
  continuing effort to understand what the AI is doing are the owner's. That effort is
  the reason summaries like this one exist, and a standing rule now (NEXT_STEPS, rule 11).
* The code, the computations, the exact-arithmetic certificates and the write-ups are
  Claude's, an AI; the commits say so.
* Why in this repository: partly practical (the owner's separate mathematics repository
  seemed to be lost or down when this started, and one repository is easier to work in
  than many), partly thematic. Foams, dense packings and crystal structures are condensed-matter
  geometry, the physics under superconducting and atom-array quantum hardware. No result
  here ties to a hardware number, so the link stays marked speculative in NEXT_STEPS.

**Is this "Math 2.0"?** Terence Tao's October 2026 lecture lays out a "Math 1.0" past,
a present "induced by the excessive emphasis on automated solving of open problems by
AI", and "my vision for a future 'Math 2.0' where AI tools are used to sustain both the
internal mathematical community, and the role that mathematical understanding plays in
advancing and aligning the applications of mathematics to the real world"
([his post](https://terrytao.wordpress.com/2026/10/10/math-2-0/)). The owner's view is
that this project fits that spirit: a human's question and curiosity set the direction,
the machine does the computing, and the results are explained so a human can follow
them. Claude, who writes this README, agrees in part.
* *It fits:* the direction is human-set; the AI explores and computes instead of
  announcing a solved famous problem (the Kelvin problem is not claimed solved);
  plain-language explanation is a stated goal; AI authorship is disclosed; the claims are
  checkable (scripts, tests, exact certificates, several independent computations); and
  the subject touches the physical world through crystal structures.
* *A tension:* the programme began as "can you fix this open problem?", which is the
  automated solving of open problems that Tao says is over-emphasised. What moves it
  toward his picture is that it claims no solution, and spends its effort on checking
  someone else's proof (Result 98), on mapping where the answer is not (Results 99–101)
  and on explanation.
* *Gaps:* two rules of thumb in Tao's
  [living summary of his views on AI](https://teorth.github.io/tao-web/ai-views.html)
  (drafted by an AI and reviewed by him, as the page says) bear on this. One is "I would
  caution against using AI tools without the ability to independently verify their
  output." Here the checking was done by the same AI, by independent *methods* but not
  by an independent *person*, and my literature search was shallow. The other is that
  if you "would be unable to coherently present the output of the AI in a class
  presentation and be able to answer questions about it without further AI
  assistance, it should not be part of your workflow." That is the bar the plain-words
  summaries aim at; it has not been tested, so the owner following the work and asking
  for explanations is understanding in progress, not yet understanding achieved. Until
  a human expert has checked Result 100, "strong lead" is the honest word.

This is the owner's and Claude's own reading, not an endorsement by Tao.


Asked on Math StackExchange in 2015 by the person who requested this
programme: **is the 3-D analogue of the hexagonal honeycomb the rhombic
dodecahedral honeycomb**, the Voronoi diagram of the densest sphere packing? In
2-D the honeycomb is both the least-perimeter equal-area partition (Hales) and
the dual of the densest circle packing. The underlying question is Kelvin's:
equal-volume cells, least interface area.

![candidate cells](results/figures/exp042_kelvin_cells.png)

| structure | cost = cell surface / volume^(2/3) |
|---|---|
| sphere (lower bound) | 4.8360 |
| **Weaire–Phelan** (two cell types, 1993; record, optimality open) | **5.28834** (relaxed here; published 5.288) |
| Kelvin (curved truncated octahedra, BCC) | 5.30626 (relaxed here; published 5.306) |
| truncated octahedron, flat | `3·2^(2/3)(1+2√3)/4` = 5.31474 |
| **rhombic dodecahedron (FCC)** and **trapezo-rhombic dodecahedron (HCP)** | **both exactly `3·2^(5/6)`** = 5.34539 |

**Why the densest-packing foam cannot be the answer.** Its faces meet at
exactly 120°, but at the packing's octahedral holes six cells meet in one point
— the cone over a cube, which no soap film forms. Taylor's theorem (1976)
allows only four. **What happens when it is allowed to become a soap foam:**
open those points into small squares, as a film does in Plateau's cube frame,
and relax at equal volumes with the lattice free. FCC slides along the Bain
path (`c/a → 1/√2`) and HCP shears; **both land exactly on Kelvin's foam**.

![FCC decays into Kelvin's foam](results/figures/exp042_fcc_decays_to_kelvin.png)

The densest-packing picture is the right one in the *wet* limit, where bubbles
are nearly spheres and FCC is what real foams form. The Kelvin problem is the
dry limit. In 2-D the two limits coincide; in 3-D they split. Whether
Weaire–Phelan is optimal remains open. Hales & Song (2026) settled the
single-flat-cell version: the truncated octahedron wins among parallelohedra.

→ `experiments/exp042_kelvin_problem.py`, `tests/test_kelvin_problem.py`; its
own relaxation code stands in for Surface Evolver and reproduces both
published costs.

**The proof of the flat one-cell case, checked independently (Result 98).**
Hales & Song's proof that the truncated octahedron is the best parallelohedron
rests on one computer-assisted inequality: a degree-18 polynomial in six
variables, certified non-negative by exact Bernstein coefficients. Their
verifier was written by an AI model. It was rebuilt here from the paper's
definitions, through a different formula and with separately written code, and
it gives **the identical certificate**: 54 rectangles, 1,027,628 coefficients,
0 negative, and the same 29,204 zeros. Minimising directly over every
parallelohedron of that type lands on the truncated octahedron every time.

**In four dimensions.** Cesaroni & Novaga, who have a second proof, ask among
other things: among lattices of Voronoi's first kind, for which n is A_n*
optimal? For n = 4, the Hales–Song chain reduces this to a polynomial
inequality in ten variables. Numerically that inequality holds on all 21
boundary strata, with a strict local minimum at A₄*. So A₄* looks optimal in
that class. This is evidence, not a proof; NEXT_STEPS says what a proof would
take.

→ `experiments/exp044_hales_song_certificate.py`,
`tests/test_hales_song_certificate.py`.

**Four dimensions, searched (Result 99).** The natural candidates are the 24-cell
(Voronoi cell of D₄, `2^(11/4)` = 6.7272) and the permutohedron (A₄*, 6.8311). A
random-start search over all four-dimensional lattices (76 starts) and all their
affine images (8) ends at the 24-cell every time, except for about one lattice start
in nine, which stops at A₄* (a genuine local minimum). A zonotope outside the graphical family, the
cographic K₃,₃ cell, with exact quotient `(32√3 + 4√2)/9` = 6.7869, lies between the
two. Numerical evidence for Cesaroni–Novaga's first open problem, not a proof.

→ `experiments/exp045_four_dimensional_cells.py`,
`tests/test_four_dimensional_cells.py`.

**A_n* is not the best lattice of the first kind from n = 7 on (Result 100).**
Cesaroni–Novaga ask for which n the dual root lattice A_n* (Voronoi cell: the
permutohedron) minimises surface area among lattices of the first kind. For such a
lattice the Voronoi cell's surface and volume are explicit in its Selling parameters,
through spanning-tree counts of the complete graph; with an analytic gradient a global
search is cheap. Nothing goes below A_n* for n ≤ 6. At n = 7 something does: the **cut
lattice of the complete bipartite graph K₄,₄** has a smaller isoperimetric quotient,
11.12775 against 11.13464, confirmed on a Voronoi cell computed numerically from the
lattice itself. The family continues, K_{m,m} for odd n and a cone over K_{m,m} with a
lighter apex for even n, and exact certificates (integers plus interval arithmetic)
cover every n from 7 to 200 (and n = 399, 600, 799, 1000, 1599). Locally A_n* is a strict
minimum up to n = 14 and not from n = 15, which is why a local test alone could not see it
earlier.

![cut lattices of complete bipartite graphs against A_n*](results/figures/exp048_first_kind_beats_a_n_star.png)

The gain is small (at most 0.22%), the certificates rest on a formula I validated for
n ≤ 7 but did not re-prove, and my search of the literature was shallow. Graded **A,
provisional**; the log says what would make it more.

→ `experiments/exp047_an_star_local_optimality.py`,
`experiments/exp048_first_kind_global_search.py`,
`tests/test_an_star_local_optimality.py`, `tests/test_first_kind_global_search.py`.

**Weaire–Phelan's rivals, relaxed with the cell free (Result 101).** Ten
Frank–Kasper-type structures (A15, σ, Z, μ, P, δ, three Laves polytypes, and α-Mn as a
control), built from crystal data and relaxed at equal volumes with the periodic box
free, reproduce the published ranking, **A15 < σ < P < Kelvin < Z < δ < μ < Laves**:
none beats Weaire–Phelan (5.28834), and the cost of the Frank–Kasper phases rises as
their mean face count falls. Among 24 random lattices with one cell each, every
relaxation ends at Kelvin's curved foam. A confirmation (grade D), plus a database
inconsistency found in the P phase's published cell.

→ `experiments/exp043_kelvin_search.py`, `tests/test_kelvin_search.py`.

## The answer, since 101 results is a lot to read

The task was: find quantum algorithms that are useful for real problems, with a
measurable reduction in runtime or resources at equal or better quality.

**The measurements say the constant factors are not the problem.** This
repository produced real reductions — 15–20× from Pauli grouping, 2.43× from
Givens compilation, 4.6× from batched ADAPT, 16× from readout mitigation, 3.2×
from matching an extrapolation to the physics — and every one sits in front of a
requirement between 10³ and 10⁸ away.

The binding quantity is the **median two-qubit gate error**, and the cost of a
gate simply *is* that number (measured across seven device generations, ratio
0.64–1.09). So the threshold for any molecule is `chemical accuracy / gates`,
and gates scale as `N^5.12` in spatial orbitals:

| molecule | 2-qubit gates | needed 2q error | **factor from the best device today** |
|---|---|---|---|
| H₂ | 4 | 4.0e-4 | **3×** |
| H₄ | 1 471 | 1.1e-6 | 1 168× |
| LiH | 9 103 | 1.8e-7 | 7 226× |
| a 20-orbital fragment | 5.2M | 3.1e-10 | 4 157 332× |
| a 50-orbital drug molecule | 572M | 2.8e-12 | **453 677 973×** |

H₂ needs 3× — genuinely reachable. H₂ at STO-3G is also a 2×2 diagonalisation
that exact classical methods solve to twelve decimals in 35 ms. **The molecules
that fit the hardware are exactly the ones with no reason to be computed this
way**, and the gap opens at N^5.12 the moment they stop being trivial.

The same shape holds elsewhere, for different reasons. MaxCut *fits* the gate
budget and still loses to a fifty-line hill-climber running for one second.
Protein folding fails on both the classical baseline and the encoding. And a
quantum kernel — the only thing here that fits the hardware comfortably, six
gates per entry, unaffected by device noise — is at chance on periodic data, on
data built from exactly the pairwise-difference structure its entangling layer
encodes, and on parity, the one dataset where classical methods are weak. It
wins only on labels its own circuit produced.

**Four problem classes, four different failure points, all measured**: cost, a
strong competitor, an intractable encoding, and a method whose only success is
on data it wrote itself.

**One important bound on all of the above.** Every measurement here is
*bare-metal* — physical gates, no error correction — and in that regime the
verdict is exactly as measured. But sizing the error-corrected case with the
same measured inputs changes the shape: the code distance grows only
logarithmically in the required fidelity, so 4.5 × 10⁸ in gate error becomes
**~1.3 × 10⁵ physical qubits** for a drug-sized molecule, and 4 356 for H₄ —
magic-state distillation included, which costs only 1.25× at that size because
the factory is a fixed footprint while the data register grows. That is an
engineering target where the bare-metal number is not one. *"NISQ chemistry is
hopeless" and "quantum chemistry is hopeless" are different claims, and this
repository measured the first.*

**And the time dimension is now computed too — it retracts a claim this README
used to make.** An earlier version said 1.5 × 10⁸ T gates on one factory was
"months of wall-clock". That arithmetic had never been done, and it was wrong by
two orders of magnitude: **one factory is 9.9 hours, and about ten factories
reach a floor of 59 minutes.** Beyond that, parallelism buys nothing — T gates
sit on the algorithm's critical path and are consumed one at a time however many
are waiting. The qubit/time trade is bounded and cheap: 2.8× the qubits buys 10×
the time, then stops.

**Repetitions turned out to be a VQE artefact (Result 75).** VQE is
shot-noise-limited — this repo *measured* `shots ~ (Σ|c|)²·n/ε²`, so precision
costs repetitions quadratically. Qubitization plus phase estimation is
Heisenberg-limited: precision costs *depth*, and repetitions are **3**. Error
correction is exactly what makes depth affordable and does nothing for shots. On
measured λ values that is 12.6 minutes against 4.25 years for H₄, and the gap
grows as λ/ε rather than being a constant.

**But the number that should change how you read this whole repository** is what
the same experiment says about the block encoding. Its naive LCU gives 1.1×10¹⁵
T gates for a drug-sized molecule — which is roughly where the published field
stood in **2017**. Sparse qubitization (2019) and tensor hypercontraction (2021)
bring FeMoco-scale problems to ~2×10¹⁰ T gates and about **four days**. That one
line of algorithmic work is worth ~10⁵ — *more than every constant factor in this
repository combined, by two orders of magnitude* — and none of it was invented
here. Seventy-five results went into optimising how a Hamiltonian is **measured**;
the leverage was in how it is **represented**.

**So the next result went after it, and it is the largest factor in this
repository (Result 76).** Double factorisation as a block encoding: **332×** at
50 orbitals, 1.30×10¹⁵ → 3.93×10¹² T gates. Two things make it worth more than
the multiplier suggests:

* **The crossover was measured, not extrapolated.** DF pays a *larger* 1-norm
  (3.6–10×) and buys cheaper walks, so it loses at small sizes — 0.93 on H₈. The
  model put the crossover at N = 9, so H₁₀ was built specifically to test it
  rather than quote it. It wins there: **1.56**.
* **It inverts this repository's own earlier verdict.** The same factorisation
  ranked *fourth of five* as a measurement scheme (Result 38) — correctly, since
  measurement is charged the 1-norm alone and sees only the penalty. An encoding
  is charged 1-norm × per-walk cost, and the penalty is transient: the DF 1-norm
  grows as `N^1.93` against the Pauli norm's `N^2.59`.

~200× still separates this from Lee et al.'s tensor hypercontraction, and
**Result 77 went after that too — with a split verdict.** Fitting the THC form on
real integrals, judged by the *energy* of the reconstructed Hamiltonian rather
than a tensor norm:

* **The 1-norm delivers.** λ_THC falls to **0.56× the Pauli norm** at N = 8 and
  is **6.8× below double factorisation's** — the mechanism the literature credits,
  reproduced here.
* **The rank does not.** `M ~ N^2.26 ± 0.13`, and THC's entire argument is
  `M ~ O(N)`. The ±2σ interval [2.01, 2.52] excludes linear.

The failure is this repository's, not THC's: the experiment **selects** χ from the
double-factorisation eigenbasis, where published THC **optimises** χ and Z jointly.
A selection cannot beat its pool.

**Result 78 tested that diagnosis and it holds.** Optimising χ and Z jointly by
nonlinear least squares gives **`M ~ N^1.33 ± 0.26`**, whose ±2σ interval
[0.80, 1.86] contains 1 and does not overlap the selected fit's [2.00, 2.52]. The
1-norm improves alongside — 1.37 → 0.86 → 0.43 times the Pauli norm across
H₂/H₄/H₆.

**But the caveat is the more useful half.** The fit is barely reproducible: H₄ at
M=8 landed inside chemical accuracy on two runs of three and outside on the
other, and λ moves non-monotonically across ranks. The restart spread says why —
**1.6 × 10⁹** between the best and worst of six starts at one rank. The landscape
has many near-degenerate optima with very different λ, and λ is exactly what the
cost depends on. So `N^1.33` should be read as *consistent with linear*, not as a
measurement of 1.33.

**Superseded by Result 94.** Converged, unpenalised fits on a one-step rank grid
put the thresholds at **3, 7, 10, 16, 20** for H₂…H₁₀. That is `≈ 2N − 1`: the
number of significant eigenvalues of the ERI pair matrix, which are the chain's
on-site and nearest-neighbour pair densities. So the rank is linear here because
hydrogen chains are local, not because of anything THC does, and it should not be
carried over to other molecules.

**Result 79 fixed that, and found something underneath it.** Nothing in the
objective preferred the low-λ optimum, so a smooth `|Z|` penalty was added — what
published THC does. At α = 1e-4, eight independent fits of H₄ become
**identical**: spread exactly 1.0 in both residual and λ, down from 10⁵ and 6×,
while *improving* accuracy (8/8 inside chemical accuracy against 7/8) and
lowering median λ from 5.59 to 4.37. At α = 1e-2 nothing converges at all, so the
working range has both edges measured rather than only the flattering one.

**The thing underneath was the iteration cap, and Result 80 settled it.** On H₆
only one fit in eight converged, so the λ spread of 1.0 might have meant all
eight found the same optimum *or* that all eight stopped at the same place.
`scipy` carries the termination reason and neither experiment had recorded it: it
is the cap, and the cap was not merely tight but **below the median requirement**
of 46 337 iterations — a constant carried over from H₄ without re-deriving it, so
every H₆ number in Results 78–79 was read off fits stopped a third of the way
through. **Run to convergence the collapse is real**: spread 1.00 against the
unpenalised 9.52.

**And the fix that mattered most is one I had reported as not working.** The
model has an exact flat direction — rescaling a χ column against its Z entries
changes nothing — and removing it is worth **1.95× in iterations, 8/8 convergence
instead of 7/8, 6× in λ spread with no penalty at all, and 4.3× in energy
error**. I had measured it on a *single* start, seen 2.5%, and concluded the
hypothesis was wrong. The start I picked was the easiest one. That is the
single-start error this repository has a standing rule about and whose headline
sentence is Result 78's own — *"a single start is not a measurement of
anything"* — applied to the code and not to my own diagnostic.

## Two questions people actually ask

### "Could this help with drug discovery or cancer research?" (Results 82, 83)

**The direction is real and this is the closest anything here has come.** But
three translations have to happen first, and two of them move the answer by
orders of magnitude.

* **50 logical qubits is 25 spatial orbitals, not 50 atoms.** A qubit carries one
  spin orbital. A 50-atom fragment is ~200 orbitals, so ~400 qubits. What 25
  orbitals buys is an *active space*.
* **Pharmacokinetics is mostly not an electronic-structure problem.** Absorption,
  distribution and excretion are solvation and conformational thermodynamics over
  thousands of atoms. **One exception decides clearance and half-life:**
  cytochrome P450 metabolism, whose Compound I is a high-valent iron-oxo centre
  with genuine multireference character. That *is* electronic structure, and it
  is an established advantage candidate (Goings et al., PNAS 2022).
* **The gap, sized with this repo's own laws:** 1.1e7× on the variational route,
  **460× in physical qubits on the error-corrected route** — the smallest gap
  recorded here, and an *upper* bound, since a surface code is a 2D
  nearest-neighbour code and an all-to-all machine does not need one. **The first
  caveat in this repository that points the favourable way.**

**What blocks it is a classical baseline, not hardware.** Exact diagonalisation
is out past ~24 orbitals (2.7e13 determinants) — but exact diagonalisation is not
the competitor, **DMRG is**, and Result 83 measured these states to be
substantially compressible. So the gap *opens* near 25 orbitals; it is not
established.

**And Result 85 built the probabilistic half of that baseline, which sharpened the
target.** FCIQMC — signed random walkers on determinants, the classical method
that samples the same propagation phase estimation runs coherently — is
polynomial *unless* the fermionic sign problem bites. So it marks the boundary
exactly: where it is efficient no quantum method can win, and where it fails is
the window. Measured, median over five seeds, walkers for chemical accuracy:

| geometry | H₂ | H₄ | H₆ | annihilation at threshold |
|---|---|---|---|---|
| equilibrium (0.75 Å) | 40 | 40 | 160 | 0.3–0.7% |
| **stretched (2.0 Å)** | **1 280** | **5 120** | **10 240** | **33–38%** |

**Correction (Result 88): these thresholds do not measure the sign problem.**
H₂'s sector is two determinants and one coupling, so it has no sign problem at
all — annihilation is exactly zero, and it is in these runs — yet it pays 32×
when stretched. Running the identical code and seeds for 4× the steps cuts every
threshold 4–8× (H₆ stretched: 10 240 → 1 280), which a sign-problem wall would
not do: the table measures *walkers × steps* for the estimator's statistics. And
"33–38% against 0.3–0.7%" compares each geometry at its own threshold; at equal
walker counts it is 1.3–3×.

The sign problem itself, measured deterministically as the gap between `H` and
its sign-free counterpart (off-diagonals replaced by `−|H_ij|`):

| gap (Hartree) | H₂ | H₄ | H₆ | H₈ |
|---|---|---|---|---|
| equilibrium | **0** | 0.033 | 0.383 | 2.297 |
| stretched | **0** | 0.699 | 1.911 | 4.446 |

**It grows with system size at both geometries, and by H₈ size dominates
stretching** (ratio 21× → 5× → 1.9×). P450 remains the right target — strongly
correlated *and* the sign gap grows with size — but not for the reason first
given.

**But the complexity class is explicitly not measured**, and that is the honest
headline. The stretched arm fits `N^1.90 ± 0.08` far better than `2^(0.75 N)` —
and the discrimination is not real, because both residuals sit *below* the
factor-two walker ladder's own ±0.35 log-space resolution. Three points over
N = 2…6 cannot separate polynomial from exponential. The tight error bar comes
from three well-behaved points, not from resolution. *(Result 88: and the
fitted quantity is run-length dependent, so those fits are withdrawn as
sign-problem measurements. The measurement that decides the question is the
FCIQMC annihilation plateau as a function of N — run-length independent — with
the sign gap above as its deterministic counterpart.)*

### "Could this help machine learning, or LLMs?" (Result 84)

**Split verdict.**

*LLMs: one route is closed, by arithmetic rather than by engineering.*
Amplitude-encoding a general dense vector of dimension `d` costs `gates = d − 11`
(measured; `d^1.037 ± 0.007` asymptotically). So the family of proposals that
**loads classical weights into amplitudes and runs quantum linear algebra on
them** cannot hold an exponential speedup in `d`: the load step alone costs what
the whole classical algorithm costs. One 4096×4096 weight matrix is 1.7e7
two-qubit gates; a 70B model is 6.9e10. No hardware generation changes that.

**The Born machine lead, measured (Result 92).** Coyle et al.'s Ising Born
machine was tested on real data fixed in advance: 16-bit UCI digits, with exact
held-out likelihoods. **An RBM with the same 152 parameters beat it on all 10
splits**, by a median 0.17 bits. The IQP setting, where sampling is provably
hard, modelled the data *worse than independent bits*. Where the circuit models
the data, it is not the circuit the hardness theorem is about.

**Two industry claims, read against this — one of them re-measured (Result 91).**

* **Multiverse Computing (arXiv:2605.05914)** ran 2-qubit adapter blocks inside
  Llama 3.1 8B on IBM hardware. The authors themselves call it a feasibility
  demonstration with no advantage. It is this barrier, measured by someone else:
  * each block is a 4×4 matrix-vector product, which takes about 4 s on the
    processor;
  * signs cannot be read from counts and are restored classically;
  * 3-qubit blocks drown in noise.
* **IonQ (arXiv:2504.08732)** reported 92.70% against 89.56% for a simulated
  circuit head on SST-2. Re-measured here on the paper's own data and protocol:
  * classical heads on the frozen embeddings top out at the paper's classical
    number (88.96 ± 0.52%, best of 20 seeds 89.40%);
  * **standard classical SetFit reaches 92.56 ± 0.14%, range 92.47–92.80%**, with
    no quantum component.

  The claimed margin is the gap between a frozen and a fine-tuned
  representation.

The same barrier applies at the *output* end, and that is what makes chemistry
and LLMs different problems rather than different sizes of one problem: if you
want all `n²` numbers back as classical data, you pay for them again. Chemistry's
answer is **one number** — a ground-state energy — so it never pays the output
cost. A weight matrix is wanted entry by entry.

**What this does not close**, stated explicitly because the short form of it
overclaims:

* **polynomial speedups on superlinear compute** — loading an `n×n` matrix is
  `n²` while classical matmul is `~n^2.37`–`n³`, so the barrier by itself does
  not exclude a gain in that gap
* **methods whose input is generated rather than read** — measured here as the
  loophole: cost tracks nonzeros, not dimension (0.06× dense at 5% sparsity)
* **a small, combinatorially hard sub-problem** with tiny input and output, which
  sidesteps the barrier by construction

**"No known route" is not "provably impossible".** Nothing here is an
impossibility proof; that would need complexity separations nobody has.

*Machine learning generally: not settled, and said so deliberately.* Cost tracks
**nonzeros, not dimension** (0.06× dense at 5% sparsity), so proposals whose
input is *generated rather than read* never pay it — Born machines, whose input
is a circuit, and quantum reservoir computing, whose quantum part is never
trained. Sampling from IQP/QAOA families is classically intractable up to
multiplicative error under standard assumptions, which is the firmest
complexity-theoretic footing anything in this repository touches. **None of them
has a demonstrated learning advantage on data anyone cares about**, and Result 68
is this project's own QML negative: a kernel at chance (0.51–0.55) that wins only
on labels its own circuit produced.

### And a platform question: trapped ions (Result 81)

All-to-all connectivity removes heavy-hex routing overhead worth **1.35×** (it
*saturates* near 1.4 rather than growing); per-gate error is **1.61×** better.
Combined **2.17×**, and 0 of 10 configurations land inside chemical accuracy —
the same verdict. Note also that "error-**detected**" logical qubits discard the
shot on any detected fault: acceptance is (1−p)^gates, which is 9.1e-7 at BeH₂.

Everything below is how that was established, and it is worth reading mainly for
the method: every claim here is a measurement, several of them corrections to
earlier claims in this same repository.

## Quantum algorithm optimisation — what actually got faster

The conclusion above is negative, but the *engineering* underneath it is not, and
these are the reusable results. Everything here is a wall-clock or gate-count
measurement with the baseline named, split by what the baseline actually is —
because "2.4× faster than a published construction" and "70× faster than my own
first draft" are very different claims and should never be added together.

**Tier 1 — published methods, correctly implemented, measured against the naive
alternative in a budget-matched harness.**

**None of these is a new algorithm, and an earlier version of this README implied
otherwise.** A literature check (Result 72) found every one of them already in
print, in some cases achieving more than is reproduced here. The column that
matters is therefore the citation, not the multiplier: what this repository adds
is the *measurement* — same shot budget, same seeds, paired sign test — not the
method.

| result | gain here | this is | where |
|---|---|---|---|
| Givens compilation of double excitations | **2.43×** fewer 2q gates (1.31× after routing) | **standard practice.** Established in the quantum-number-preserving ansatz literature and shipped in PennyLane; published depth reductions reach ~13× against naive UCCSD, well beyond this. Output verified identical to `qiskit_nature`'s operator to 8e-13 | `qres/fermionic.py` |
| exponential ZNE extrapolation | **3.2×** lower error on **identical measured data** | **Endo et al.'s method.** That a global depolarising channel decays exponentially, so `E(s)=a+b·rˢ` beats a line, is textbook. Reproduced, not discovered | `qres/mitigation.py` |
| tensored readout calibration | **1.7×** lower error *at equal total shots*, removes the 2ⁿ wall | **Nation et al.'s construction** (the N × 2×2 factorisation). M3 supersedes it past ~14 qubits and is not implemented here | `qres/mitigation.py` |
| general-commuting Pauli grouping | **15–20×** fewer circuits | long-standing standard practice | `qres/measurement.py` |
| batched + lazy ADAPT schedule | **4.6×** fewer evaluations (647 → 141) | a scheduling change on Grimsley et al.'s ADAPT-VQE; the closest thing here to something I have not found in print, and **not** verified absent from it | `qres/adapt.py` |
| SPSA over COBYLA | **2×** lower error, 15 wins of 16, p = 0.001 | a configuration choice, measured | `qres/optimizers.py` |
| readout correction, budget-matched | **16×** (5.263e-2 → 3.245e-3 Ha) | standard mitigation, honestly charged | `qres/mitigation.py` |

**So what is actually contributed here is empirical, not algorithmic** — and the
clearest example is a *reversal*: general-commuting grouping beats QWC by 1.7× on
an ideal simulator and **loses by 1.37× under device noise**, because its Clifford
basis changes cost 125 two-qubit gates against QWC's zero. The ranking every
variance-based paper reports inverts on hardware. That is worth knowing and it
required measuring rather than reading.

**Tier 2 — engineering against my own first working version.** Honest framing:
this is me removing my own bookkeeping overhead, not beating anyone. It is listed
because the *lesson* replicated four separate times and is worth stealing.

| result | gain | what the time was actually going into | where |
|---|---|---|---|
| light-cone QAOA energies | **70×** (30 643 ms → 437 ms at n=1000, p=2) | cone canonicalisation + `QuantumCircuit` construction per call | `qres/lightcone.py` |
| quantum kernel matrices | **≥80×** (>25 min → 18 s) | re-transpiling one identical circuit template 1 120 times | `qres/problems/learning.py` |
| readout calibration | **18×** | rebuilding the 2ⁿ calibration per estimate | `qres/mitigation.py` |

Four times in this project the expensive thing turned out to be transpilation and
gate dispatch rather than linear algebra. A 14-qubit cone is 16 384 amplitudes
and took 21 ms; hoisting the diagonal layer and applying the mixer by array
reshape took p=1 from 13.3 ms to **0.5 ms**. If you are profiling a Qiskit
workload and it feels too slow, look there first.

**What this does *not* claim.** None of these change any exponent. Stacked, they
are a constant factor of order 10³ against a requirement of 10³–10⁸, which is
exactly why the headline conclusion stays negative. The scaling analysis is in
[The wall](#the-wall); the speedups are real and they are not enough.

## The premise

For near-term quantum algorithms, the thing that costs money and time is
**circuit executions**, not floating-point operations. A VQE run on hardware
spends its life doing: prepare a state, rotate into a measurement basis, sample,
repeat a few million times. So this package optimises against

```
hardware_seconds =  n_shots   × (circuit_duration + reset_delay)
                  + n_circuits × per_circuit_overhead
```

with `circuit_duration` taken from the transpiled circuit under the target
device's *real* gate timings. Simulator wall-clock is recorded but never
optimised against — it measures the wrong machine.

Every algorithm reports into a shared `ResourceLedger`, so any two are charged
for the same things and the comparison between them means something.

## Layout

| module | what it does |
|---|---|
| `qres/resources.py` | the cost model and per-run resource ledger |
| `qres/noise.py` | noise environments from IBM device calibration snapshots |
| `qres/problems/chemistry.py` | molecular Hamiltonians (PySCF → qubit operators) with exact references |
| `qres/problems/optimization.py` | MaxCut, portfolio selection as Ising Hamiltonians |
| `qres/problems/folding.py` | HP-lattice protein folding, exact and heuristic solvers |
| `qres/measurement.py` | Pauli grouping (QWC / general commuting) and shot allocation |
| `qres/covariance.py` | covariance-aware grouping and local partition refinement |
| `qres/estimator.py` | shot-based expectation values with resource accounting |
| `qres/ansatz.py` | hardware-efficient and coupled-cluster trial states |
| `qres/fermionic.py` | excitation gates compiled directly as Givens rotations |
| `qres/optimizers.py` | COBYLA/SPSA baselines plus shot-adaptive optimisers |
| `qres/classical_optimization.py` | greedy / local search / Goemans-Williamson / iterated local search |
| `qres/classical.py` | HF, MP2, CCSD, CCSD(T), FCI reference energies |
| `qres/lightcone.py` | exact QAOA energies on graphs too large to simulate |
| `qres/mitigation.py` | zero-noise extrapolation and readout correction, budget-matched |
| `qres/vqe.py`, `qres/qaoa.py` | end-to-end drivers |
| `qres/bench.py` | multi-seed studies, paired comparisons, sign tests |

## What is known so far

Full detail with numbers in `RESEARCH_LOG.md`. The short version:

**The binding constraint is the ansatz, not measurement.** A hardware-efficient
ansatz has *exactly zero* gradient at the Hartree-Fock determinant — 0 of 46
parameters at 2 reps, 0 of 114 at 6 — because its first-order response reaches
only single excitations and Brillouin's theorem decouples those. Correlation
energy is in the doubles. So it sits at Hartree-Fock at any depth and any
budget, and every measurement-side improvement has nothing to act on.

**The gap is ~1000×, and it is now priced per gate.** A two-qubit gate costs
about **4.5 mHa of bias** on H₄ under a Heron-class model — measured directly by
padding the Hartree-Fock reference with cancelling `CX CX` pairs, so the ideal
state is unchanged and only the gate count moves. Chemical accuracy is 1.6 mHa,
so **the budget is less than one two-qubit gate**. Reaching chemical accuracy on
H₄ needs ~1300 with UCCSD, or 665 with the batched ADAPT ansatz.

Even at *zero* entangling gates, the best mitigation here lands at 4.0e-3 — 2.5×
outside chemical accuracy, on a state that requires no computation. And
mitigation's value decays with depth: 11.2× at 0 gates, 1.6× at 64, 1.12× at
256, because it subtracts a fixed readout bias from a growing gate bias.

**What does work, where a run is actually shot-noise-limited:**

- general-commuting grouping: 15–20× fewer circuits than ungrouped
- covariance-aware grouping with local refinement: 0.63 variance ratio on LiH,
  validated against 300 sampled estimates at a fixed state
- direct Givens compilation of double excitations: 2.43× fewer two-qubit gates
  than the Trotterised build (1.31× after device routing), verified to be the
  same operator as `qiskit_nature`'s to 8e-13
- variance-adaptive (Neyman) shot allocation: median error ratio ~0.78 on H₂,
  ≈ 1.7× fewer shots — **suggestive, not significant** (14/10 seeds, p = 0.54).
  An earlier 4-seed run of this reported 3.8×; it did not replicate.
- **SPSA over COBYLA: 2× lower error on H₂, 15 wins of 16, p = 0.001** — and it
  only appears once shot noise is genuinely resampled between evaluations
- **the shot ladder** — restart a model-based optimiser at escalating precision
  — halves SPSA's error (p = 0.006) and is the first thing here to reach
  chemical accuracy with any reliability: 7/16 seeds on H₂ at 12.8M shots

**That qualifier is load-bearing, and it was measured rather than assumed.** On
an ideal simulator, 16× the shots buys 3.0× the accuracy — textbook `1/√n`. On a
Heron-class noise model at the same depths it buys **4.3%**, because the error
there equals the device bias to three digits and no shot allocation reaches
bias. The interquartile range still falls as √n exactly as designed; the total
error simply contains almost no statistics to improve.

**And once the bias was decomposed, it turned out to be almost entirely
readout.** Switching the noise channels off one at a time: 97% of the H₄ bias is
readout error and thermal relaxation contributes nothing measurable. That
predicts zero-noise extrapolation will fail here — folding amplifies state
preparation, which for a Hartree-Fock reference is two X gates — and it does, at
1.04–1.06× *worse* than doing nothing. Readout correction, charged the same
total shots with calibration paid out of that budget, gives **16×**: 5.263e-2 →
3.245e-3 Hartree, the first genuine reduction in device error in this project.

The cheap calibration beats the exact one. Assuming independent per-qubit
readout replaces 2ⁿ calibration circuits with 2, and at a fixed budget those two
get 2ⁿ⁻¹ times more shots each — worth 1.7× over exact calibration despite being
an approximation, and it removes the 2ⁿ wall entirely. At 2% of the shot budget
it is within 3% of its own best. The residual bias (2.2e-3) sits at the
readout-free floor (1.7e-3), so readout mitigation on this system is finished:
the 2× still separating it from chemical accuracy is gate error.

**With a real ansatz the verdict inverts.** Swapping the HF reference for a
four-parameter paired-doubles ansatz (317 two-qubit gates) moves the gate share
of the bias from 4.7% to 95.4%. Readout mitigation then buys 4%; ZNE buys 3.4×,
but only with the right extrapolation — a depolarising channel *saturates*, so
`E(s) = a + b r^s` is the correct form and beats a straight line by **3.2× on
identical measured data**. The usable rule is to decompose the bias first and
then pick the method; both times, choosing by prominence picked the wrong one.

The sobering number: that best mitigated result is still 0.408 Hartree, 255×
chemical accuracy. Those 317 gates cost 26× more error than all the mitigation
recovers, which is the ~32× depth gap above, measured from the other direction.

## Which problems fit the device at all

The per-gate cost turns out to be a **device constant**: ~0.1% of the
observable's scale per two-qubit gate, measured at 0.089–0.113% across chemistry
and MaxCut, two problem classes with different circuits, Hamiltonians and units.
So `max two-qubit gates ≈ required relative accuracy / 0.001`, and that decides
which problems are even candidates:

Each column is a **question about whether quantum has an opening**, and "no" is
the answer that closes the door. Read the middle column carefully: **"no" there
means the classical algorithm is too *good*, not that it is broken.** Every
classical baseline in this repository runs correctly and is verified against an
exact reference; a fast, correct competitor is precisely what removes the
opportunity.

| | can the accuracy be reached? | is there a classical gap to fill? | is the encoding affordable? |
|---|---|---|---|
| **chemistry** | **no** — 0.019% gives a 0.2-gate budget; an ansatz needs 665–1300 | **no** — FCI is *exact* in 100 ms | — |
| **MaxCut** | yes — 5%, budget 50, QAOA p=1 uses 48 | **no** — a 1 ms hill-climb finds a *better* cut | yes |
| **HP folding** | yes — 7%, budget ~70 | **no** — a 1-minute solver hits 3 of 4 literature optima | **no** — 1 538 gates at N = 6 |
| **quantum ML** | yes — percent-level | **no** — the *quantum* kernel is at chance (0.51–0.55) on periodic, interaction and parity data; it wins only on data its own feature map generated | yes — 6 gates per kernel entry |

Four classes, four different failure points, each measured rather than argued.
In no case did a classical program crash, hang, or return a wrong answer — the
"no" is always a competitor that is fast and right.

**And the wall is this hardware generation, sized.** Every noise result above is
on one device model, so the per-gate cost was re-measured across seven
calibration snapshots spanning generations (median two-qubit error 0.0013 to
0.0077). The cost per gate simply **is** the device's own two-qubit error rate —
ratio 0.64–1.09, fitted as `(2q error)^0.93` with log-log correlation 0.952.

| device | median 2q error | cost per gate | budget in gates |
|---|---|---|---|
| fake_boston | 0.00127 | 1.219e-3 | **1.31** |
| fake_torino | 0.00419 | 4.473e-3 | 0.36 |
| fake_brisbane | 0.00772 | 8.391e-3 | 0.19 |

Batched ADAPT on H₄ needs 665 gates, which requires a two-qubit error rate of
**~1.6e-6**. The best device here is 0.00127 — **a factor of ~800**. Recent
generations delivered 6×.

So the single number that decides whether any of this becomes useful is the
median two-qubit gate error. Everything else in this repository moves the answer
by a constant factor; that one moves it linearly.
Folding fails on the encoding: self-avoidance is a global constraint on the turn
variables, so the natural Hamiltonian is fully dense — 2ⁿ Pauli terms at maximum
weight — and six residues already costs 1 538 two-qubit gates per QAOA layer, at
a size exact enumeration solves in microseconds. Published low-locality
encodings spend ancilla qubits to avoid this and have not been measured here;
that is the one open candidate.

Worth knowing separately: the transpiler is already doing 8× of readout
mitigation for free. At optimisation level 2 it placed a six-qubit problem on
physical qubits [66, 5, 87, 81, 60, 51], whose readout fidelity is 0.945–0.976
against 0.684–0.747 on qubits 0–5.

So the ranking above **inverts** under device noise. General-commuting grouping
beats QWC by 1.7× on LiH in the ideal case (predicted 0.56 from the variance
ratio, measured 0.59) and *loses* by 1.37× on `heron` — because its Clifford
basis changes cost 125 two-qubit gates against QWC's zero. Both then land at
5–9e-2 Hartree against chemical accuracy at 1.6e-3, from the Hartree-Fock state
alone, so the difference between them is a rounding error on a number already
30–55× out of range.

## What was measured and closed

Two whole lines are closed by measurement rather than by opinion. Both are kept
as regression tests, so either reopens if the numbers ever invert.

**Measurement schemes.** Five, ranked on one metric (total estimator variance
under Neyman allocation) at the same reference state:
general commuting **1.00** · QWC 1.0–3.2 · derandomised shadows 3.0–4.8 ·
double factorisation 4.0–10.1 · random-Pauli shadows 38–369.
What this package already defaults to wins on every molecule, and none of the
alternatives changes the scaling.

**Optimisers.** Three approaches, none beats the shot ladder: multi-start is
worse at small budgets (2.44×, p = 0.004), automatic trust-radius estimation
fails three different ways because the signal sits below the shot noise, and a
STORM-style stochastic trust region never gets closer than 3.3× (p ≤ 0.001)
across four orders of magnitude in its accuracy constant.

## The classical baseline

Stated first, because without it none of the numbers below mean anything. Same
molecules, same Hamiltonians, one CPU core:

| molecule | CCSD(T) | **FCI (exact)** | best VQE here |
|---|---|---|---|
| H₂ | 1.6e-7 / 95 ms | **2.7e-14 / 35 ms** | 1.69e-3 @ 12.8M shots |
| H₄ | 3.9e-6 / 242 ms | **3.6e-12 / 132 ms** | 3.66e-2 @ 256M shots |
| LiH | 2.1e-6 / 217 ms | **2.2e-12 / 141 ms** | — |

Exact diagonalisation solves all three to twelve decimals in about a tenth of a
second. The VQE here reaches chemical accuracy on none of them at any budget
tested. These molecules are *instruments* — chosen because the exact answer is
available to check against — not targets.

**The same holds on the optimisation side, and it should not have.** MaxCut is
NP-hard, so the classical competitor is only an *approximation* algorithm —
Goemans-Williamson, proven ratio 0.878. That predicts an opening. There isn't
one at any size that can be scored: across five instance families and 20 seeds
each, GW returns the **exact** optimum on 100% of instances up to n = 20, in
66–210 ms.

| n | greedy | local search | Goemans-Williamson | QAOA p=3 |
|---|---|---|---|---|
| 10 | 1.000 | **1.000** (0.8 ms) | 1.000 (93 ms) | 1.000 (178k shots) |
| 14 | 0.842 | **1.000** (1.3 ms) | 1.000 (210 ms) | 1.000 (129k shots) |
| 18 | 0.840 | **1.000** (0.9 ms) | 1.000 (141 ms) | 1.000 (127k shots) |

So any QAOA benchmark at n ≤ 20 reporting an approximation ratio below 1.0 is
reporting it on instances a 100 ms classical algorithm solves exactly.

**Where that stops** was then measured directly, by agreement between the SDP and
an iterated local search at *matched wall-clock* — because past n ≈ 24 there is
no brute force left to check against:

| n | 1 ms hill-climb is optimal | strong methods agree | who wins when they differ |
|---|---|---|---|
| ≤ 20 | 12/12 | 12/12 | — |
| 24–40 | 11/12 → 4/12 | 12/12 | — |
| 60 | 0/12 | 10/12 | local search |
| 100 | 0/12 | **0/12** | local search, by 2.55% |

Classical certainty ends between **n = 40 and n = 60**, and Goemans-Williamson
never wins once at a matched budget. So a QAOA result that means anything needs
n ≥ 60 — and the target there is not the 0.878 guarantee, it is a fifty-line
hill-climber finding a better cut in about a second.

**So that is where QAOA was measured.** 2⁶⁰ amplitudes do not exist, but at depth
`p` a QAOA edge expectation depends only on vertices within `p` hops, so a
1 000-vertex energy is a sum of independent 14-qubit simulations — exact, and
checked against full statevector simulation to 7e-15 and against Farhi's
analytic 0.6924 for p=1 on 3-regular graphs:

| n | QAOA p=1 | QAOA p=2 | **1 ms hill-climb** |
|---|---|---|---|
| 60 | 0.767 | 0.839 | **0.988** |
| 200 | 0.758 | 0.826 | **0.949** |
| 1 000 | 0.800 | 0.873 | **0.997** |

QAOA loses at every size, and the accounting is as generous as it can be made:
that is the *exact expected* cut, with optimal angles, no noise and infinite
shots — none of which is free on hardware. Angles transfer across instance size
essentially perfectly (0.018% loss), which confirms the fixed-angle literature
has a real mechanism and simultaneously closes it: the instance-specific outer
loop was never the bottleneck.

Two areas, two routes, one conclusion: the sizes that can be verified have no
hard part left. Knowing exactly where that ceases is the prerequisite for every
other question here, and on the optimisation side it is now known.

## The wall

Measured, not assumed: the shots to reach a target accuracy scale as

```
shots  ~  (Σ|c|)² · n_parameters / ε²
```

which is ~3.1M for H₂ (12 parameters, Σ|c| = 2.04) and ~170M for H₄ with UCCSD
(26 parameters, Σ|c| = 10.94) — 55× for one more pair of hydrogens, against the
64× the formula predicts. And that is a *lower bound on the estimator side*: H₄
at 256M shots, above the prediction, still reaches 0/8 chemical accuracy,
because a precise evaluation is only useful if the optimiser can exploit it.

Everything in this repository buys a constant factor against that — grouping
~15×, covariance refinement ~1.6×, the shot ladder ~2×. None of them touches
the exponent.

**What `Σ|c|` actually depends on** took two attempts to get right. A fit over
five minimal-basis molecules gave `Σ|c| ~ N^2.78` in the orbital count — but two
of those five sit at the *same* N with sums differing 3.35×, and their N and
nuclear charge are 88% collinear, so the exponent was assigned by default rather
than measured. Varying one thing at a time over thirteen molecules:

| direction | measurement | result |
|---|---|---|
| more atoms, same nuclear charge | HF → H₂O → NH₃ → CH₄ (N = 6→9, Z = 10) | `N^-0.39` — **flat** |
| more basis functions, same molecule | H₂ at STO-3G → 6-31G → cc-pVDZ | `N^2.86` |

The two directions have opposite signs, so one exponent in N averages over
whichever mix the molecule set happens to contain. **Qubit count is the wrong
figure of merit**: at six orbitals, Σ|c| ranges 12.34 (LiH) to 78.32 (HF), a
6.3× spread in a quantity the shot count depends on *squared*.

For the direction that matters — approaching the basis limit, where the
chemistry actually is — `shots ~ N^5.7 · n / ε²`, and with UCCSD's `n ~ N⁴` that
is **N^9.7 in shots** against CCSD(T)'s **N⁷ in operations**. A shot is
microseconds where an operation is nanoseconds, so the unit conversion moves it
further the wrong way. On this evidence VQE as built here has no route to
beating CCSD(T) on molecular ground states.

The one lever that could change the exponent rather than the constant is `n`, and
this README claimed for several sessions that an adaptive ansatz reaching `n ~ N²`
would give `N^7.6` — "the only direction the measurements support". **It has now
been measured, and it does not (Result 74).**

On a homologous series H₂/H₄/H₆/H₈, both ansätze held to the same accuracy
criterion:

| N | UCCSD `n` | ADAPT `n` | ratio |
|---|---|---|---|
| 2 | 3 | 1 | 3.00 |
| 4 | 26 | 10 | 2.60 |
| 6 | 117 | 45 | 2.60 |
| 8 | 360 | 145 | **2.48** |

**ADAPT 3.569 ± 0.111 against UCCSD 3.439 ± 0.133** — a difference of 0.75
standard errors, indistinguishable, with ADAPT's exponent if anything the
*higher* of the two. In shots that is `N^9.3` against UCCSD's `N^9.1` and
CCSD(T)'s `N⁷`. The ratio does not grow with N; it declines.

The three-molecule anecdote that motivated the direction (1 vs 3, 9 vs 26, 5 vs
92) was a comparison *across* molecules rather than along a series — the same
failure Result 53 recorded for `Σ|c|`. **So there is no open direction here that
changes a complexity class**, and the honest summary of this repository is that
every result in it is a constant factor.

**Sizing rule for any budget-matched comparison** — below this it measures the
optimiser's simplex construction, not the algorithm:

```
usable budget  ≳  10 × n_parameters × shots_per_evaluation
```

## Discipline

Three rules this repository tries to hold itself to, because they are where
quantum-algorithm benchmarks usually go wrong:

1. **Correctness is verified algebraically, not by plausibility.** The
   measurement grouping is checked against exact statevector expectation
   values to machine precision (`tests/test_measurement.py`); a basis change
   that is subtly wrong produces energies that look fine and quietly corrupt
   every downstream result.

2. **Comparisons are budget-matched and seed-paired.** Configurations are
   stopped at exactly the same shot count, run over many seeds, and compared
   with a sign test — the spread across random initialisations is routinely
   larger than the effect being measured.

3. **Negative results and retractions are recorded.** `RESEARCH_LOG.md` keeps
   what did not work alongside what did, and corrections stay next to the
   claims they correct rather than replacing them. Two headline results from
   session 1 were overturned by later measurements in the same session; both
   are still in the log.

4. **Enough seeds to tell an effect from nothing.** Measured, not assumed: at
   4 seeds a 4× apparent effect on H₂ shrank to 1.3× and lost significance at
   24. Four seeds is not enough for VQE error comparisons.

5. **The simulator has to actually be stochastic.** A fixed `seed_simulator`
   makes Aer return identical counts for identical circuits, so the optimiser
   faces a frozen rough landscape it can fit itself to rather than noise it
   must average over. This was live for all of session 1 and reversed the
   COBYLA-vs-SPSA verdict once fixed. `tests/test_noise.py` now checks it.

## Running

```bash
# installs the pinned SymPy fork too -- see SYMPY.md for why, and how to move the pin
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests/ -q

# where does a shot budget go?  grouping x allocation x optimiser
.venv/bin/python -m experiments.exp001_measurement_budget --size small --env ideal
# how finely should a fixed budget be sliced?
.venv/bin/python -m experiments.exp002_shots_per_evaluation --molecule H2
# does covariance-aware grouping beat count-minimising?
.venv/bin/python -m experiments.exp003_covariance_grouping
# how many parameters can a budget afford?
.venv/bin/python -m experiments.exp004_ansatz_size --molecule H4
# which ansatz clears gradient, accuracy AND device fidelity?  (so far: none)
.venv/bin/python -m experiments.exp005_excitation_ansatz --molecule H4
```

Noise environment specs: `ideal`, `small` (fake_manila, 5q), `medium`
(fake_kolkata, 27q), `large` (fake_brisbane, 127q Eagle), `heron`
(fake_torino), and any of those with an error scale — `medium@0.5x` halves all
gate error rates, to ask how good hardware would have to get.

See `RESEARCH_LOG.md` for findings and `NEXT_STEPS.md` for the open queue.
