// LPHYS1201 — 2D Ising Model Lab Report (max 4 pages)
// Compile with: typst compile report.typ report.pdf

#set document(
  title: "2D Ising Model Simulation using the Metropolis Algorithm",
  author: ("Nathan Specht", "Juan Pulido Pedrazo"),
)

#set page(
  paper: "a4",
  margin: (x: 1.45cm, y: 1.25cm),
  footer: context align(right, text(size: 8pt, fill: luma(110))[
    LPHYS1201 — 2D Ising Model #h(1fr) Page #counter(page).display("1 / 1", both: true)
  ]),
)

#set text(
  font: ("Libertinus Serif", "New Computer Modern", "DejaVu Serif"),
  size: 9.1pt,
  lang: "en",
)

#set par(justify: true, leading: 0.52em, spacing: 0.66em)
#show table: set par(justify: false)

#set heading(numbering: "1.1.")
#show heading.where(level: 1): set text(size: 11pt, weight: "bold", fill: rgb("#1b365d"))
#show heading.where(level: 1): set block(above: 0.75em, below: 0.45em)
#show heading.where(level: 2): set text(size: 9.6pt, weight: "bold", fill: rgb("#2c4c7e"))
#show heading.where(level: 2): set block(above: 0.55em, below: 0.35em)

#show figure: set block(above: 0.42em, below: 0.52em, breakable: false)
#show figure.caption: set text(size: 8.0pt, fill: luma(60))
#show raw.where(block: false): set text(size: 8.2pt)

// --- Title Block ---
#align(center)[
  #text(size: 15pt, weight: "bold", fill: rgb("#1b365d"))[
    2D Ising Model Simulation using the Metropolis Algorithm
  ] \
  #v(0.12em)
  #text(size: 9.3pt, fill: luma(70))[
    LPHYS1201 — Programming Project Report #h(0.8em) | #h(0.8em)
    Nathan Specht & Juan Pulido Pedrazo #h(0.8em) | #h(0.8em) December 2026
  ]
  #v(0.18em)
  #line(length: 100%, stroke: 0.6pt + rgb("#1b365d"))
]
#v(0.15em)

= Introduction

The Ising model is a foundational statistical-mechanics model of ferromagnetism used to study collective macroscopic behavior—most notably continuous phase transitions—from simple local interactions. It consists of an $N times N$ square lattice in which each site $i$ carries a magnetic dipole (spin) $s_i in {-1, +1}$. The total energy of a configuration is given by the Hamiltonian
$ E = -J sum_(chevron.l i, j chevron.r) s_i s_j - B sum_i s_i, $
where $J$ is the nearest-neighbor coupling constant ($J > 0$ ferromagnetic, $J < 0$ antiferromagnetic), $chevron.l i, j chevron.r$ runs over all nearest-neighbor pairs, and $B$ is an external magnetic field. Energy minimization favors spin alignment, whereas thermal fluctuations at temperature $T$ (expressed in reduced units $J \/ k_B$, setting $k_B = 1$) promote disorder. The macroscopic order parameter is the normalized magnetization $M = frac(1, N^2) sum_i s_i in [-1, 1]$.

*Project goals.* The objective of this project is to simulate the stochastic time evolution of a 2D spin lattice governed by the Ising model using the Metropolis Monte Carlo algorithm, optimize the implementation for large parameter sweeps, and analyze the evolution of macroscopic observables ($E$, $M$) and phase-transition signatures as functions of external parameters ($T$, $B$, $J$, $N$, and initial state $S_0$).

= Algorithm and Code Structure

== Metropolis Algorithm and Checkerboard Acceleration

We first implemented the standard single-spin Metropolis algorithm. At each step, one spin $s_i$ is chosen uniformly at random and proposed to flip ($s_i -> -s_i$). Because only nearest-neighbor interactions change, the energy difference is evaluated locally in $O(1)$ time:
$ Delta E = 2 s_i ( J sum_(j in cal(N)(i)) s_j + B ), $
where $cal(N)(i)$ denotes the four direct neighbors of site $i$. The flip is always accepted if $Delta E <= 0$, and accepted with Boltzmann probability $w = e^(-Delta E \/ T)$ if $Delta E > 0$. One Monte Carlo sweep consists of $N^2$ flip attempts.

To improve performance, we exploited the bipartite structure of the 2D square lattice: since flipping a spin only depends on its four nearest neighbors (all of the opposite parity), all sites of one color on a checkerboard pattern can be updated simultaneously, followed by the opposite color. This update scheme preserves exact equilibrium thermodynamics while accelerating convergence per sweep: under $N^2$ random draws, each spin has probability $(1 - 1\/N^2)^(N^2) -> e^(-1) approx 37%$ of not being selected, so only $1 - e^(-1) approx 63%$ of sites are attempted per sweep, whereas the checkerboard sweep updates $100%$ of the lattice deterministically in two vectorized passes.

Finally, compiling the checkerboard sweep with Numba (`@njit`) and precomputing the $9 times 2$ lookup table of $e^(-Delta E \/ T)$ values yields a *\~280--350$times$ speedup* over random Metropolis at $N = 100$ (`0.085 ms` vs. `24 ms` per sweep), making multi-hundred-temperature Curie sweeps practical (@fig-algos).

#figure(
  image("graphs/algo_comparison.png", width: 88%),
  caption: [Comparison of Random Metropolis, vectorized NumPy checkerboard, and Numba JIT checkerboard: (left) runtime per sweep vs. lattice size $N$, (center) energy convergence from a random state ($N = 30, T = 2.0$), and (right) identical equilibrium $|M|(T)$ phase transition ($N = 20$).],
) <fig-algos>

== Code Architecture

The codebase is organized into six modular Python files separating physics, time evolution, analysis, and visualization (@tbl-structure). The lattice uses an $(N+2) times (N+2)$ `int8` array with a zero-padded border to implement open boundary conditions without branch checks, cutting memory usage by $8times$ relative to `float64` while keeping an exact integer spin sum to eliminate floating-point drift in $M$. For parallel Curie sweeps (`curie.py`), `ProcessPoolExecutor` distributes temperatures across CPU cores with `record_grids=False` to minimize RAM overhead.

#figure(
  table(
    columns: (auto, 1fr),
    inset: (x: 6pt, y: 2.8pt),
    stroke: (x: none, y: 0.4pt + luma(200)),
    fill: (_, row) => if row == 0 { rgb("#edf2f7") } else { none },
    align: left,
    [*Module*], [*Responsibility*],
    [`lattice.py`], [2D `lattice` class (`int8` open-boundary grid), cached $E$/$M$ observables, and Random / NumPy / Numba Metropolis sweep backends.],
    [`simulation.py`], [Multi-phase time-evolution controller (`T`, `B`, `J`, `S` updates), optional grid snapshots, and rolling-window stability auto-stop.],
    [`plotting.py`], [Matplotlib visualizers (`plot_Energy_Magnetization`, `plot_compare_experiments`, `plot_grids_slider_steps`, interactive `experiment` explorer with run pinning).],
    [`curie.py`], [Parallel temperature sweep (`ProcessPoolExecutor`) locating $T_c$ and plotting smoothed $M(T)$ and $E(T)$ curves.],
    [`compare_algos.py`], [Automated benchmark comparing speed, convergence rate, and thermodynamic equivalence across the three sweep backends.],
    [`main.py`], [Interactive Matplotlib menu launching presets, parameter comparisons, the live simulator, Curie sweeps, and algorithm benchmarks.],
  ),
  caption: [Modular architecture of the Python implementation (see `README.md` for installation and execution instructions).],
) <tbl-structure>

= Results and Discussion

== Curie Temperature and Phase Transition

For the infinite 2D square Ising lattice at $B = 0$, Onsager's exact analytical solution predicts a second-order ferromagnetic--paramagnetic phase transition at the critical (Curie) temperature
$ T_c = (2 J) / (k_B ln(sqrt(2) + 1)) approx 2.269 thin J / k_B. $
Using `curie.py`, we ran 300 independent simulations from an aligned state ($S_0 = +1, N = 100, J = 1, B = 0$) over $T in [1.0, 4.0]$ with step $Delta T = 0.01$ (@fig-curie). Below $T_c$, thermal fluctuations are small and the lattice remains ordered ($M approx 1$, low energy near the ground state $E_0 = -2 J N(N - 1) = -19 thin 800$). Across $T_c approx 2.269$, $M(T)$ drops sharply to $0$ while $E(T)$ exhibits its steepest slope—an inflection point corresponding to the divergence (peak at finite $N$) of the specific heat $C_V = partial E \/ partial T$. The slight rounding and tiny shift below $2.269$ are physically expected from finite-size effects ($N = 100$) and open boundary conditions, where edge spins have fewer neighbors and lower local ordering energy.

#figure(
  image("graphs/curie.png", width: 84%),
  caption: [Parallel Curie temperature sweep ($N = 100, J = 1, B = 0, S_0 = +1$, 150 sweeps per temperature). Raw points and moving-average curves match Onsager's theoretical critical temperature $T_c approx 2.269 thin J \/ k_B$ (dashed vertical line).],
) <fig-curie>

== Finite-Size Effects and Spontaneous Symmetry Breaking

Below $T_c$ at $B = 0$, the Hamiltonian is invariant under global spin inversion ($s_i -> -s_i$, $bb(Z)_2$ symmetry), giving two degenerate ferromagnetic states ($+M$ and $-M$). Reversing the entire lattice requires nucleating a domain wall of length $tilde.op N$ with free-energy barrier $Delta F prop N$, so the mean waiting time between reversals scales exponentially with system size:
$ tau tilde.op e^(Delta F \/ T) tilde.op e^(c N). $
In @fig-finite-size ($N = 15, T = 1.9 < T_c, B = 0$), the barrier is small enough that complete magnetization reversals between $M approx +0.9$ and $M approx -0.9$ occur every few thousand sweeps, while the total energy remains stationary around $E approx -340$ due to $bb(Z)_2$ symmetry. As $N -> infinity$, $tau -> infinity$ and the system stays permanently trapped in one magnetized state (*spontaneous symmetry breaking*).

#figure(
  image("graphs/finite_size.png", width: 88%),
  caption: [Finite-size magnetization reversals at $N = 15, T = 1.9 < T_c, B = 0, J = 1$ over $16 thin 800$ sweeps: $M(t)$ switches repeatedly between $plus.minus 0.9$ while $E(t)$ remains invariant.],
) <fig-finite-size>

== Ferromagnetic Domain Coarsening

Starting from a disordered random state ($S_0 = 0$) on a larger lattice ($N = 100$) quenched well below $T_c$ at $T = 1.1 thin J\/k_B$ and $B = 0$ (@fig-domains), neighboring spins rapidly align locally, driving the energy down from $E approx 0$ to $E approx -19 thin 100$ (within $3.5%$ of the ground state $-19 thin 800$) in just 50 sweeps. However, macroscopic magnetization reaches only $M approx +0.44$ because large $+1$ and $-1$ domains form independently and compete across a narrow domain wall whose curvature-driven coarsening proceeds slowly.

#figure(
  image("graphs/domains.png", width: 88%),
  caption: [Ferromagnetic domain formation after 50 sweeps from a random initial state ($N = 100, T = 1.1 thin J\/k_B, B = 0, J = 1$): competing $+1$ (red) and $-1$ (blue) domains yield low energy ($E approx -19 thin 100$) with intermediate net magnetization ($M approx +0.44$).],
) <fig-domains>

== Thermal Melting and Quenching Across $T_c$

Starting from a fully aligned state ($S_0 = +1, N = 35, J = 1, B = 0$), the lattice remains locked at $M approx +1$ as long as $T = 1.5 < T_c$ (@fig-heat-quench). Heating above the critical temperature ($T = 3.5 > T_c$) destroys long-range order ($M approx 0, E approx -800$). Upon quenching back below $T_c$ ($T = 1.8$), the system re-orders spontaneously into the opposite ferromagnetic state ($M approx -0.92$), confirming that passing above $T_c$ is required to unlock an aligned zero-field lattice.

#figure(
  image("graphs/heat_quench.png", width: 76%),
  caption: [Heating and quenching across $T_c$ ($N = 35, J = 1, B = 0, S_0 = +1$): the aligned $+1$ state stays trapped at $T = 1.5$, melts at $T = 3.5$, and spontaneously breaks symmetry into $M approx -0.92$ upon quenching to $T = 1.8$.],
) <fig-heat-quench>

== External Magnetic Field $B$ and Hysteresis

Introducing an external field $B != 0$ explicitly breaks $bb(Z)_2$ symmetry by favoring spins aligned with $B$. We tested both regimes:

- *Magnetic reversal and coercivity below $T_c$ (@fig-hysteresis):* At $T = 1.5 < T_c$ ($N = 50, J = 1$), applying $B = +0.5$ rapidly aligns the lattice to $M approx +1$. Reversing the field to $B = -0.5$ instantaneously raises the energy (spins are momentarily antiparallel to $B$), and magnetization lags behind the field switch before flipping collectively to $M approx -1$ as energy relaxes back to $E approx -6 thin 100$. Returning to $B = +0.5$ produces a symmetric lag and reversal, demonstrating ferromagnetic coercivity and hysteresis.
- *Induced magnetization above $T_c$ (@fig-field-b):* In the paramagnetic phase ($T = 2.5 > T_c, N = 50, S_0 = 0$), zero field ($B = 0$) leaves $M$ fluctuating near $0$, whereas increasing $B in {0.1, 0.5, 1.5}$ progressively lowers $E\/N^2$ from $-1.05$ to $-3.30$ and aligns the lattice up to $M approx 0.97$ despite $T > T_c$.

#figure(
  image("graphs/hysteresis.png", width: 76%),
  caption: [Field-reversal hysteresis at $N = 50, J = 1, T = 1.5 < T_c$ under $B: +0.5 -> -0.5 -> +0.5$: each reversal causes a transient energy barrier spike and delayed collective spin flip.],
) <fig-hysteresis>

#figure(
  image("graphs/external_field_B.png", width: 84%),
  caption: [Effect of an external magnetic field $B in {0, 0.1, 0.5, 1.5}$ above $T_c$ ($N = 50, J = 1, T = 2.5, S_0 = 0$): even in the paramagnetic regime, $B$ breaks symmetry, lowers $E\/N^2$, and induces strong magnetization.],
) <fig-field-b>

== Coupling Strength $J$ and Antiferromagnetism

Varying $J in {-1, 0.3, 1, 2}$ at fixed $T = 2.0$ from $S_0 = +1$ (@fig-coupling-j) verifies both $T_c prop |J|$ and the ferromagnetic--antiferromagnetic duality: weak coupling ($J = 0.3, T_c approx 0.68$) melts into paramagnetic disorder ($E\/N^2 approx -0.1, M approx 0$), whereas $J = 1$ and $J = 2$ remain ordered ($M approx 0.86$ and $1.00$). For the antiferromagnet ($J = -1$), the aligned initial state maximizes energy ($E\/N^2 approx +2$) and collapses into an alternating checkerboard state sharing the exact same equilibrium energy ($E\/N^2 approx -1.7$) as $J = +1$, while total magnetization cancels tightly to $M approx 0$.

#figure(
  image("graphs/coupling_J.png", width: 84%),
  caption: [Coupling strength comparison ($N = 50, B = 0, T = 2.0, S_0 = +1$): $J = 0.3$ melts, $J = 1, 2$ stay ferromagnetic, and the antiferromagnet ($J = -1$) matches $J = +1$ in energy while cancelling net magnetization ($M approx 0$).],
) <fig-coupling-j>

= Individual Contributions

- *Nathan Specht:* Main architecture, Metropolis/checkerboard/Numba implementation, simulations.
- *Juan Pulido Pedrazo:* Physics understanding, and mathematical analysis, and helping with the implementation of the algorithms and plotting.

= Use of Artificial Intelligence Tools

We used the Antigravity IDE (Gemini Pro plan) as a development assistant for: (i) identifying bugs and edge cases (e.g., $T <= 0$ guards, magnetization drift, UI event handling), (ii) generating and refining Matplotlib plots and interactive widgets (`plotting.py`, `compare_algos.py`), (iii) suggesting NumPy/Numba vectorization and memory optimizations (`lattice.py`, `curie.py`), (iv) inline code completion, and (v) structuring and formatting this report in Typst. All physical modeling choices, experiments, and result validations were carried out and verified by the team.

= Scientific References

#set enum(numbering: "[1]")
+ E. Ising, _"Beitrag zur Theorie des Ferromagnetismus,"_ Zeitschrift für Physik *31*, 253--258 (1925).
+ L. Onsager, _"Crystal Statistics. I. A Two-Dimensional Model with an Order-Disorder Transition,"_ Physical Review *65*(3--4), 117--149 (1944).
+ N. Metropolis, A. W. Rosenbluth, M. N. Rosenbluth, A. H. Teller, and E. Teller, _"Equation of State Calculations by Fast Computing Machines,"_ Journal of Chemical Physics *21*(6), 1087--1092 (1953).
+ M. E. J. Newman and G. T. Barkema, _Monte Carlo Methods in Statistical Physics_, Oxford University Press (1999).
