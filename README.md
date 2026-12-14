# 2D Ising Model Simulator (LPHYS1201)

A modular Python implementation of the 2D Ising model using the Metropolis Monte Carlo algorithm (with random single-spin updates, vectorized NumPy checkerboard sweeps, and optional Numba JIT acceleration), interactive Matplotlib visualizations, and parallel Curie-temperature analysis.

---

## Quick Start — How to Run

### 1. Prerequisites & Installation

Requires **Python 3.9+** with `numpy` and `matplotlib` (and optionally `numba` for JIT-accelerated sweeps).

```bash
# (Optional) Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate      # Linux / macOS
# .venv\Scripts\activate       # Windows (PowerShell / cmd)

# Install required dependencies
pip install -r requirements.txt

# (Optional) Install Numba for ~300x faster checkerboard sweeps
pip install numba
```

> If `numba` is not installed, the simulator automatically falls back to the vectorized NumPy checkerboard implementation with identical physics.

### 2. Launch the Interactive Menu

```bash
python3 main.py
```

A Matplotlib menu opens with five modes:
- **`presets`**: Run curated multi-phase experiments (heating/quenching across $T_c$, simulated annealing, hysteresis loop, field pulses above/below $T_c$, weak vs. strong $J$, antiferromagnet $J = -1$).
- **`compare parameters`**: Overlay multiple experiments on shared Energy per spin ($E/N^2$) and Magnetization ($M$) graphs to compare temperatures across $T_c$, external field $B$, coupling $J$, initial states $S_0$, or finite-size effects $N$.
- **`experiment`**: Interactive simulator displaying the live 2D spin lattice alongside stacked $E/N^2$ and $M$ graphs. Adjust `N`, `S0`, `J`, `B`, `T`, and `Steps` with sliders, click **Run** or **Auto (until stable)** to chain phases, click **Pin for compare** / **Clear pinned** to overlay and compare multiple parameter sets on the same graphs, **Reset** to re-initialize, and press the **`←` / `→` arrow keys** to browse recorded sweeps.
- **`curie`**: Parallel temperature sweep plotting $M(T)$ and $E(T)$ against Onsager's critical temperature $T_c = \frac{2|J|}{\ln(1 + \sqrt{2})} \approx 2.269\,|J|$.
- **`compare algorithms`**: Benchmarks runtime, convergence, and equilibrium equivalence across Random Metropolis, Checkerboard (NumPy), and Checkerboard (Numba).

### 3. Run Standalone Scripts (CLI)

You can also run the analysis scripts directly from the terminal:

```bash
# Parallel Curie temperature sweep (use --help for all options)
python3 curie.py
python3 curie.py --N 80 --t-min 1.0 --t-max 4.0 --t-step 0.02 --save graphs/curie.png --no-show

# Compare Metropolis sweep algorithms (speed, convergence, equilibrium)
python3 compare_algos.py
python3 compare_algos.py --save graphs/algo_comparison.png --no-show
```

To force the classic single-spin random Metropolis algorithm instead of checkerboard sweeps, set `FAST = False` in `lattice.py`.

---

## Project Structure

| File / Directory | Role |
| :--- | :--- |
| `main.py` | Interactive Matplotlib menu tying together presets, live explorer, Curie sweep, and benchmarks. |
| `lattice.py` | `lattice` class (`int8` spin grid with open zero-padded boundaries), energy/magnetization observables, and Metropolis sweep backends (random, NumPy checkerboard, Numba JIT). |
| `simulation.py` | `simulation` runner supporting multi-phase parameter changes (`T`, `B`, `J`, `S`), observable tracking, optional grid snapshot recording, and automatic equilibrium detection. |
| `plotting.py` | Visualization tools: `plot_Energy_Magnetization`, `plot_compare_experiments`, `plot_grids_slider_steps`, and the interactive `experiment` explorer (with run pinning). |
| `curie.py` | Multi-process temperature sweep (`ProcessPoolExecutor`) to locate $T_c$ and plot $M(T)$ and $E(T)$. |
| `compare_algos.py` | Benchmark suite comparing speed, convergence rate, and thermodynamic equivalence of the sweep backends. |
| `requirements.txt` | Python dependencies (`numpy`, `matplotlib`, optional `numba`). |
| `graphs/` | Saved figures illustrating phase transition, spin domains, finite-size effects, and algorithm benchmarks. |

---

## Physics Background

The Ising model simulates ferromagnetic properties in a material. It is a simple approach used to study macroscopic properties of the material, notably its phase transition.

The model consists of a lattice (a grid) where each site is occupied by a magnetic dipole (a spin) that can be in one of two states: $+1$ or $-1$. The dynamics of the system tend to minimize the energy:

$$E = -J \sum_{\langle i,j \rangle} s_i s_j - B \sum_i s_i$$

where $J$ is the interaction strength between spins, $s_i$ is the spin at site $i$, $\sum_{\langle i,j \rangle}$ denotes the sum over nearest neighbors, and $B$ is the interaction strength with an external magnetic field. Conversely, temperature tends to increase thermal disorder.

### Metropolis Algorithm

1. **Initialization:** Generate an initial configuration $S_0 = (s_1, \dots, s_{N^2})$ (all aligned or random).
2. **Propose a flip:** Select a spin (or an independent checkerboard sublattice) and flip it.
3. **Accept or reject:** Evaluate the energy change $\Delta E = E_{\text{new}} - E_{\text{old}}$. Accept if $\Delta E \le 0$; otherwise accept with probability $w = e^{-\Delta E / T}$ (in reduced units $k_B = 1$).
4. **Repeat:** Perform $N^2$ spin-flip attempts per Monte Carlo sweep and track macroscopic observables ($E$, normalized magnetization $M = \frac{1}{N^2}\sum_i s_i$) over time.

