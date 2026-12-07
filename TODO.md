# Ising Model — Project TODO

## 1. Core Lattice & Metropolis (`lattice.py`)
- [x] Initialize `(N + 2, N + 2)` grid with zero-padded border conditions (no interaction between opposite sides)
- [x] Implement `compute_energy()` and `compute_magnetization()`
- [x] Implement single-spin Metropolis `attempt_flip()` with incremental `dE` update
- [x] Implement random initial state when `S0 == 0` (populate `self.grid[1:-1, 1:-1]` with `-1`/`+1` while keeping the `0` border intact)
- [x] Validate `S0` in `__init__` (raise `ValueError` if `S0 not in [-1, 0, 1]`)
- [x] Handle `T <= 0` safely in `attempt_flip()` to avoid division by zero in `np.exp(-dE / self.T)`
- [x] Support Monte Carlo sweeps (`N * N` spin-flip attempts per time step $t \to t+1$)
- [x] Add fast checkerboard vectorized sweep (`_sweep_fast()` with optional Numba JIT)
- [x] Guard `sweep()` against `ZeroDivisionError` when `FAST = False` and `N * N < samples_per_sweep`

## 2. Simulation Runner (`simulation.py` & `curie.py`)
- [x] Use composition (`self.lattice`) instead of inheriting from `lattice`
- [x] Record magnetization over time alongside `energyOverTime`
- [x] Add optional grid snapshot recording (`self.lattice.get_lattice_copy()`) to inspect domain evolution
- [x] Replace `from lattice import *` with an explicit import (`from lattice import lattice`)
- [x] Add parallel temperature sweep to locate $T_c$ (`sweep_curie()` in `curie.py`)
- [x] Add multi-phase support in `simulation.step()` (varying `T`, `B`, `J`, `S`, and phase labels)

## 3. Visualization (`plotting.py` & `curie.py`)
- [x] Plot 2D lattice heatmaps (`grid[1:-1, 1:-1]`, excluding the zero-padded border) with interactive sliders (`plot_grids_slider_steps()`, `experiment()`)
- [x] Plot $M(T)$ phase transition curve highlighting the critical temperature $T_c$ (`plot_curie()` in `curie.py`)
- [x] Add parameter annotations and phase markers to `plot_Energy_Magnetization()`
- [x] Fix magnetization y-axis limits in `experiment()` (currently `[-N*N*1.05, N*N*1.05]` instead of `[-1.05, 1.05]` for normalized magnetization)
- [x] Also plot energy $E(T)$ alongside $M(T)$ in `curie.py`
- [ ] Save generated figures into a `figures/` directory

## 4. Experiments (`main.py` & `README.md` guidelines)
- [x] Test different initial configurations: all aligned ($S_0 = -1$ or $+1$) vs. random ($S_0 = 0$) (`presets()`, `experiment()`)
- [x] Observe domain formation and the abrupt shift in magnetization below $T_c$ (`curie()`, `presets()`, `experiment()`)
- [x] Demonstrate that starting from an aligned state requires exceeding $T_c$ to change the lattice state (`curie()` with $S_0 = 1$, thermal melting preset)
- [x] Compare parameter regimes: $B = 0$ vs. strong $B$, weak $J$ vs. strong $J$, antiferromagnet $J = -1$ (`presets()`)
- [x] Replace remaining wildcard import (`from plotting import *`) in `main.py` with explicit imports

## 5. Testing & Project Setup
- [ ] Add `tests/test_lattice.py` to check:
  - `attempt_flip()`'s incremental `dE` matches full `compute_energy()` after a flip
  - Known analytical energy & magnetization for a fully aligned lattice
  - Zero-padded borders remain `0` after initialization and steps
- [x] Clean up `.gitignore` (ignore `__pycache__/` and `.venv/`, stop ignoring `.gitignore`, untrack committed `__pycache__/*.pyc` files) and add `requirements.txt` (`numpy`, `matplotlib`, optional `numba`)
