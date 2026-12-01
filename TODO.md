# Ising Model — Project TODO

## 1. Core Lattice & Metropolis (`lattice.py`)
- [x] Initialize `(N + 2, N + 2)` grid with zero-padded border conditions (no interaction between opposite sides)
- [x] Implement `compute_energy()` and `compute_magnetization()`
- [x] Implement single-spin Metropolis `attempt_flip()` with incremental `dE` update
- [x] Implement random initial state when `S0 == 0` (populate `self.grid[1:-1, 1:-1]` with `-1`/`+1` while keeping the `0` border intact)
- [x] Validate `S0` in `__init__` (raise `ValueError` if `S0 not in [-1, 0, 1]`)
- [x] Handle `T <= 0` safely in `attempt_flip()` to avoid division by zero in `np.exp(-dE / self.T)`
- [x] Support Monte Carlo sweeps (attempting a set percentage of `N * N` spin flips per time step $t \to t+1$, as described in `README.md`)
- [x] Guard `sweep()` against `ZeroDivisionError` when `int(fraction * N * N) < samples_per_sweep` (and forward `fraction` in `simulation.step()`)

## 2. Simulation Runner (`simulation.py`)
- [x] Use composition (`self.lattice`) instead of inheriting from `lattice`
- [x] Record magnetization over time alongside `energyOverTime`
- [x] Add optional grid snapshot recording (e.g., `self.lattice.grid[1:-1, 1:-1].copy()`) to inspect domain evolution
- [ ] Add helper(s) for temperature sweeps / varying $T$ over a run
- [x] Replace `from lattice import *` with an explicit import (`from lattice import lattice`)

## 3. Visualization (`plotting.py`)
- [ ] Improve $E(t)$ and $M(t)$ plot in `plot_Energy_Magnetization()` with proper titles, legends, and parameter annotations (basic curves & axis labels already in place)
- [ ] Plot 2D lattice heatmaps (`grid[1:-1, 1:-1]`, excluding the zero-padded border) to visualize spin domains
- [ ] Plot phase transition curves ($E$ and $M$ vs. temperature $T$) highlighting the critical temperature $T_c$
- [ ] Save generated figures into a `figures/` directory

## 4. Experiments (`main.py` & `README.md` guidelines)
- [ ] Test different initial configurations: all aligned ($S_0 = -1$ or $+1$) vs. random ($S_0 = 0$)
- [ ] Compare parameter regimes: $B = 0$ vs. strong $B$, weak $J$ vs. strong $J$
- [ ] Observe domain formation and the abrupt shift in energy and magnetization below $T_c$
- [ ] Demonstrate that starting from an aligned state requires exceeding $T_c$ to change the lattice state
- [ ] Replace wildcard imports (`from simulation import *`, `from plotting import *`) with explicit imports and remove unused `import numpy as np`

## 5. Testing & Project Setup
- [ ] Add `tests/test_lattice.py` to check:
  - `attempt_flip()`'s incremental `dE` matches full `compute_energy()` after a flip
  - Known analytical energy & magnetization for a fully aligned lattice
  - Zero-padded borders remain `0` after initialization and steps
- [ ] Clean up `.gitignore` (ignore `__pycache__/` and `.venv/`, stop ignoring `.gitignore`, untrack committed `__pycache__/*.pyc` files) and add `requirements.txt` (`numpy`, `matplotlib`)
