# Ising Model — Project TODO

## 1. Core Lattice & Metropolis (`lattice.py`)
- [x] Initialize `(N + 2, N + 2)` grid with zero-padded border conditions (no interaction between opposite sides)
- [x] Implement `compute_energy()` and `compute_magnetization()`
- [x] Implement single-spin Metropolis `step()` with incremental `dE` update
- [ ] Implement random initial state when `S0 == 0` (populate `self.grid[1:-1, 1:-1]` with `-1`/`+1` while keeping the `0` border intact)
- [ ] Validate `S0` in `__init__` (raise `ValueError` if `S0 not in [-1, 0, 1]`)
- [ ] Handle `T <= 0` safely in `step()` to avoid division by zero in `np.exp(-dE / self.T)`
- [x] Support Monte Carlo sweeps (attempting a set percentage of `N * N` spin flips per time step $t \to t+1$, as described in `README.md`)

## 2. Simulation Runner (`simulation.py`)
- [x] Use composition (`self.lattice`) instead of inheriting from `lattice`
- [ ] Record magnetization over time alongside `energyOverTime`
- [ ] Add optional grid snapshot recording (e.g., `self.lattice.grid[1:-1, 1:-1].copy()`) to inspect domain evolution
- [ ] Add helper(s) for temperature sweeps / varying $T$ over a run
- [ ] Replace `from lattice import *` with an explicit import (`from lattice import lattice`)

## 3. Visualization (`plotting.py`)
- [ ] Plot energy $E(t)$ and magnetization $M(t)$ over time with proper titles, axis labels, legends, and parameter annotations
- [ ] Plot 2D lattice heatmaps (`grid[1:-1, 1:-1]`, excluding the zero-padded border) to visualize spin domains
- [ ] Plot phase transition curves ($E$ and $M$ vs. temperature $T$) highlighting the critical temperature $T_c$
- [ ] Save generated figures into a `figures/` directory

## 4. Experiments (`main.py` & `README.md` guidelines)
- [ ] Test different initial configurations: all aligned ($S_0 = -1$ or $+1$) vs. random ($S_0 = 0$)
- [ ] Compare parameter regimes: $B = 0$ vs. strong $B$, weak $J$ vs. strong $J$
- [ ] Observe domain formation and the abrupt shift in energy and magnetization below $T_c$
- [ ] Demonstrate that starting from an aligned state requires exceeding $T_c$ to change the lattice state
- [ ] Replace `from simulation import *` with an explicit import

## 5. Testing & Project Setup
- [ ] Add `tests/test_lattice.py` to check:
  - `step()`'s incremental `dE` matches full `compute_energy()` after a flip
  - Known analytical energy & magnetization for a fully aligned lattice
  - Zero-padded borders remain `0` after initialization and steps
- [ ] Add `.gitignore` (e.g., `__pycache__/`, `.venv/`) and `requirements.txt` (`numpy`, `matplotlib`)
