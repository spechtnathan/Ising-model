"""Time-evolution runner for the 2D Ising model.

Manages multi-phase experiments (changing T, B, J, or resetting spin state S),
records energy/magnetization histories and optional 2D lattice snapshots, and
supports automatic stopping once observables stabilize.
"""

import numpy as np
from lattice import lattice


class simulation:
    """High-level controller that evolves a `lattice` over Monte Carlo sweeps."""

    def __init__(self, N, J, B, T, S0, record_grids=True):
        """Create a simulation wrapping a new N x N Ising lattice.

        Args:
            N: Lattice side length.
            J: Nearest-neighbor coupling constant.
            B: External magnetic field.
            T: Initial temperature.
            S0: Initial state (-1: down, 0: random, 1: up).
            record_grids: If True, store a copy of the spin grid after each sweep.
                Set to False for large parameter sweeps (e.g. Curie curves) to save RAM.
        """
        self.lattice = lattice(N, J, B, T, S0)
        self.S0 = S0
        self.record_grids = record_grids
        self.energyOverTime = [self.lattice.energy]
        self.magnetizationOverTime = [self.lattice.magnetization]
        self.sweeps_count = 0
        self.grids = [self.lattice.get_lattice_copy()] if record_grids else []
        self.phases = []
        self.param_history = []

    def step(
        self,
        n=1,
        samples_per_sweep=10,
        T=None,
        B=None,
        J=None,
        S=None,
        label=None,
        until_stable=False,
        tol=0.01,
        window=25,
        patience=10,
        max_steps=2000,
    ):
        """Advance the simulation by `n` sweeps, or until observables stabilize.

        Optional parameter arguments (`T`, `B`, `J`, `S`) update the lattice before
        stepping, enabling multi-phase experiments (e.g. heating, quenching, hysteresis).

        Args:
            n: Number of sweeps to run, or None to run until equilibrium.
            samples_per_sweep: Samples recorded per sweep (-1 disables recording).
            T, B, J: Optional new temperature, external field, or coupling constant.
            S: Optional spin state reset (-1, 0, or 1).
            label: Optional phase name shown on plots.
            until_stable: Stop early once rolling-window means of E and M stabilize.
            tol: Minimum tolerance on rolling-window mean drift.
            window: Rolling window size (in sweeps) for equilibrium detection.
            patience: Consecutive stable sweeps required before stopping.
            max_steps: Upper bound on sweeps when `until_stable` is enabled.

        Returns:
            List of recorded 2D spin grids (empty if `record_grids=False`).
        """
        if T is not None:
            self.lattice.T = T
        if B is not None:
            self.lattice.B = B
        if J is not None:
            self.lattice.J = J
        if S is not None:
            self.lattice.set_state(S)
        elif B is not None or J is not None:
            # Recompute cached energy when Hamiltonian parameters change
            self.lattice.compute_energy()

        auto_stop = until_stable or n is None
        if not auto_stop and n < 0:
            raise ValueError("Number of sweeps n must be non-negative")

        self.param_history.append({"J": self.lattice.J, "B": self.lattice.B, "T": self.lattice.T})
        start = self.sweeps_count
        limit = max_steps if auto_stop else n

        e_scale_norm = (self.lattice.N ** 2) * max(abs(self.lattice.J), abs(self.lattice.B), 1.0)
        e_hist, m_hist = [], []
        stable_streak = 0

        for _ in range(limit):
            self.sweeps_count += 1
            self.lattice.sweep(
                samples_per_sweep=samples_per_sweep,
                E=self.energyOverTime,
                M=self.magnetizationOverTime,
            )
            if self.record_grids:
                self.grids.append(self.lattice.get_lattice_copy())

            if auto_stop:
                e_hist.append(self.lattice.energy / e_scale_norm)
                m_hist.append(self.lattice.magnetization)
                if len(e_hist) >= 2 * window:
                    e_prev = np.asarray(e_hist[-2 * window : -window])
                    e_curr = np.asarray(e_hist[-window:])
                    m_prev = np.asarray(m_hist[-2 * window : -window])
                    m_curr = np.asarray(m_hist[-window:])
                    de = abs(np.mean(e_curr) - np.mean(e_prev))
                    dm = abs(np.mean(m_curr) - np.mean(m_prev))
                    if de <= max(tol, 0.5 * np.std(e_curr)) and dm <= max(tol, 0.5 * np.std(m_curr)):
                        stable_streak += 1
                        if stable_streak >= patience:
                            break
                    else:
                        stable_streak = 0

        if label is not None:
            self.phases.append((start, self.sweeps_count, label))
        return self.grids
