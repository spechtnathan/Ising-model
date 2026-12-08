import numpy as np
from lattice import lattice

class simulation:
    def __init__(self, N, J, B, T, S0):
        self.lattice = lattice(N, J, B, T, S0)
        self.energyOverTime = [self.lattice.energy]
        self.magnetizationOverTime = [self.lattice.magnetization]
        self.sweeps_count = 0
        self.grids = [self.lattice.get_lattice_copy()]
        self.fields = [self.lattice.B]
        self.phases = []
        self.param_history = []

    def step(
        self,
        n = 1,
        samples_per_sweep = 10,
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
        """
        Perform n sweeps of the simulation, or run until energy and magnetization
        stabilize when until_stable=True (or n is None).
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
            self.lattice.compute_energy()

        self.param_history.append({"J": self.lattice.J, "B": self.lattice.B, "T": self.lattice.T})
        start = self.sweeps_count
        auto_stop = until_stable or n is None
        limit = max_steps if auto_stop else n

        b_scale = float(np.max(np.abs(self.lattice.B)))
        e_scale_norm = (self.lattice.N ** 2) * max(abs(self.lattice.J), b_scale, 1.0)
        e_hist, m_hist = [], []
        stable_streak = 0

        for _ in range(limit):
            self.sweeps_count += 1
            self.lattice.sweep(samples_per_sweep = samples_per_sweep, E = self.energyOverTime, M = self.magnetizationOverTime)
            self.grids.append(self.lattice.get_lattice_copy())
            self.fields.append(self.lattice.B)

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