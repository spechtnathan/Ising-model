"""2D Ising spin lattice with Metropolis Monte Carlo dynamics.

Implements a square N x N lattice with open (zero-padded) boundary conditions
and Hamiltonian:

    E = -J * sum_{<i, j>} s_i * s_j - B * sum_i s_i

Three sweep backends are supported:
- Random single-spin Metropolis (`FAST = False`)
- Vectorized NumPy checkerboard sweep (`FAST = True`, without Numba)
- Numba JIT-compiled checkerboard sweep (`FAST = True`, when Numba is installed)
"""

import numpy as np

FAST = True

try:
    from numba import njit
    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False

if _HAS_NUMBA:
    @njit(cache=True)
    def _checkerboard_sweep_numba(grid, N, J, B, T, energy, spin_sum):
        """Perform one checkerboard Metropolis sweep using Numba JIT compilation."""
        # Precompute exp(-dE / T) for all 9 neighbor sums (-4..4) and both spin states (+1, -1)
        exp_pos = np.empty(9)
        exp_neg = np.empty(9)
        for idx in range(9):
            n_sum = idx - 4
            dE_p = 2.0 * (J * n_sum + B)
            dE_n = -dE_p
            exp_pos[idx] = 1.0 if dE_p <= 0.0 else np.exp(-dE_p / T)
            exp_neg[idx] = 1.0 if dE_n <= 0.0 else np.exp(-dE_n / T)

        # Update even (parity=0) then odd (parity=1) sublattices independently
        for parity in range(2):
            for r in range(1, N + 1):
                c_start = 1 + ((r + parity) & 1)
                for c in range(c_start, N + 1, 2):
                    s = int(grid[r, c])
                    n_sum = (
                        int(grid[r - 1, c])
                        + int(grid[r + 1, c])
                        + int(grid[r, c - 1])
                        + int(grid[r, c + 1])
                    )
                    dE = 2.0 * s * (J * n_sum + B)
                    prob = exp_pos[n_sum + 4] if s > 0 else exp_neg[n_sum + 4]
                    if dE <= 0.0 or np.random.random() < prob:
                        grid[r, c] = -s
                        energy += dE
                        spin_sum -= 2 * s
        return energy, spin_sum


class lattice:
    """2D square spin lattice governed by the Ising model.

    Attributes:
        N: Side length of the square lattice (total N * N spins).
        J: Coupling constant between nearest-neighbor spins (J > 0: ferromagnetic).
        B: External magnetic field strength.
        T: Temperature in reduced units (k_B = 1).
        grid: (N + 2, N + 2) int8 array with a zero-padded border for open boundaries.
        energy: Cached total energy of the lattice.
        magnetization: Cached normalized magnetization in [-1, 1].
    """

    def __init__(self, N, J, B, T, S0):
        """Initialize an N x N lattice with parameters (J, B, T) and initial state S0.

        Args:
            N: Number of spins per side (positive integer).
            J: Nearest-neighbor interaction strength.
            B: External magnetic field.
            T: Temperature (must be > 0 when performing Metropolis updates).
            S0: Initial spin configuration (-1: all down, 0: random, 1: all up).
        """
        if not isinstance(N, (int, np.integer)) or N <= 0:
            raise ValueError("Lattice size N must be a positive integer")

        self.N = int(N)
        self.J = J
        self.B = B
        self.T = T
        self.energy = 0.0
        self.magnetization = 0.0
        self._spin_sum = 0
        self.rng = np.random.default_rng()

        self.set_state(S0)

        parity = np.indices((self.N, self.N)).sum(axis=0) % 2
        self._checkerboard_masks = (parity == 0, parity == 1)

    def set_state(self, S):
        """Reset all spins to S (-1: down, 0: random, 1: up) and recompute observables."""
        if S not in (-1, 0, 1):
            raise ValueError("state must be -1, 0, or 1")

        # Use int8 to minimize memory footprint across long snapshot histories
        self.grid = np.full((self.N + 2, self.N + 2), S, dtype=np.int8)
        if S == 0:
            self.random_state()

        # Open boundary conditions: zero-padded halo prevents wrap-around interactions
        self.grid[0, :] = 0
        self.grid[-1, :] = 0
        self.grid[:, 0] = 0
        self.grid[:, -1] = 0

        self.compute_energy()
        self.compute_magnetization()

    def random_state(self):
        """Assign each interior spin independently to -1 or +1 with equal probability."""
        self.grid[1:-1, 1:-1] = self.rng.choice(
            np.array([-1, 1], dtype=np.int8), size=(self.N, self.N)
        )

    def compute_energy(self):
        """Compute and cache the total energy of the lattice from scratch."""
        # Count each nearest-neighbor pair once (downward and rightward shifts)
        neighbor_sum = np.roll(self.grid, -1, axis=0) + np.roll(self.grid, -1, axis=1)
        interaction_energy = -self.J * int(np.sum(self.grid * neighbor_sum, dtype=np.int64))
        field_energy = -self.B * int(np.sum(self.grid, dtype=np.int64))
        self.energy = float(interaction_energy + field_energy)
        return self.energy

    def compute_magnetization(self):
        """Compute and cache the normalized magnetization M = (1 / N^2) * sum(s_i)."""
        self._spin_sum = int(np.sum(self.grid, dtype=np.int64))
        self.magnetization = self._spin_sum / (self.N * self.N)
        return self.magnetization

    def get_lattice_copy(self):
        """Return a copy of the interior N x N spin grid (excluding the zero border)."""
        return self.grid[1:-1, 1:-1].copy()

    def attempt_flip(self):
        """Attempt to flip one randomly chosen spin using the Metropolis criterion.

        Returns:
            Tuple (energy, magnetization) after the flip attempt.
        """
        if self.T <= 0:
            raise ValueError("Temperature must be greater than 0")

        row = self.rng.integers(1, self.N + 1)
        col = self.rng.integers(1, self.N + 1)
        s_old = int(self.grid[row, col])

        # Energy change for flipping s_old -> -s_old:
        #   E_old = -s_old * (J * n_sum + B),  E_new = +s_old * (J * n_sum + B)
        #   dE = E_new - E_old = 2 * s_old * (J * n_sum + B)
        # Example (all +1 neighbors, s_old = +1 -> -1): dE = +8J + 2B.
        n_sum = (
            int(self.grid[row - 1, col])
            + int(self.grid[row + 1, col])
            + int(self.grid[row, col - 1])
            + int(self.grid[row, col + 1])
        )
        dE = 2.0 * s_old * (self.J * n_sum + self.B)

        if dE <= 0.0 or self.rng.random() < np.exp(-dE / self.T):
            self.grid[row, col] = -s_old
            self.energy += dE
            self._spin_sum -= 2 * s_old
            self.magnetization = self._spin_sum / (self.N * self.N)

        return self.energy, self.magnetization

    def _sweep_fast(self, samples_per_sweep=-1, E=None, M=None):
        """Perform a checkerboard Metropolis sweep (Numba JIT if available, else NumPy)."""
        if self.T <= 0:
            raise ValueError("Temperature must be greater than 0")

        if _HAS_NUMBA:
            self.energy, self._spin_sum = _checkerboard_sweep_numba(
                self.grid,
                self.N,
                float(self.J),
                float(self.B),
                float(self.T),
                float(self.energy),
                int(self._spin_sum),
            )
            self.magnetization = self._spin_sum / (self.N * self.N)
        else:
            g = self.grid
            interior = g[1:-1, 1:-1]
            for mask in self._checkerboard_masks:
                neighbors = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
                dE = 2.0 * interior * (self.J * neighbors + self.B)
                favorable = dE <= 0.0
                # Clamp exponent <= 0 to avoid overflow when dE < 0
                boltzmann_prob = np.exp(np.minimum(-dE / self.T, 0.0))
                thermal_accept = self.rng.random((self.N, self.N)) < boltzmann_prob
                accept = mask & (favorable | thermal_accept)
                interior[accept] *= -1
                self.energy += float(np.sum(dE[accept]))
                self._spin_sum += 2 * int(np.sum(interior[accept], dtype=np.int64))
            self.magnetization = self._spin_sum / (self.N * self.N)

        if samples_per_sweep >= 0 and E is not None and M is not None:
            E.append(self.energy)
            M.append(self.magnetization)

    def sweep(self, samples_per_sweep=-1, E=None, M=None):
        """Perform one Monte Carlo sweep (N * N spin-flip attempts).

        Args:
            samples_per_sweep: Number of (E, M) samples to append during the sweep.
                Use -1 to skip recording, 0 to record every flip (when FAST is False),
                or a positive integer to subsample. In checkerboard mode (FAST=True),
                one sample is recorded at the end of the sweep whenever >= 0.
            E: Optional list to append energy samples to.
            M: Optional list to append magnetization samples to.
        """
        if FAST:
            self._sweep_fast(samples_per_sweep=samples_per_sweep, E=E, M=M)
            return

        total_flips = self.N * self.N
        stride = max(1, total_flips // samples_per_sweep) if samples_per_sweep > 0 else 1

        for i in range(total_flips):
            e, m = self.attempt_flip()
            if samples_per_sweep < 0 or E is None or M is None:
                continue
            if samples_per_sweep == 0 or i % stride == 0:
                E.append(e)
                M.append(m)
