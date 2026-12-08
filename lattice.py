import numpy as np

FAST = True

try:
    from numba import njit
    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False

FIELD_SHAPES = ("uniform", "gradient", "split", "spot", "random")


def make_field(N, shape="uniform", strength=0.0, rng=None):
    """Create an (N, N) magnetic field array for a named spatial profile."""
    strength = float(strength)
    if shape == "uniform":
        return np.full((N, N), strength, dtype=float)
    if shape == "gradient":
        return np.broadcast_to(np.linspace(-strength, strength, N), (N, N)).copy()
    if shape == "split":
        field = np.full((N, N), -strength, dtype=float)
        field[:, : N // 2] = strength
        return field
    if shape == "spot":
        coords = np.linspace(-1.0, 1.0, N)
        xx, yy = np.meshgrid(coords, coords)
        return strength * np.exp(-(xx**2 + yy**2) / (2.0 * 0.3**2))
    if shape == "random":
        rng = rng or np.random.default_rng()
        return rng.uniform(-abs(strength), abs(strength), size=(N, N))
    raise ValueError(f"Unknown field shape {shape!r}; choose from {FIELD_SHAPES}")


if _HAS_NUMBA:
    @njit(cache=True)
    def _checkerboard_sweep_numba(grid, N, J, B_grid, T, energy, magnetization):
        for parity in range(2):
            for r in range(1, N + 1):
                c_start = 1 + ((r + parity) & 1)
                for c in range(c_start, N + 1, 2):
                    s = grid[r, c]
                    n_sum = grid[r - 1, c] + grid[r + 1, c] + grid[r, c - 1] + grid[r, c + 1]
                    dE = 2.0 * s * (J * n_sum + B_grid[r - 1, c - 1])
                    if dE <= 0.0 or np.random.random() < np.exp(-dE / T):
                        grid[r, c] = -s
                        energy += dE
                        magnetization -= 2.0 * s / (N * N)
        return energy, magnetization

# Spin lattice of a material
class lattice:
    # N : The number of electrons on the side of the square lattice
    # J : The interaction strength between two spin neighbors
    # B : The magnetic field encompassing the material
    # T : The temperture of the material
    # S0: The initial state of the material, -1: Down, 0: Random, 1: Up
    def __init__(self, N, J, B, T, S0):
        self.N = N
        self.J = J
        self.B = B
        self.T = T
        self.energy = 0
        self.magnetization = 0
        self.rng = np.random.default_rng()

        self.set_state(S0)
        self._checkerboard_masks = (
            (np.indices((N, N)).sum(axis=0) % 2) == 0,
            (np.indices((N, N)).sum(axis=0) % 2) == 1,
        )

    @property
    def B(self):
        return self._B

    @B.setter
    def B(self, value):
        arr = np.asarray(value, dtype=float)
        if arr.ndim == 0:
            self._B = np.full((self.N, self.N), float(arr), dtype=float)
        elif arr.shape == (self.N, self.N):
            self._B = np.ascontiguousarray(arr, dtype=float)
        else:
            raise ValueError(f"B must be a scalar or have shape ({self.N}, {self.N}), got {arr.shape}")

    def set_state(self, S):
        if S not in [-1,0,1]:
            raise ValueError("state must be -1, 0, or 1")
        
        self.grid = np.ones((self.N + 2, self.N + 2)) * S
        if S == 0:
            self.random_state()

        # Defined border conditions, no interaction between opposite sides
        self.grid[0, :] = 0
        self.grid[-1, :] = 0
        self.grid[:, 0] = 0
        self.grid[:, -1] = 0

        self.compute_energy()
        self.compute_magnetization()

    def random_state(self):
        """
        Set each spin to a random state, -1 or 1
        """
        self.grid[1:-1, 1:-1] = self.rng.choice([-1, 1], size=(self.N, self.N))

    def compute_energy(self):
        """
        Compute the energy of the lattice
        """
        
        # Interaction energy
        # Sum of products of nearest neighbors (np.roll shifts the grid)
        Energy = - self.J * np.sum(self.grid * (np.roll(self.grid, -1, axis=0) + np.roll(self.grid, -1, axis=1)))
        # Magnetic field energy (supports uniform or spatially varying B)
        Energy += - np.sum(self.B * self.grid[1:-1, 1:-1])
        # Cache the total energy
        self.energy = float(Energy)
        return self.energy

    def compute_magnetization(self):
        """
        Compute the magnetization of the lattice
        """
        # Sum of all spins
        Magnetization = float(np.sum(self.grid) / (self.N * self.N))
        self.magnetization = Magnetization
        return Magnetization

    def get_lattice_copy(self):
        """
        Get a copy of the lattice
        """
        return self.grid[1:-1, 1:-1].copy()

    def attempt_flip(self):
        """
        Attempt to flip a random spin using the Metropolis algorithm
        """

        # change one random spin
        row = self.rng.integers(1, self.N + 1)
        column = self.rng.integers(1, self.N + 1)
        self.grid[row][column] *= -1 

        # Compute Energy difference
        # dE = - 2 * J * (s1 + s2 + s3 + s4) - 2 * B * s0 with s0 the spin changed and s1 to s4 neirest neighbors
        # Times 2 to cancel previous energy
        #    1                |     1                |
        #  1 1 1 E = -4J + 5B |  1 -1 1 E = -4J + 3B | dE = -8J -2B 
        #    1                |     1                |
        dE = - self.J * 2 * (self.grid[row-1][column] + self.grid[row+1][column] + self.grid[row][column-1] + self.grid[row][column+1]) * self.grid[row][column]
        dE -= self.B[row - 1, column - 1] * self.grid[row][column] * 2

        if self.T <= 0:
            raise ValueError("Temperature must be greater than 0")
        
        # accept or reject regarding the energy change
        if dE <= 0 or self.rng.random() < np.exp(-dE / self.T):
            self.energy += dE

            # change Magnetization if accepted
            self.magnetization += 2 * self.grid[row][column] / (self.N * self.N)
        else:
            self.grid[row][column] *= -1 # change back the spin if rejected

        return self.energy, self.magnetization

    def _sweep_fast(self, samples_per_sweep = -1, E = None, M = None):
        """
        Checkerboard vectorized Metropolis sweep (uses Numba if installed, else NumPy).
        """
        if self.T <= 0:
            raise ValueError("Temperature must be greater than 0")

        if _HAS_NUMBA:
            self.energy, self.magnetization = _checkerboard_sweep_numba(
                self.grid, self.N, float(self.J), self.B, float(self.T), float(self.energy), float(self.magnetization)
            )
        else:
            g = self.grid
            interior = g[1:-1, 1:-1]
            for mask in self._checkerboard_masks:
                neighbors = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
                dE = 2.0 * interior * (self.J * neighbors + self.B)
                accept = mask & (
                    (dE <= 0.0)
                    | (self.rng.random((self.N, self.N)) < np.exp(np.minimum(-dE / self.T, 0.0)))
                )
                interior[accept] *= -1
                self.energy += float(np.sum(dE[accept]))
                self.magnetization += 2.0 * float(np.sum(interior[accept])) / (self.N * self.N)

        if samples_per_sweep >= 0 and E is not None and M is not None:
            E.append(self.energy)
            M.append(self.magnetization)

    def sweep(self, samples_per_sweep = -1, E = None, M = None):
        """
        Perform a Monte Carlo sweep of the lattice
        """
        if FAST:
            self._sweep_fast(samples_per_sweep = samples_per_sweep, E = E, M = M)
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