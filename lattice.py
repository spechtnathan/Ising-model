import numpy as np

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
        # Magnetic field energy
        Energy += - self.B * np.sum(self.grid)
        # Cache the total energy
        self.energy = Energy
        return Energy

    def compute_magnetization(self):
        """
        Compute the magnetization of the lattice
        """
        # Sum of all spins
        Magnetization = np.sum(self.grid) / (self.N * self.N)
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
        dE -= self.B * self.grid[row][column] * 2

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

    def sweep(self, fraction = 1.0, samples_per_sweep = -1, E = None, M = None):
        """
        Perform a Monte Carlo sweep of the lattice
        """
        for i in range(int(fraction * self.N * self.N)):
            e, m = self.attempt_flip()
            if samples_per_sweep < 0:
                continue
            if samples_per_sweep == 0 or (i % (int(fraction * self.N * self.N) // samples_per_sweep) == 0 and E is not None and M is not None):
                E.append(e)
                M.append(m)