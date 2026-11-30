from lattice import *

class simulation:
    def __init__(self, N, J, B, T, S0):
        self.lattice = lattice(N, J, B, T, S0)
        self.energyOverTime = [self.lattice.energy]
        self.magnetizationOverTime = [self.lattice.magnetization]

    def step(self, n = 1, samples_per_sweep = 10):
        """
        Perform n steps of the simulation
        """
        for i in range(n):
            self.lattice.sweep(samples_per_sweep = samples_per_sweep, E = self.energyOverTime, M = self.magnetizationOverTime)