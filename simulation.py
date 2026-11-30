from lattice import *

class simulation:
    def __init__(self, N, J, B, T, S0):
        self.lattice = lattice(N, J, B, T, S0)
        self.energyOverTime = [self.lattice.energy]
        self.magnetizationOverTime = [self.lattice.magnetization]

    def step(self, n = 1):
        for i in range(n):
            self.lattice.sweep(E = self.energyOverTime, M = self.magnetizationOverTime)