from lattice import lattice

class simulation:
    def __init__(self, N, J, B, T, S0):
        self.lattice = lattice(N, J, B, T, S0)
        self.energyOverTime = [self.lattice.energy]
        self.magnetizationOverTime = [self.lattice.magnetization]

    def step(self, n = 1, samples_per_sweep = 10, grids = None):
        """
        Perform n steps of the simulation
        """
        if grids is None:
            grids = [self.lattice.get_lattice_copy()]

        for i in range(n):
            self.lattice.sweep(samples_per_sweep = samples_per_sweep, E = self.energyOverTime, M = self.magnetizationOverTime)
            grids.append(self.lattice.get_lattice_copy())

        return grids