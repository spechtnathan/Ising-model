import numpy as np
from simulation import simulation
from plotting import *

def test1():
    s = simulation(N=100, J=1, B=2, T=2, S0=0)
    grids = s.step(20, samples_per_sweep = 10)

    s.lattice.T = 0.1

    grids = s.step(20, samples_per_sweep = 10, grids=grids)

    plot_grids_slider(grids)
    plot_Energy_Magnetization(s.energyOverTime, s.magnetizationOverTime)


# Curie Temp

# 1. B0 N30 S1

def curie():
    s = simulation(N=50, J=1, B=0, T=0.1, S0=1)
    T = 5
    while T < 10:
        s.lattice.set_state(1)
        grids = []
        s.lattice.T = T
        s.step(10, samples_per_sweep = 10, grids=grids)
        s.lattice.T = 0.1
        plot_grids_slider(s.step(10, samples_per_sweep = 10, grids=grids))

        T += 1
        print(T)

    plot_Energy_Magnetization(s.energyOverTime, s.magnetizationOverTime)

#curie()

experiment()