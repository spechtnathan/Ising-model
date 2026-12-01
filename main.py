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
    a, b, p = 2, 3, 0.1
    T = a
    dots = [[] for _ in range(15)]
    while T < b:
        s.lattice.set_state(1)
        grids = []
        s.lattice.T = T

        for i in range(10):
            s.step(15)
            dots[i].append((T, s.lattice.magnetization))

        T += p
        print(T)

    # Plot curves: |magnetization| vs T at different step counts
    for i in [0, 4, 9]:
        ts, ms = zip(*dots[i])
        plt.plot(ts, np.abs(ms), marker='o', label=f'Steps={(i + 1) * 15}')
    plt.axvline(2 / np.log(1 + np.sqrt(2)), color='k', linestyle='--', label='Tc ≈ 2.269')
    plt.xlabel('T')
    plt.ylabel('|Magnetization|')
    plt.legend()
    plt.show()

curie()

#experiment()