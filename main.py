import numpy as np
from simulation import *
from plotting import *


s = simulation(N=200, J=1, B=1, T=73, S0=-1)
s.step(10, samples_per_sweep = 10)

plot_Energy_Magnetization(s.energyOverTime, s.magnetizationOverTime)