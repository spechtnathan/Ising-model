from simulation import simulation
from plotting import *
from curie import curie
import curses

def select(stdscr, opts):
    idx = 0
    while True:
        stdscr.clear()
        for i, o in enumerate(opts):
            stdscr.addstr(i, 0, f"{'>' if i == idx else ' '} {o}")
        key = stdscr.getch()
        if key == curses.KEY_UP: idx = (idx - 1) % len(opts)
        elif key == curses.KEY_DOWN: idx = (idx + 1) % len(opts)
        elif key in (10, 13): return opts[idx]


def test1():
    s = simulation(N=100, J=1, B=2, T=2, S0=0)
    grids = s.step(20, samples_per_sweep = 10)

    s.lattice.T = 0.1

    grids = s.step(20, samples_per_sweep = 10, grids=grids)

    #plot_grids_slider(grids)
    plot_Energy_Magnetization(s)

experiments = {
    "test1": test1,
    "curie": curie,
    "experiment": experiment,
}

if __name__ == "__main__":
    choice = curses.wrapper(select, list(experiments.keys()))
    print("Selected:", choice)
    experiments[choice]()