"""Interactive entry point for the 2D Ising model project.

Launches a Matplotlib menu giving access to:
- `presets`: curated multi-phase physics experiments
- `experiment`: interactive spin lattice explorer with live sliders
- `curie`: parallel temperature sweep locating the Curie temperature T_c
- `compare algorithms`: speed, convergence, and equilibrium benchmark
"""

import matplotlib.pyplot as plt
from matplotlib.widgets import Button

from compare_algos import main as compare_algos_main
from curie import curie
from plotting import experiment, plot_Energy_Magnetization
from simulation import simulation


def select(opts, title="Select an option"):
    """Display a vertical list of Matplotlib buttons and return the chosen label (or None)."""
    if not opts:
        return None

    choice = None
    fig, axes = plt.subplots(len(opts), 1, figsize=(8, max(3, len(opts) * 0.6)))
    fig.suptitle(title)
    axes = [axes] if len(opts) == 1 else axes

    def pick(opt):
        nonlocal choice
        choice = opt
        plt.close(fig)

    buttons = [Button(ax, opt) for ax, opt in zip(axes, opts)]
    for btn, opt in zip(buttons, opts):
        btn.on_clicked(lambda _, o=opt: pick(o))

    plt.tight_layout()
    plt.show()
    return choice


def presets():
    """Run one of the pre-configured multi-phase Ising experiments."""
    preset_specs = {
        "Heat & quench across Tc (aligned +1: T=1.5 -> 3.5 -> 1.5)": (
            dict(N=50, J=1, B=0, T=1.5, S0=1),
            [
                dict(n=50, label="Aligned (T=1.5)"),
                dict(n=80, T=3.5, label="Melt (T=3.5)"),
                dict(n=100, T=1.5, label="Quench (T=1.5)"),
            ],
        ),
        "Simulated annealing (random: T=4.0 -> Tc -> 0.5)": (
            dict(N=50, J=1, B=0, T=4.0, S0=0),
            [
                dict(n=50, label="Hot (T=4.0)"),
                dict(n=60, T=2.269, label="Critical (T=Tc)"),
                dict(n=100, T=0.5, label="Cold (T=0.5)"),
            ],
        ),
        "Hysteresis loop (T=1.5, B: +0.5 -> -0.5 -> +0.5)": (
            dict(N=50, J=1, B=0.5, T=1.5, S0=0),
            [
                dict(n=60, label="B=+0.5"),
                dict(n=80, B=-0.5, label="B=-0.5"),
                dict(n=80, B=0.5, label="B=+0.5"),
            ],
        ),
        "Field pulse & remanence (T=1.5, B=1.0 -> 0)": (
            dict(N=50, J=1, B=1.0, T=1.5, S0=0),
            [
                dict(n=50, label="Field on (B=1.0)"),
                dict(n=100, B=0.0, label="Field off (B=0)"),
            ],
        ),
        "Field pulse above Tc (T=3.5, B=1.0 -> 0)": (
            dict(N=50, J=1, B=1.0, T=3.5, S0=0),
            [
                dict(n=50, label="Field on (B=1.0)"),
                dict(n=80, B=0.0, label="Field off (B=0)"),
            ],
        ),
        "Weak vs strong coupling J (T=2.0, J=0.3 -> 1.5)": (
            dict(N=50, J=0.3, B=0, T=2.0, S0=0),
            [
                dict(n=80, label="Weak (J=0.3)"),
                dict(n=100, J=1.5, label="Strong (J=1.5)"),
            ],
        ),
        "Ferromagnetic quench (T=0.5, J=1, B=0, random)": (
            dict(N=50, J=1, B=0, T=0.5, S0=0),
            [dict(n=120)],
        ),
        "Critical point Tc (T=2.269, J=1, B=0, random)": (
            dict(N=50, J=1, B=0, T=2.269, S0=0),
            [dict(n=120)],
        ),
        "Antiferromagnet checkerboard (T=1.0, J=-1, B=0, random)": (
            dict(N=50, J=-1, B=0, T=1.0, S0=0),
            [dict(n=120)],
        ),
    }
    choice = select(list(preset_specs.keys()), title="Select a preset")
    if choice is None:
        return
    print("Selected:", choice)
    init_kwargs, phases = preset_specs[choice]
    s = simulation(**init_kwargs)
    for phase in phases:
        s.step(**phase, samples_per_sweep=10)
    plot_Energy_Magnetization(s)


experiments = {
    "presets": presets,
    "experiment": experiment,
    "curie": curie,
    "compare algorithms": compare_algos_main,
    "exit": None,
}


def main():
    """Run the main experiment selection loop until the user exits or closes the menu."""
    while True:
        choice = select(list(experiments.keys()), title="Select an experiment")
        if choice is None or choice == "exit":
            break
        print("Selected:", choice)
        experiments[choice]()


if __name__ == "__main__":
    main()
