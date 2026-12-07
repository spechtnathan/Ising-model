from simulation import simulation
from plotting import plot_Energy_Magnetization, experiment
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


def _prompt(message, cast, default=None):
    suffix = f" [{default}]" if default is not None else ""
    while True:
        raw = input(f"{message}{suffix}: ").strip()
        if not raw and default is not None:
            return default
        try:
            return cast(raw)
        except ValueError:
            print("Invalid input, please try again.")


def input_settings():
    N = _prompt("Enter the size of the lattice", int, default=50)
    phases = []
    J, B, T, steps = 1.0, 0.0, 1.5, 100

    while True:
        phase_num = len(phases) + 1
        print(f"\n--- Phase {phase_num} ---")
        J = _prompt("Coupling constant J", float, default=J)
        B = _prompt("External magnetic field B", float, default=B)
        T = _prompt("Temperature T", float, default=T)

        if phase_num == 1:
            while True:
                S = _prompt("Initial state S0 (0 for random, +/-1 for aligned)", int, default=0)
                if S in (-1, 0, 1):
                    break
                print("State must be -1, 0, or 1.")
        else:
            while True:
                raw_s = input("Reset state S (0 random, +/-1 aligned, Enter to keep): ").strip()
                if not raw_s:
                    S = None
                    break
                try:
                    S = int(raw_s)
                    if S in (-1, 0, 1):
                        break
                except ValueError:
                    pass
                print("State must be -1, 0, 1, or empty.")

        while True:
            default_steps = "auto" if steps is None else str(steps)
            raw_steps = input(f"Number of steps (or 'auto' until stabilized) [{default_steps}]: ").strip().lower()
            if not raw_steps:
                break
            if raw_steps in ("auto", "0"):
                steps = None
                break
            try:
                val = int(raw_steps)
                if val > 0:
                    steps = val
                    break
            except ValueError:
                pass
            print("Enter a positive integer or 'auto'.")

        label = input("Phase label (optional): ").strip() or None
        phases.append(dict(n=steps, J=J, B=B, T=T, S=S, label=label))

        more = input("Add another phase? [y/N]: ").strip().lower()
        if more not in ("y", "yes"):
            break

    first = phases[0]
    s = simulation(N=N, J=first["J"], B=first["B"], T=first["T"], S0=first["S"])
    multi = len(phases) > 1
    varying = [k for k in ("T", "B", "J") if len({p[k] for p in phases}) > 1]

    for i, phase in enumerate(phases):
        lbl = phase["label"]
        if lbl is None and multi:
            if i == 0:
                parts = [f"{k}={phase[k]}" for k in varying]
            else:
                prev = phases[i - 1]
                parts = [f"{k}={phase[k]}" for k in ("T", "B", "J") if phase[k] != prev[k]]
                if phase["S"] is not None:
                    parts.append(f"S={phase['S']}")
            lbl = ", ".join(parts) if parts else f"Phase {i + 1}"

        before = s.sweeps_count
        if i == 0:
            s.step(phase["n"], samples_per_sweep=10, label=lbl, until_stable=(phase["n"] is None))
        else:
            prev = phases[i - 1]
            s.step(
                phase["n"],
                samples_per_sweep=10,
                T=phase["T"] if phase["T"] != prev["T"] else None,
                B=phase["B"] if phase["B"] != prev["B"] else None,
                J=phase["J"] if phase["J"] != prev["J"] else None,
                S=phase["S"],
                label=lbl,
                until_stable=(phase["n"] is None),
            )
        if phase["n"] is None:
            print(f"Phase {i + 1} stabilized after {s.sweeps_count - before} sweeps.")

    plot_Energy_Magnetization(s)

def presets():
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
    choice = curses.wrapper(select, list(preset_specs.keys()))
    print("Selected:", choice)
    init_kwargs, phases = preset_specs[choice]
    s = simulation(**init_kwargs)
    for phase in phases:
        s.step(**phase, samples_per_sweep=10)
    plot_Energy_Magnetization(s)

experiments = {
    "presets": presets,
    "input settings": input_settings,
    "curie": curie,
    "experiment": experiment,
}

if __name__ == "__main__":
    choice = curses.wrapper(select, list(experiments.keys()))
    print("Selected:", choice)
    experiments[choice]()