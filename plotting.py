import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

from simulation import simulation


def _format_constant_params(s):
    params = [f"N={s.lattice.N}"]
    history = getattr(s, "param_history", None) or [
        {"J": s.lattice.J, "B": s.lattice.B, "T": s.lattice.T}
    ]
    for key in ("J", "B", "T"):
        vals = [h[key] for h in history]
        if len(set(vals)) == 1:
            params.append(f"{key}={vals[0]}")
        elif not s.phases:
            seq = [vals[0]]
            for v in vals[1:]:
                if v != seq[-1]:
                    seq.append(v)
            params.append(f"{key}={'→'.join(str(v) for v in seq)}")
    return ", ".join(params)


def plot_Energy_Magnetization(s, show=True):
    """
    Plot the energy and magnetization as a function of time
    """
    fig, ax_e = plt.subplots()

    t_axis = np.linspace(0, s.sweeps_count, len(s.energyOverTime))
    (line_e,) = ax_e.plot(t_axis, s.energyOverTime, color="tab:blue", label="Energy")
    ax_e.set_xlabel(f"{s.sweeps_count} sweeps with {_format_constant_params(s)}")
    ax_e.set_ylabel("Energy", color="tab:blue")
    ax_e.tick_params(axis="y", labelcolor="tab:blue")
    ax_e.set_title("Energy & Magnetization", pad=24 if s.phases else 10)

    ax_m = ax_e.twinx()
    (line_m,) = ax_m.plot(t_axis, s.magnetizationOverTime, color="tab:orange", label="Magnetization")
    ax_m.set_ylabel("Magnetization", color="tab:orange")
    ax_m.tick_params(axis="y", labelcolor="tab:orange")
    #ax_m.set_ylim(-1.05, 1.05)

    for start, end, label in s.phases:
        if start > 0:
            ax_e.axvline(start, color="gray", linestyle="--", alpha=0.7)
        ax_e.text(
            (start + end) / 2,
            1.02,
            label,
            transform=ax_e.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=9,
            clip_on=False,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="0.95", edgecolor="0.8"),
        )

    ax_m.legend([line_e, line_m], ["Energy", "Magnetization"], loc="best")
    fig.tight_layout()

    if show:
        plt.show()

    return fig, (ax_e, ax_m)


def plot_grids_slider_steps(grids, cmap="coolwarm", show=True):
    """
    Display a sequence of 2D spin grids with an interactive slider_steps (and left/right arrow keys).
    """
    if not grids:
        raise ValueError("grids must contain at least one grid")

    fig, ax = plt.subplots()
    im = ax.imshow(grids[0], cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
    ax.set_title(f"Step 0 / {len(grids) - 1}")
    fig.colorbar(im, ax=ax, ticks=[-1, 1], label="Spin")

    slider_steps = None
    if len(grids) > 1:
        fig.subplots_adjust(bottom=0.2)
        slider_steps_ax = fig.add_axes([0.2, 0.05, 0.6, 0.04])
        slider_steps = Slider(
            ax=slider_steps_ax,
            label="Step",
            valmin=0,
            valmax=len(grids) - 1,
            valinit=0,
            valstep=1,
        )

        def update(val):
            idx = int(val)
            im.set_data(grids[idx])
            ax.set_title(f"Step {idx} / {len(grids) - 1}")
            fig.canvas.draw_idle()

        def on_key(event):
            if event.key == "right" and slider_steps.val < len(grids) - 1:
                slider_steps.set_val(slider_steps.val + 1)
            elif event.key == "left" and slider_steps.val > 0:
                slider_steps.set_val(slider_steps.val - 1)

        slider_steps.on_changed(update)
        fig.canvas.mpl_connect("key_press_event", on_key)
        fig._slider_steps = slider_steps  # prevent garbage collection when show=False

    if show:
        plt.show()

    return fig, ax, slider_steps


def experiment(cmap="coolwarm", show=True):
    """
    Interactive Ising simulation explorer with live spin lattice,
    energy/magnetization curves, and parameter sliders.
    """
    fig, (ax_grid, ax_em) = plt.subplots(1, 2, figsize=(12, 6.5))
    fig.subplots_adjust(left=0.07, right=0.92, top=0.92, bottom=0.36, wspace=0.28)

    slider_specs = [
        ("Step", 1, 300, 1, 1),
        ("N", 10, 100, 30, 5),
        ("J", 0, 10, 1, 0.1),
        ("B", -10, 10, 0, 0.1),
        ("T", 0.1, 10, 0.1, 0.1),
        ("S", -1, 1, 0, 1),
    ]
    sliders = {}
    for i, (label, vmin, vmax, vinit, vstep) in enumerate(slider_specs):
        y = 0.03 + i * 0.042
        sax = fig.add_axes([0.18, y, 0.68, 0.028])
        sliders[label] = Slider(
            ax=sax,
            label=label,
            valmin=vmin,
            valmax=vmax,
            valinit=vinit,
            valstep=vstep,
        )

    slider_steps = sliders["Step"]
    slider_N = sliders["N"]
    slider_J = sliders["J"]
    slider_B = sliders["B"]
    slider_T = sliders["T"]
    slider_S = sliders["S"]

    def run_sim():
        N = int(slider_N.val)
        steps = int(slider_steps.val)
        S0 = int(slider_S.val)
        s = simulation(N=N, J=slider_J.val, B=slider_B.val, T=slider_T.val, S0=S0)
        grids = s.step(steps)
        return s, grids, N, steps

    s, grids, N, steps = run_sim()

    # Left subplot: spin lattice
    im = ax_grid.imshow(grids[-1], cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
    ax_grid.set_title(f"Lattice — Step {steps}")
    fig.colorbar(im, ax=ax_grid, ticks=[-1, 1], label="Spin")

    # Right subplot: energy & magnetization over time (twin y-axes for independent scales)
    t_axis = np.linspace(0, steps, len(s.energyOverTime))
    (line_e,) = ax_em.plot(t_axis, s.energyOverTime, color="tab:blue", label="Energy")
    ax_em.set_xlabel("Sweep")
    ax_em.set_ylabel("Energy", color="tab:blue")
    ax_em.tick_params(axis="y", labelcolor="tab:blue")
    ax_em.set_title("Energy & Magnetization")

    ax_m = ax_em.twinx()
    (line_m,) = ax_m.plot(t_axis, s.magnetizationOverTime, color="tab:orange", label="Magnetization")
    ax_m.set_ylabel("Magnetization", color="tab:orange")
    ax_m.tick_params(axis="y", labelcolor="tab:orange")
    ax_m.set_ylim(-N * N * 1.05, N * N * 1.05)

    ax_em.legend([line_e, line_m], ["Energy", "Magnetization"], loc="best")

    def update(val):
        s_new, grids_new, N_new, steps_new = run_sim()

        im.set_data(grids_new[-1])
        im.set_extent((-0.5, N_new - 0.5, N_new - 0.5, -0.5))
        ax_grid.set_title(f"Lattice — Step {steps_new}")

        t_new = np.linspace(0, steps_new, len(s_new.energyOverTime))
        line_e.set_data(t_new, s_new.energyOverTime)
        ax_em.relim()
        ax_em.autoscale_view()

        line_m.set_data(t_new, s_new.magnetizationOverTime)
        ax_m.set_ylim(- 1.05, 1.05)
        ax_m.set_xlim(0, steps_new)

        fig.canvas.draw_idle()

    def on_key(event):
        if event.key == "right" and slider_steps.val < slider_steps.valmax:
            slider_steps.set_val(slider_steps.val + 1)
        elif event.key == "left" and slider_steps.val > slider_steps.valmin:
            slider_steps.set_val(slider_steps.val - 1)

    for sl in sliders.values():
        sl.on_changed(update)
    fig.canvas.mpl_connect("key_press_event", on_key)
    fig._sliders = sliders  # prevent garbage collection when show=False

    if show:
        plt.show()

    return fig, (ax_grid, ax_em, ax_m), sliders