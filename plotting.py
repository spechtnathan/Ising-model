"""Matplotlib visualization tools for the 2D Ising model.

Provides:
- `plot_Energy_Magnetization`: dual-axis time evolution of energy and magnetization
- `plot_grids_slider_steps`: 2D spin lattice heatmap viewer with step slider
- `experiment`: interactive multi-phase simulator with live parameter sliders
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider

from simulation import simulation


def _format_constant_params(s):
    """Build a concise summary string of lattice size and constant/varying parameters."""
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
    """Plot total energy and normalized magnetization as a function of Monte Carlo sweeps."""
    fig, ax_e = plt.subplots()

    t_axis = np.linspace(0, s.sweeps_count, len(s.energyOverTime))
    (line_e,) = ax_e.plot(t_axis, s.energyOverTime, color="tab:blue", label="Energy")
    ax_e.set_xlabel(f"Sweeps ({s.sweeps_count} total — {_format_constant_params(s)})")
    ax_e.set_ylabel("Energy", color="tab:blue")
    ax_e.tick_params(axis="y", labelcolor="tab:blue")
    ax_e.set_title("Energy & Magnetization", pad=24 if s.phases else 10)
    ax_e.grid(True, alpha=0.3)

    ax_m = ax_e.twinx()
    (line_m,) = ax_m.plot(t_axis, s.magnetizationOverTime, color="tab:orange", label="Magnetization")
    ax_m.set_ylabel("Magnetization", color="tab:orange")
    ax_m.tick_params(axis="y", labelcolor="tab:orange")
    ax_m.set_ylim(-1.05, 1.05)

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

    ax_m.legend([line_e, line_m], ["Energy", "Magnetization"], loc="best", framealpha=0.9)
    fig.tight_layout()

    if show:
        plt.show()

    return fig, (ax_e, ax_m)


def plot_grids_slider_steps(grids, cmap="coolwarm", show=True):
    """Display a sequence of 2D spin grids with a step slider and left/right arrow controls."""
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
    """Interactive Ising simulator with live spin grid, E/M plots, sliders, and multi-phase runs."""
    fig, (ax_grid, ax_em) = plt.subplots(1, 2, figsize=(12, 7.2))
    fig.subplots_adjust(left=0.07, right=0.92, top=0.88, bottom=0.42, wspace=0.28)

    slider_specs = [
        ("S0 (reset)", -1, 1, 0, 1),
        ("N (reset)", 10, 100, 50, 5),
        ("J", -5.0, 5.0, 1.0, 0.1),
        ("B", -5.0, 5.0, 0.0, 0.1),
        ("T", 0.1, 6.0, 1.5, 0.1),
        ("Steps", 1, 300, 50, 1),
    ]
    sliders = {}
    for i, (label, vmin, vmax, vinit, vstep) in enumerate(slider_specs):
        sax = fig.add_axes([0.18, 0.03 + i * 0.038, 0.68, 0.025])
        sliders[label] = Slider(ax=sax, label=label, valmin=vmin, valmax=vmax, valinit=vinit, valstep=vstep)

    btn_run = Button(fig.add_axes([0.18, 0.29, 0.20, 0.045]), "Run")
    btn_auto = Button(fig.add_axes([0.42, 0.29, 0.20, 0.045]), "Auto (until stable)")
    btn_reset = Button(fig.add_axes([0.66, 0.29, 0.20, 0.045]), "Reset")

    def params():
        return (
            round(sliders["J"].val, 2),
            round(sliders["B"].val, 2),
            round(sliders["T"].val, 2),
        )

    def make_sim():
        J, B, T = params()
        return simulation(N=int(sliders["N (reset)"].val), J=J, B=B, T=T, S0=int(sliders["S0 (reset)"].val))

    state = {"sim": make_sim(), "frame": 0, "artists": []}

    im = ax_grid.imshow(state["sim"].grids[0], cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
    fig.colorbar(im, ax=ax_grid, ticks=[-1, 1], label="Spin")
    ax_grid.set_xlabel("Use ← / → arrow keys to browse recorded sweeps")

    (line_e,) = ax_em.plot([], [], color="tab:blue", label="Energy")
    ax_em.set_xlabel("Sweep")
    ax_em.set_ylabel("Energy", color="tab:blue")
    ax_em.tick_params(axis="y", labelcolor="tab:blue")
    ax_em.set_title("Energy & Magnetization", pad=24)
    ax_em.grid(True, alpha=0.3)

    ax_m = ax_em.twinx()
    (line_m,) = ax_m.plot([], [], color="tab:orange", label="Magnetization")
    ax_m.set_ylabel("Magnetization", color="tab:orange")
    ax_m.tick_params(axis="y", labelcolor="tab:orange")
    ax_m.set_ylim(-1.05, 1.05)
    # Attach legend to the foreground twin axis so curves never draw over it
    ax_m.legend([line_e, line_m], ["Energy", "Magnetization"], loc="best", framealpha=0.9)

    def redraw():
        s = state["sim"]
        frame = state["frame"]
        N = s.lattice.N

        im.set_data(s.grids[frame])
        im.set_extent((-0.5, N - 0.5, N - 0.5, -0.5))
        ax_grid.set_title(f"Lattice — Sweep {frame} / {s.sweeps_count}")

        t_axis = np.linspace(0, s.sweeps_count, len(s.energyOverTime))
        line_e.set_data(t_axis, s.energyOverTime)
        line_m.set_data(t_axis, s.magnetizationOverTime)
        ax_em.set_xlim(0, max(s.sweeps_count, 1))
        ax_em.relim()
        ax_em.autoscale_view(scalex=False)

        for artist in state["artists"]:
            artist.remove()
        state["artists"].clear()
        for start, end, label in s.phases:
            if start > 0:
                state["artists"].append(ax_em.axvline(start, color="gray", linestyle="--", alpha=0.7))
            state["artists"].append(
                ax_em.text(
                    (start + end) / 2,
                    1.02,
                    label,
                    transform=ax_em.get_xaxis_transform(),
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    clip_on=False,
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="0.95", edgecolor="0.8"),
                )
            )

        fig.canvas.draw_idle()

    def run_phase(auto=False):
        s = state["sim"]
        J, B, T = params()
        if s.sweeps_count == 0:
            label = f"T={T:g}, B={B:g}, J={J:g}"
        else:
            changed = [
                f"{k}={v:g}"
                for k, v, prev in (("T", T, s.lattice.T), ("B", B, s.lattice.B), ("J", J, s.lattice.J))
                if v != prev
            ]
            label = ", ".join(changed) if changed else None

        n = None if auto else int(sliders["Steps"].val)
        s.step(n, T=T, B=B, J=J, label=label, until_stable=auto)
        if label is None and s.phases:
            start, _, prev_label = s.phases[-1]
            s.phases[-1] = (start, s.sweeps_count, prev_label)

        state["frame"] = len(s.grids) - 1
        redraw()

    def reset(_=None):
        state["sim"] = make_sim()
        state["frame"] = 0
        redraw()

    def on_key(event):
        max_frame = len(state["sim"].grids) - 1
        if event.key == "right" and state["frame"] < max_frame:
            state["frame"] += 1
            redraw()
        elif event.key == "left" and state["frame"] > 0:
            state["frame"] -= 1
            redraw()

    btn_run.on_clicked(lambda _: run_phase(auto=False))
    btn_auto.on_clicked(lambda _: run_phase(auto=True))
    btn_reset.on_clicked(reset)
    fig.canvas.mpl_connect("key_press_event", on_key)
    fig._widgets = (sliders, btn_run, btn_auto, btn_reset)

    run_phase(auto=False)
    if show:
        plt.show()

    return fig, (ax_grid, ax_em, ax_m), sliders
