import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, RadioButtons, Slider

from lattice import FIELD_SHAPES, make_field
from simulation import simulation


def _format_B(B):
    arr = np.asarray(B, dtype=float)
    lo, hi = round(float(arr.min()), 2), round(float(arr.max()), 2)
    if np.isclose(lo, hi):
        return f"{lo:g}"
    return f"[{lo:g}, {hi:g}]"


def _format_constant_params(s):
    params = [f"N={s.lattice.N}"]
    history = getattr(s, "param_history", None) or [
        {"J": s.lattice.J, "B": s.lattice.B, "T": s.lattice.T}
    ]
    for key in ("J", "B", "T"):
        vals = [_format_B(h[key]) if key == "B" else h[key] for h in history]
        if len(set(vals)) == 1:
            params.append(f"{key}={vals[0]}")
        elif not s.phases:
            seq = [vals[0]]
            for v in vals[1:]:
                if v != seq[-1]:
                    seq.append(v)
            params.append(f"{key}={'→'.join(str(v) for v in seq)}")
    return ", ".join(params)


def _draw_energy_magnetization(ax_e, s):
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
    return ax_m


def plot_Energy_Magnetization(s, show=True):
    """
    Plot the energy and magnetization as a function of time
    """
    fig, ax_e = plt.subplots()
    ax_m = _draw_energy_magnetization(ax_e, s)
    fig.tight_layout()

    if show:
        plt.show()

    return fig, (ax_e, ax_m)


def plot_simulation(s, cmap="coolwarm", show=True):
    """
    Plot the final spin lattice, applied magnetic field B(x, y),
    and energy/magnetization curves side by side.
    """
    fig, (ax_grid, ax_B, ax_e) = plt.subplots(
        1, 3, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1, 1, 1.35]}
    )

    im_s = ax_grid.imshow(s.grids[-1], cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
    ax_grid.set_title(f"Lattice — Sweep {s.sweeps_count}")
    fig.colorbar(im_s, ax=ax_grid, ticks=[-1, 1], fraction=0.046, pad=0.04, label="Spin")

    b_show = next((f for f in reversed(s.fields) if not np.isclose(f.min(), f.max())), s.fields[-1])
    lim = max(float(np.max(np.abs(b_show))), 1.0)
    im_b = ax_B.imshow(b_show, cmap=cmap, vmin=-lim, vmax=lim, interpolation="nearest")
    ax_B.set_title("B field (before field off)" if b_show is not s.fields[-1] else "B field")
    fig.colorbar(im_b, ax=ax_B, fraction=0.046, pad=0.04, label="B")

    ax_m = _draw_energy_magnetization(ax_e, s)
    fig.tight_layout()

    if show:
        plt.show()

    return fig, (ax_grid, ax_B, ax_e, ax_m)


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
    magnetic field B(x, y) heatmap, energy/magnetization curves,
    field-shape selector, parameter sliders, and multi-phase controls.
    """
    fig = plt.figure(figsize=(14, 7.4))
    gs = fig.add_gridspec(
        1, 3, left=0.04, right=0.94, top=0.88, bottom=0.44, wspace=0.52, width_ratios=[1, 1, 1.35]
    )
    ax_grid = fig.add_subplot(gs[0])
    ax_B = fig.add_subplot(gs[1])
    ax_em = fig.add_subplot(gs[2])

    ax_radio = fig.add_axes([0.04, 0.04, 0.14, 0.28])
    ax_radio.set_title("B field shape", fontsize=10, pad=6)
    radio_shape = RadioButtons(ax_radio, FIELD_SHAPES, active=0)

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
        sax = fig.add_axes([0.28, 0.03 + i * 0.038, 0.62, 0.025])
        sliders[label] = Slider(ax=sax, label=label, valmin=vmin, valmax=vmax, valinit=vinit, valstep=vstep)

    btn_run = Button(fig.add_axes([0.28, 0.29, 0.19, 0.045]), "Run")
    btn_auto = Button(fig.add_axes([0.495, 0.29, 0.19, 0.045]), "Auto (until stable)")
    btn_reset = Button(fig.add_axes([0.71, 0.29, 0.19, 0.045]), "Reset")

    def params():
        return (
            round(sliders["J"].val, 2),
            round(sliders["B"].val, 2),
            round(sliders["T"].val, 2),
        )

    def build_B(N, shape=None):
        _, B_val, _ = params()
        return make_field(N, shape or state["shape"], B_val)

    def make_sim(shape="uniform"):
        N = int(sliders["N (reset)"].val)
        J, B_val, T = params()
        B_arr = make_field(N, shape, B_val)
        return simulation(N=N, J=J, B=B_arr, T=T, S0=int(sliders["S0 (reset)"].val)), B_arr

    sim0, B0 = make_sim("uniform")
    state = {
        "sim": sim0,
        "frame": 0,
        "shape": "uniform",
        "next_B": B0,
        "prev_B_spec": None,
        "artists": [],
    }

    im = ax_grid.imshow(sim0.grids[0], cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
    fig.colorbar(im, ax=ax_grid, ticks=[-1, 1], fraction=0.046, pad=0.04, label="Spin")

    im_B = ax_B.imshow(B0, cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
    fig.colorbar(im_B, ax=ax_B, fraction=0.046, pad=0.04, label="B")

    (line_e,) = ax_em.plot([], [], color="tab:blue", label="Energy")
    ax_em.set_xlabel("Sweep")
    ax_em.set_ylabel("Energy", color="tab:blue")
    ax_em.tick_params(axis="y", labelcolor="tab:blue")
    ax_em.set_title("Energy & Magnetization", pad=24)

    ax_m = ax_em.twinx()
    (line_m,) = ax_m.plot([], [], color="tab:orange", label="Magnetization")
    ax_m.set_ylabel("Magnetization", color="tab:orange")
    ax_m.tick_params(axis="y", labelcolor="tab:orange")
    ax_m.set_ylim(-1.05, 1.05)
    ax_em.legend([line_e, line_m], ["Energy", "Magnetization"], loc="best")

    def draw_B(B_arr, title):
        N = B_arr.shape[0]
        lim = max(float(np.max(np.abs(B_arr))), 1.0)
        im_B.set_data(B_arr)
        im_B.set_extent((-0.5, N - 0.5, N - 0.5, -0.5))
        im_B.set_clim(-lim, lim)
        ax_B.set_title(title)

    def redraw():
        s = state["sim"]
        frame = state["frame"]
        N = s.lattice.N

        im.set_data(s.grids[frame])
        im.set_extent((-0.5, N - 0.5, N - 0.5, -0.5))
        ax_grid.set_title(f"Lattice — Sweep {frame} / {s.sweeps_count}")

        draw_B(s.fields[frame], f"B field — {_format_B(s.fields[frame])}")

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

    def update_B_preview(_=None):
        state["next_B"] = build_B(state["sim"].lattice.N)
        draw_B(state["next_B"], f"B field — {state['shape']} (preview)")
        fig.canvas.draw_idle()

    def on_shape(label):
        state["shape"] = label
        update_B_preview()

    def run_phase(auto=False):
        s = state["sim"]
        J, B_val, T = params()
        shape = state["shape"]
        B_arr = state["next_B"]
        b_tag = f"{B_val:g}" if shape == "uniform" else f"{shape}({B_val:g})"

        if s.sweeps_count == 0:
            label = f"T={T:g}, B={b_tag}, J={J:g}"
        else:
            changed = []
            if T != s.lattice.T:
                changed.append(f"T={T:g}")
            if (shape, B_val) != state["prev_B_spec"] or not np.array_equal(B_arr, s.lattice.B):
                changed.append(f"B={b_tag}")
            if J != s.lattice.J:
                changed.append(f"J={J:g}")
            label = ", ".join(changed) if changed else None

        n = None if auto else int(sliders["Steps"].val)
        s.step(n, T=T, B=B_arr, J=J, label=label, until_stable=auto)
        if label is None and s.phases:
            start, _, prev_label = s.phases[-1]
            s.phases[-1] = (start, s.sweeps_count, prev_label)

        state["prev_B_spec"] = (shape, B_val)
        state["frame"] = len(s.grids) - 1
        redraw()

    def reset(_=None):
        sim_new, B_new = make_sim(state["shape"])
        state["sim"] = sim_new
        state["next_B"] = B_new
        state["prev_B_spec"] = None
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

    radio_shape.on_clicked(on_shape)
    sliders["B"].on_changed(update_B_preview)
    btn_run.on_clicked(lambda _: run_phase(auto=False))
    btn_auto.on_clicked(lambda _: run_phase(auto=True))
    btn_reset.on_clicked(reset)
    fig.canvas.mpl_connect("key_press_event", on_key)
    fig._widgets = (sliders, radio_shape, btn_run, btn_auto, btn_reset)

    run_phase(auto=False)
    if show:
        plt.show()

    return fig, (ax_grid, ax_B, ax_em, ax_m), sliders