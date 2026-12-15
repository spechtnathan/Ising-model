"""Matplotlib visualization tools for the 2D Ising model.

Provides:
- `plot_Energy_Magnetization`: dual-axis time evolution of energy and magnetization
- `plot_compare_experiments`: overlay multiple experiments on shared E/N² and M plots
- `plot_grids_slider_steps`: 2D spin lattice heatmap viewer with step slider
- `experiment`: interactive multi-phase simulator with sliders and run pinning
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
            params.append(f"{key}={vals[0]:g}")
        elif not s.phases:
            seq = [vals[0]]
            for v in vals[1:]:
                if v != seq[-1]:
                    seq.append(v)
            params.append(f"{key}={'→'.join(f'{v:g}' for v in seq)}")
    return ", ".join(params)


def _extract_run_meta(s):
    """Extract comparable parameter metadata from a `simulation` instance."""
    history = getattr(s, "param_history", None) or [
        {"J": s.lattice.J, "B": s.lattice.B, "T": s.lattice.T}
    ]

    def _fmt_seq(vals):
        seq = [vals[0]]
        for v in vals[1:]:
            if v != seq[-1]:
                seq.append(v)
        return "→".join(f"{v:g}" for v in seq)

    meta = {
        "N": str(s.lattice.N),
        "J": _fmt_seq([h["J"] for h in history]),
        "B": _fmt_seq([h["B"] for h in history]),
        "T": _fmt_seq([h["T"] for h in history]),
    }
    if hasattr(s, "S0"):
        meta["S0"] = str(s.S0)
    return meta


def _summarize_run_labels(metas):
    """Split run parameter metadata into shared subtitle text and concise per-run labels."""
    if not metas:
        return "", []

    keys = [k for k in ("N", "J", "B", "T", "S0") if all(k in m for m in metas)]
    shared_keys = [k for k in keys if len({m[k] for m in metas}) == 1]
    varying_keys = [k for k in keys if k not in shared_keys]

    shared_text = ", ".join(f"{k}={metas[0][k]}" for k in shared_keys)

    raw_labels = []
    for meta in metas:
        use_keys = varying_keys if varying_keys else keys
        raw_labels.append(", ".join(f"{k}={meta[k]}" for k in use_keys))

    # Disambiguate identical parameter runs (e.g. comparing stochastic trials)
    counts = {}
    for lbl in raw_labels:
        counts[lbl] = counts.get(lbl, 0) + 1
    seen = {}
    labels = []
    for lbl in raw_labels:
        if counts[lbl] > 1:
            seen[lbl] = seen.get(lbl, 0) + 1
            labels.append(f"{lbl} (#{seen[lbl]})")
        else:
            labels.append(lbl)

    return shared_text, labels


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


def plot_compare_experiments(
    simulations,
    labels=None,
    normalize_energy=True,
    title="Parameter Comparison",
    save_path=None,
    show=True,
):
    """Overlay multiple `simulation` runs on shared Energy and Magnetization graphs.

    Args:
        simulations: Dict `{label: simulation}` or sequence of `simulation` objects.
        labels: Optional list of curve labels (ignored if `simulations` is a dict).
        normalize_energy: If True (default), plot energy per spin `E / N^2` so runs
            with different lattice sizes `N` are directly comparable on the same axis.
        title: Main figure title.
        save_path: Optional file path to save the figure.
        show: Whether to call `plt.show()`.

    Returns:
        Tuple `(fig, (ax_e, ax_m))`.
    """
    if isinstance(simulations, dict):
        sims = list(simulations.values())
        run_labels = list(simulations.keys())
        shared_text, _ = _summarize_run_labels([_extract_run_meta(s) for s in sims])
    else:
        sims = list(simulations)
        if not sims:
            raise ValueError("simulations must contain at least one simulation")
        shared_text, auto_labels = _summarize_run_labels([_extract_run_meta(s) for s in sims])
        run_labels = list(labels) if labels is not None else auto_labels

    if not sims:
        raise ValueError("simulations must contain at least one simulation")
    if len(run_labels) != len(sims):
        raise ValueError("labels must have the same length as simulations")

    fig, (ax_e, ax_m) = plt.subplots(1, 2, figsize=(13, 5), sharex=True)

    for s, lbl in zip(sims, run_labels):
        t_axis = np.linspace(0, s.sweeps_count, len(s.energyOverTime))
        energy = np.asarray(s.energyOverTime, dtype=float)
        if normalize_energy:
            energy = energy / (s.lattice.N * s.lattice.N)

        (line,) = ax_e.plot(t_axis, energy, linewidth=1.8, label=lbl)
        ax_m.plot(t_axis, s.magnetizationOverTime, linewidth=1.8, color=line.get_color(), label=lbl)

    ax_e.set_xlabel("Sweep")
    ax_e.set_ylabel("Energy per Spin (E / N²)" if normalize_energy else "Total Energy (E)")
    ax_e.set_title("Energy vs Sweep")
    ax_e.grid(True, alpha=0.3)
    ax_e.legend(loc="best", framealpha=0.9)

    ax_m.set_xlabel("Sweep")
    ax_m.set_ylabel("Magnetization (M)")
    ax_m.set_title("Magnetization vs Sweep")
    ax_m.set_ylim(-1.05, 1.05)
    ax_m.grid(True, alpha=0.3)
    ax_m.legend(loc="best", framealpha=0.9)

    full_title = f"{title} ({shared_text})" if shared_text else title
    fig.suptitle(full_title)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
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
    """Interactive Ising simulator with live spin grid, stacked E/N² & M plots, and run pinning.

    Use `Pin for compare` to keep the current run on the Energy and Magnetization graphs,
    then adjust parameters and click `Reset` + `Run` to overlay and compare multiple experiments.
    """
    fig = plt.figure(figsize=(13, 7.6))
    gs = fig.add_gridspec(2, 2, left=0.06, right=0.96, top=0.90, bottom=0.40, wspace=0.26, hspace=0.38)
    ax_grid = fig.add_subplot(gs[:, 0])
    ax_e = fig.add_subplot(gs[0, 1])
    ax_m = fig.add_subplot(gs[1, 1], sharex=ax_e)

    slider_specs = [
        ("$S_0$ (reset)", -1, 1, 0, 1),
        ("N (reset)", 10, 100, 50, 5),
        ("J", -5.0, 5.0, 1.0, 0.1),
        ("B", -5.0, 5.0, 0.0, 0.1),
        ("T", 0.1, 6.0, 1.5, 0.1),
        ("Steps", 1, 300, 50, 1),
    ]
    sliders = {}
    for i, (label, vmin, vmax, vinit, vstep) in enumerate(slider_specs):
        sax = fig.add_axes([0.16, 0.025 + i * 0.036, 0.72, 0.024])
        sliders[label] = Slider(ax=sax, label=label, valmin=vmin, valmax=vmax, valinit=vinit, valstep=vstep)

    btn_run = Button(fig.add_axes([0.06, 0.285, 0.15, 0.042]), "Run")
    btn_auto = Button(fig.add_axes([0.23, 0.285, 0.20, 0.042]), "Auto (until stable)")
    btn_reset = Button(fig.add_axes([0.45, 0.285, 0.14, 0.042]), "Reset")
    btn_pin = Button(fig.add_axes([0.61, 0.285, 0.18, 0.042]), "Pin for compare")
    btn_clear = Button(fig.add_axes([0.81, 0.285, 0.15, 0.042]), "Clear pinned")

    def params():
        return (
            round(sliders["J"].val, 2),
            round(sliders["B"].val, 2),
            round(sliders["T"].val, 2),
        )

    def make_sim():
        J, B, T = params()
        return simulation(N=int(sliders["N (reset)"].val), J=J, B=B, T=T, S0=int(sliders["$S_0$ (reset)"].val))

    state = {"sim": make_sim(), "frame": 0, "pinned": []}

    im = ax_grid.imshow(state["sim"].grids[0], cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
    fig.colorbar(im, ax=ax_grid, ticks=[-1, 1], label="Spin")
    ax_grid.set_xlabel("Use ← / → arrow keys to browse recorded sweeps")

    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    def _snapshot_run(s):
        N2 = s.lattice.N * s.lattice.N
        return {
            "t": np.linspace(0, s.sweeps_count, len(s.energyOverTime)),
            "e": np.asarray(s.energyOverTime, dtype=float) / N2,
            "m": np.asarray(s.magnetizationOverTime, dtype=float),
            "sweeps": s.sweeps_count,
            "meta": _extract_run_meta(s),
        }

    def redraw():
        s = state["sim"]
        frame = state["frame"]
        N = s.lattice.N

        im.set_data(s.grids[frame])
        im.set_extent((-0.5, N - 0.5, N - 0.5, -0.5))
        ax_grid.set_title(f"Lattice — Sweep {frame} / {s.sweeps_count}")

        ax_e.clear()
        ax_m.clear()

        current = _snapshot_run(s)
        all_runs = state["pinned"] + [current]
        shared_text, run_labels = _summarize_run_labels([r["meta"] for r in all_runs])
        has_pinned = len(state["pinned"]) > 0

        # Draw pinned runs first, then highlight the active run on top
        for idx, (run, lbl) in enumerate(zip(state["pinned"], run_labels[:-1])):
            color = palette[idx % len(palette)]
            ax_e.plot(run["t"], run["e"], linewidth=1.6, alpha=0.8, color=color, label=lbl)
            ax_m.plot(run["t"], run["m"], linewidth=1.6, alpha=0.8, color=color, label=lbl)

        active_color = palette[len(state["pinned"]) % len(palette)] if has_pinned else "tab:blue"
        active_m_color = active_color if has_pinned else "tab:orange"
        active_label = f"Current: {run_labels[-1]}" if has_pinned else "Current"

        ax_e.plot(current["t"], current["e"], linewidth=2.2, color=active_color, label=active_label)
        ax_m.plot(current["t"], current["m"], linewidth=2.2, color=active_m_color, label=active_label)

        max_sweeps = max([r["sweeps"] for r in all_runs] + [1])
        ax_e.set_xlim(0, max_sweeps)
        ax_e.set_ylabel("Energy / Spin (E / N²)")
        ax_e.set_title(
            f"Energy per Spin ({shared_text})" if (has_pinned and shared_text) else "Energy per Spin",
            pad=20 if (not has_pinned and s.phases) else 8,
        )
        ax_e.grid(True, alpha=0.3)

        ax_m.set_xlabel("Sweep")
        ax_m.set_ylabel("Magnetization (M)")
        ax_m.set_title("Magnetization")
        ax_m.set_ylim(-1.05, 1.05)
        ax_m.grid(True, alpha=0.3)

        # Show phase boundaries/badges for single-run view (keeps multi-run view clean)
        if not has_pinned:
            for start, end, label in s.phases:
                if start > 0:
                    ax_e.axvline(start, color="gray", linestyle="--", alpha=0.7)
                    ax_m.axvline(start, color="gray", linestyle="--", alpha=0.7)
                ax_e.text(
                    (start + end) / 2,
                    1.02,
                    label,
                    transform=ax_e.get_xaxis_transform(),
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    clip_on=False,
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="0.95", edgecolor="0.8"),
                )
        else:
            ax_e.legend(loc="best", fontsize=8, framealpha=0.9)
            ax_m.legend(loc="best", fontsize=8, framealpha=0.9)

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

    def pin_current(_=None):
        state["pinned"].append(_snapshot_run(state["sim"]))
        redraw()

    def clear_pinned(_=None):
        state["pinned"].clear()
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
    btn_pin.on_clicked(pin_current)
    btn_clear.on_clicked(clear_pinned)
    fig.canvas.mpl_connect("key_press_event", on_key)
    fig._widgets = (sliders, btn_run, btn_auto, btn_reset, btn_pin, btn_clear)

    run_phase(auto=False)
    if show:
        plt.show()

    return fig, (ax_grid, ax_e, ax_m), sliders

