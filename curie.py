"""Parallel temperature sweep to locate the Curie critical temperature T_c.

Runs independent Ising simulations across a range of temperatures using
`ProcessPoolExecutor` and plots equilibrium magnetization M(T) and energy E(T)
against Onsager's exact 2D critical temperature T_c = 2|J| / ln(1 + sqrt(2)).
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
import numpy as np
import matplotlib.pyplot as plt

import lattice as lattice_module
from simulation import simulation


def _print_progress(done, total, width=30):
    """Render an in-place terminal progress bar for the temperature sweep."""
    filled = int(width * done / total)
    bar = "█" * filled + "░" * (width - filled)
    print(f"\rCurie sweep: [{bar}] {done}/{total} ({100 * done / total:5.1f}%)", end="", flush=True)
    if done == total:
        print()


def run_temperature(T, steps=15, checkpoints=10, cool_T=0.05, cool_steps=100, N=50, J=1, B=0, S0=1):
    """Run a single Ising simulation at temperature T, recording M and E at each checkpoint."""
    s = simulation(N=N, J=J, B=B, T=float(T), S0=S0, record_grids=False)
    mags = []
    energies = []
    for _ in range(checkpoints):
        s.step(steps, samples_per_sweep=-1)
        mags.append(s.lattice.magnetization)
        energies.append(s.lattice.energy)

    cooled_mag = None
    cooled_energy = None
    if cool_T is not None and cool_steps > 0:
        s.step(cool_steps, T=cool_T, samples_per_sweep=-1)
        cooled_mag = s.lattice.magnetization
        cooled_energy = s.lattice.energy

    return mags, cooled_mag, energies, cooled_energy


def sweep_curie(
    t_min=1.0,
    t_max=4.0,
    t_step=0.1,
    steps=15,
    checkpoints=10,
    cool_T=0.05,
    cool_steps=100,
    N=50,
    J=1,
    B=0,
    S0=1,
):
    """Run a parallel temperature sweep to locate the Curie temperature."""
    if t_step <= 0 or t_min >= t_max:
        raise ValueError("Require t_step > 0 and t_min < t_max")

    temps = np.arange(t_min, t_max, t_step)

    # Warm up Numba JIT cache once in the main process before spawning workers
    if lattice_module.FAST and lattice_module._HAS_NUMBA:
        lattice_module.lattice(4, J=float(J), B=float(B), T=float(temps[0]), S0=S0).sweep()

    worker = partial(
        run_temperature,
        steps=steps,
        checkpoints=checkpoints,
        cool_T=cool_T,
        cool_steps=cool_steps,
        N=N,
        J=J,
        B=B,
        S0=S0,
    )

    total = len(temps)
    results = [None] * total
    _print_progress(0, total)
    with ProcessPoolExecutor() as executor:
        futures = {executor.submit(worker, T): idx for idx, T in enumerate(temps)}
        for done, future in enumerate(as_completed(futures), start=1):
            results[futures[future]] = future.result()
            _print_progress(done, total)

    mag_curves = np.array([mags for mags, _, _, _ in results]).T  # shape: (checkpoints, len(temps))
    energy_curves = np.array([energies for _, _, energies, _ in results]).T
    has_cool = cool_T is not None and cool_steps > 0
    cooled_mag = np.array([cm for _, cm, _, _ in results]) if has_cool else None
    cooled_energy = np.array([ce for _, _, _, ce in results]) if has_cool else None
    return temps, mag_curves, cooled_mag, energy_curves, cooled_energy


def _smooth(y, window):
    """Edge-padded moving average smoothing."""
    if window <= 1 or len(y) < window:
        return y
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    padded = np.pad(y, (pad_left, pad_right), mode="edge")
    kernel = np.ones(window) / window
    return np.convolve(padded, kernel, mode="valid")


def _plot_quantity(ax, temps, curves, cooled, steps, checkpoint_indices, cool_T, tc, smooth_window, ylabel, title):
    """Plot smoothed curves (with raw sample dots) and the theoretical T_c line on `ax`."""
    for idx in checkpoint_indices:
        if 0 <= idx < len(curves):
            y = curves[idx]
            (line,) = ax.plot(temps, _smooth(y, smooth_window), linewidth=2, label=f"Steps={(idx + 1) * steps}")
            if smooth_window > 1:
                ax.plot(temps, y, ".", color=line.get_color(), alpha=0.25, markersize=3)

    if cooled is not None:
        (line,) = ax.plot(temps, _smooth(cooled, smooth_window), linewidth=2, label=f"Cooled T={cool_T}")
        if smooth_window > 1:
            ax.plot(temps, cooled, ".", color=line.get_color(), alpha=0.25, markersize=3)

    ax.axvline(tc, color="k", linestyle="--", label=f"Tc ≈ {tc:.3f}")
    ax.set_xlabel("Temperature T")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()


def plot_curie(
    temps,
    curves,
    cooled=None,
    energy_curves=None,
    cooled_energy=None,
    steps=15,
    checkpoint_indices=None,
    cool_T=0.05,
    J=1,
    smooth_window=11,
    save_path=None,
    show=True,
):
    """Plot Magnetization (and optionally Energy) vs temperature T across simulation checkpoints."""
    if checkpoint_indices is None:
        checkpoint_indices = (len(curves) - 1,)

    tc = 2 * abs(J) / np.log(1 + np.sqrt(2))

    if energy_curves is not None:
        fig, (ax_m, ax_e) = plt.subplots(1, 2, figsize=(12, 5), sharex=True)
        _plot_quantity(ax_m, temps, curves, cooled, steps, checkpoint_indices, cool_T, tc, smooth_window, "Magnetization", "Magnetization vs T")
        _plot_quantity(ax_e, temps, energy_curves, cooled_energy, steps, checkpoint_indices, cool_T, tc, smooth_window, "Energy", "Energy vs T")
        fig.suptitle("Curie Temperature Sweep")
        fig.tight_layout()
        axes = (ax_m, ax_e)
    else:
        fig, ax = plt.subplots()
        _plot_quantity(ax, temps, curves, cooled, steps, checkpoint_indices, cool_T, tc, smooth_window, "Magnetization", "Curie Temperature Sweep")
        axes = ax

    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()

    return fig, axes


def curie(
    t_min=1.0,
    t_max=4.0,
    t_step=0.01,
    steps=15,
    checkpoints=10,
    cool_T=0.05,
    cool_steps=0,
    N=100,
    J=1,
    B=0,
    S0=1,
    smooth_window=11,
    save_path=None,
    show=True,
):
    """Run the parallel Curie temperature experiment and plot the results."""
    temps, mag_curves, cooled_mag, energy_curves, cooled_energy = sweep_curie(
        t_min=t_min,
        t_max=t_max,
        t_step=t_step,
        steps=steps,
        checkpoints=checkpoints,
        cool_T=cool_T,
        cool_steps=cool_steps,
        N=N,
        J=J,
        B=B,
        S0=S0,
    )
    return plot_curie(
        temps,
        mag_curves,
        cooled=cooled_mag,
        energy_curves=energy_curves,
        cooled_energy=cooled_energy,
        steps=steps,
        cool_T=cool_T,
        J=J,
        smooth_window=smooth_window,
        save_path=save_path,
        show=show,
    )


def _parse_args():
    parser = argparse.ArgumentParser(description="Run a parallel Curie temperature sweep for the 2D Ising model.")
    parser.add_argument("--N", type=int, default=100, help="Lattice side length (default: 100)")
    parser.add_argument("--t-min", type=float, default=1.0, help="Minimum temperature (default: 1.0)")
    parser.add_argument("--t-max", type=float, default=4.0, help="Maximum temperature (default: 4.0)")
    parser.add_argument("--t-step", type=float, default=0.01, help="Temperature step (default: 0.01)")
    parser.add_argument("--save", type=str, default=None, help="Optional path to save the figure")
    parser.add_argument("--no-show", action="store_true", help="Do not display the plot window")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    curie(
        t_min=args.t_min,
        t_max=args.t_max,
        t_step=args.t_step,
        N=args.N,
        save_path=args.save,
        show=not args.no_show,
    )

