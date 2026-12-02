from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
import numpy as np
import matplotlib.pyplot as plt

from simulation import simulation


def _print_progress(done, total, width=30):
    filled = int(width * done / total)
    bar = "█" * filled + "░" * (width - filled)
    print(f"\rCurie sweep: [{bar}] {done}/{total} ({100 * done / total:5.1f}%)", end="", flush=True)
    if done == total:
        print()


def run_temperature(T, steps=15, checkpoints=10, cool_T=0.05, cool_steps=100, N=50, J=1, B=0, S0=1):
    """Run a single Ising simulation at temperature T, recording magnetization at each checkpoint."""
    s = simulation(N=N, J=J, B=B, T=float(T), S0=S0)
    mags = []
    for _ in range(checkpoints):
        s.step(steps)
        mags.append(s.lattice.magnetization)

    cooled_mag = None
    if cool_T is not None and cool_steps > 0:
        s.lattice.T = cool_T
        s.step(cool_steps)
        cooled_mag = s.lattice.magnetization

    return mags, cooled_mag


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
    temps = np.arange(t_min, t_max, t_step)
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

    curves = np.array([mags for mags, _ in results]).T  # shape: (checkpoints, len(temps))
    cooled = (
        np.array([cooled_mag for _, cooled_mag in results])
        if cool_T is not None and cool_steps > 0
        else None
    )
    return temps, curves, cooled


def _smooth(y, window):
    """Edge-padded moving average smoothing."""
    if window <= 1 or len(y) < window:
        return y
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    padded = np.pad(y, (pad_left, pad_right), mode="edge")
    kernel = np.ones(window) / window
    return np.convolve(padded, kernel, mode="valid")


def plot_curie(
    temps,
    curves,
    cooled=None,
    steps=15,
    checkpoint_indices=(9,),
    cool_T=0.05,
    J=1,
    smooth_window=11,
    show=True,
):
    """Plot Magnetization vs temperature T across simulation checkpoints."""
    fig, ax = plt.subplots()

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

    tc = 2 * J / np.log(1 + np.sqrt(2))
    ax.axvline(tc, color="k", linestyle="--", label=f"Tc ≈ {tc:.3f}")
    ax.set_xlabel("T")
    ax.set_ylabel("Magnetization")
    ax.set_title("Curie Temperature Sweep")
    ax.legend()

    if show:
        plt.show()

    return fig, ax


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
    show=True,
):
    """Run the parallel Curie temperature experiment and plot the results."""
    temps, curves, cooled = sweep_curie(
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
        curves,
        cooled=cooled,
        steps=steps,
        cool_T=cool_T,
        J=J,
        smooth_window=smooth_window,
        show=show,
    )


if __name__ == "__main__":
    curie()
