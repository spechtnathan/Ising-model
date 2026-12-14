"""Compare the Ising sweep algorithms in lattice.py (speed, convergence, and equilibrium)."""

import argparse
from contextlib import contextmanager
import time
import numpy as np
import matplotlib.pyplot as plt

import lattice


@contextmanager
def _use_algo(fast, numba=False):
    """Temporarily switch the active sweep backend in `lattice`."""
    orig_fast, orig_numba = lattice.FAST, lattice._HAS_NUMBA
    lattice.FAST = fast
    lattice._HAS_NUMBA = numba
    try:
        yield
    finally:
        lattice.FAST, lattice._HAS_NUMBA = orig_fast, orig_numba


def available_algos():
    """Return the list of available sweep backends on this machine."""
    algos = [
        ("Random Metropolis", dict(fast=False, numba=False)),
        ("Checkerboard (NumPy)", dict(fast=True, numba=False)),
    ]
    if lattice._HAS_NUMBA:
        algos.append(("Checkerboard (Numba)", dict(fast=True, numba=True)))
    return algos


def benchmark_speed(sizes=(10, 20, 30, 50, 75, 100), T=2.0):
    """Measure average milliseconds per sweep across lattice sizes for each algorithm."""
    algos = available_algos()
    times_ms = {name: [] for name, _ in algos}

    print(f"{'N':>4} | " + " | ".join(f"{name:>20}" for name, _ in algos) + " | Speedup (vs Random)")
    print("-" * (30 + 23 * len(algos)))

    for N in sizes:
        row = []
        for name, cfg in algos:
            n_sweeps = max(3, int(3000 / (N * N))) if not cfg["fast"] else max(20, int(50000 / (N * N)))
            with _use_algo(**cfg):
                lat = lattice.lattice(N, J=1.0, B=0.0, T=T, S0=0)
                lat.sweep()  # warm-up (important for Numba JIT)
                t0 = time.perf_counter()
                for _ in range(n_sweeps):
                    lat.sweep()
                ms = (time.perf_counter() - t0) * 1000.0 / n_sweeps
            times_ms[name].append(ms)
            row.append(f"{ms:16.3f} ms")

        best_ms = min(times_ms[name][-1] for name, _ in algos)
        speedup = times_ms["Random Metropolis"][-1] / best_ms
        print(f"{N:>4} | " + " | ".join(f"{cell:>20}" for cell in row) + f" | {speedup:7.1f}x")

    return sizes, times_ms


def compare_convergence(N=30, T=2.0, sweeps=100, trials=10):
    """Compare mean energy per spin E/N^2 over sweeps from a random initial state."""
    algos = available_algos()
    curves = {}
    for name, cfg in algos:
        runs = np.empty((trials, sweeps + 1))
        with _use_algo(**cfg):
            for k in range(trials):
                lat = lattice.lattice(N, J=1.0, B=0.0, T=T, S0=0)
                runs[k, 0] = lat.energy / (N * N)
                for step in range(1, sweeps + 1):
                    lat.sweep()
                    runs[k, step] = lat.energy / (N * N)
        curves[name] = runs.mean(axis=0)
    return np.arange(sweeps + 1), curves


def compare_equilibrium(N=20, temps=None, burn_in=60, sample_sweeps=80, trials=4):
    """Compare equilibrium <|M|>(T) across Tc to verify identical thermodynamics."""
    if temps is None:
        temps = np.linspace(1.0, 3.6, 14)
    algos = available_algos()
    mags = {}
    for name, cfg in algos:
        mean_m = []
        with _use_algo(**cfg):
            for T in temps:
                vals = []
                for _ in range(trials):
                    lat = lattice.lattice(N, J=1.0, B=0.0, T=float(T), S0=1)
                    for _ in range(burn_in):
                        lat.sweep()
                    for _ in range(sample_sweeps):
                        lat.sweep()
                        vals.append(abs(lat.magnetization))
                mean_m.append(np.mean(vals))
        mags[name] = np.array(mean_m)
    return temps, mags


def plot_comparison(sizes, times_ms, sweep_axis, conv_curves, temps, eq_mags, save_path=None, show=True):
    """Plot runtime, convergence, and equilibrium equivalence side by side."""
    fig, (ax_speed, ax_conv, ax_eq) = plt.subplots(1, 3, figsize=(15, 4.5))

    # 1. Runtime per sweep
    for name, ms in times_ms.items():
        ax_speed.plot(sizes, ms, marker="o", linewidth=2, label=name)
    ax_speed.set_yscale("log")
    ax_speed.set_xlabel("Lattice size N")
    ax_speed.set_ylabel("Time per sweep (ms)")
    ax_speed.set_title("Speed Comparison (log scale)")
    ax_speed.grid(True, which="both", alpha=0.3)
    ax_speed.legend()

    # 2. Convergence over sweeps
    for name, energy in conv_curves.items():
        ax_conv.plot(sweep_axis, energy, linewidth=2, label=name)
    ax_conv.set_xlabel("Sweep")
    ax_conv.set_ylabel("Mean Energy per Spin (E / N²)")
    ax_conv.set_title("Convergence (N=30, T=2.0, S0=0)")
    ax_conv.grid(True, alpha=0.3)
    ax_conv.legend()

    # 3. Equilibrium phase transition
    tc = 2.0 / np.log(1.0 + np.sqrt(2.0))
    for name, m in eq_mags.items():
        ax_eq.plot(temps, m, marker="o", linewidth=2, markersize=5, label=name)
    ax_eq.axvline(tc, color="k", linestyle="--", label=f"Tc ≈ {tc:.3f}")
    ax_eq.set_xlabel("Temperature T")
    ax_eq.set_ylabel("Equilibrium |M|")
    ax_eq.set_title("Phase Transition Equivalence (N=20)")
    ax_eq.grid(True, alpha=0.3)
    ax_eq.legend()

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    return fig


def main(save_path=None, show=True):
    """Run all algorithm benchmarks and display (or save) the comparison figure."""
    if not lattice._HAS_NUMBA:
        print("Note: numba is not installed — comparing Random Metropolis vs Checkerboard (NumPy).\n")

    sizes, times_ms = benchmark_speed()
    print("\nRunning convergence comparison...")
    sweep_axis, conv_curves = compare_convergence()
    print("Running equilibrium M(T) comparison...")
    temps, eq_mags = compare_equilibrium()

    plot_comparison(sizes, times_ms, sweep_axis, conv_curves, temps, eq_mags, save_path=save_path, show=show)


def _parse_args():
    parser = argparse.ArgumentParser(description="Benchmark and compare Ising Metropolis sweep backends.")
    parser.add_argument("--save", type=str, default=None, help="Optional path to save the comparison figure")
    parser.add_argument("--no-show", action="store_true", help="Do not display the plot window")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(save_path=args.save, show=not args.no_show)

