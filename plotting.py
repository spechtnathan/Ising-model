import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

from simulation import simulation


def plot_Energy_Magnetization(Energy, Magnetization):
    """
    Plot the energy and magnetization as a function of time
    """
    fig, ax = plt.subplots()
    ax.plot(Energy)
    ax.plot(Magnetization)
    ax.set_xlabel("Time")
    ax.set_ylabel("Energy / Magnetization")
    plt.show()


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
    Display a sequence of 2D spin grids with an interactive slider_steps (and left/right arrow keys).
    """

    fig, ax = plt.subplots()

    slider_steps = None
    slider_N = None
    slider_J = None
    slider_B = None
    slider_T = None
    slider_S = None

    fig.subplots_adjust(bottom=0.2)
    slider_steps_ax = fig.add_axes([0.2, 0.05, 0.6, 0.04])
    slider_steps = Slider(
        ax=slider_steps_ax,
        label="Step",
        valmin=1,
        valmax=10,
        valinit=1,
        valstep=1,
    )
    slider_N_ax = fig.add_axes([0.2, 0.1, 0.6, 0.04])
    slider_N = Slider(
        ax=slider_N_ax,
        label="N",
        valmin=10,
        valmax=100,
        valinit=30,
        valstep=5,
    )
    slider_J_ax = fig.add_axes([0.2, 0.1, 0.6, 0.04])
    slider_J = Slider(
        ax=slider_J_ax,
        label="J",
        valmin=0,
        valmax=10,
        valinit=0,
        valstep=0.1,
    )
    slider_B_ax = fig.add_axes([0.2, 0.15, 0.6, 0.04])
    slider_B = Slider(
        ax=slider_B_ax,
        label="B",
        valmin=-10,
        valmax=10,
        valinit=0,
        valstep=0.1,
    )
    slider_T_ax = fig.add_axes([0.2, 0.2, 0.6, 0.04])
    slider_T = Slider(
        ax=slider_T_ax,
        label="T",
        valmin=0.1,
        valmax=10,
        valinit=0.1,
        valstep=0.1,
    )
    slider_S_ax = fig.add_axes([0.2, 0.25, 0.6, 0.04])
    slider_S = Slider(
        ax=slider_S_ax,
        label="S",
        valmin=-1,
        valmax=1,
        valinit=0,
        valstep=1,
    )

    s = simulation(N=slider_N.val, J=slider_J.val, B=slider_B.val, T=slider_T.val, S0=slider_S.val)
    grids = s.step(slider_steps.val)
    im = ax.imshow(grids[0], cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
    ax.set_title(f"Step 0 / {len(grids) - 1}")
    fig.colorbar(im, ax=ax, ticks=[-1, 1], label="Spin")

    def update(val):
        s = simulation(N=slider_N.val, J=slider_J.val, B=slider_B.val, T=slider_T.val, S0=slider_S.val)
        grids = s.step(slider_steps.val)
        idx = int(slider_steps.val)
        im.set_data(grids[idx])
        ax.set_title(f"Step {idx} / {len(grids) - 1}")
        fig.canvas.draw_idle()

    def on_key(event):
        if event.key == "right" and slider_steps.val < len(grids) - 1:
            slider_steps.set_val(slider_steps.val + 1)
        elif event.key == "left" and slider_steps.val > 0:
            slider_steps.set_val(slider_steps.val - 1)

    slider_steps.on_changed(update)
    slider_N.on_changed(update)
    slider_J.on_changed(update)
    slider_B.on_changed(update)
    slider_T.on_changed(update)
    slider_S.on_changed(update)
    fig.canvas.mpl_connect("key_press_event", on_key)
    fig._slider_steps = slider_steps  # prevent garbage collection when show=False

    if show:
        plt.show()

    return fig, ax, slider_steps