import matplotlib.pyplot as plt
from matplotlib.widgets import Slider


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


def plot_grids_slider(grids, cmap="coolwarm", show=True):
    """
    Display a sequence of 2D spin grids with an interactive slider (and left/right arrow keys).
    """
    if not grids:
        raise ValueError("grids must contain at least one grid")

    fig, ax = plt.subplots()
    im = ax.imshow(grids[0], cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
    ax.set_title(f"Step 0 / {len(grids) - 1}")
    fig.colorbar(im, ax=ax, ticks=[-1, 1], label="Spin")

    slider = None
    if len(grids) > 1:
        fig.subplots_adjust(bottom=0.2)
        slider_ax = fig.add_axes([0.2, 0.05, 0.6, 0.04])
        slider = Slider(
            ax=slider_ax,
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
            if event.key == "right" and slider.val < len(grids) - 1:
                slider.set_val(slider.val + 1)
            elif event.key == "left" and slider.val > 0:
                slider.set_val(slider.val - 1)

        slider.on_changed(update)
        fig.canvas.mpl_connect("key_press_event", on_key)
        fig._slider = slider  # prevent garbage collection when show=False

    if show:
        plt.show()

    return fig, ax, slider