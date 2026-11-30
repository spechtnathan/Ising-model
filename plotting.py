import matplotlib.pyplot as plt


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