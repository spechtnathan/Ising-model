import matplotlib.pyplot as plt


def plot_Energy_Magnetization(Energy, Magnetization):
    fig, ax = plt.subplots()
    ax.plot(Energy)
    ax.plot(Magnetization)
    ax.set_xlabel("Time")
    ax.set_ylabel("Energy / Magnetization")
    plt.show()