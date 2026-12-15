# Ising Model

## A brief introduction to the problem.

The Ising model simulates ferromagnetic properties in a material. It is a simple approach used to study certain macroscopic properties of the material, notably its phase transition.

The model consists of a lattice (a grid) of size $N\times N$ in which each element represents a magnetic dipole (a spin) that can be in one of two states: $+1$ or $-1$. The dynamics of the system tend to minimize the energy:

$$E = -J \sum_{\langle i,j \rangle} s_i s_j - B \sum_i s_i$$

where $J$ is the interaction strength between spins, $s_i$ is the spin at site $i$, $\sum_{\langle i,j \rangle}$ denotes the sum over nearest neighbors, and $B$ is the interaction strength with an external magnetic field. Conversely, temperature tends to increase chaos.

**Project Goals**

The goal of this project is to simulate a spin lattice whose evolution is governed by the Ising model. This implementation will be carried out using the Metropolis algorithm.

This simulation will then be used to study the evolution of certain macroscopic properties (magnetization, total energy, etc.) as functions of external parameters. The signatures of a phase transition should be observed.

## A description of the algorithm used to solve the problem and the structure of the code.
We first started implementing the Metropolis algorithm by attempting a random spin flip and accepting it or rejecting it with condition based on the energy change.

$$\Delta E = 2 s_i (J \sum_{j \in N(i)} s_j + B)$$

If $\Delta E > 0$, we accept the flip with probability $e^{-\Delta E/T}$. If $\Delta E < 0$, we accept the flip with probability $1$ (always accepted).

We then wrote an optimization based on the structure of the 2D lattice. In fact, a spin flip only affects direct neighbors, so we can safely update all spins of each color on a checkboard patterns at the same time. This method doesn't affect the equilibrium properties of the system but it accelerates the convergence of the system toward equilibrium because on a random spin change each spin has $e^{-1} \approx 37\%$ chance to not be selected. So on average we have $1 - 0.37 = 63\%$ of the lattice being updated at each step. On the checkerboard method, we update all spins of each color at the same time.

<img src="./graphs/algo_comparison.png" alt="Different algorithms"/>

As we can see, the checkerboard algorithm is much faster than the random spin change algorithm. It converges faster but the result is the same.

Numba is a just-in-time compiler that can significantly speed up Python code. This is useful for running hundreds of simulation to find the critical temperature.

For the project structure, we use different python files for different parts of the project. We use `lattice.py` for the lattice implementation, `simulation.py` for the simulation part, `plotting.py` to generate all the plots and `curie.py` to find the critical temperature.


## A discussion of one or more results and their plausibility, supported by graphs.
Curie temperature we verified that the phase transition occurs at $T_c = 2.269 J/k_B$.

$$T_c=\frac{2J}{\ln\left(\sqrt{2}+1\right)}\approx 2.269\,\frac{J}{k_B},$$

<img src="./graphs/curie.png" alt="Curie temperature"/>

Finite-size effect: Because the waiting time scales exponentially with lattice size ($\tau \sim e^{\Delta F/T} \sim e^{\text{const}\cdot N}$), reversals happen every few thousand sweeps at N=15, whereas for a large lattice (N->infinity) the system stays locked in one state (spontaneous symmetry breaking).
<img src="./graphs/finite_size.png" alt="Finite size effects"/>

At $T=1.1J/k_b$, the system is in a ferromagnetic state with large spin domains.
<img src="./graphs/domains.png" alt="Spin domains"/>

Demonstrates magnetic reversal with lag (coercivity): switching $B$ temporarily spikes the energy before the lattice flips completely from $M\approx +1$ to $-1$ and back.
<img src="./graphs/hysteresis.png" alt="Hysteresis loop"/>

Shows how an external field breaks $Z_2$ symmetry, lowers $E/N^2$, and induces strong net magnetization even in the paramagnetic phase above $T_c$.
symmetry, lowers $E/N^2$, and induces strong net magnetization even in the paramagnetic phase above $T_c$.

<img src="./graphs/external_field_B.png" alt="External field effect"/>

## The individual contribution of each team member (no more than one line per person).
Nathan Specht: Main structure of the project, most of the simulations and plotting.

## A description of how you used artificial intelligence tools: for which tasks, which parts of the code, etc.
Antigravity IDE with Gemini Pro Plan :
- Bugs and edge case finding.
- Matplotlib plot generation.
- Optimization suggestions.
- In-line suggestions.

## A list of references used for the scientific part. TODO: Add examples