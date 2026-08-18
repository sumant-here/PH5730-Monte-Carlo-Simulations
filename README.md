# Monte Carlo Simulation of Classical and Quantum Ising Models

A computational physics project exploring **classical and quantum spin systems using Monte Carlo methods**. The project implements **Metropolis Monte Carlo** and **Variational Monte Carlo (VMC)** to study phase transitions, magnetic hysteresis, metastability, relaxation dynamics, and quantum critical behavior.

---

## 📌 Overview

This project investigates the behavior of Ising spin systems using numerical simulations based on statistical mechanics and quantum Monte Carlo techniques.

The work is divided into three major studies:

1. **Classical 2D Anisotropic Ising Model** — investigation of thermal phase transitions and critical temperature.
2. **Magnetic Hysteresis and Metastability** — study of magnetization reversal, coercive fields, relaxation, and field sweep-rate effects.
3. **Variational Monte Carlo for Quantum Ising Models** — estimation of ground-state properties and investigation of quantum phase transitions.

The numerical results are compared with theoretical predictions and, where applicable, exact diagonalization results.

---

## 🎯 Objectives

* Implement Monte Carlo algorithms for spin-system simulations.
* Study thermal phase transitions in classical Ising models.
* Investigate the effects of anisotropic interactions.
* Analyze magnetic hysteresis and metastable states.
* Study magnetization reversal and domain dynamics.
* Implement Variational Monte Carlo for quantum spin systems.
* Investigate quantum phase transitions using a transverse magnetic field.
* Compare numerical simulations with analytical and exact results.

---

# 🔬 1. Classical 2D Anisotropic Ising Model

The classical Ising model consists of spins arranged on a two-dimensional lattice, where each spin can take the value:

[
s_i = \pm1
]

The system is described by the Hamiltonian

[
H = -\sum_{\langle i,j\rangle} J_{ij}s_i s_j
]

where the interaction strengths can differ along different lattice directions.

### Simulation

The anisotropic model was simulated using the **Metropolis Monte Carlo algorithm**.

Key simulation parameters:

| Parameter            |        Value |
| -------------------- | -----------: |
| Lattice size         | (32\times32) |
| (J_x)                |          1.0 |
| (J_y)                |          0.1 |
| Temperature range    |    0.5 – 3.0 |
| Equilibration sweeps |         2000 |
| Measurement sweeps   |         8000 |

The simulation calculates thermodynamic quantities such as:

* Energy
* Magnetization
* Specific heat
* Energy fluctuations

### Critical Temperature

The critical temperature was estimated from the behavior of the specific heat and compared with the theoretical prediction.

The simulation gives approximately:

[
T_c \approx 0.95
]

while the theoretical value is approximately:

[
T_c \approx 0.906
]

The small difference can be attributed to finite-size effects and statistical fluctuations in the Monte Carlo simulation.

---

# 🧲 2. Magnetic Hysteresis and Metastability

The second study investigates the response of the 2D Ising model to an external magnetic field.

The Hamiltonian includes an external field term:

[
H = -J\sum_{\langle i,j\rangle}s_i s_j
-h\sum_i s_i
]

where (h) represents the external magnetic field.

### Simulation Setup

A (64\times64) lattice was used to study the evolution of magnetization while sweeping the magnetic field.

Important parameters include:

* Temperature: (T=1.5)
* Periodic boundary conditions
* Metropolis Monte Carlo dynamics
* Field sweep from (+2\rightarrow-2\rightarrow+2)
* Field step: (\Delta h=0.05)
* 2000 equilibration Monte Carlo steps
* 1000 measurement steps

### What Was Studied?

The simulation investigates:

* Magnetic hysteresis
* Metastable states
* Magnetization reversal
* Coercive field
* Temperature dependence
* Field sweep-rate dependence
* Relaxation after field reversal
* Domain nucleation and growth

The resulting magnetization-field curve exhibits a hysteresis loop, demonstrating the delayed response of the system to changes in the external magnetic field.

The coercive field was estimated to be approximately:

[
|h_c| \approx 0.25
]

---

## 🔄 Magnetization Reversal

When the external magnetic field changes direction, the system does not immediately reverse its magnetization.

Instead, it can remain in a **metastable state** before the formation and growth of oppositely aligned spin domains causes rapid magnetization reversal.

This provides a computational demonstration of how microscopic spin dynamics can produce macroscopic hysteresis.

---

# ⚛️ 3. Variational Monte Carlo for Quantum Ising Models

The third part extends the study from classical spin systems to quantum systems using **Variational Monte Carlo (VMC)**.

The goal is to estimate the ground-state properties of a quantum Ising model using a parameterized trial wavefunction.

The variational energy is given by

[
E(\theta)=
\frac{\langle\psi(\theta)|H|\psi(\theta)\rangle}
{\langle\psi(\theta)|\psi(\theta)\rangle}
]

where (\theta) represents the variational parameters.

### VMC Procedure

The implementation follows the standard Monte Carlo workflow:

1. Initialize a spin configuration.
2. Propose a spin update.
3. Calculate the probability ratio.
4. Accept or reject the configuration using the Metropolis criterion.
5. Sample configurations from the variational probability distribution.
6. Calculate the local energy.
7. Estimate the expectation value of the energy.
8. Optimize the variational parameters.

---

## 🎲 Zero-Variance Principle

The project also examines the **zero-variance principle**.

For an exact eigenstate of the Hamiltonian, the local energy is constant across all sampled configurations.

Therefore:

[
\mathrm{Var}(E_L)=0
]

As the trial wavefunction approaches the true ground state, the variance of the local energy should decrease.

This provides a useful diagnostic for evaluating the quality of the variational wavefunction.

---

# 🌌 4. Quantum Phase Transition

The quantum Ising model was studied as a function of the transverse magnetic field (h_x).

The transverse field competes with the spin-spin interaction, driving the system between different quantum phases.

The study investigates the transition between:

**Ferromagnetic phase → Quantum critical region → Paramagnetic phase**

The transition occurs near:

[
\frac{h_x}{J}\approx1
]

The project studies quantities such as:

* Ground-state energy
* Magnetization
* Variational parameters
* Energy variance
* Quantum critical behavior

VMC results are also compared with **exact diagonalization** where applicable.

---

# 📊 Key Results

### Classical Ising Model

* Implemented Metropolis Monte Carlo for a 2D anisotropic Ising system.
* Estimated the critical temperature from thermodynamic observables.
* Obtained (T_c\approx0.95), close to the theoretical value of approximately (0.906).
* Demonstrated the effects of finite system size and Monte Carlo sampling.

### Magnetic Hysteresis

* Observed clear hysteresis in the magnetization-field response.
* Estimated the coercive field.
* Investigated metastability and delayed magnetization reversal.
* Studied temperature and field sweep-rate dependence.
* Observed relaxation and domain formation following field reversal.

### Variational Monte Carlo

* Implemented Metropolis sampling for a quantum spin system.
* Calculated local and variational energies.
* Investigated the zero-variance principle.
* Optimized variational parameters.
* Compared VMC calculations with exact diagonalization.
* Studied the quantum phase transition induced by a transverse magnetic field.

---

# 🛠️ Technologies & Methods

### Programming

* Python

### Scientific Computing

* NumPy
* Matplotlib
* Numba

### Computational Methods

* Monte Carlo Simulation
* Metropolis Algorithm
* Variational Monte Carlo
* Exact Diagonalization
* Statistical Sampling

### Physics Concepts

* Ising Model
* Statistical Mechanics
* Phase Transitions
* Magnetic Hysteresis
* Metastability
* Quantum Phase Transitions
* Spin Systems

---

# 📁 Repository Structure

```text
PH5730/
│
├── README.md
│
├── notebooks/
│   ├── classical_ising_model.ipynb
│   ├── magnetic_hysteresis.ipynb
│   └── variational_monte_carlo.ipynb
│
├── results/
│   ├── hysteresis.png
│   ├── temperature_dependence.png
│   ├── relaxation.png
│   ├── spin_configuration.png
│   └── sweep_rate_dependence.png
│
├── reports/
│   ├── quiz2_report.pdf
│   └── end_sem_report.pdf
│
└── requirements.txt
```

---

# 🚀 Getting Started

## 1. Clone the Repository

```bash
git clone https://github.com/sumant-here/PH5730.git
cd PH5730
```

## 2. Install Dependencies

```bash
pip install -r requirements.txt
```

## 3. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the notebooks inside the `notebooks/` directory and execute the cells to reproduce the simulations.

---

# 📈 Reproducibility

The simulations are stochastic and therefore individual runs may produce slightly different numerical results.

Random seeds can be specified where required to make experiments reproducible.

For more reliable estimates, increase:

* Number of equilibration steps
* Number of measurement steps
* Number of Monte Carlo samples
* Number of independent simulation runs

---

# 💡 Key Learnings

Through this project, I gained practical experience in:

* Translating physical models into computational algorithms.
* Implementing Metropolis Monte Carlo from scratch.
* Handling equilibration and statistical sampling.
* Measuring thermodynamic observables from Monte Carlo configurations.
* Understanding finite-size effects near phase transitions.
* Simulating metastability and magnetic hysteresis.
* Implementing Variational Monte Carlo for quantum systems.
* Comparing numerical simulations with theoretical and exact results.
* Using vectorization and JIT compilation to improve simulation performance.

---

# 🎓 Course Information

**Course:** PH5730 — Computational Physics
**Project:** Monte Carlo Simulation of Classical and Quantum Spin Systems

**Author:** Sumant
**Repository:** [PH5730](https://github.com/sumant-here/PH5730)

---

## ⭐ Project Highlights

> **Classical Monte Carlo → Magnetic Hysteresis → Variational Monte Carlo → Quantum Phase Transition**

This project demonstrates how computational methods can be used to study complex physical phenomena ranging from classical thermal phase transitions to quantum critical behavior.
