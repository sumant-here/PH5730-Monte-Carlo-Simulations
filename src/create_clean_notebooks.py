"""
Script to create the 4 clean, documented, and publication-ready Jupyter Notebooks.
"""

import json
import os


def make_cell(cell_type, source):
    if isinstance(source, list):
        src = [s + "\n" if not s.endswith("\n") else s for s in source]
    else:
        src = [s + "\n" for s in source.split("\n")]
    # remove trailing empty newline if needed
    if src and src[-1] == "\n":
        src[-1] = ""
    return {
        "cell_type": cell_type,
        "metadata": {},
        "source": src,
        **({"outputs": [], "execution_count": None} if cell_type == "code" else {})
    }


def save_notebook(filepath, cells):
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.12"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Saved {filepath}")


# Notebook 1: Continuous Metropolis & VMC
nb1_cells = [
    make_cell("markdown", [
        "# Continuous Metropolis Sampling & Variational Monte Carlo (VMC)",
        "**Author:** Sumanta Pradhan (EP23B030)  ",
        "**Course:** PH5730 - Computational Physics  ",
        "",
        "---",
        "",
        "## Overview",
        "This notebook explores:",
        "1. **Continuous 1D Metropolis Sampling** for Gaussian trial distributions $p(x) \\propto e^{-2\\alpha x^2}$.",
        "2. **Step-size $\\delta$ calibration** to achieve the optimal $\\sim 50\\%$ acceptance rate.",
        "3. **Autocorrelation function** $C(k)$ and correlation time analysis.",
        "4. **Variational Monte Carlo (VMC)** for the 1D quantum harmonic oscillator with quartic perturbation (anharmonic oscillator):",
        "   $$H = -\\frac{1}{2} \\frac{d^2}{dx^2} + \\frac{1}{2} x^2 + \\lambda x^4$$",
        "5. **Zero-Variance Principle**: Demonstrating that $\\mathrm{Var}(E_L) \\to 0$ when the trial wavefunction approaches an exact eigenstate."
    ]),
    make_cell("code", [
        "import numpy as np",
        "import matplotlib.pyplot as plt",
        "import sys, os",
        "sys.path.append('..')",
        "from src.continuous_vmc import (",
        "    metropolis_sampler_1d,",
        "    scan_acceptance_vs_step_size,",
        "    compute_autocorrelation,",
        "    local_energy_anharmonic,",
        "    run_vmc_oscillator,",
        "    optimize_variational_alpha,",
        "    verify_central_limit_theorem",
        ")",
        "",
        "plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')",
        "plt.rcParams['figure.dpi'] = 110"
    ]),
    make_cell("markdown", [
        "### Part 1: Step Size Calibration & Acceptance Ratio",
        "We probe step sizes $\\delta \\in [0.1, 5.0]$ to identify the step size yielding $\\approx 50\\%$ acceptance."
    ]),
    make_cell("code", [
        "deltas, acceptance_rates, best_delta = scan_acceptance_vs_step_size(alpha=0.5, n_steps=100000, seed=42)",
        "print(f'Optimal step size delta for ~50% acceptance: {best_delta:.2f}')",
        "",
        "plt.figure(figsize=(7, 4.5))",
        "plt.plot(deltas, acceptance_rates, 'o-', color='#2563eb', label=r'Acceptance $\eta(\\delta)$')",
        "plt.axhline(0.5, color='#dc2626', linestyle='--', label='50% Target')",
        "plt.axvline(best_delta, color='#16a34a', linestyle=':', label=f'Optimal $\\delta \\approx {best_delta:.2f}$')",
        "plt.xlabel(r'Proposal Step Size $\\delta$')",
        "plt.ylabel('Acceptance Rate')",
        "plt.title('Acceptance Rate vs Step Size (n_steps = 100k)')",
        "plt.legend()",
        "plt.grid(True)",
        "plt.show()"
    ]),
    make_cell("markdown", [
        "### Part 2: Sampling Distribution & Autocorrelation",
        "We generate samples with the calibrated step size and evaluate the sample distribution against analytical Gaussian density and compute autocorrelation."
    ]),
    make_cell("code", [
        "samples, acc = metropolis_sampler_1d(alpha=0.5, n_steps=100000, delta=best_delta, seed=42)",
        "acf = compute_autocorrelation(samples, max_lag=200)",
        "",
        "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))",
        "",
        "x_grid = np.linspace(-3, 3, 200)",
        "p_analytical = np.sqrt(2 * 0.5 / np.pi) * np.exp(-2 * 0.5 * x_grid**2)",
        "ax1.hist(samples, bins=80, density=True, color='#60a5fa', edgecolor='white', alpha=0.7, label='MCMC Samples')",
        "ax1.plot(x_grid, p_analytical, 'r-', lw=2, label='Analytical $p(x)$')",
        "ax1.set_title('Sampled Distribution $p(x) \\propto e^{-2\\alpha x^2}$') ",
        "ax1.set_xlabel('x')",
        "ax1.set_ylabel('Probability Density')",
        "ax1.legend()",
        "",
        "ax2.plot(acf, color='#8b5cf6', lw=1.8)",
        "ax2.set_title('Autocorrelation Function $C(k)$')",
        "ax2.set_xlabel('Lag $k$')",
        "ax2.set_ylabel('Autocorrelation')",
        "ax2.grid(True)",
        "",
        "plt.tight_layout()",
        "plt.show()"
    ]),
    make_cell("markdown", [
        "### Part 3: VMC for Anharmonic Oscillator & Central Limit Theorem Check",
        "We simulate with $\\lambda = 0.1$ and verify the Central Limit Theorem standard error scaling $\\mathrm{SE} \\propto 1/\\sqrt{N}$."
    ]),
    make_cell("code", [
        "vmc_res = run_vmc_oscillator(alpha=0.5, lam=0.1, n_steps=60000, seed=42)",
        "print(f\"Mean Energy <E>: {vmc_res['energy_mean']:.6f} +/- {vmc_res['energy_std_err']:.6f}\")",
        "print(f\"Local Energy Variance: {vmc_res['energy_var']:.6f}\")",
        "",
        "sample_sizes, inv_sqrt_n, errors = verify_central_limit_theorem(vmc_res['local_energies'])",
        "",
        "plt.figure(figsize=(7, 4.5))",
        "plt.plot(inv_sqrt_n, errors, 'o', color='#8b5cf6', alpha=0.6, label='Monte Carlo Std Error')",
        "p = np.polyfit(inv_sqrt_n, errors, 1)",
        "plt.plot(inv_sqrt_n, np.polyval(p, inv_sqrt_n), '-', color='#ea580c', lw=2, label=f'CLT Fit (Slope = {p[0]:.3f})')",
        "plt.xlabel(r'$1 / \\sqrt{N}$') ",
        "plt.ylabel('Standard Error')",
        "plt.title('Central Limit Theorem Verification: $\\\\mathrm{SE} \\\\propto 1/\\\\sqrt{N}$') ",
        "plt.legend()",
        "plt.grid(True)",
        "plt.show()"
    ]),
    make_cell("markdown", [
        "### Part 4: Zero-Variance Principle & Variational Parameter Optimization",
        "We sweep $\\alpha \\in [0.2, 0.8]$ to locate the variational ground state energy minimum $E_{\\min}$."
    ]),
    make_cell("code", [
        "alphas = np.linspace(0.2, 0.8, 25)",
        "opt = optimize_variational_alpha(alphas, lam=0.1, n_eq=3000, n_samples=25000, seed=42)",
        "print(f\"Optimal alpha: {opt['optimal_alpha']:.4f}\")",
        "print(f\"Minimum Energy <E>: {opt['minimum_energy']:.6f}\")",
        "print(f\"Variance at optimal alpha: {opt['variance_at_optimal']:.6f}\")",
        "",
        "fig, ax1 = plt.subplots(figsize=(8, 5))",
        "ax2 = ax1.twinx()",
        "p1 = ax1.plot(opt['alphas'], opt['energies'], 'o-', color='#4f46e5', lw=2, label=r'Mean Energy $\\langle E \\rangle$')",
        "p2 = ax2.plot(opt['alphas'], opt['variances'], 's--', color='#db2777', lw=2, label=r'Variance $\\mathrm{Var}(E_L)$')",
        "ax1.set_xlabel(r'Variational Parameter $\\alpha$')",
        "ax1.set_ylabel(r'Energy $\\langle E \\rangle$', color='#4f46e5')",
        "ax2.set_ylabel(r'Variance $\\mathrm{Var}(E_L)$', color='#db2777')",
        "plt.title(r'Variational Optimization & Zero-Variance Principle ($\\lambda=0.1$)', fontweight='bold')",
        "lines = p1 + p2",
        "labels = [l.get_label() for l in lines]",
        "ax1.legend(lines, labels, loc='upper center')",
        "plt.tight_layout()",
        "plt.show()"
    ])
]
save_notebook("notebooks/01_continuous_metropolis_vmc.ipynb", nb1_cells)


# Notebook 2: Classical Anisotropic Ising Model
nb2_cells = [
    make_cell("markdown", [
        "# 2D Classical Anisotropic Ising Model Simulation",
        "**Author:** Sumanta Pradhan (EP23B030)  ",
        "**Course:** PH5730 - Computational Physics  ",
        "",
        "---",
        "",
        "## Physics Overview",
        "The two-dimensional anisotropic Ising Hamiltonian is given by:",
        "$$H = -J_x \\sum_{\\langle i, j \\rangle_x} s_{i,j} s_{i+1,j} - J_y \\sum_{\\langle i, j \\rangle_y} s_{i,j} s_{i,j+1}$$",
        "where $J_x = 1.0$ represents spatial coupling and $J_y = 0.1$ represents imaginary-time coupling.",
        "",
        "### Exact Critical Temperature (Onsager Solution)",
        "The analytical critical condition for the anisotropic rectangular lattice is:",
        "$$\\sinh\\left(\\frac{2 J_x}{T_c}\\right) \\sinh\\left(\\frac{2 J_y}{T_c}\\right) = 1$$",
        "For $J_x = 1.0, J_y = 0.1$, solving this yields $T_c^{\\text{exact}} \\approx 0.906$."
    ]),
    make_cell("code", [
        "import numpy as np",
        "import matplotlib.pyplot as plt",
        "import sys, os",
        "sys.path.append('..')",
        "from src.classical_ising import (",
        "    simulate_anisotropic_ising,",
        "    solve_onsager_tc",
        ")",
        "",
        "plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')",
        "plt.rcParams['figure.dpi'] = 110"
    ]),
    make_cell("markdown", [
        "### Temperature Scan & Specific Heat Peak",
        "We simulate a $32 \\times 32$ lattice across 51 temperature points $T \\in [0.5, 3.0]$ using vectorized checkerboard Metropolis updates."
    ]),
    make_cell("code", [
        "temps = np.linspace(0.5, 3.0, 51)",
        "res = simulate_anisotropic_ising(l=32, jx=1.0, jy=0.1, temps=temps, eq_sweeps=1500, meas_sweeps=6000, seed=42)",
        "",
        "print(f\"Theoretical Onsager Tc: {res['tc_exact']:.4f}\")",
        "print(f\"Simulated Specific Heat Peak Tc: {res['tc_simulated']:.4f}\")",
        "",
        "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))",
        "",
        "ax1.plot(res['temperatures'], res['specific_heat'], 'o-', color='#0284c7', lw=2, label='Simulated $C_v$ ($32 \\times 32$)')",
        "ax1.axvline(res['tc_exact'], color='#ef4444', linestyle='--', lw=2, label=f'Onsager $T_c = {res[\"tc_exact\"]:.3f}$') ",
        "ax1.axvline(res['tc_simulated'], color='#10b981', linestyle=':', lw=2, label=f'Peak $T_c \\approx {res[\"tc_simulated\"]:.3f}$') ",
        "ax1.set_xlabel('Temperature $T$')",
        "ax1.set_ylabel('Specific Heat $C_v$')",
        "ax1.set_title('Specific Heat $C_v$ vs Temperature')",
        "ax1.legend()",
        "ax1.grid(True)",
        "",
        "ax2.plot(res['temperatures'], res['energy_per_spin'], 's-', color='#d97706', lw=2, label='Energy $\\langle E \\rangle / N$')",
        "ax2.set_xlabel('Temperature $T$')",
        "ax2.set_ylabel('Energy per spin $\\langle E \\rangle / N$')",
        "ax2.set_title('Internal Energy vs Temperature')",
        "ax2.legend()",
        "ax2.grid(True)",
        "",
        "plt.tight_layout()",
        "plt.show()"
    ]),
    make_cell("markdown", [
        "### Finite-Size Effects Discussion",
        "On a finite $32 \\times 32$ lattice, the specific heat peak is slightly broadened and shifted upward ($T_c \\approx 0.950$) from the exact infinite-lattice thermodynamic limit ($T_c = 0.906$). As $L \\to \\infty$, the peak sharpens and converges toward the exact Onsager value."
    ])
]
save_notebook("notebooks/02_classical_anisotropic_ising.ipynb", nb2_cells)


# Notebook 3: Magnetic Hysteresis & Metastability
nb3_cells = [
    make_cell("markdown", [
        "# Magnetic Hysteresis, Metastability & Domain Dynamics in 2D Ising Model",
        "**Author:** Sumanta Pradhan (EP23B030)  ",
        "**Course:** PH5730 - Computational Physics  ",
        "",
        "---",
        "",
        "## Overview",
        "This study investigates non-equilibrium dynamics under time-varying magnetic fields $h(t)$:",
        "1. **Hysteresis Loop Simulation** on a $64 \\times 64$ lattice ($h: +2.0 \\to -2.0 \\to +2.0$).",
        "2. **Coercive Field Estimation** $|h_c| \\approx 0.25$.",
        "3. **Temperature Dependence** ($T = 1.0, 1.5, 2.0, 2.5$).",
        "4. **Sweep Rate Effects** ($100$ vs $1000$ MCS/step).",
        "5. **Domain Nucleation and Relaxation** after sudden field reversal to $h = -0.8$."
    ]),
    make_cell("code", [
        "import numpy as np",
        "import matplotlib.pyplot as plt",
        "import sys, os",
        "sys.path.append('..')",
        "from src.hysteresis import (",
        "    run_hysteresis_loop,",
        "    run_temperature_dependence,",
        "    run_sweep_rate_dependence,",
        "    simulate_nucleation_relaxation",
        ")",
        "",
        "plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')",
        "plt.rcParams['figure.dpi'] = 110"
    ]),
    make_cell("markdown", [
        "### Part 1: Hysteresis Loop at $T = 1.5$"
    ]),
    make_cell("code", [
        "loop = run_hysteresis_loop(l=64, t=1.5, h_max=2.0, h_step=0.05, equil_steps=2000, meas_steps=1000, seed=42)",
        "print(f\"Estimated Coercive Field |hc|: {loop['coercive_field_mean']:.3f}\")",
        "",
        "plt.figure(figsize=(7, 5))",
        "plt.plot(loop['h_down'], loop['m_down'], 'o-', color='#2563eb', lw=1.5, markersize=3, label='Field Decreasing ($+2 \\to -2$)')",
        "plt.plot(loop['h_up'], loop['m_up'], 's-', color='#dc2626', lw=1.5, markersize=3, label='Field Increasing ($-2 \\to +2$)')",
        "plt.axhline(0, color='black', lw=0.8, linestyle='--')",
        "plt.axvline(0, color='black', lw=0.8, linestyle='--')",
        "plt.xlabel('External Field $h$')",
        "plt.ylabel('Magnetization $m$')",
        "plt.title(f\"Magnetic Hysteresis Loop ($L=64, T=1.5, |h_c| \\\\approx {loop['coercive_field_mean']:.2f}$)\")",
        "plt.legend()",
        "plt.grid(True)",
        "plt.show()"
    ]),
    make_cell("markdown", [
        "### Part 2: Temperature Dependence ($T=1.0, 1.5, 2.0, 2.5$)"
    ]),
    make_cell("code", [
        "temp_res = run_temperature_dependence(l=64, temperatures=[1.0, 1.5, 2.0, 2.5], seed=7)",
        "",
        "plt.figure(figsize=(8, 5.5))",
        "colors = {'1.0': '#1e40af', '1.5': '#0284c7', '2.0': '#eab308', '2.5': '#ef4444'}",
        "for t_val, data in temp_res.items():",
        "    c = colors.get(str(t_val), '#000')",
        "    plt.plot(data['h_down'], data['m_down'], color=c, lw=2, label=f'T = {t_val} (hc ~ {data[\"coercive_field_mean\"]:.2f})')",
        "    plt.plot(data['h_up'], data['m_up'], '--', color=c, lw=1.5)",
        "",
        "plt.xlabel('External Field $h$')",
        "plt.ylabel('Magnetization $m$')",
        "plt.title('Hysteresis Loop vs Temperature ($L=64$)')",
        "plt.legend()",
        "plt.grid(True)",
        "plt.show()"
    ]),
    make_cell("markdown", [
        "### Part 3: Field Sweep Rate Dependence (Dynamic Broadening)"
    ]),
    make_cell("code", [
        "rate_res = run_sweep_rate_dependence(l=64, t=1.5, rates=[100, 1000], seed=11)",
        "",
        "plt.figure(figsize=(8, 5.5))",
        "plt.plot(rate_res[100]['h_down'], rate_res[100]['m_down'], color='#e11d48', lw=2, label='Fast Sweep (100 MCS/step)')",
        "plt.plot(rate_res[100]['h_up'], rate_res[100]['m_up'], '--', color='#e11d48', lw=1.5)",
        "plt.plot(rate_res[1000]['h_down'], rate_res[1000]['m_down'], color='#059669', lw=2, label='Slow Sweep (1000 MCS/step)')",
        "plt.plot(rate_res[1000]['h_up'], rate_res[1000]['m_up'], '--', color='#059669', lw=1.5)",
        "plt.xlabel('External Field $h$')",
        "plt.ylabel('Magnetization $m$')",
        "plt.title('Sweep Rate Dependence of Hysteresis Loop ($T=1.5$)')",
        "plt.legend()",
        "plt.grid(True)",
        "plt.show()"
    ]),
    make_cell("markdown", [
        "### Part 4: Nucleation and Domain Growth Snapshots"
    ]),
    make_cell("code", [
        "relax_res = simulate_nucleation_relaxation(l=64, t=1.5, h_final=-0.8, total_steps=600, seed=3)",
        "",
        "fig, ax = plt.subplots(figsize=(8, 4))",
        "ax.plot(relax_res['magnetization_trace'], color='black', lw=2, label='Magnetization m(t)')",
        "for t_snap in relax_res['snapshot_times']:",
        "    ax.axvline(t_snap, linestyle='--', color='#dc2626')",
        "ax.axhline(0, color='gray', lw=0.8)",
        "ax.set_xlabel('Time (MCS)')",
        "ax.set_ylabel('Magnetization $m(t)$')",
        "ax.set_title('Relaxation after Sudden Field Reversal ($h = -0.8$)')",
        "ax.grid(True)",
        "plt.show()",
        "",
        "fig, axes = plt.subplots(1, 3, figsize=(12, 4))",
        "titles = [f'Before Drop (t={relax_res[\"snapshot_times\"][0]})', f'During Drop (t={relax_res[\"snapshot_times\"][1]})', f'Final State (t={relax_res[\"snapshot_times\"][2]})']",
        "for ax_i, snap, tit in zip(axes, relax_res['snapshots'], titles):",
        "    ax_i.imshow(snap, cmap='plasma', vmin=-1, vmax=1)",
        "    ax_i.set_title(tit)",
        "    ax_i.axis('off')",
        "plt.suptitle('Spin Lattice Domain Configurations During Nucleation & Reversal')",
        "plt.tight_layout()",
        "plt.show()"
    ])
]
save_notebook("notebooks/03_magnetic_hysteresis_metastability.ipynb", nb3_cells)


# Notebook 4: Quantum Ising Model (TFIM) VMC
nb4_cells = [
    make_cell("markdown", [
        "# Quantum Transverse Field Ising Model (TFIM) via Variational Monte Carlo",
        "**Author:** Sumanta Pradhan (EP23B030)  ",
        "**Course:** PH5730 - Computational Physics  ",
        "",
        "---",
        "",
        "## Quantum Hamiltonian",
        "$$H = -J \\sum_{i=1}^N \\sigma_i^z \\sigma_{i+1}^z - h_x \\sum_{i=1}^N \\sigma_i^x$$",
        "",
        "### Jastrow Trial Wavefunction",
        "$$\\psi(S) = \\exp\\left(\\alpha \\sum_{i=1}^N s_i s_{i+1} + \\beta \\sum_{i=1}^N s_i\\right)$$",
        "",
        "### Local Energy Formula",
        "$$E_L(S) = -J \\sum_{i=1}^N s_i s_{i+1} - h_x \\sum_{i=1}^N \\exp\\left(-2 s_i [\\alpha (s_{i-1} + s_{i+1}) + \\beta]\\right)$$"
    ]),
    make_cell("code", [
        "import numpy as np",
        "import matplotlib.pyplot as plt",
        "import sys, os",
        "sys.path.append('..')",
        "from src.quantum_vmc import (",
        "    exact_diagonalization_tfim,",
        "    optimize_tfim_parameters,",
        "    scan_quantum_phase_transition",
        ")",
        "",
        "plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')",
        "plt.rcParams['figure.dpi'] = 110"
    ]),
    make_cell("markdown", [
        "### Quantum Phase Transition Sweep ($h_x \\in [0.1, 2.0]$)",
        "We compare VMC variational ground state energies and absolute magnetization $\\langle |m_z| \\rangle$ against exact diagonalization for $N = 10$ spins."
    ]),
    make_cell("code", [
        "hx_range = np.arange(0.1, 2.1, 0.1)",
        "q_res = scan_quantum_phase_transition(hx_values=hx_range, n_spins=10, j=1.0, seed=42)",
        "",
        "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))",
        "",
        "ax1.plot(q_res['hx_values'], q_res['ed_energies'], 'o-', color='#0284c7', lw=2, label='Exact Diagonalization ($N=10$)')",
        "ax1.plot(q_res['hx_values'], q_res['vmc_energies'], 's--', color='#ea580c', lw=2, label='Jastrow VMC ($N=10$)')",
        "ax1.set_xlabel(r'Transverse Field $h_x / J$')",
        "ax1.set_ylabel(r'Ground State Energy per Spin $E_0 / N$')",
        "ax1.set_title('Ground State Energy: VMC vs Exact Diagonalization')",
        "ax1.legend()",
        "ax1.grid(True)",
        "",
        "ax2.plot(q_res['hx_values'], q_res['ed_magnetizations'], 'o-', color='#16a34a', lw=2, label=r'Exact $\\langle |m_z| \\rangle$')",
        "ax2.plot(q_res['hx_values'], q_res['vmc_magnetizations'], 's--', color='#9333ea', lw=2, label=r'VMC $\\langle |m_z| \\rangle$')",
        "ax2.axvline(1.0, color='#dc2626', linestyle='--', label='Critical Point $h_x/J = 1$')",
        "ax2.set_xlabel(r'Transverse Field $h_x / J$')",
        "ax2.set_ylabel(r'Absolute Magnetization $\\langle |m_z| \\rangle$')",
        "ax2.set_title('Quantum Phase Transition Order Parameter')",
        "ax2.legend()",
        "ax2.grid(True)",
        "",
        "plt.tight_layout()",
        "plt.show()"
    ])
]
save_notebook("notebooks/04_quantum_ising_tfim_vmc.ipynb", nb4_cells)

print("All 4 clean notebooks created!")
