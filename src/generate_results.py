"""
Result Generator and Plotting Script
PH5730 - Computational Physics
"""

import matplotlib.pyplot as plt
import numpy as np
import os
import sys

from src.continuous_vmc import (
    scan_acceptance_vs_step_size,
    run_vmc_oscillator,
    optimize_variational_alpha,
    verify_central_limit_theorem
)
from src.classical_ising import (
    simulate_anisotropic_ising
)
from src.quantum_vmc import (
    scan_quantum_phase_transition
)


def generate_all_plots():
    os.makedirs("results", exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    plt.rcParams["font.sans-serif"] = "Arial"
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["figure.dpi"] = 150

    print("1. Generating Continuous Metropolis & VMC Plots...")
    deltas, rates, best_d = scan_acceptance_vs_step_size(alpha=0.5, n_steps=50000, seed=42)
    plt.figure(figsize=(7, 4.5))
    plt.plot(deltas, rates, "o-", color="#3b82f6", lw=2, label=r"Acceptance Rate $\eta(\delta)$")
    plt.axhline(0.5, color="#ef4444", linestyle="--", label=r"Target $\sim 50\%$")
    plt.axvline(best_d, color="#10b981", linestyle=":", label=f"Optimal $\\delta \\approx {best_d:.2f}$")
    plt.xlabel(r"Proposal Step Size $\delta$", fontsize=11)
    plt.ylabel("Acceptance Rate", fontsize=11)
    plt.title(r"Continuous Metropolis: Acceptance vs Proposal Step Size ($\alpha=0.5$)", fontsize=12, fontweight="bold")
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig("results/acceptance_vs_delta.png", dpi=200)
    plt.close()

    alphas = np.linspace(0.2, 0.8, 25)
    opt_res = optimize_variational_alpha(alphas, lam=0.1, n_eq=3000, n_samples=20000, seed=42)
    fig, ax1 = plt.subplots(figsize=(7.5, 4.8))
    ax2 = ax1.twinx()
    p1 = ax1.plot(opt_res["alphas"], opt_res["energies"], "o-", color="#6366f1", lw=2, label=r"Mean Energy $\langle E \rangle$")
    p2 = ax2.plot(opt_res["alphas"], opt_res["variances"], "s--", color="#ec4899", lw=2, label=r"Energy Variance $\mathrm{Var}(E_L)$")
    ax1.set_xlabel(r"Variational Parameter $\alpha$", fontsize=11)
    ax1.set_ylabel(r"Ground State Energy $\langle E \rangle$", color="#6366f1", fontsize=11)
    ax2.set_ylabel(r"Variance $\mathrm{Var}(E_L)$", color="#ec4899", fontsize=11)
    plt.title(r"Zero-Variance Principle & Variational Optimization ($\lambda=0.1$)", fontsize=12, fontweight="bold")
    lines = p1 + p2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper center", frameon=True)
    plt.tight_layout()
    plt.savefig("results/zero_variance_optimization.png", dpi=200)
    plt.close()

    vmc_sho = run_vmc_oscillator(alpha=0.5, lam=0.1, n_steps=60000, seed=42)
    sample_sizes, inv_sqrt_n, errors = verify_central_limit_theorem(vmc_sho["local_energies"])
    plt.figure(figsize=(7, 4.5))
    plt.plot(inv_sqrt_n, errors, "o", color="#8b5cf6", alpha=0.7, label="Monte Carlo Std Error")
    poly = np.polyfit(inv_sqrt_n, errors, 1)
    plt.plot(inv_sqrt_n, np.polyval(poly, inv_sqrt_n), "-", color="#f59e0b", lw=2, label=f"Linear Fit (Slope = {poly[0]:.3f})")
    plt.xlabel(r"$1 / \sqrt{N}$", fontsize=11)
    plt.ylabel("Standard Error of Mean", fontsize=11)
    plt.title(r"Central Limit Theorem Verification: $\mathrm{SE} \propto 1/\sqrt{N}$", fontsize=12, fontweight="bold")
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig("results/clt_verification.png", dpi=200)
    plt.close()

    print("2. Generating Classical Anisotropic Ising Model Plots...")
    temps = np.linspace(0.5, 2.5, 35)
    ising_res = simulate_anisotropic_ising(l=32, jx=1.0, jy=0.1, temps=temps, eq_sweeps=1000, meas_sweeps=4000, seed=42)
    tc_ex = ising_res["tc_exact"]
    tc_sim = ising_res["tc_simulated"]
    plt.figure(figsize=(7.5, 4.8))
    plt.plot(ising_res["temperatures"], ising_res["specific_heat"], "o-", color="#0ea5e9", lw=2, label=r"Simulated $C_v$ ($32 \times 32$)")
    plt.axvline(tc_ex, color="#ef4444", linestyle="--", lw=2, label=f"Onsager Exact $T_c = {tc_ex:.3f}$")
    plt.axvline(tc_sim, color="#10b981", linestyle=":", lw=2, label=f"Simulated Peak $T_c \\approx {tc_sim:.3f}$")
    plt.xlabel("Temperature $T$", fontsize=11)
    plt.ylabel("Specific Heat $C_v$", fontsize=11)
    plt.title(r"Anisotropic 2D Ising Specific Heat ($J_x=1.0, J_y=0.1$)", fontsize=12, fontweight="bold")
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig("results/specific_heat_anisotropic.png", dpi=200)
    plt.close()

    print("3. Generating Quantum TFIM Phase Transition Plots...")
    q_res = scan_quantum_phase_transition(hx_values=np.arange(0.1, 2.1, 0.1), n_spins=10, j=1.0, seed=42)
    plt.figure(figsize=(7.5, 4.8))
    plt.plot(q_res["hx_values"], q_res["ed_energies"], "o-", color="#06b6d4", lw=2, label="Exact Diagonalization ($N=10$)")
    plt.plot(q_res["hx_values"], q_res["vmc_energies"], "s--", color="#f97316", lw=2, label="Jastrow VMC ($N=10$)")
    plt.xlabel(r"Transverse Field $h_x / J$", fontsize=11)
    plt.ylabel(r"Ground State Energy per Spin $E_0 / N$", fontsize=11)
    plt.title("Quantum Ising Model: Ground State Energy vs Transverse Field", fontsize=12, fontweight="bold")
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig("results/vmc_vs_exact_diagonalization.png", dpi=200)
    plt.close()

    plt.figure(figsize=(7.5, 4.8))
    plt.plot(q_res["hx_values"], q_res["ed_magnetizations"], "o-", color="#10b981", lw=2, label=r"Exact Order Parameter $\langle |m_z| \rangle$")
    plt.plot(q_res["hx_values"], q_res["vmc_magnetizations"], "s--", color="#a855f7", lw=2, label=r"VMC Order Parameter $\langle |m_z| \rangle$")
    plt.axvline(1.0, color="#ef4444", linestyle="--", label=r"Quantum Critical Point $h_x / J = 1.0$")
    plt.xlabel(r"Transverse Field $h_x / J$", fontsize=11)
    plt.ylabel(r"Absolute Magnetization $\langle |m_z| \rangle$", fontsize=11)
    plt.title(r"Quantum Phase Transition: Ferromagnetic $\to$ Paramagnetic", fontsize=12, fontweight="bold")
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig("results/quantum_phase_transition.png", dpi=200)
    plt.close()

    print("Successfully generated all result assets!")


if __name__ == "__main__":
    generate_all_plots()
