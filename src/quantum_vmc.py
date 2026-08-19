"""
Quantum Variational Monte Carlo (VMC) and Exact Diagonalization for TFIM
PH5730 - Computational Physics
Author: Sumanta Pradhan (EP23B030)
"""

import numpy as np
from typing import Tuple, Dict, Any, List, Optional


def exact_diagonalization_tfim(
    n_spins: int = 8,
    j: float = 1.0,
    hx: float = 1.0,
    pbc: bool = True
) -> Tuple[float, np.ndarray, float]:
    """
    Solve the 1D Quantum Transverse Field Ising Model exactly via full Hamiltonian diagonalization:
        H = -J * sum(sigma_i^z * sigma_{i+1}^z) - hx * sum(sigma_i^x)

    Returns:
        e0_per_spin: Ground state energy per spin E0 / N.
        ground_state: Eigenvector of ground state.
        abs_mz: Order parameter <|mz|> = sum_S |<S|psi>|^2 * |sum s_i / N|.
    """
    dim = 2 ** n_spins

    # Construct sparse or dense matrices
    # Basis state index b: bit i is (1 - s_i) / 2 -> s_i = 1 - 2 * ((b >> i) & 1)
    diag = np.zeros(dim, dtype=np.float64)
    h_matrix = np.zeros((dim, dim), dtype=np.float64)

    # Diagonal ZZ interaction
    for b in range(dim):
        zz_sum = 0.0
        for i in range(n_spins):
            next_i = (i + 1) % n_spins if pbc else i + 1
            if next_i < n_spins:
                s_i = 1 - 2 * ((b >> i) & 1)
                s_next = 1 - 2 * ((b >> next_i) & 1)
                zz_sum += s_i * s_next
        diag[b] = -j * zz_sum

    np.fill_diagonal(h_matrix, diag)

    # Off-diagonal transverse field term: flips bit i
    for b in range(dim):
        for i in range(n_spins):
            b_flipped = b ^ (1 << i)
            h_matrix[b, b_flipped] -= hx

    # Diagonalize
    eigenvalues, eigenvectors = np.linalg.eigh(h_matrix)
    e0 = float(eigenvalues[0])
    e0_per_spin = e0 / n_spins
    psi0 = eigenvectors[:, 0]

    # Calculate absolute magnetization <|mz|>
    probs = np.abs(psi0) ** 2
    abs_mz_val = 0.0
    for b in range(dim):
        m_b = 0.0
        for i in range(n_spins):
            s_i = 1 - 2 * ((b >> i) & 1)
            m_b += s_i
        abs_mz_val += probs[b] * (abs(m_b) / n_spins)

    return e0_per_spin, psi0, float(abs_mz_val)


def local_energy_tfim(
    spins: np.ndarray,
    j: float,
    hx: float,
    alpha: float,
    beta: float = 0.0
) -> float:
    """
    Calculate local energy E_L(S) for Jastrow trial wavefunction:
        psi(S) = exp(alpha * sum(s_i * s_{i+1}) + beta * sum(s_i))

    E_L(S) = -J * sum(s_i * s_{i+1}) - hx * sum_i exp(-2 * s_i * (alpha * (s_{i-1} + s_{i+1}) + beta))
    """
    n = len(spins)
    s_next = np.roll(spins, -1)
    s_prev = np.roll(spins, 1)

    # Classical diagonal energy
    diag_e = -j * np.sum(spins * s_next)

    # Off-diagonal transverse field kinetic ratio
    local_fields = alpha * (s_prev + s_next) + beta
    ratios = np.exp(-2.0 * spins * local_fields)
    offdiag_e = -hx * np.sum(ratios)

    return float(diag_e + offdiag_e)


def vmc_sampler_tfim(
    n_spins: int,
    j: float,
    hx: float,
    alpha: float,
    beta: float = 0.0,
    eq_sweeps: int = 1500,
    meas_sweeps: int = 6000,
    seed: Optional[int] = None
) -> Dict[str, Any]:
    """
    Run Variational Monte Carlo for 1D Transverse Field Ising Model with Jastrow ansatz.
    """
    rng = np.random.default_rng(seed)
    spins = rng.choice([-1, 1], size=n_spins).astype(np.int8)

    # Detailed balance acceptance: w(S -> S^(i)) = exp(-4 * alpha * s_i * (s_{i-1} + s_{i+1}) - 4 * beta * s_i)
    def attempt_sweep():
        for _ in range(n_spins):
            i = rng.integers(0, n_spins)
            s_i = spins[i]
            s_prev = spins[(i - 1) % n_spins]
            s_next = spins[(i + 1) % n_spins]

            log_ratio = -4.0 * s_i * (alpha * (s_prev + s_next) + beta)
            if log_ratio >= 0.0 or rng.random() < np.exp(log_ratio):
                spins[i] = -s_i

    # Equilibration
    for _ in range(eq_sweeps):
        attempt_sweep()

    # Measurements
    el_list = np.zeros(meas_sweeps)
    mz_abs_list = np.zeros(meas_sweeps)

    for step in range(meas_sweeps):
        attempt_sweep()
        el = local_energy_tfim(spins, j=j, hx=hx, alpha=alpha, beta=beta)
        el_list[step] = el / n_spins
        mz_abs_list[step] = abs(np.sum(spins)) / n_spins

    e_mean = float(np.mean(el_list))
    e_var = float(np.var(el_list))
    e_err = float(np.sqrt(e_var / meas_sweeps))
    mz_mean = float(np.mean(mz_abs_list))

    return {
        "n_spins": n_spins,
        "j": j,
        "hx": hx,
        "alpha": alpha,
        "beta": beta,
        "energy_per_spin": e_mean,
        "energy_variance": e_var,
        "energy_stderr": e_err,
        "abs_magnetization": mz_mean
    }


def optimize_tfim_parameters(
    n_spins: int,
    j: float,
    hx: float,
    alpha_grid: Optional[np.ndarray] = None,
    beta_grid: Optional[np.ndarray] = None,
    eq_sweeps: int = 500,
    meas_sweeps: int = 2000,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Perform grid search optimization of (alpha, beta) for a given transverse field hx.
    """
    if alpha_grid is None:
        # Heuristic search range around theoretical coupling
        alpha_grid = np.linspace(0.05, 0.8, 16)
    if beta_grid is None:
        beta_grid = np.array([0.0])

    best_energy = float("inf")
    best_alpha = float(alpha_grid[0])
    best_beta = float(beta_grid[0])
    best_res: Dict[str, Any] = {}

    for a in alpha_grid:
        for b in beta_grid:
            res = vmc_sampler_tfim(
                n_spins=n_spins,
                j=j,
                hx=hx,
                alpha=a,
                beta=b,
                eq_sweeps=eq_sweeps,
                meas_sweeps=meas_sweeps,
                seed=seed
            )
            if res["energy_per_spin"] < best_energy:
                best_energy = res["energy_per_spin"]
                best_alpha = a
                best_beta = b
                best_res = res

    return {
        "optimal_alpha": best_alpha,
        "optimal_beta": best_beta,
        "best_vmc_result": best_res
    }


def scan_quantum_phase_transition(
    hx_values: Optional[np.ndarray] = None,
    n_spins: int = 10,
    j: float = 1.0,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Sweep transverse field hx from 0.1 to 2.0 to study the quantum phase transition
    (Ferromagnetic -> Quantum Critical Point at hx/J=1.0 -> Paramagnetic).
    Computes both Exact Diagonalization and optimized VMC observables.
    """
    if hx_values is None:
        hx_values = np.arange(0.1, 2.1, 0.1)

    ed_energies = []
    ed_magnetizations = []
    vmc_energies = []
    vmc_magnetizations = []
    rel_errors = []

    for hx in hx_values:
        # Exact Diagonalization
        ed_e, _, ed_mz = exact_diagonalization_tfim(n_spins=n_spins, j=j, hx=hx)
        ed_energies.append(ed_e)
        ed_magnetizations.append(ed_mz)

        # Fast VMC optimization
        opt = optimize_tfim_parameters(n_spins=n_spins, j=j, hx=hx, seed=seed)
        vmc_e = opt["best_vmc_result"]["energy_per_spin"]
        vmc_mz = opt["best_vmc_result"]["abs_magnetization"]
        vmc_energies.append(vmc_e)
        vmc_magnetizations.append(vmc_mz)

        rel_err = abs((vmc_e - ed_e) / ed_e) * 100.0
        rel_errors.append(rel_err)

    return {
        "hx_values": hx_values,
        "n_spins": n_spins,
        "j": j,
        "ed_energies": np.array(ed_energies),
        "ed_magnetizations": np.array(ed_magnetizations),
        "vmc_energies": np.array(vmc_energies),
        "vmc_magnetizations": np.array(vmc_magnetizations),
        "relative_error_percent": np.array(rel_errors)
    }
