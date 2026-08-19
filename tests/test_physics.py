"""
Unit Tests for PH5730 Computational Physics Modules
"""

import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.continuous_vmc import (
    metropolis_sampler_1d,
    local_energy_anharmonic,
    run_vmc_oscillator,
    compute_autocorrelation
)
from src.classical_ising import (
    solve_onsager_tc,
    initialize_lattice,
    calculate_energy,
    calculate_magnetization
)
from src.hysteresis import (
    calculate_coercive_field
)
from src.quantum_vmc import (
    exact_diagonalization_tfim,
    local_energy_tfim,
    vmc_sampler_tfim
)


def test_continuous_metropolis():
    samples, acc = metropolis_sampler_1d(alpha=0.5, n_steps=20000, delta=1.5, seed=42)
    assert 0.35 <= acc <= 0.65
    # Variance of p(x) ~ exp(-2*alpha*x^2) is 1/(4*alpha) = 0.5 for alpha=0.5
    assert np.isclose(np.var(samples), 0.5, atol=0.08)


def test_harmonic_oscillator_zero_variance():
    # When lambda = 0 and alpha = 0.5 (true ground state of SHO): E_L(x) should be exactly 0.5 for all x!
    x_test = np.linspace(-3.0, 3.0, 50)
    el = local_energy_anharmonic(x_test, alpha=0.5, lam=0.0)
    assert np.allclose(el, 0.5, atol=1e-12)


def test_onsager_tc():
    # Isotropic Onsager: Tc = 2 / ln(1 + sqrt(2)) ~ 2.269185
    tc_iso = solve_onsager_tc(1.0, 1.0)
    assert np.isclose(tc_iso, 2.269185, atol=1e-4)

    # Anisotropic Jx=1.0, Jy=0.1 -> Tc ~ 0.906
    tc_aniso = solve_onsager_tc(1.0, 0.1)
    assert np.isclose(tc_aniso, 0.906, atol=1e-2)


def test_ising_energy():
    spins_up = initialize_lattice(4, state="all_up")
    e_up = calculate_energy(spins_up, jx=1.0, jy=1.0, h=0.0)
    # On 4x4 lattice, each spin has 2 unique bonds per dimension -> 16 horizontal + 16 vertical = 32 bonds
    # Total energy = -32 * 1.0 = -32.0
    assert np.isclose(e_up, -32.0)
    assert calculate_magnetization(spins_up) == 16


def test_coercive_field():
    h_vals = np.array([1.0, 0.5, 0.0, -0.5, -1.0])
    m_vals = np.array([1.0, 0.8, 0.4, -0.4, -1.0])
    hc = calculate_coercive_field(h_vals, m_vals)
    # Zero crossing is between h=0.0 (m=0.4) and h=-0.5 (m=-0.4) -> hc = 0.25
    assert np.isclose(hc, 0.25)


def test_quantum_tfim_exact_diag():
    # For hx = 0 (classical limit), E0/N = -J = -1.0
    e0_class, _, mz_class = exact_diagonalization_tfim(n_spins=6, j=1.0, hx=0.0)
    assert np.isclose(e0_class, -1.0)
    assert np.isclose(mz_class, 1.0)

    # Variational principle: VMC energy must be >= Exact ground state energy
    e0_ed, _, _ = exact_diagonalization_tfim(n_spins=6, j=1.0, hx=0.5)
    vmc_res = vmc_sampler_tfim(n_spins=6, j=1.0, hx=0.5, alpha=0.3, eq_sweeps=500, meas_sweeps=2000, seed=42)
    assert vmc_res["energy_per_spin"] >= e0_ed - 0.05  # within small statistical fluctuation
