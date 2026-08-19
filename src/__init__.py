"""
PH5730: Computational Physics - Monte Carlo Simulation Library
Classical and Quantum Spin Systems
Author: Sumanta Pradhan (EP23B030)
"""

from .continuous_vmc import (
    metropolis_sampler_1d,
    run_vmc_oscillator,
    optimize_variational_alpha,
    compute_autocorrelation,
    verify_central_limit_theorem
)

from .classical_ising import (
    solve_onsager_tc,
    initialize_lattice,
    calculate_energy,
    calculate_magnetization,
    simulate_anisotropic_ising
)

from .hysteresis import (
    run_hysteresis_loop,
    run_temperature_dependence,
    run_sweep_rate_dependence,
    simulate_nucleation_relaxation,
    calculate_coercive_field
)

from .quantum_vmc import (
    exact_diagonalization_tfim,
    vmc_sampler_tfim,
    optimize_tfim_parameters,
    scan_quantum_phase_transition
)

__all__ = [
    "metropolis_sampler_1d",
    "run_vmc_oscillator",
    "optimize_variational_alpha",
    "compute_autocorrelation",
    "verify_central_limit_theorem",
    "solve_onsager_tc",
    "initialize_lattice",
    "calculate_energy",
    "calculate_magnetization",
    "simulate_anisotropic_ising",
    "run_hysteresis_loop",
    "run_temperature_dependence",
    "run_sweep_rate_dependence",
    "simulate_nucleation_relaxation",
    "calculate_coercive_field",
    "exact_diagonalization_tfim",
    "vmc_sampler_tfim",
    "optimize_tfim_parameters",
    "scan_quantum_phase_transition"
]
