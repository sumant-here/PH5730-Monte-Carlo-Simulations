"""
Continuous Metropolis and 1D Variational Monte Carlo (VMC) Module
PH5730 - Computational Physics
Author: Sumanta Pradhan (EP23B030)
"""

import numpy as np
from typing import Tuple, Dict, Any, List, Optional


def unnormalized_gaussian(x: np.ndarray, alpha: float) -> np.ndarray:
    """Calculate unnormalized Gaussian probability density p(x) ~ exp(-2 * alpha * x^2)."""
    return np.exp(-2.0 * alpha * (x ** 2))


def metropolis_sampler_1d(
    alpha: float,
    n_steps: int,
    delta: float = 1.0,
    x0: float = 0.0,
    burn_in: int = 0,
    record_every: int = 1,
    seed: Optional[int] = None
) -> Tuple[np.ndarray, float]:
    """
    Perform 1D Metropolis Monte Carlo sampling for distribution p(x) ~ exp(-2 * alpha * x^2).

    Parameters:
        alpha: Variational parameter.
        n_steps: Total Monte Carlo steps.
        delta: Step size for uniform proposal [-delta, delta].
        x0: Initial position.
        burn_in: Number of initial steps to discard.
        record_every: Subsampling frequency.
        seed: Random seed.

    Returns:
        samples: Array of accepted coordinate samples.
        acceptance_rate: Acceptance ratio of proposed moves.
    """
    rng = np.random.default_rng(seed)
    x = x0
    samples: List[float] = []
    accepted = 0

    for step in range(n_steps):
        # Propose displacement
        r = rng.uniform(-1.0, 1.0)
        x_new = x + delta * r

        # Acceptance probability
        log_w = -2.0 * alpha * (x_new ** 2 - x ** 2)
        if log_w >= 0.0 or rng.random() < np.exp(log_w):
            x = x_new
            accepted += 1

        if step >= burn_in and ((step - burn_in) % record_every == 0):
            samples.append(x)

    acc_rate = accepted / n_steps
    return np.array(samples), acc_rate


def scan_acceptance_vs_step_size(
    alpha: float = 0.5,
    deltas: Optional[np.ndarray] = None,
    n_steps: int = 100_000,
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Scan acceptance rate as a function of proposal step size delta to locate ~50% acceptance.
    """
    if deltas is None:
        deltas = np.linspace(0.1, 5.0, 20)

    rates = []
    for d in deltas:
        _, acc = metropolis_sampler_1d(alpha=alpha, n_steps=n_steps, delta=d, seed=seed)
        rates.append(acc)

    rates_arr = np.array(rates)
    best_idx = int(np.argmin(np.abs(rates_arr - 0.5)))
    best_delta = float(deltas[best_idx])
    return deltas, rates_arr, best_delta


def compute_autocorrelation(data: np.ndarray, max_lag: int = 500) -> np.ndarray:
    """
    Compute normalized autocorrelation function C(k) for lag k in [0, max_lag - 1].
    """
    centered = data - np.mean(data)
    variance = np.var(data)
    if variance == 0:
        return np.zeros(max_lag)

    n = len(data)
    max_lag = min(max_lag, n - 1)
    acf = np.zeros(max_lag)
    for k in range(max_lag):
        c_k = np.sum(centered[:n - k] * centered[k:]) / (n - k)
        acf[k] = c_k / variance
    return acf


def local_energy_anharmonic(x: np.ndarray, alpha: float, lam: float = 0.1) -> np.ndarray:
    """
    Calculate local energy E_L(x) for trial wavefunction psi(x) = exp(-alpha * x^2)
    in Hamiltonian H = -1/2 d^2/dx^2 + 1/2 x^2 + lam * x^4.

    Analytical derivation:
      E_L(x) = H psi(x) / psi(x) = alpha - 2 * alpha^2 * x^2 + 1/2 * x^2 + lam * x^4
    """
    return alpha - 2.0 * (alpha ** 2) * (x ** 2) + 0.5 * (x ** 2) + lam * (x ** 4)


def run_vmc_oscillator(
    alpha: float = 0.5,
    lam: float = 0.1,
    n_steps: int = 50_000,
    burn_in_frac: float = 0.1,
    delta: float = 1.0,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Execute Variational Monte Carlo for the 1D anharmonic oscillator.
    """
    burn_in = int(n_steps * burn_in_frac)
    samples, acc = metropolis_sampler_1d(
        alpha=alpha,
        n_steps=n_steps,
        delta=delta,
        burn_in=burn_in,
        seed=seed
    )

    e_local = local_energy_anharmonic(samples, alpha=alpha, lam=lam)
    e_mean = float(np.mean(e_local))
    e_var = float(np.var(e_local))
    e_err = float(np.sqrt(e_var / len(e_local)))

    return {
        "alpha": alpha,
        "lambda": lam,
        "acceptance_rate": acc,
        "energy_mean": e_mean,
        "energy_var": e_var,
        "energy_std_err": e_err,
        "samples": samples,
        "local_energies": e_local
    }


def optimize_variational_alpha(
    alphas: np.ndarray,
    lam: float = 0.1,
    n_eq: int = 5000,
    n_samples: int = 30000,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Optimize alpha over a grid to locate ground state energy and demonstrate zero-variance principle.
    """
    rng = np.random.default_rng(seed)
    energies = []
    variances = []
    acc_rates = []

    for a in alphas:
        step_size = 0.5 / np.sqrt(a)
        x = 0.0
        s_list = []
        accepted = 0
        total_steps = n_eq + n_samples

        for i in range(total_steps):
            x_new = x + rng.normal(0, step_size)
            log_w = -2.0 * a * (x_new ** 2 - x ** 2)
            if log_w >= 0.0 or rng.random() < np.exp(log_w):
                x = x_new
                if i >= n_eq:
                    accepted += 1

            if i >= n_eq:
                s_list.append(x)

        s_arr = np.array(s_list)
        el = local_energy_anharmonic(s_arr, alpha=a, lam=lam)
        e_mean = np.mean(el)
        e_var = np.var(el)

        energies.append(e_mean)
        variances.append(e_var)
        acc_rates.append(accepted / n_samples)

    e_arr = np.array(energies)
    v_arr = np.array(variances)
    min_idx = int(np.argmin(e_arr))

    return {
        "alphas": alphas,
        "energies": e_arr,
        "variances": v_arr,
        "acceptance_rates": np.array(acc_rates),
        "optimal_alpha": float(alphas[min_idx]),
        "minimum_energy": float(e_arr[min_idx]),
        "variance_at_optimal": float(v_arr[min_idx])
    }


def verify_central_limit_theorem(
    local_energies: np.ndarray,
    sample_sizes: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Verify Central Limit Theorem convergence SE(N) ~ 1/sqrt(N).
    """
    if sample_sizes is None:
        sample_sizes = np.arange(1000, len(local_energies), 200)

    errors = []
    inv_sqrt_n = []

    for n in sample_sizes:
        sub = local_energies[:n]
        err = np.std(sub, ddof=1) / np.sqrt(n)
        errors.append(err)
        inv_sqrt_n.append(1.0 / np.sqrt(n))

    return sample_sizes, np.array(inv_sqrt_n), np.array(errors)
