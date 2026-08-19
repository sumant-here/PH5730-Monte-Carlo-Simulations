"""
2D Classical Anisotropic Ising Model Simulation Module
PH5730 - Computational Physics
Author: Sumanta Pradhan (EP23B030)
"""

import numpy as np
from typing import Tuple, Dict, Any, Optional, List


def solve_onsager_tc(jx: float = 1.0, jy: float = 0.1) -> float:
    """
    Solve for exact critical temperature Tc of the 2D anisotropic Ising model using Onsager's condition:
        sinh(2 * jx / Tc) * sinh(2 * jy / Tc) = 1
    """
    if jx == jy:
        return float(2.0 * jx / np.log(1.0 + np.sqrt(2.0)))

    # Bisection search
    t_low, t_high = 0.01, 10.0 * max(jx, jy)
    for _ in range(100):
        t_mid = 0.5 * (t_low + t_high)
        val = np.sinh(2.0 * jx / t_mid) * np.sinh(2.0 * jy / t_mid)
        if val > 1.0:
            t_low = t_mid
        else:
            t_high = t_mid
    return float(0.5 * (t_low + t_high))


def initialize_lattice(l: int, state: str = "random", seed: Optional[int] = None) -> np.ndarray:
    """
    Initialize an (L x L) spin lattice.

    Parameters:
        l: Linear dimension.
        state: 'all_up' (+1), 'all_down' (-1), or 'random' (+/-1).
        seed: Random seed.
    """
    rng = np.random.default_rng(seed)
    if state == "all_up":
        return np.ones((l, l), dtype=np.int8)
    elif state == "all_down":
        return -np.ones((l, l), dtype=np.int8)
    else:
        return rng.choice([-1, 1], size=(l, l)).astype(np.int8)


def calculate_energy(spins: np.ndarray, jx: float = 1.0, jy: float = 0.1, h: float = 0.0) -> float:
    """
    Compute total Hamiltonian energy of the 2D anisotropic lattice with periodic boundaries:
        H = -Jx * sum(s_{i,j} * s_{i+1,j}) - Jy * sum(s_{i,j} * s_{i,j+1}) - h * sum(s_{i,j})
    """
    horizontal = -jx * np.sum(spins * np.roll(spins, -1, axis=0))
    vertical = -jy * np.sum(spins * np.roll(spins, -1, axis=1))
    field_term = -h * np.sum(spins)
    return float(horizontal + vertical + field_term)


def calculate_magnetization(spins: np.ndarray) -> float:
    """Compute total magnetization M = sum(s_{i,j})."""
    return float(np.sum(spins))


def update_sublattice_checkerboard(
    spins: np.ndarray,
    mask: np.ndarray,
    t: float,
    jx: float = 1.0,
    jy: float = 0.1,
    h: float = 0.0,
    rng: Optional[np.random.Generator] = None
) -> None:
    """
    Perform a vectorized Metropolis update across one checkerboard sublattice.
    """
    if rng is None:
        rng = np.random.default_rng()

    # Nearest neighbour interaction sums
    neigh = (
        jx * (np.roll(spins, 1, axis=0) + np.roll(spins, -1, axis=0))
        + jy * (np.roll(spins, 1, axis=1) + np.roll(spins, -1, axis=1))
        + h
    )

    de = 2.0 * spins * neigh
    rands = rng.random(spins.shape)
    flip_condition = (de <= 0.0) | (rands < np.exp(-de / t))
    spins[mask & flip_condition] *= -1


def simulate_anisotropic_ising(
    l: int = 32,
    jx: float = 1.0,
    jy: float = 0.1,
    h: float = 0.0,
    temps: Optional[np.ndarray] = None,
    eq_sweeps: int = 2000,
    meas_sweeps: int = 8000,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Run full temperature scan for 2D anisotropic Ising model to extract thermodynamic observables.
    """
    if temps is None:
        temps = np.linspace(0.5, 3.0, 51)

    rng = np.random.default_rng(seed)
    n = l * l
    x_idx, y_idx = np.indices((l, l))
    black = (x_idx + y_idx) % 2 == 0
    white = ~black

    spins = rng.choice([-1, 1], size=(l, l)).astype(np.int8)

    energies_mean = []
    magnetizations_mean = []
    abs_magnetizations_mean = []
    specific_heats = []
    susceptibilities = []

    for t in temps:
        # Equilibration
        for _ in range(eq_sweeps):
            update_sublattice_checkerboard(spins, black, t, jx, jy, h, rng)
            update_sublattice_checkerboard(spins, white, t, jx, jy, h, rng)

        # Measurements
        e_list = np.zeros(meas_sweeps)
        m_list = np.zeros(meas_sweeps)

        for step in range(meas_sweeps):
            update_sublattice_checkerboard(spins, black, t, jx, jy, h, rng)
            update_sublattice_checkerboard(spins, white, t, jx, jy, h, rng)
            e_list[step] = calculate_energy(spins, jx, jy, h)
            m_list[step] = calculate_magnetization(spins)

        # Thermodynamics
        e_mean = np.mean(e_list)
        e2_mean = np.mean(e_list ** 2)
        cv = (e2_mean - e_mean ** 2) / (n * (t ** 2))

        m_mean = np.mean(m_list)
        m_abs_mean = np.mean(np.abs(m_list))
        m2_mean = np.mean(m_list ** 2)
        chi = (m2_mean - (m_abs_mean ** 2)) / (n * t)

        energies_mean.append(e_mean / n)
        magnetizations_mean.append(m_mean / n)
        abs_magnetizations_mean.append(m_abs_mean / n)
        specific_heats.append(cv)
        susceptibilities.append(chi)

    tc_exact = solve_onsager_tc(jx, jy)
    cv_arr = np.array(specific_heats)
    tc_simulated = float(temps[int(np.argmax(cv_arr))])

    return {
        "lattice_size": l,
        "total_spins": n,
        "jx": jx,
        "jy": jy,
        "h": h,
        "temperatures": temps,
        "energy_per_spin": np.array(energies_mean),
        "magnetization_per_spin": np.array(magnetizations_mean),
        "abs_magnetization_per_spin": np.array(abs_magnetizations_mean),
        "specific_heat": cv_arr,
        "magnetic_susceptibility": np.array(susceptibilities),
        "tc_exact": tc_exact,
        "tc_simulated": tc_simulated
    }
