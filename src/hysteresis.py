"""
Magnetic Hysteresis, Metastability, and Domain Dynamics Module
PH5730 - Computational Physics
Author: Sumanta Pradhan (EP23B030)
"""

import numpy as np
import time
from typing import Tuple, Dict, Any, List, Optional

try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator


@njit(fastmath=True)
def sweep_step_numba(spins: np.ndarray, beta: float, h: float, l: int) -> None:
    """Perform one full Monte Carlo sweep (L*L single-spin Metropolis trial updates)."""
    for _ in range(l * l):
        i = np.random.randint(0, l)
        j = np.random.randint(0, l)
        s = spins[i, j]

        nb = (
            spins[(i + 1) % l, j]
            + spins[(i - 1) % l, j]
            + spins[i, (j + 1) % l]
            + spins[i, (j - 1) % l]
        )

        de = 2.0 * s * (nb + h)
        if de <= 0.0 or np.random.random() < np.exp(-beta * de):
            spins[i, j] = -s


@njit
def calc_magnetization(spins: np.ndarray) -> float:
    """Calculate total magnetization."""
    return float(np.sum(spins))


@njit(fastmath=True)
def field_scan_numba(
    spins: np.ndarray,
    beta: float,
    h_vals: np.ndarray,
    mcs_steps: int,
    l: int
) -> np.ndarray:
    """Perform field scan recording averaged magnetization over the measurement window."""
    n = l * l
    mag_out = np.zeros(len(h_vals))
    cutoff = mcs_steps // 2

    for k in range(len(h_vals)):
        h = h_vals[k]
        m_sum = 0.0
        count = 0

        for t in range(mcs_steps):
            sweep_step_numba(spins, beta, h, l)
            if t >= cutoff:
                m_sum += calc_magnetization(spins) / n
                count += 1

        mag_out[k] = m_sum / count

    return mag_out


def calculate_coercive_field(h_vals: np.ndarray, m_vals: np.ndarray) -> float:
    """
    Extract the coercive field |hc| by linear interpolation across the m = 0 zero-crossing.
    """
    signs = np.sign(m_vals)
    crossings = np.where(np.diff(signs) != 0)[0]
    if len(crossings) == 0:
        return 0.0

    k = crossings[0]
    h0, h1 = h_vals[k], h_vals[k + 1]
    m0, m1 = m_vals[k], m_vals[k + 1]

    if m1 == m0:
        return abs(float(h0))

    hc = h0 - m0 * (h1 - h0) / (m1 - m0)
    return abs(float(hc))


def run_hysteresis_loop(
    l: int = 64,
    t: float = 1.5,
    h_max: float = 2.0,
    h_step: float = 0.05,
    equil_steps: int = 2000,
    meas_steps: int = 1000,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Simulate complete dynamic hysteresis loop (h_max -> -h_max -> h_max).
    """
    np.random.seed(seed)
    beta = 1.0 / t

    h_down = np.arange(h_max, -h_max - h_step / 2.0, -h_step)
    h_up = np.arange(-h_max, h_max + h_step / 2.0, h_step)

    # Initial state all spins up
    spins = np.ones((l, l), dtype=np.int64)

    # Equilibration in strong positive field
    for _ in range(equil_steps):
        sweep_step_numba(spins, beta, h_max, l)

    # Downward sweep
    m_down = field_scan_numba(spins, beta, h_down, meas_steps, l)

    # Upward sweep
    m_up = field_scan_numba(spins, beta, h_up, meas_steps, l)

    hc_down = calculate_coercive_field(h_down, m_down)
    hc_up = calculate_coercive_field(h_up, m_up)
    hc_avg = 0.5 * (hc_down + hc_up)

    return {
        "lattice_size": l,
        "temperature": t,
        "h_down": h_down,
        "m_down": m_down,
        "h_up": h_up,
        "m_up": m_up,
        "coercive_field_down": hc_down,
        "coercive_field_up": hc_up,
        "coercive_field_mean": hc_avg
    }


def run_temperature_dependence(
    l: int = 64,
    temperatures: Optional[List[float]] = None,
    h_max: float = 2.0,
    h_step: float = 0.05,
    equil_steps: int = 2000,
    meas_steps: int = 1000,
    seed: int = 7
) -> Dict[str, Any]:
    """
    Analyze hysteresis loop narrowing across multiple temperatures T = [1.0, 1.5, 2.0, 2.5].
    """
    if temperatures is None:
        temperatures = [1.0, 1.5, 2.0, 2.5]

    results = {}
    for t_val in temperatures:
        loop = run_hysteresis_loop(
            l=l,
            t=t_val,
            h_max=h_max,
            h_step=h_step,
            equil_steps=equil_steps,
            meas_steps=meas_steps,
            seed=seed
        )
        results[t_val] = loop

    return results


def run_sweep_rate_dependence(
    l: int = 64,
    t: float = 1.5,
    rates: Optional[List[int]] = None,
    seed: int = 11
) -> Dict[str, Any]:
    """
    Study sweep rate dynamic hysteresis broadening for 100 MCS/step vs 1000 MCS/step.
    """
    if rates is None:
        rates = [100, 1000]

    results = {}
    for r in rates:
        loop = run_hysteresis_loop(
            l=l,
            t=t,
            equil_steps=2000,
            meas_steps=r,
            seed=seed
        )
        results[r] = loop

    return results


def simulate_nucleation_relaxation(
    l: int = 64,
    t: float = 1.5,
    h_final: float = -0.8,
    total_steps: int = 600,
    equil_steps: int = 2000,
    seed: int = 3
) -> Dict[str, Any]:
    """
    Simulate domain nucleation and relaxation after sudden field reversal to h_final.
    Captures magnetization decay m(t) and spatial spin lattice snapshots across 3 key stages.
    """
    np.random.seed(seed)
    beta = 1.0 / t
    n = l * l

    # Initial state equilibrated at +2.0
    spins = np.ones((l, l), dtype=np.int64)
    for _ in range(equil_steps):
        sweep_step_numba(spins, beta, 2.0, l)

    # First pass to identify transition milestones
    test_spins = spins.copy()
    m_trace = np.zeros(total_steps)
    for step in range(total_steps):
        sweep_step_numba(test_spins, beta, h_final, l)
        m_trace[step] = calc_magnetization(test_spins) / n

    # Determine snapshot indices
    drop_indices = np.where(m_trace < 0.5)[0]
    t1 = max(2, int(drop_indices[0]) - 3) if len(drop_indices) > 0 else 10
    zero_indices = np.where(m_trace < 0.0)[0]
    t2 = int(zero_indices[0]) if len(zero_indices) > 0 else 20
    t3 = total_steps - 5
    snap_times = np.array([t1, t2, t3])

    # Second pass with exact snapshot captures
    spins_run = spins.copy()
    m_final = np.zeros(total_steps)
    snapshots = np.zeros((len(snap_times), l, l), dtype=np.int8)
    snap_idx = 0

    for step in range(total_steps):
        sweep_step_numba(spins_run, beta, h_final, l)
        m_final[step] = calc_magnetization(spins_run) / n

        if snap_idx < len(snap_times) and step == snap_times[snap_idx]:
            snapshots[snap_idx] = spins_run.copy()
            snap_idx += 1

    return {
        "lattice_size": l,
        "temperature": t,
        "h_final": h_final,
        "total_steps": total_steps,
        "magnetization_trace": m_final,
        "snapshot_times": snap_times,
        "snapshots": snapshots
    }
