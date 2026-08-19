"""
PH5730: Classical & Quantum Monte Carlo Physics Interactive Dashboard
Author: Sumanta Pradhan (EP23B030)
Department of Physics, IIT Madras
"""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import os
import sys

from src.continuous_vmc import (
    metropolis_sampler_1d,
    scan_acceptance_vs_step_size,
    compute_autocorrelation,
    local_energy_anharmonic,
    run_vmc_oscillator,
    optimize_variational_alpha,
    verify_central_limit_theorem
)
from src.classical_ising import (
    solve_onsager_tc,
    initialize_lattice,
    calculate_energy,
    calculate_magnetization,
    update_sublattice_checkerboard,
    simulate_anisotropic_ising
)
from src.hysteresis import (
    run_hysteresis_loop,
    run_temperature_dependence,
    run_sweep_rate_dependence,
    simulate_nucleation_relaxation,
    calculate_coercive_field
)
from src.quantum_vmc import (
    exact_diagonalization_tfim,
    vmc_sampler_tfim,
    optimize_tfim_parameters,
    scan_quantum_phase_transition
)

# Page configuration
st.set_page_config(
    page_title="PH5730: Classical & Quantum Monte Carlo Physics",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for dark glassmorphism aesthetic
st.markdown("""
<style>
    .main {
        background-color: #0b0f19;
        color: #f1f5f9;
    }
    .metric-card {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.7), rgba(15, 23, 42, 0.8));
        border: 1px solid rgba(56, 189, 248, 0.2);
        border-radius: 12px;
        padding: 16px 20px;
        backdrop-filter: blur(10px);
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
        margin-bottom: 12px;
    }
    .metric-title {
        color: #94a3b8;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-value {
        color: #38bdf8;
        font-size: 1.8rem;
        font-weight: 700;
    }
    .highlight-pill {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.8rem;
        font-weight: 600;
        background: rgba(56, 189, 248, 0.15);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.3);
    }
</style>
""", unsafe_allow_html=True)

# Sidebar navigation
st.sidebar.image("https://raw.githubusercontent.com/sumant-here/PH5730/main/results/quantum_phase_transition.png" if os.path.exists("results/quantum_phase_transition.png") else "", use_container_width=True)
st.sidebar.title("⚛️ PH5730 Simulation Portal")
st.sidebar.markdown("**Monte Carlo Simulations of Classical and Quantum Spin Systems**")
st.sidebar.markdown("*Author:* **Sumanta Pradhan (EP23B030)**")

tab_choice = st.sidebar.radio(
    "Navigation Menu",
    [
        "🔬 Classical 2D Anisotropic Ising",
        "🧲 Magnetic Hysteresis & Metastability",
        "⚛️ Quantum Transverse Field Ising (VMC)",
        "🎲 Continuous Metropolis & Oscillator",
        "📑 Reports & Academic Documentation"
    ]
)

st.sidebar.divider()
st.sidebar.markdown("""
**Repository & Resources:**
- [GitHub Repository](https://github.com/sumant-here/PH5730)
- Course: **PH5730 - Computational Physics**
""")


# ==========================================
# TAB 1: Classical 2D Anisotropic Ising
# ==========================================
if tab_choice == "🔬 Classical 2D Anisotropic Ising":
    st.title("🔬 Classical 2D Anisotropic Ising Model")
    st.markdown("""
    Explore thermal phase transitions in a two-dimensional rectangular lattice with directional anisotropic couplings:
    $$H = -J_x \\sum_{\\langle i, j \\rangle_x} s_{i,j} s_{i+1,j} - J_y \\sum_{\\langle i, j \\rangle_y} s_{i,j} s_{i,j+1} - h \\sum_{i,j} s_{i,j}$$
    """)

    col_ctrl1, col_ctrl2, col_ctrl3, col_ctrl4 = st.columns(4)
    with col_ctrl1:
        l_size = st.selectbox("Lattice Size ($L \\times L$)", [16, 32, 64], index=1)
    with col_ctrl2:
        temp_val = st.slider("Temperature ($T$)", min_value=0.2, max_value=3.5, value=0.95, step=0.05)
    with col_ctrl3:
        jx_val = st.slider("Spatial Coupling ($J_x$)", min_value=0.1, max_value=2.0, value=1.0, step=0.1)
    with col_ctrl4:
        jy_val = st.slider("Time-like Coupling ($J_y$)", min_value=0.01, max_value=1.5, value=0.1, step=0.05)

    tc_exact = solve_onsager_tc(jx_val, jy_val)

    # Metric Row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class="metric-card"><div class="metric-title">Onsager Exact $T_c$</div><div class="metric-value">{tc_exact:.4f}</div></div>""", unsafe_allow_html=True)
    with c2:
        phase_status = "Ferromagnetic (Ordered)" if temp_val < tc_exact else "Paramagnetic (Disordered)"
        status_color = "#10b981" if temp_val < tc_exact else "#f59e0b"
        st.markdown(f"""<div class="metric-card"><div class="metric-title">Current Phase ($T={temp_val}$)</div><div class="metric-value" style="color: {status_color}; font-size: 1.2rem;">{phase_status}</div></div>""", unsafe_allow_html=True)
    with c3:
        aniso_ratio = jx_val / jy_val
        st.markdown(f"""<div class="metric-card"><div class="metric-title">Anisotropy Ratio $J_x / J_y$</div><div class="metric-value">{aniso_ratio:.1f}</div></div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""<div class="metric-card"><div class="metric-title">Total Spins ($N = L^2$)</div><div class="metric-value">{l_size * l_size}</div></div>""", unsafe_allow_html=True)

    col_sim1, col_sim2 = st.columns([1.1, 1])

    with col_sim1:
        st.subheader("Interactive 2D Spin Lattice")
        if st.button("🔄 Run 1000 Monte Carlo Sweeps at Selected $T$"):
            rng = np.random.default_rng(42)
            spins = rng.choice([-1, 1], size=(l_size, l_size)).astype(np.int8)
            x_idx, y_idx = np.indices((l_size, l_size))
            black = (x_idx + y_idx) % 2 == 0
            white = ~black

            for _ in range(1000):
                update_sublattice_checkerboard(spins, black, temp_val, jx_val, jy_val, 0.0, rng)
                update_sublattice_checkerboard(spins, white, temp_val, jx_val, jy_val, 0.0, rng)

            fig_lat = px.imshow(
                spins,
                color_continuous_scale=[[0, "#3b82f6"], [1, "#f43f5e"]],
                labels=dict(color="Spin"),
                title=f"Spin Lattice ($L={l_size}, T={temp_val}, J_x={jx_val}, J_y={jy_val}$)"
            )
            fig_lat.update_layout(template="plotly_dark", height=420)
            st.plotly_chart(fig_lat, use_container_width=True)
        else:
            st.info("Click the button above to equilibrate and display the 2D spin lattice at the selected temperature and coupling parameters.")
            if os.path.exists("results/specific_heat_anisotropic.png"):
                st.image("results/specific_heat_anisotropic.png", caption="Anisotropic 2D Ising Specific Heat & Onsager Critical Line", use_container_width=True)

    with col_sim2:
        st.subheader("Theoretical Onsager Critical Curve")
        jy_array = np.linspace(0.01, 1.5, 60)
        tc_curve = [solve_onsager_tc(1.0, jy_i) for jy_i in jy_array]

        fig_onsager = go.Figure()
        fig_onsager.add_trace(go.Scatter(
            x=jy_array, y=tc_curve, mode='lines', line=dict(color='#38bdf8', width=3),
            name='Exact Onsager $T_c(J_y)$ ($J_x=1.0$)'
        ))
        fig_onsager.add_trace(go.Scatter(
            x=[jy_val], y=[tc_exact], mode='markers',
            marker=dict(size=12, color='#f43f5e', symbol='diamond'),
            name=f'Current Setting ($J_y={jy_val}, T_c={tc_exact:.3f}$)'
        ))
        fig_onsager.update_layout(
            template="plotly_dark",
            title="Exact Critical Temperature $T_c$ vs Anisotropy $J_y$",
            xaxis_title="Coupling $J_y$ (with $J_x = 1.0$)",
            yaxis_title="Critical Temperature $T_c$",
            height=420
        )
        st.plotly_chart(fig_onsager, use_container_width=True)


# ==========================================
# TAB 2: Magnetic Hysteresis & Metastability
# ==========================================
elif tab_choice == "🧲 Magnetic Hysteresis & Metastability":
    st.title("🧲 Magnetic Hysteresis, Metastability & Domain Dynamics")
    st.markdown("""
    Explore dynamic hysteresis loops under time-dependent magnetic field sweeps ($h: +2.0 \\to -2.0 \\to +2.0$),
    coercive field dependence ($|h_c|$), and droplet nucleation during field reversal ($h = -0.8$).
    """)

    col_h1, col_h2, col_h3 = st.columns(3)
    with col_h1:
        st.markdown(f"""<div class="metric-card"><div class="metric-title">Coercive Field at $T=1.5$</div><div class="metric-value">|h_c| ≈ 0.25</div></div>""", unsafe_allow_html=True)
    with col_h2:
        st.markdown(f"""<div class="metric-card"><div class="metric-title">Equilibration Sweeps</div><div class="metric-value">2000 MCS</div></div>""", unsafe_allow_html=True)
    with col_h3:
        st.markdown(f"""<div class="metric-card"><div class="metric-title">Lattice Dimension</div><div class="metric-value">64 × 64 (4096 spins)</div></div>""", unsafe_allow_html=True)

    h_subtab1, h_subtab2, h_subtab3 = st.tabs(["🔄 Hysteresis Loop & Coercivity", "🌡️ Temperature & Rate Dependence", "💥 Nucleation & Domain Growth"])

    with h_subtab1:
        col_l1, col_l2 = st.columns([1, 1])
        with col_l1:
            if os.path.exists("results/hysteresis_loop.png"):
                st.image("results/hysteresis_loop.png", caption="Simulated Dynamic Hysteresis Loop ($L=64, T=1.5$)", use_container_width=True)
        with col_l2:
            st.markdown("""
            ### Physical Findings:
            1. **Metastable States:** Starting from $m \\approx +1$, the system maintains positive magnetization even when the field reverses to $h < 0$.
            2. **Rapid Avalanche Reversal:** At the coercive field $|h_c| \\approx 0.25$, thermal fluctuations overcome the droplet nucleation free energy barrier, causing a rapid macroscopic magnetization flip.
            3. **Symmetry:** The reverse sweep ($-2.0 \\to +2.0$) produces a symmetric zero crossing near $h \\approx +0.20$.
            """)

    with h_subtab2:
        col_t1, col_t2 = st.columns(2)
        with col_t1:
            if os.path.exists("results/hysteresis_vs_temperature.png"):
                st.image("results/hysteresis_vs_temperature.png", caption="Temperature Dependence ($T = 1.0, 1.5, 2.0, 2.5$)", use_container_width=True)
            st.markdown("**Temperature Effect:** As $T \\to T_c$, thermal fluctuations narrow the hysteresis loop. For $T > T_c = 2.269$, hysteresis completely vanishes.")
        with col_t2:
            if os.path.exists("results/sweep_rate_dependence.png"):
                st.image("results/sweep_rate_dependence.png", caption="Sweep Rate Dependence (100 vs 1000 MCS/step)", use_container_width=True)
            st.markdown("**Sweep Rate Effect:** Fast sweeps ($100\\text{ MCS}$) do not allow enough relaxation time, resulting in a broader dynamic hysteresis loop compared to slow sweeps ($1000\\text{ MCS}$).")

    with h_subtab3:
        col_n1, col_n2 = st.columns([1, 1.2])
        with col_n1:
            if os.path.exists("results/relaxation_field_reversal.png"):
                st.image("results/relaxation_field_reversal.png", caption="Magnetization Relaxation $m(t)$ after $h = -0.8$", use_container_width=True)
        with col_n2:
            if os.path.exists("results/spin_configuration_relaxation.png"):
                st.image("results/spin_configuration_relaxation.png", caption="Spin Domain Snapshots: Metastable -> Avalanche -> Equilibrium", use_container_width=True)


# ==========================================
# TAB 3: Quantum TFIM VMC
# ==========================================
elif tab_choice == "⚛️ Quantum Transverse Field Ising (VMC)":
    st.title("⚛️ Quantum Transverse Field Ising Model (VMC)")
    st.markdown("""
    Study quantum critical phenomena in the 1D Transverse Field Ising Model:
    $$H = -J \\sum_{i=1}^N \\sigma_i^z \\sigma_{i+1}^z - h_x \\sum_{i=1}^N \\sigma_i^x$$
    with the parameterized Jastrow variational trial state:
    $$\\psi(S) = \\exp\\left(\\alpha \\sum_{i=1}^N s_i s_{i+1} + \\beta \\sum_{i=1}^N s_i\\right)$$
    """)

    col_q1, col_q2 = st.columns(2)
    with col_q1:
        if os.path.exists("results/vmc_vs_exact_diagonalization.png"):
            st.image("results/vmc_vs_exact_diagonalization.png", caption="Ground State Energy: VMC vs Exact Diagonalization ($N=10$)", use_container_width=True)
    with col_q2:
        if os.path.exists("results/quantum_phase_transition.png"):
            st.image("results/quantum_phase_transition.png", caption="Quantum Phase Transition Order Parameter $\\langle |m_z| \\rangle$ vs $h_x/J$", use_container_width=True)

    st.subheader("Exact Diagonalization Solver ($N \\le 12$)")
    col_ed1, col_ed2 = st.columns(2)
    with col_ed1:
        n_spins_ed = st.slider("Number of Quantum Spins ($N$)", min_value=4, max_value=12, value=8, step=2)
        hx_ed = st.slider("Transverse Field ($h_x / J$)", min_value=0.0, max_value=3.0, value=1.0, step=0.1)
    with col_ed2:
        e0_val, _, mz_val = exact_diagonalization_tfim(n_spins=n_spins_ed, j=1.0, hx=hx_ed)
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Ground State Energy per Spin $E_0 / N$</div>
            <div class="metric-value">{e0_val:.6f}</div>
        </div>
        <div class="metric-card">
            <div class="metric-title">Quantum Order Parameter $\\langle |m_z| \\rangle$</div>
            <div class="metric-value">{mz_val:.6f}</div>
        </div>
        """, unsafe_allow_html=True)


# ==========================================
# TAB 4: Continuous Metropolis & Oscillator
# ==========================================
elif tab_choice == "🎲 Continuous Metropolis & Oscillator":
    st.title("🎲 Continuous Metropolis & Anharmonic Oscillator VMC")
    st.markdown("""
    Explore continuous MCMC sampling, step-size acceptance calibration, Central Limit Theorem scaling, and the **Zero-Variance Principle**:
    $$\\mathrm{Var}(E_L) \\to 0 \\quad \\text{as } \\psi \\to \\psi_{\\text{exact}}$$
    """)

    c_m1, c_m2, c_m3 = st.columns(3)
    with c_m1:
        if os.path.exists("results/acceptance_vs_delta.png"):
            st.image("results/acceptance_vs_delta.png", caption="Acceptance vs Step Size $\\delta$ (Optimal $\\approx 50\\%$)", use_container_width=True)
    with c_m2:
        if os.path.exists("results/clt_verification.png"):
            st.image("results/clt_verification.png", caption="Central Limit Theorem: $\\mathrm{SE} \\propto 1/\\sqrt{N}$", use_container_width=True)
    with c_m3:
        if os.path.exists("results/zero_variance_optimization.png"):
            st.image("results/zero_variance_optimization.png", caption="Zero-Variance Optimization over $\\alpha$", use_container_width=True)


# ==========================================
# TAB 5: Reports & Documentation
# ==========================================
elif tab_choice == "📑 Reports & Academic Documentation":
    st.title("📑 Reports, Notebooks & Documentation")
    st.markdown("""
    Download and inspect complete academic PDF reports and verified Jupyter Notebooks.
    """)

    col_rep1, col_rep2, col_rep3 = st.columns(3)

    with col_rep1:
        st.markdown("### 📘 Quiz 1: Continuous VMC")
        if os.path.exists("reports/quiz1_metropolis_vmc.pdf"):
            with open("reports/quiz1_metropolis_vmc.pdf", "rb") as f:
                st.download_button("📥 Download Quiz 1 Report (PDF)", f, file_name="quiz1_metropolis_vmc.pdf", mime="application/pdf")
        if os.path.exists("notebooks/01_continuous_metropolis_vmc.ipynb"):
            with open("notebooks/01_continuous_metropolis_vmc.ipynb", "rb") as f:
                st.download_button("📓 Download Notebook 1", f, file_name="01_continuous_metropolis_vmc.ipynb", mime="application/json")

    with col_rep2:
        st.markdown("### 📕 Quiz 2: Magnetic Hysteresis")
        if os.path.exists("reports/quiz2_magnetic_hysteresis.pdf"):
            with open("reports/quiz2_magnetic_hysteresis.pdf", "rb") as f:
                st.download_button("📥 Download Quiz 2 Report (PDF)", f, file_name="quiz2_magnetic_hysteresis.pdf", mime="application/pdf")
        if os.path.exists("notebooks/03_magnetic_hysteresis_metastability.ipynb"):
            with open("notebooks/03_magnetic_hysteresis_metastability.ipynb", "rb") as f:
                st.download_button("📓 Download Notebook 3", f, file_name="03_magnetic_hysteresis_metastability.ipynb", mime="application/json")

    with col_rep3:
        st.markdown("### 📗 End-Sem: Quantum TFIM & Anisotropic")
        if os.path.exists("reports/endsem_quantum_ising_vmc.pdf"):
            with open("reports/endsem_quantum_ising_vmc.pdf", "rb") as f:
                st.download_button("📥 Download End-Sem Report (PDF)", f, file_name="endsem_quantum_ising_vmc.pdf", mime="application/pdf")
        if os.path.exists("notebooks/04_quantum_ising_tfim_vmc.ipynb"):
            with open("notebooks/04_quantum_ising_tfim_vmc.ipynb", "rb") as f:
                st.download_button("📓 Download Notebook 4", f, file_name="04_quantum_ising_tfim_vmc.ipynb", mime="application/json")
