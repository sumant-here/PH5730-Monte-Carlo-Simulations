# ⚛️ Monte Carlo Simulation of Classical and Quantum Spin Systems

[![Live Demo](https://img.shields.io/badge/Live_Simulation-GitHub_Pages-38bdf8?style=for-the-badge&logo=googlechrome&logoColor=white)](https://sumant-here.github.io/PH5730-Monte-Carlo-Simulations/)
[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Course](https://img.shields.io/badge/Course-PH5730_Computational_Physics-10b981?style=for-the-badge)](https://www.iitm.ac.in/)
[![Author](https://img.shields.io/badge/Author-Sumanta_Pradhan_(EP23B030)-a855f7?style=for-the-badge)](https://github.com/sumant-here)

> **An advanced computational physics research suite and interactive web simulation platform investigating classical and quantum phase transitions, dynamic magnetic hysteresis, metastability, and Variational Monte Carlo (VMC) techniques.**

---

## 🌟 Interactive Web Simulation Portal

Experience the simulations live in your browser:
👉 **[Launch Live Simulation Portal](https://sumant-here.github.io/PH5730-Monte-Carlo-Simulations/)**

### ✨ Web Portal Capabilities:
* 🖥️ **60 FPS 2D Spin Lattice Simulator:** Live Metropolis updates on $32\times32$, $48\times48$, and $64\times64$ lattices with customizable cyber-quantum color palettes.
* 🎛️ **Real-Time Physics Tuning:** Sliders for Temperature ($T$), Directional Couplings ($J_x, J_y$), and External Magnetic Field ($h$).
* 📈 **Live Hysteresis Loop Tracer:** Dynamic back-and-forth field sweeps ($h: +2.0 \to -2.0 \to +2.0$) with real-time coercive field ($|h_c|$) extraction.
* 💥 **Metastable Droplet Avalanche Visualizer:** Step-by-step relaxation player capturing sub-critical nucleation, critical droplet growth, and equilibrium reversal.
* ⚛️ **Quantum TFIM Explorer:** Interactive Jastrow variational parameter ($\alpha$) optimization, Zero-Variance Principle demonstrator ($\mathrm{Var}(E_L) \to 0$), and Exact Diagonalization comparison.
* 📐 **LaTeX Theory Hub:** Mathematical formulations, Onsager exact solutions, and detailed balance derivations rendered with KaTeX.

---

## 🔬 Scientific Research Pillars

```mermaid
graph TD
    A[PH5730: Monte Carlo Spin Systems] --> B[1. Continuous Metropolis & VMC]
    A --> C[2. 2D Anisotropic Classical Ising]
    A --> D[3. Magnetic Hysteresis & Metastability]
    A --> E[4. Quantum TFIM & Variational MC]

    B --> B1[Step-size Calibration ~50%]
    B --> B2[Autocorrelation & CLT 1/√N]
    B --> B3[Zero-Variance Principle Var=0]

    C --> C1[Checkerboard Metropolis]
    C --> C2[Specific Heat Peak Cv]
    C --> C3[Onsager Exact Tc = 0.906]

    D --> D1[Dynamic Field Sweeps +2 to -2]
    D --> D2[Coercive Field |hc| ≈ 0.25]
    D --> D3[Domain Nucleation & Avalanche]

    E --> E1[2-Parameter Jastrow Ansatz]
    E --> E2[Local Energy EL Derivation]
    E --> E3[Quantum Critical Point hx/J = 1]
```

---

## 📊 Key Physical Results & Formulations

### 1. 2D Classical Anisotropic Ising Model
$$H = -J_x \sum_{\langle i,j \rangle_x} s_{i,j} s_{i+1,j} - J_y \sum_{\langle i,j \rangle_y} s_{i,j} s_{i,j+1} - h \sum_{i,j} s_{i,j}$$

* **Coupling Constants:** Spatial $J_x = 1.0$, Imaginary-Time $J_y = 0.1$.
* **Onsager Analytical Critical Temperature:**
  $$\sinh\left(\frac{2 J_x}{T_c}\right) \sinh\left(\frac{2 J_y}{T_c}\right) = 1 \implies T_c^{\text{exact}} \approx 0.9064$$
* **Numerical Simulation:** Measured specific heat peak on $32\times32$ lattice at $T_c \approx 0.950$ (finite-size rounding).

| Observable | Simulated ($32\times32$) | Analytical Onsager / Exact | Notes |
| :--- | :---: | :---: | :--- |
| **Critical Temp $T_c$** | $\approx 0.950$ | $0.9064$ | Finite-size shift $\Delta T \propto L^{-1/\nu}$ |
| **Isotropic $T_c$ ($J_x=J_y$)** | $\approx 2.27$ | $2.2692$ | Standard 2D Ising limit |

---

### 2. Magnetic Hysteresis & Non-Equilibrium Dynamics
$$H = -J \sum_{\langle i,j \rangle} s_i s_j - h(t) \sum_i s_i$$

* **Coercive Field:** $|h_c| \approx 0.250$ at $T = 1.5$.
* **Thermal Narrowing:** Hysteresis area shrinks smoothly as $T \to T_c = 2.269$ and vanishes completely in the paramagnetic phase ($T = 2.5$).
* **Dynamic Broadening:** Fast sweeps ($100\text{ MCS/step}$) exhibit wider loops than near-equilibrium slow sweeps ($1000\text{ MCS/step}$).
* **Droplet Nucleation Regime ($h = -0.8$):**
  1. *Metastable Plateau ($t < 10\text{ MCS}$):* System trapped in false vacuum with $m \approx +1$.
  2. *Avalanche Decay ($t \approx 18\text{ MCS}$):* Nucleus exceeds critical droplet radius $R_c = \sigma / (2|h|)$, triggering rapid collapse.
  3. *Reversed Ground State ($t > 50\text{ MCS}$):* Magnetization settles into new equilibrium ($m \approx -1$).

---

### 3. Quantum Transverse Field Ising Model (TFIM) via VMC
$$\hat{H} = -J \sum_{i=1}^N \sigma_i^z \sigma_{i+1}^z - h_x \sum_{i=1}^N \sigma_i^x$$

* **Jastrow Wavefunction Ansatz:**
  $$\psi(S) = \exp\left(\alpha \sum_{i=1}^N s_i s_{i+1} + \beta \sum_{i=1}^N s_i\right)$$
* **Local Energy Formula:**
  $$E_L(S) = -J \sum_{i=1}^N s_i s_{i+1} - h_x \sum_{i=1}^N \exp\left(-2 s_i [\alpha(s_{i-1} + s_{i+1}) + \beta]\right)$$
* **Quantum Phase Transition:** Order parameter $\langle |m_z| \rangle$ drops sharply at the quantum critical point $h_x / J = 1.0$, transitioning from ferromagnetic order to quantum paramagnetism.

---

### 4. Continuous Metropolis & Zero-Variance Principle
* **1D Anharmonic Oscillator:** $H = -\frac{1}{2}\frac{d^2}{dx^2} + \frac{1}{2}x^2 + \lambda x^4$.
* **Zero-Variance Principle:** For an exact eigenstate, $H\psi = E\psi \implies E_L(x) = E_0 = \text{const} \implies \mathrm{Var}(E_L) \equiv 0$.
* **Central Limit Theorem:** Verified statistical uncertainty decay $\mathrm{SE}(\langle E \rangle) \propto 1/\sqrt{N}$.

---

## 📁 Repository Structure

```text
PH5730/
├── .github/
│   └── workflows/
│       └── deploy.yml                   # Automated GitHub Pages CI/CD workflow
├── notebooks/
│   ├── 01_continuous_metropolis_vmc.ipynb
│   ├── 02_classical_anisotropic_ising.ipynb
│   ├── 03_magnetic_hysteresis_metastability.ipynb
│   └── 04_quantum_ising_tfim_vmc.ipynb
├── src/
│   ├── __init__.py
│   ├── continuous_vmc.py                # 1D MCMC, Anharmonic VMC & CLT
│   ├── classical_ising.py               # 2D Anisotropic Ising Checkerboard MCMC
│   ├── hysteresis.py                    # Non-equilibrium Field Sweeps & Nucleation
│   ├── quantum_vmc.py                   # Quantum TFIM, Jastrow VMC & Exact Diag
│   └── generate_results.py              # Publication-grade plot generator
├── reports/
│   ├── quiz1_metropolis_vmc.pdf         # Quiz 1 Full Report
│   ├── quiz2_magnetic_hysteresis.pdf    # Quiz 2 Full Report
│   └── endsem_quantum_ising_vmc.pdf     # End-Sem Full Report
├── results/                             # Generated High-Resolution Figures
│   ├── acceptance_vs_delta.png
│   ├── clt_verification.png
│   ├── hysteresis_loop.png
│   ├── hysteresis_vs_temperature.png
│   ├── sweep_rate_dependence.png
│   ├── relaxation_field_reversal.png
│   ├── spin_configuration_relaxation.png
│   ├── specific_heat_anisotropic.png
│   ├── quantum_phase_transition.png
│   ├── vmc_vs_exact_diagonalization.png
│   └── zero_variance_optimization.png
├── tests/
│   └── test_physics.py                  # Pytest verification suite
├── docs/                                # GitHub Pages Static Build
│   ├── index.html
│   ├── style.css
│   └── app.js
├── index.html                           # Standalone Web Simulation Portal
├── style.css                            # Modern Cyber-Quantum Dark Styling
├── app.js                               # Real-Time Web Simulation Engine
├── streamlit_app.py                     # Streamlit Cloud Web Application
├── requirements.txt                     # Dependencies
└── pyproject.toml                       # Python Packaging Configuration
```

---

## 🚀 Getting Started & Local Execution

### 1. Clone the Repository
```bash
git clone https://github.com/sumant-here/PH5730.git
cd PH5730
```

### 2. Set Up Virtual Environment & Install Dependencies
```bash
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Run Unit Tests
```bash
pytest -v tests/
```

### 4. Launch Interactive Web Portal (Local Server)
```bash
python -m http.server 8000
```
Open [http://localhost:8000](http://localhost:8000) in your browser.

### 5. Launch Streamlit Application
```bash
streamlit run streamlit_app.py
```

### 6. Run Jupyter Notebooks
```bash
jupyter notebook notebooks/
```

---

## 🌐 Deployment Instructions

### A. GitHub Pages (Automated Deployment)
This repository includes a pre-configured GitHub Actions workflow in [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml).
1. Push this repository to GitHub.
2. In your repository settings, navigate to **Settings** $\to$ **Pages**.
3. Under **Build and deployment** $\to$ **Source**, select **GitHub Actions**.
4. The site will automatically build and deploy to:
   `https://<username>.github.io/PH5730/`

### B. Streamlit Community Cloud (1-Click)
1. Go to [share.streamlit.io](https://share.streamlit.io/).
2. Select your repository `PH5730`.
3. Set the Main file path to `streamlit_app.py`.
4. Click **Deploy**!

---

## 🎓 Academic Information & Citation

* **Course:** PH5730 — Computational Physics
* **Institution:** Indian Institute of Technology Madras (IIT Madras)
* **Author:** Sumanta Pradhan (Roll No: `EP23B030`)
* **Repository:** [https://github.com/sumant-here/PH5730-Monte-Carlo-Simulations](https://github.com/sumant-here/PH5730-Monte-Carlo-Simulations)

---

## 📜 License
This project is licensed under the MIT License - see the LICENSE file for details.
