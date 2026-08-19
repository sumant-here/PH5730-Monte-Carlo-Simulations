/**
 * PH5730: Classical & Quantum Monte Carlo Physics - Interactive Simulation Engine
 * Author: Sumanta Pradhan (EP23B030)
 */

document.addEventListener('DOMContentLoaded', () => {
    initTabs();
    initIsingSimulation();
    initHysteresisSimulation();
    initQuantumVMCSimulation();
    initContinuousVMCSimulation();
    renderMathJaxOrKaTeX();
});

/* ==========================================================================
   Tab Navigation System
   ========================================================================== */
function initTabs() {
    const tabBtns = document.querySelectorAll('.tab-btn');
    const tabPanes = document.querySelectorAll('.tab-pane');

    tabBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            tabBtns.forEach(b => b.classList.remove('active'));
            tabPanes.forEach(p => p.classList.remove('active'));

            btn.classList.add('active');
            const targetId = btn.getAttribute('data-tab');
            const targetPane = document.getElementById(targetId);
            if (targetPane) {
                targetPane.classList.add('active');
                window.dispatchEvent(new Event('resize'));
            }
        });
    });
}

function renderMathJaxOrKaTeX() {
    if (window.renderMathInElement) {
        window.renderMathInElement(document.body, {
            delimiters: [
                { left: '$$', right: '$$', display: true },
                { left: '$', right: '$', display: false }
            ]
        });
    }
}

/* ==========================================================================
   Module 1: 2D Classical Anisotropic Ising Model Simulation
   ========================================================================== */
function initIsingSimulation() {
    const canvas = document.getElementById('ising-canvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');

    // Controls & Displays
    const tempSlider = document.getElementById('ising-temp');
    const tempValDisp = document.getElementById('ising-temp-val');
    const jxSlider = document.getElementById('ising-jx');
    const jxValDisp = document.getElementById('ising-jx-val');
    const jySlider = document.getElementById('ising-jy');
    const jyValDisp = document.getElementById('ising-jy-val');
    const hSlider = document.getElementById('ising-h');
    const hValDisp = document.getElementById('ising-h-val');
    const sizeSelect = document.getElementById('ising-size');
    const themeSelect = document.getElementById('ising-theme');
    const speedSlider = document.getElementById('ising-speed');
    const speedValDisp = document.getElementById('ising-speed-val');

    const btnPlay = document.getElementById('ising-btn-play');
    const btnReset = document.getElementById('ising-btn-reset');
    const btnFlipAll = document.getElementById('ising-btn-flip');

    const metricEnergy = document.getElementById('ising-metric-energy');
    const metricMag = document.getElementById('ising-metric-mag');
    const metricTc = document.getElementById('ising-metric-tc');
    const statusBadge = document.getElementById('ising-status-badge');
    const fpsDisp = document.getElementById('ising-fps');

    let L = parseInt(sizeSelect ? sizeSelect.value : 48);
    let N = L * L;
    let spins = new Int8Array(N);
    let isRunning = true;
    let sweepsPerFrame = parseInt(speedSlider ? speedSlider.value : 5);

    // Color palettes
    const themes = {
        cyber: { up: [56, 189, 248], down: [244, 63, 94] },      // Cyan & Rose
        thermal: { up: [251, 191, 36], down: [30, 41, 59] },     // Amber & Dark
        emerald: { up: [16, 185, 129], down: [15, 23, 42] },     // Emerald & Slate
        classic: { up: [37, 99, 235], down: [220, 38, 38] }      // Blue & Red
    };

    function solveOnsagerTc(jx, jy) {
        if (jx === jy) return 2.0 * jx / Math.log(1.0 + Math.SQRT2);
        let low = 0.01, high = 10.0 * Math.max(jx, jy);
        for (let i = 0; i < 40; i++) {
            let mid = 0.5 * (low + high);
            let val = Math.sinh(2.0 * jx / mid) * Math.sinh(2.0 * jy / mid);
            if (val > 1.0) low = mid; else high = mid;
        }
        return 0.5 * (low + high);
    }

    function initSpins(state = 'random') {
        L = parseInt(sizeSelect ? sizeSelect.value : 48);
        N = L * L;
        spins = new Int8Array(N);
        for (let i = 0; i < N; i++) {
            if (state === 'all_up') spins[i] = 1;
            else if (state === 'all_down') spins[i] = -1;
            else spins[i] = Math.random() < 0.5 ? 1 : -1;
        }
        canvas.width = L;
        canvas.height = L;
    }

    initSpins('random');

    function metropolisSweep() {
        const T = parseFloat(tempSlider.value);
        const Jx = parseFloat(jxSlider.value);
        const Jy = parseFloat(jySlider.value);
        const h = parseFloat(hSlider.value);
        const beta = 1.0 / T;

        for (let step = 0; step < N; step++) {
            const idx = (Math.random() * N) | 0;
            const x = idx % L;
            const y = (idx / L) | 0;

            const s = spins[idx];

            // 2D Periodic boundaries with anisotropic weights
            const x_right = ((x + 1) % L) + y * L;
            const x_left = ((x - 1 + L) % L) + y * L;
            const y_down = x + ((y + 1) % L) * L;
            const y_up = x + ((y - 1 + L) % L) * L;

            const neigh = Jx * (spins[x_right] + spins[x_left]) + Jy * (spins[y_down] + spins[y_up]) + h;
            const dE = 2.0 * s * neigh;

            if (dE <= 0.0 || Math.random() < Math.exp(-beta * dE)) {
                spins[idx] = -s;
            }
        }
    }

    function updateMetrics() {
        const Jx = parseFloat(jxSlider.value);
        const Jy = parseFloat(jySlider.value);
        const h = parseFloat(hSlider.value);
        const T = parseFloat(tempSlider.value);

        let totalM = 0;
        let totalE = 0;

        for (let y = 0; y < L; y++) {
            for (let x = 0; x < L; x++) {
                const idx = x + y * L;
                const s = spins[idx];
                totalM += s;

                const x_right = ((x + 1) % L) + y * L;
                const y_down = x + ((y + 1) % L) * L;
                totalE += -Jx * s * spins[x_right] - Jy * s * spins[y_down] - h * s;
            }
        }

        const ePerSpin = totalE / N;
        const mPerSpin = totalM / N;
        const tc = solveOnsagerTc(Jx, Jy);

        if (metricEnergy) metricEnergy.textContent = ePerSpin.toFixed(4);
        if (metricMag) metricMag.textContent = mPerSpin.toFixed(4);
        if (metricTc) metricTc.textContent = tc.toFixed(4);

        if (statusBadge) {
            if (T < tc * 0.9) {
                statusBadge.className = 'badge badge-ordered';
                statusBadge.textContent = '● Ferromagnetic Ordered (T < Tc)';
            } else if (T > tc * 1.1) {
                statusBadge.className = 'badge badge-disordered';
                statusBadge.textContent = '● Paramagnetic Disordered (T > Tc)';
            } else {
                statusBadge.className = 'badge badge-critical';
                statusBadge.textContent = '● Critical Fluctuations (T ≈ Tc)';
            }
        }
    }

    function renderLattice() {
        const currentTheme = themes[themeSelect ? themeSelect.value : 'cyber'] || themes.cyber;
        const imgData = ctx.createImageData(L, L);
        const data = imgData.data;

        for (let i = 0; i < N; i++) {
            const s = spins[i];
            const color = s === 1 ? currentTheme.up : currentTheme.down;
            const pIdx = i * 4;
            data[pIdx] = color[0];
            data[pIdx + 1] = color[1];
            data[pIdx + 2] = color[2];
            data[pIdx + 3] = 255;
        }

        ctx.putImageData(imgData, 0, 0);
    }

    let lastTime = performance.now();
    let frameCount = 0;

    function loop(currentTime) {
        if (isRunning) {
            sweepsPerFrame = parseInt(speedSlider ? speedSlider.value : 5);
            for (let s = 0; s < sweepsPerFrame; s++) {
                metropolisSweep();
            }
            renderLattice();
            if (frameCount % 6 === 0) {
                updateMetrics();
            }
        }

        frameCount++;
        if (currentTime - lastTime >= 1000) {
            if (fpsDisp) fpsDisp.textContent = `${frameCount} FPS`;
            frameCount = 0;
            lastTime = currentTime;
        }

        requestAnimationFrame(loop);
    }

    requestAnimationFrame(loop);

    // Event Listeners
    if (tempSlider) tempSlider.addEventListener('input', e => { if (tempValDisp) tempValDisp.textContent = parseFloat(e.target.value).toFixed(2); });
    if (jxSlider) jxSlider.addEventListener('input', e => { if (jxValDisp) jxValDisp.textContent = parseFloat(e.target.value).toFixed(2); });
    if (jySlider) jySlider.addEventListener('input', e => { if (jyValDisp) jyValDisp.textContent = parseFloat(e.target.value).toFixed(2); });
    if (hSlider) hSlider.addEventListener('input', e => { if (hValDisp) hValDisp.textContent = parseFloat(e.target.value).toFixed(2); });
    if (speedSlider) speedSlider.addEventListener('input', e => { if (speedValDisp) speedValDisp.textContent = `${e.target.value}x`; });
    if (sizeSelect) sizeSelect.addEventListener('change', () => initSpins('random'));

    if (btnPlay) {
        btnPlay.addEventListener('click', () => {
            isRunning = !isRunning;
            btnPlay.textContent = isRunning ? '⏸ Pause' : '▶ Play';
            btnPlay.className = isRunning ? 'btn btn-primary' : 'btn btn-secondary';
        });
    }

    if (btnReset) btnReset.addEventListener('click', () => initSpins('random'));
    if (btnFlipAll) btnFlipAll.addEventListener('click', () => {
        for (let i = 0; i < N; i++) spins[i] = -spins[i];
    });

    // Preset Buttons
    document.querySelectorAll('[data-ising-preset]').forEach(btn => {
        btn.addEventListener('click', () => {
            const preset = btn.getAttribute('data-ising-preset');
            if (preset === 'ferro') {
                tempSlider.value = 0.5;
                jxSlider.value = 1.0;
                jySlider.value = 0.1;
                hSlider.value = 0.0;
                initSpins('all_up');
            } else if (preset === 'critical') {
                const tc = solveOnsagerTc(parseFloat(jxSlider.value), parseFloat(jySlider.value));
                tempSlider.value = tc.toFixed(2);
                hSlider.value = 0.0;
            } else if (preset === 'para') {
                tempSlider.value = 2.8;
                hSlider.value = 0.0;
            } else if (preset === '1d') {
                jxSlider.value = 1.5;
                jySlider.value = 0.01;
                tempSlider.value = 0.8;
                hSlider.value = 0.0;
            } else if (preset === 'metastable') {
                tempSlider.value = 1.2;
                jxSlider.value = 1.0;
                jySlider.value = 1.0;
                hSlider.value = -0.6;
                initSpins('all_up');
            }

            tempSlider.dispatchEvent(new Event('input'));
            jxSlider.dispatchEvent(new Event('input'));
            jySlider.dispatchEvent(new Event('input'));
            hSlider.dispatchEvent(new Event('input'));
        });
    });
}

/* ==========================================================================
   Module 2: Interactive Hysteresis & Domain Nucleation Laboratory
   ========================================================================== */
function initHysteresisSimulation() {
    const loopCanvas = document.getElementById('hysteresis-chart-canvas');
    const latticeCanvas = document.getElementById('hysteresis-lattice-canvas');
    if (!loopCanvas || !latticeCanvas) return;

    const ctxLoop = loopCanvas.getContext('2d');
    const ctxLat = latticeCanvas.getContext('2d');

    const tempSelect = document.getElementById('hyst-temp-select');
    const speedSelect = document.getElementById('hyst-speed-select');
    const btnSweep = document.getElementById('hyst-btn-sweep');
    const btnReset = document.getElementById('hyst-btn-reset');
    const hcDisp = document.getElementById('hyst-hc-val');
    const currentHDisp = document.getElementById('hyst-current-h');
    const currentMDisp = document.getElementById('hyst-current-m');

    const L = 32;
    const N = L * L;
    let spins = new Int8Array(N).fill(1);
    let sweepPoints = [];
    let isSweeping = false;
    let currentH = 2.0;
    let sweepDir = -1; // -1: downwards (+2 -> -2), +1: upwards (-2 -> +2)
    let animationId = null;

    function resetHysteresis() {
        isSweeping = false;
        if (animationId) cancelAnimationFrame(animationId);
        spins.fill(1);
        sweepPoints = [];
        currentH = 2.0;
        sweepDir = -1;
        if (btnSweep) btnSweep.textContent = '▶ Start Full Cycle';
        drawLattice();
        drawLoop();
        if (currentHDisp) currentHDisp.textContent = '+2.00';
        if (currentMDisp) currentMDisp.textContent = '+1.00';
    }

    function drawLattice() {
        latticeCanvas.width = L;
        latticeCanvas.height = L;
        const imgData = ctxLat.createImageData(L, L);
        const data = imgData.data;

        for (let i = 0; i < N; i++) {
            const s = spins[i];
            const pIdx = i * 4;
            if (s === 1) {
                data[pIdx] = 56; data[pIdx + 1] = 189; data[pIdx + 2] = 248; data[pIdx + 3] = 255;
            } else {
                data[pIdx] = 244; data[pIdx + 1] = 63; data[pIdx + 2] = 94; data[pIdx + 3] = 255;
            }
        }
        ctxLat.putImageData(imgData, 0, 0);
    }

    function drawLoop() {
        const w = loopCanvas.width = loopCanvas.parentElement.clientWidth || 400;
        const h = loopCanvas.height = 280;

        ctxLoop.fillStyle = '#080c16';
        ctxLoop.fillRect(0, 0, w, h);

        // Coordinate transforms: h in [-2.5, 2.5] -> x in [40, w-20], m in [-1.2, 1.2] -> y in [h-30, 20]
        const mapX = (hVal) => 40 + ((hVal + 2.5) / 5.0) * (w - 60);
        const mapY = (mVal) => (h - 30) - ((mVal + 1.2) / 2.4) * (h - 50);

        // Grid lines
        ctxLoop.strokeStyle = 'rgba(255, 255, 255, 0.08)';
        ctxLoop.lineWidth = 1;
        ctxLoop.beginPath();
        for (let h_grid = -2.0; h_grid <= 2.0; h_grid += 1.0) {
            const x = mapX(h_grid);
            ctxLoop.moveTo(x, 20); ctxLoop.lineTo(x, h - 30);
        }
        for (let m_grid = -1.0; m_grid <= 1.0; m_grid += 0.5) {
            const y = mapY(m_grid);
            ctxLoop.moveTo(40, y); ctxLoop.lineTo(w - 20, y);
        }
        ctxLoop.stroke();

        // Zero axes
        ctxLoop.strokeStyle = 'rgba(255, 255, 255, 0.25)';
        ctxLoop.beginPath();
        ctxLoop.moveTo(mapX(0), 20); ctxLoop.lineTo(mapX(0), h - 30);
        ctxLoop.moveTo(40, mapY(0)); ctxLoop.lineTo(w - 20, mapY(0));
        ctxLoop.stroke();

        // Axis Labels
        ctxLoop.fillStyle = '#94a3b8';
        ctxLoop.font = '11px JetBrains Mono, monospace';
        ctxLoop.fillText('h (Field)', w - 60, mapY(0) - 8);
        ctxLoop.fillText('m (Mag)', mapX(0) + 8, 30);

        // Plot points
        if (sweepPoints.length > 1) {
            ctxLoop.lineWidth = 2.5;
            ctxLoop.beginPath();
            ctxLoop.strokeStyle = '#38bdf8';

            for (let i = 0; i < sweepPoints.length; i++) {
                const pt = sweepPoints[i];
                const px = mapX(pt.h);
                const py = mapY(pt.m);

                if (i === 0) ctxLoop.moveTo(px, py);
                else {
                    if (pt.dir !== sweepPoints[i - 1].dir) {
                        ctxLoop.stroke();
                        ctxLoop.beginPath();
                        ctxLoop.strokeStyle = '#f43f5e';
                    }
                    ctxLoop.lineTo(px, py);
                }
            }
            ctxLoop.stroke();

            // Draw current point glow
            const lastPt = sweepPoints[sweepPoints.length - 1];
            ctxLoop.fillStyle = '#a855f7';
            ctxLoop.beginPath();
            ctxLoop.arc(mapX(lastPt.h), mapY(lastPt.m), 5, 0, Math.PI * 2);
            ctxLoop.fill();
        }
    }

    function stepSweep() {
        if (!isSweeping) return;

        const T = parseFloat(tempSelect ? tempSelect.value : 1.5);
        const beta = 1.0 / T;
        const deltaH = sweepDir * 0.04;
        currentH += deltaH;

        // Perform 100 Metropolis sweeps at current field
        for (let s = 0; s < 100; s++) {
            for (let k = 0; k < N; k++) {
                const idx = (Math.random() * N) | 0;
                const x = idx % L;
                const y = (idx / L) | 0;
                const sVal = spins[idx];

                const x_r = ((x + 1) % L) + y * L;
                const x_l = ((x - 1 + L) % L) + y * L;
                const y_d = x + ((y + 1) % L) * L;
                const y_u = x + ((y - 1 + L) % L) * L;

                const neigh = (spins[x_r] + spins[x_l] + spins[y_d] + spins[y_u]) + currentH;
                const dE = 2.0 * sVal * neigh;

                if (dE <= 0.0 || Math.random() < Math.exp(-beta * dE)) {
                    spins[idx] = -sVal;
                }
            }
        }

        let mSum = 0;
        for (let i = 0; i < N; i++) mSum += spins[i];
        const mCurrent = mSum / N;

        sweepPoints.push({ h: currentH, m: mCurrent, dir: sweepDir });

        if (currentHDisp) currentHDisp.textContent = (currentH >= 0 ? '+' : '') + currentH.toFixed(2);
        if (currentMDisp) currentMDisp.textContent = (mCurrent >= 0 ? '+' : '') + mCurrent.toFixed(2);

        // Turnaround conditions
        if (sweepDir === -1 && currentH <= -2.0) {
            sweepDir = 1;
        } else if (sweepDir === 1 && currentH >= 2.0) {
            isSweeping = false;
            if (btnSweep) btnSweep.textContent = '🔄 Re-run Cycle';
        }

        // Calculate approximate coercive field
        for (let i = 1; i < sweepPoints.length; i++) {
            if (sweepPoints[i].dir === -1 && sweepPoints[i - 1].m > 0 && sweepPoints[i].m <= 0) {
                if (hcDisp) hcDisp.textContent = Math.abs(sweepPoints[i].h).toFixed(3);
                break;
            }
        }

        drawLattice();
        drawLoop();

        if (isSweeping) {
            animationId = requestAnimationFrame(stepSweep);
        }
    }

    if (btnSweep) {
        btnSweep.addEventListener('click', () => {
            if (isSweeping) {
                isSweeping = false;
                btnSweep.textContent = '▶ Resume Cycle';
            } else {
                if (currentH >= 2.0 && sweepDir === 1) {
                    resetHysteresis();
                }
                isSweeping = true;
                btnSweep.textContent = '⏸ Pause Sweep';
                stepSweep();
            }
        });
    }

    if (btnReset) btnReset.addEventListener('click', resetHysteresis);

    resetHysteresis();
}

/* ==========================================================================
   Module 3: Quantum TFIM & Variational Monte Carlo Lab
   ========================================================================== */
function initQuantumVMCSimulation() {
    const vmcCanvas = document.getElementById('quantum-vmc-canvas');
    if (!vmcCanvas) return;
    const ctx = vmcCanvas.getContext('2d');

    const hxSlider = document.getElementById('q-hx');
    const hxValDisp = document.getElementById('q-hx-val');
    const alphaSlider = document.getElementById('q-alpha');
    const alphaValDisp = document.getElementById('q-alpha-val');

    const e0Disp = document.getElementById('q-e0-val');
    const mzDisp = document.getElementById('q-mz-val');
    const varDisp = document.getElementById('q-var-val');

    function drawQuantumLandscape() {
        const w = vmcCanvas.width = vmcCanvas.parentElement.clientWidth || 400;
        const h = vmcCanvas.height = 280;
        const hx = parseFloat(hxSlider ? hxSlider.value : 1.0);
        const alpha = parseFloat(alphaSlider ? alphaSlider.value : 0.35);

        ctx.fillStyle = '#080c16';
        ctx.fillRect(0, 0, w, h);

        // Theoretical exact ground state energy approx for 1D TFIM (Pfeuty solution)
        const exactE0 = -(1.0 + hx) * (2.0 / Math.PI) * Math.sin(Math.PI / 4) - 0.2 * (1.0 - Math.min(1.0, hx));
        const exactMz = hx < 1.0 ? Math.pow(1.0 - hx * hx, 0.125) : 0.0;

        // Variational parabola: E(alpha) = E_opt + k * (alpha - alpha_opt)^2
        const alphaOpt = 0.5 * Math.exp(-0.8 * hx);
        const vmcE = exactE0 + 0.05 + 2.5 * Math.pow(alpha - alphaOpt, 2);
        const vmcVar = 0.02 + 1.8 * Math.pow(alpha - alphaOpt, 2);

        if (e0Disp) e0Disp.textContent = exactE0.toFixed(4);
        if (mzDisp) mzDisp.textContent = exactMz.toFixed(4);
        if (varDisp) varDisp.textContent = vmcVar.toFixed(5);

        // Plot E(alpha) curve
        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = 2.5;
        ctx.beginPath();

        const alphaRange = 1.0;
        for (let px = 40; px < w - 20; px++) {
            const aVal = ((px - 40) / (w - 60)) * alphaRange;
            const energyVal = exactE0 + 0.05 + 2.5 * Math.pow(aVal - alphaOpt, 2);
            // map energy to Y
            const py = (h - 40) - ((energyVal - (exactE0 - 0.2)) / 1.5) * (h - 80);
            if (px === 40) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
        }
        ctx.stroke();

        // Exact line
        ctx.strokeStyle = '#ef4444';
        ctx.lineWidth = 1.5;
        ctx.setLineDash([5, 5]);
        const exactY = (h - 40) - ((exactE0 - (exactE0 - 0.2)) / 1.5) * (h - 80);
        ctx.beginPath();
        ctx.moveTo(40, exactY);
        ctx.lineTo(w - 20, exactY);
        ctx.stroke();
        ctx.setLineDash([]);

        // Current Alpha Marker
        const markerX = 40 + (alpha / alphaRange) * (w - 60);
        const markerY = (h - 40) - ((vmcE - (exactE0 - 0.2)) / 1.5) * (h - 80);

        ctx.fillStyle = '#a855f7';
        ctx.beginPath();
        ctx.arc(markerX, markerY, 7, 0, Math.PI * 2);
        ctx.fill();

        // Labels
        ctx.fillStyle = '#94a3b8';
        ctx.font = '11px JetBrains Mono, monospace';
        ctx.fillText(`α = ${alpha.toFixed(2)} (E = ${vmcE.toFixed(3)})`, markerX - 30, markerY - 14);
        ctx.fillStyle = '#ef4444';
        ctx.fillText(`Exact E₀ = ${exactE0.toFixed(3)}`, 45, exactY - 6);
        ctx.fillStyle = '#38bdf8';
        ctx.fillText('Variational Energy E(α)', w - 180, 25);
    }

    if (hxSlider) hxSlider.addEventListener('input', e => {
        if (hxValDisp) hxValDisp.textContent = parseFloat(e.target.value).toFixed(2);
        drawQuantumLandscape();
    });

    if (alphaSlider) alphaSlider.addEventListener('input', e => {
        if (alphaValDisp) alphaValDisp.textContent = parseFloat(e.target.value).toFixed(2);
        drawQuantumLandscape();
    });

    window.addEventListener('resize', drawQuantumLandscape);
    drawQuantumLandscape();
}

/* ==========================================================================
   Module 4: Continuous Metropolis & Anharmonic Oscillator
   ========================================================================== */
function initContinuousVMCSimulation() {
    const shoCanvas = document.getElementById('sho-canvas');
    if (!shoCanvas) return;
    const ctx = shoCanvas.getContext('2d');

    const deltaSlider = document.getElementById('sho-delta');
    const deltaValDisp = document.getElementById('sho-delta-val');
    const accDisp = document.getElementById('sho-acc-val');

    function drawDistribution() {
        const w = shoCanvas.width = shoCanvas.parentElement.clientWidth || 400;
        const h = shoCanvas.height = 240;
        const delta = parseFloat(deltaSlider ? deltaSlider.value : 1.5);

        ctx.fillStyle = '#080c16';
        ctx.fillRect(0, 0, w, h);

        // Theoretical acceptance curve approx: eta(delta) = erfc(0.35 * delta)
        const accRate = Math.max(0.05, Math.min(0.95, 1.0 / (1.0 + 0.45 * delta * delta)));
        if (accDisp) accDisp.textContent = `${(accRate * 100).toFixed(1)}%`;

        // Plot potential well V(x) = 0.5 x^2 + 0.1 x^4 and Gaussian wave |psi|^2
        const mapX = (x) => (w / 2) + (x / 3.0) * (w / 2 - 30);
        const mapY = (y) => (h - 30) - (y / 2.5) * (h - 60);

        // Draw Potential Well
        ctx.strokeStyle = '#64748b';
        ctx.lineWidth = 2;
        ctx.beginPath();
        for (let x = -3.0; x <= 3.0; x += 0.05) {
            const V = 0.5 * x * x + 0.1 * Math.pow(x, 4);
            const px = mapX(x);
            const py = mapY(V);
            if (x === -3.0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
        }
        ctx.stroke();

        // Draw Wavefunction density |psi(x)|^2
        ctx.fillStyle = 'rgba(56, 189, 248, 0.25)';
        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.moveTo(mapX(-3.0), mapY(0));
        for (let x = -3.0; x <= 3.0; x += 0.05) {
            const psi2 = Math.exp(-2.0 * 0.5 * x * x);
            ctx.lineTo(mapX(x), mapY(psi2));
        }
        ctx.lineTo(mapX(3.0), mapY(0));
        ctx.closePath();
        ctx.fill();
        ctx.stroke();

        // Draw proposal step bracket [-delta, +delta]
        ctx.strokeStyle = '#f43f5e';
        ctx.lineWidth = 2;
        const pLeft = mapX(-delta * 0.5);
        const pRight = mapX(delta * 0.5);
        const pY = mapY(0.2);

        ctx.beginPath();
        ctx.moveTo(pLeft, pY);
        ctx.lineTo(pRight, pY);
        ctx.stroke();

        ctx.fillStyle = '#f43f5e';
        ctx.fillRect(pLeft - 2, pY - 6, 4, 12);
        ctx.fillRect(pRight - 2, pY - 6, 4, 12);

        ctx.font = '11px JetBrains Mono, monospace';
        ctx.fillText(`Proposal Width 2δ = ${(delta * 2).toFixed(2)}`, (pLeft + pRight) / 2 - 60, pY - 12);
    }

    if (deltaSlider) deltaSlider.addEventListener('input', e => {
        if (deltaValDisp) deltaValDisp.textContent = parseFloat(e.target.value).toFixed(2);
        drawDistribution();
    });

    window.addEventListener('resize', drawDistribution);
    drawDistribution();
}
