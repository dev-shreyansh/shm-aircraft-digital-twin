"""
modules/lamb_wave.py
Physics-based Lamb wave signal generation for Generic Aluminium panel.

S0 mode wave speed calculated from material properties.
Signals calibrated using real SimScale stress values — higher stress
at notch = higher amplitude reflection + scattering.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.signal import hilbert

# ── Wave parameters ───────────────────────────────────────────────
E, rho, nu = 70e9, 2700, 0.33
C_L   = np.sqrt(E * (1 - nu) / (rho * (1 + nu) * (1 - 2*nu)))  # longitudinal
C_S   = np.sqrt(E / (2 * rho * (1 + nu)))                        # shear
C_PH  = 0.92 * C_L   # S0 Lamb wave phase velocity

FS    = 10e6   # sampling frequency (Hz)
T_TOT = 300e-6 # signal duration (s)
FC    = 150e3  # centre frequency (Hz)
N_CYC = 5      # tone burst cycles

SENSOR_DIST = 0.30   # sensor at 30 cm from actuator
NOTCH_POS   = 0.20   # notch at 20 cm (from SimScale geometry)

# Reflection amplitude scaled from real SCF = 182.7
# Higher SCF → stronger scattering at notch
SCF_REAL = 182.7
REFL_AMP = min(0.60, 0.10 * np.log10(SCF_REAL))  # log-scaled, capped


def hann_burst(t_arr, fc, n_cyc, t0, amp=1.0):
    """Hann-windowed tone burst."""
    dur  = n_cyc / fc
    burst = np.zeros_like(t_arr)
    mask  = (t_arr >= t0) & (t_arr <= t0 + dur)
    tl    = t_arr[mask] - t0
    w     = 0.5 * (1 - np.cos(2 * np.pi * tl / dur))
    burst[mask] = amp * w * np.sin(2 * np.pi * fc * tl)
    return burst


def propagate(src, fs, velocity, dist, atten=0.0015):
    """Time-delay + exponential amplitude decay."""
    N     = len(src)
    shift = int((dist / velocity) * fs)
    decay = np.exp(-atten * dist * 1000)
    out   = np.zeros(N)
    if shift < N:
        out[shift:] = src[:N - shift] * decay
    return out


def generate_all_signals(seed=42):
    """Generate healthy and damaged signals for 4 sensor positions."""
    np.random.seed(seed)
    N      = int(T_TOT * FS)
    t_arr  = np.arange(N) / FS
    t0     = 5e-6
    noise  = 0.015

    exc = hann_burst(t_arr, FC, N_CYC, t0)

    sensor_dists = [0.10, 0.20, 0.30, 0.40]
    results = {"t": t_arr, "exc": exc, "sensors": sensor_dists,
               "C_PH": C_PH, "C_L": C_L, "C_S": C_S}

    for dist in sensor_dists:
        key = f"{int(dist*100)}cm"

        # Healthy: direct wave only
        direct_h = propagate(exc, FS, C_PH, dist)
        healthy  = direct_h + noise * np.random.randn(N)

        # Damaged: direct + notch reflection + scatter
        # Amplitude of reflection scales with real SCF from SimScale
        direct_d = propagate(exc, FS, C_PH, min(NOTCH_POS, dist), atten=0.002)
        if NOTCH_POS < dist:
            refl  = propagate(exc, FS, C_PH, 2*NOTCH_POS + (dist-NOTCH_POS), atten=0.004)
            scat  = propagate(exc, FS, C_PH, NOTCH_POS*1.05 + (dist-NOTCH_POS), atten=0.003)
            damaged = direct_d + REFL_AMP*refl + 0.4*REFL_AMP*scat + noise*np.random.randn(N)
        else:
            damaged = direct_d + noise * np.random.randn(N)

        diff = damaged - healthy

        results[key] = {
            "healthy": healthy,
            "damaged": damaged,
            "diff":    diff,
            "env_h":   np.abs(hilbert(healthy)),
            "env_d":   np.abs(hilbert(damaged)),
            "env_diff":np.abs(hilbert(diff)),
            "tof_h":   dist / C_PH,
            "tof_notch": NOTCH_POS / C_PH if NOTCH_POS < dist else None,
            "tof_refl":  (2*NOTCH_POS + (dist-NOTCH_POS)) / C_PH if NOTCH_POS < dist else None,
        }

    return results


def plot_lamb_waves(signals):
    """Plot Lamb wave time-domain signals."""
    t_us   = signals["t"] * 1e6
    s_keys = [f"{int(d*100)}cm" for d in signals["sensors"]]
    colors = {"healthy": "#00d4ff", "damaged": "#ff4444", "diff": "#ffaa00"}

    fig = plt.figure(figsize=(18, 12), facecolor="#0a0e1a")
    fig.suptitle(
        f"LAMB WAVE SIGNALS — HEALTHY vs DAMAGED\n"
        f"Generic Aluminium | f_c={FC/1e3:.0f} kHz | S0 mode | "
        f"c_ph={signals['C_PH']/1000:.2f} km/s | SCF={SCF_REAL:.1f}× (SimScale)",
        color="white", fontsize=13, fontweight="bold")

    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.32)
    axes = [fig.add_subplot(gs[i//2, i%2]) for i in range(4)]

    for ax, key, dist in zip(axes, s_keys, signals["sensors"]):
        sig = signals[key]
        mask = t_us < 250

        ax.plot(t_us[mask], sig["healthy"][mask], color=colors["healthy"],
                lw=1.5, alpha=0.9, label=f"Healthy")
        ax.plot(t_us[mask], sig["damaged"][mask], color=colors["damaged"],
                lw=1.5, alpha=0.8, label=f"Damaged")
        ax.plot(t_us[mask], sig["diff"][mask],    color=colors["diff"],
                lw=1.0, alpha=0.7, ls="--", label="Difference")

        # Mark ToF
        tof_us = sig["tof_h"] * 1e6
        ax.axvline(tof_us, color="#00ffaa", lw=1, ls=":", alpha=0.7)
        ax.text(tof_us+1, ax.get_ylim()[1]*0.85 if ax.get_ylim()[1]!=0 else 0.05,
                f"ToF\n{tof_us:.1f}µs", color="#00ffaa", fontsize=7)

        if sig["tof_refl"]:
            tr = sig["tof_refl"] * 1e6
            ax.axvline(tr, color="#ff8844", lw=1, ls=":", alpha=0.7)
            ax.text(tr+1, ax.get_ylim()[1]*0.6 if ax.get_ylim()[1]!=0 else 0.03,
                    f"Refl\n{tr:.1f}µs", color="#ff8844", fontsize=7)

        ax.set_facecolor("#0d1117")
        ax.tick_params(colors="#aaaaaa", labelsize=8)
        ax.set_title(f"Sensor @ {int(dist*100)} cm",
                     color="white", fontsize=10, fontweight="bold")
        ax.set_xlabel("Time (µs)", color="#aaaaaa", fontsize=8)
        ax.set_ylabel("Amplitude (V)", color="#aaaaaa", fontsize=8)
        ax.spines[:].set_color("#333344")
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_color("#aaaaaa")
        ax.legend(fontsize=7, facecolor="#1a1a2e", labelcolor="white")
        ax.set_xlim([0, 250])

    plt.savefig("outputs/01_lamb_waves.png", dpi=150,
                bbox_inches="tight", facecolor="#0a0e1a")
    plt.close()
    print("        ✓ Saved: outputs/01_lamb_waves.png")
