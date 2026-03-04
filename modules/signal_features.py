"""
modules/signal_features.py
FFT analysis and damage-sensitive feature extraction.

Features extracted:
  - RMS amplitude
  - Kurtosis (impulse indicator — spikes at damage)
  - Crest factor
  - Spectral centroid (frequency shift due to damage)
  - Peak frequency
  - Spectral energy ratio (damage band vs total)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.signal import welch
from scipy.stats  import kurtosis, skew

FS = 10e6
FC = 150e3


def extract_features(sig, fs=FS):
    """Extract 6 damage-sensitive features from a signal."""
    N    = len(sig)
    rms  = np.sqrt(np.mean(sig**2))
    mean = np.mean(sig)
    std  = np.std(sig) + 1e-12
    kurt = float(kurtosis(sig))
    peak = np.max(np.abs(sig))
    crest= peak / (rms + 1e-12)

    # Welch PSD
    f_w, Pxx = welch(sig, fs, nperseg=min(512, N//4))
    total_energy  = np.sum(Pxx) + 1e-12
    centroid      = np.sum(f_w * Pxx) / total_energy
    peak_freq     = f_w[np.argmax(Pxx)]

    # Damage band energy ratio: energy outside ±20% of fc / total
    fc_lo, fc_hi  = FC * 0.8, FC * 1.2
    in_band       = (f_w >= fc_lo) & (f_w <= fc_hi)
    out_band_ratio= np.sum(Pxx[~in_band]) / total_energy

    return {
        "rms":             rms,
        "kurtosis":        kurt,
        "crest_factor":    crest,
        "spectral_centroid": centroid / 1e3,   # kHz
        "peak_frequency":  peak_freq / 1e3,    # kHz
        "out_band_ratio":  out_band_ratio,
    }


def extract_all_features(signals):
    """Extract features for all sensors, healthy and damaged."""
    results = {}
    for dist in signals["sensors"]:
        key = f"{int(dist*100)}cm"
        sig = signals[key]
        fh  = extract_features(sig["healthy"])
        fd  = extract_features(sig["damaged"])

        # Compute delta % for each feature
        deltas = {}
        for k in fh:
            vh, vd = fh[k], fd[k]
            deltas[k] = (vd - vh) / (abs(vh) + 1e-12) * 100

        results[key] = {
            "dist": dist, "healthy": fh, "damaged": fd, "delta": deltas
        }

    return results


def plot_features(features):
    """Plot feature comparison across all sensors."""
    keys  = ["rms", "kurtosis", "crest_factor",
             "spectral_centroid", "peak_frequency", "out_band_ratio"]
    labels= ["RMS", "Kurtosis", "Crest Factor",
             "Spectral Centroid (kHz)", "Peak Freq (kHz)", "Out-band Energy Ratio"]

    sensor_keys = list(features.keys())
    x = np.arange(len(sensor_keys))
    w = 0.35

    fig = plt.figure(figsize=(20, 14), facecolor="#0a0e1a")
    fig.suptitle(
        "FFT FEATURE EXTRACTION — DAMAGE DETECTION\n"
        "SHM for Aircraft | Healthy vs Damaged (notch @ 200mm) | Real SCF = 182.7×",
        color="white", fontsize=13, fontweight="bold")

    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.38)

    def style(ax, title):
        ax.set_facecolor("#0d1117")
        ax.tick_params(colors="#aaaaaa", labelsize=8)
        ax.set_title(title, color="white", fontsize=9, fontweight="bold", pad=7)
        ax.spines[:].set_color("#333344")
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_color("#aaaaaa")

    for idx, (k, lbl) in enumerate(zip(keys, labels)):
        ax = fig.add_subplot(gs[idx // 3, idx % 3])
        vals_h = [features[sk]["healthy"][k] for sk in sensor_keys]
        vals_d = [features[sk]["damaged"][k] for sk in sensor_keys]

        b1 = ax.bar(x - w/2, vals_h, w, color="#00d4ff", alpha=0.9, label="Healthy")
        b2 = ax.bar(x + w/2, vals_d, w, color="#ff4444", alpha=0.9, label="Damaged")
        ax.set_xticks(x)
        ax.set_xticklabels([f"S{i+1}\n{sk}" for i, sk in enumerate(sensor_keys)],
                            fontsize=7)
        ax.set_ylabel(lbl, color="#aaaaaa", fontsize=7)
        ax.legend(fontsize=7, facecolor="#1a1a2e", labelcolor="white")
        style(ax, f"{lbl}")

    # 7th panel: Delta % heatmap
    ax7 = fig.add_subplot(gs[2, 2])
    delta_matrix = np.array([
        [features[sk]["delta"][k] for k in keys]
        for sk in sensor_keys
    ])
    im = ax7.imshow(delta_matrix, cmap="RdYlGn_r", aspect="auto",
                    vmin=-50, vmax=50)
    ax7.set_xticks(range(len(keys)))
    ax7.set_xticklabels(["RMS","Kurt","Crest","Cent","PkF","OBR"],
                         fontsize=7, color="#aaaaaa", rotation=30)
    ax7.set_yticks(range(len(sensor_keys)))
    ax7.set_yticklabels([f"S{i+1} {sk}" for i, sk in enumerate(sensor_keys)],
                         fontsize=7, color="#aaaaaa")
    for i in range(len(sensor_keys)):
        for j in range(len(keys)):
            ax7.text(j, i, f"{delta_matrix[i,j]:+.0f}%",
                     ha="center", va="center", fontsize=6,
                     color="white", fontweight="bold")
    fig.colorbar(im, ax=ax7, shrink=0.7).set_label("Δ%", color="#aaaaaa", fontsize=7)
    ax7.set_facecolor("#0d1117")
    ax7.set_title("Feature Δ% Heatmap\n(Damaged − Healthy)",
                  color="white", fontsize=9, fontweight="bold")

    plt.savefig("outputs/02_fft_features.png", dpi=150,
                bbox_inches="tight", facecolor="#0a0e1a")
    plt.close()
    print("        ✓ Saved: outputs/02_fft_features.png")

    # Print feature table
    print(f"\n  {'Sensor':<8} {'Feature':<22} {'Healthy':>10} {'Damaged':>10} {'Δ%':>8}")
    print("  " + "-" * 62)
    for sk in sensor_keys:
        for k in keys:
            vh = features[sk]["healthy"][k]
            vd = features[sk]["damaged"][k]
            dp = features[sk]["delta"][k]
            flag = " ◄ ANOMALY" if abs(dp) > 15 else ""
            print(f"  {sk:<8} {k:<22} {vh:>10.4f} {vd:>10.4f} {dp:>7.1f}%{flag}")
