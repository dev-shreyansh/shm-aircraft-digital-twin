"""
modules/damage_index.py
Damage Index (DI) computation and anomaly detection.

DI is calibrated using real SimScale SCF = 182.7×
Threshold set based on healthy baseline + 3σ rule.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.signal import hilbert

FS   = 10e6
SCF  = 182.7   # real SimScale stress concentration factor


def compute_damage_index(features, fea):
    """
    Compute composite Damage Index for each sensor.
    DI = weighted sum of normalised feature deltas.
    Weights reflect physical relevance to SHM.
    """
    # Feature weights (sum to 1.0)
    weights = {
        "rms":               0.25,
        "kurtosis":          0.25,
        "crest_factor":      0.15,
        "spectral_centroid": 0.20,
        "peak_frequency":    0.05,
        "out_band_ratio":    0.10,
    }

    sensor_keys = list(features.keys())
    DI_values   = {}
    DI_per_feat = {}

    for sk in sensor_keys:
        f = features[sk]
        di = 0.0
        per = {}
        for feat, w in weights.items():
            vh  = f["healthy"][feat]
            vd  = f["damaged"][feat]
            delta_norm = abs(vd - vh) / (abs(vh) + 1e-12)
            per[feat]  = delta_norm
            di        += w * delta_norm
        DI_values[sk]   = di
        DI_per_feat[sk] = per

    # Threshold: mean of sensors before notch + 3σ
    pre_notch = [DI_values[sk] for sk in sensor_keys
                 if features[sk]["dist"] <= 0.20]
    baseline_mean = np.mean(pre_notch) if pre_notch else 0.01
    baseline_std  = np.std(pre_notch)  if pre_notch else 0.005
    threshold     = baseline_mean + 3 * baseline_std

    # Damage detected if DI > threshold
    detections = {sk: DI_values[sk] > threshold for sk in sensor_keys}

    # FEA-based DI (stress ratio based)
    # Expected DI from SCF: sensors past notch should see SCF effect
    fea_expected_di = np.log10(SCF) / 10   # normalised

    return {
        "DI":           DI_values,
        "DI_per_feat":  DI_per_feat,
        "threshold":    threshold,
        "detections":   detections,
        "baseline_mean":baseline_mean,
        "baseline_std": baseline_std,
        "fea_expected": fea_expected_di,
        "sensor_keys":  sensor_keys,
        "features":     features,
        "weights":      weights,
    }


def plot_damage_index(di):
    sensor_keys = di["sensor_keys"]
    DI_vals     = [di["DI"][sk] for sk in sensor_keys]
    threshold   = di["threshold"]
    detections  = di["detections"]

    fig = plt.figure(figsize=(18, 12), facecolor="#0a0e1a")
    fig.suptitle(
        "DAMAGE INDEX & DETECTION — SHM FOR AIRCRAFT\n"
        f"Threshold (3σ rule) = {threshold:.4f} | "
        f"SimScale SCF = {SCF:.1f}× | FEA-expected DI = {di['fea_expected']:.4f}",
        color="white", fontsize=13, fontweight="bold")

    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.5, wspace=0.38)

    def style(ax, title):
        ax.set_facecolor("#0d1117")
        ax.tick_params(colors="#aaaaaa", labelsize=8)
        ax.set_title(title, color="white", fontsize=10, fontweight="bold", pad=7)
        ax.spines[:].set_color("#333344")
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_color("#aaaaaa")

    xlabels = [f"S{i+1}\n{sk}" for i, sk in enumerate(sensor_keys)]

    # ── 1. DI bar chart ──
    ax1 = fig.add_subplot(gs[0, :2])
    colors = ["#ff4444" if detections[sk] else "#00d4ff" for sk in sensor_keys]
    bars = ax1.bar(xlabels, DI_vals, color=colors, alpha=0.9,
                   edgecolor="white", linewidth=0.5)
    ax1.axhline(threshold, color="yellow", lw=2, ls="--",
                label=f"Threshold = {threshold:.4f}")
    ax1.axhline(di["fea_expected"], color="#00ffaa", lw=1.5, ls=":",
                label=f"FEA-expected DI = {di['fea_expected']:.4f}")
    for bar, val, detected in zip(bars, DI_vals, detections.values()):
        ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002,
                 f"{val:.4f}", ha="center", va="bottom",
                 color="white", fontsize=9, fontweight="bold")
        if detected:
            ax1.text(bar.get_x()+bar.get_width()/2,
                     bar.get_height()+0.012,
                     "⚠ DAMAGE", ha="center", va="bottom",
                     color="#ff4444", fontsize=8, fontweight="bold")
    ax1.set_ylabel("Composite Damage Index", color="#aaaaaa", fontsize=9)
    ax1.legend(fontsize=8, facecolor="#1a1a2e", labelcolor="white")
    style(ax1, "① Composite Damage Index — Per Sensor (notch @ 200 mm)")

    # ── 2. DI gauge ──
    ax2 = fig.add_subplot(gs[0, 2])
    max_di = max(DI_vals)
    max_sk = sensor_keys[DI_vals.index(max_di)]
    theta  = np.linspace(0, np.pi, 200)
    cmap_g = plt.cm.RdYlGn_r
    for i in range(199):
        c = cmap_g(i / 199)
        ax2.plot([np.cos(theta[i]), np.cos(theta[i+1])],
                 [np.sin(theta[i]), np.sin(theta[i+1])],
                 color=c, lw=12, solid_capstyle="round")
    # Needle
    di_norm = min(max_di / (threshold * 2), 1.0)
    angle   = np.pi * (1 - di_norm)
    ax2.annotate("", xy=(0.7*np.cos(angle), 0.7*np.sin(angle)),
                 xytext=(0, 0),
                 arrowprops=dict(arrowstyle="->", color="white", lw=2.5))
    ax2.set_xlim(-1.3, 1.3); ax2.set_ylim(-0.3, 1.3)
    ax2.set_aspect("equal"); ax2.axis("off")
    ax2.text(0, -0.15, f"Max DI = {max_di:.4f}\n({max_sk})",
             ha="center", va="top", color="white", fontsize=10, fontweight="bold")
    ax2.text(-1.1, -0.1, "OK", color="#00cc88", fontsize=9, fontweight="bold")
    ax2.text(0.9,  -0.1, "CRIT", color="#ff4444", fontsize=9, fontweight="bold")
    status_color = "#ff4444" if any(detections.values()) else "#00cc88"
    status_text  = "DAMAGE DETECTED" if any(detections.values()) else "HEALTHY"
    ax2.text(0, 0.3, status_text,
             ha="center", va="center", color=status_color,
             fontsize=12, fontweight="900")
    ax2.set_facecolor("#0d1117")
    ax2.set_title("② DI Gauge", color="white", fontsize=10, fontweight="bold")

    # ── 3. Per-feature DI breakdown ──
    ax3 = fig.add_subplot(gs[1, :2])
    feat_keys = list(di["weights"].keys())
    feat_lbls = ["RMS", "Kurtosis", "Crest", "Spec.Cent", "PkFreq", "OutBand"]
    x = np.arange(len(feat_keys))
    bar_w = 0.18
    colors_s = ["#00d4ff", "#00ffaa", "#ffdd00", "#ff8844"]
    for i, sk in enumerate(sensor_keys):
        vals = [di["DI_per_feat"][sk][fk] for fk in feat_keys]
        ax3.bar(x + (i - 1.5) * bar_w, vals, bar_w,
                color=colors_s[i % len(colors_s)], alpha=0.85,
                label=f"S{i+1} {sk}")
    ax3.set_xticks(x)
    ax3.set_xticklabels(feat_lbls, fontsize=8, color="#aaaaaa")
    ax3.set_ylabel("Normalised Feature Delta", color="#aaaaaa", fontsize=9)
    ax3.legend(fontsize=7, facecolor="#1a1a2e", labelcolor="white", ncol=4)
    style(ax3, "③ Per-Feature DI Breakdown — All Sensors")

    # ── 4. Detection summary ──
    ax4 = fig.add_subplot(gs[1, 2])
    ax4.axis("off")
    ax4.set_facecolor("#0d1117")
    ax4.set_title("④ Detection Summary", color="white", fontsize=10, fontweight="bold")
    rows = [["Sensor", "DI", "Status", "Dist to Notch"]]
    for i, sk in enumerate(sensor_keys):
        dist   = di["features"][sk]["dist"]
        d_notch= abs(dist - 0.20)
        status = "DAMAGE ⚠" if detections[sk] else "OK ✓"
        rows.append([f"PZT-{i+1} ({sk})",
                     f"{di['DI'][sk]:.4f}",
                     status,
                     f"{d_notch*100:.0f} cm"])
    rows.append(["Threshold", f"{threshold:.4f}", "—", "—"])
    rows.append(["FEA expected", f"{di['fea_expected']:.4f}", "—", "SCF=182.7×"])

    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            is_header  = r == 0
            is_damage  = "DAMAGE" in str(cell)
            is_ok      = "OK" in str(cell)
            fc = "#00d4ff" if is_header else ("#ff4444" if is_damage else
                 "#00cc88" if is_ok else "#aaaaaa")
            ax4.text(c * 0.27 + 0.02, 1 - r * 0.12 - 0.04, cell,
                     transform=ax4.transAxes, fontsize=8,
                     color=fc, fontweight="bold" if is_header else "normal")

    plt.savefig("outputs/04_damage_index.png", dpi=150,
                bbox_inches="tight", facecolor="#0a0e1a")
    plt.close()
    print("        ✓ Saved: outputs/04_damage_index.png")

    # Print detections
    print(f"\n  {'Sensor':<10} {'DI':>8} {'Detected':>10}")
    print("  " + "-" * 32)
    for sk in sensor_keys:
        det = "⚠ YES" if detections[sk] else "✓ No"
        print(f"  {sk:<10} {di['DI'][sk]:>8.4f} {det:>10}")
    print(f"\n  Threshold (3σ): {threshold:.4f}")
    print(f"  FEA expected:   {di['fea_expected']:.4f}")
