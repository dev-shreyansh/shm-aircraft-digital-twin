"""
modules/sensor_placement.py
Greedy stress-weighted sensor placement optimization.
Stress field derived from real SimScale Von Mises results.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter

Lx, Ly = 0.60, 0.20
Nx, Ny = 120, 40
R_SENSOR = 0.07   # PZT sensing radius (m)


def build_stress_field(fea):
    """
    Build 2D stress field from real SimScale max stress values.
    Uses 30 kPa case (worst case) as basis for sensor placement.
    Calibrated to match SimScale healthy panel max = 5.14 GPa at support.
    """
    x_g = np.linspace(0, Lx, Nx)
    y_g = np.linspace(0, Ly, Ny)
    XX, YY = np.meshgrid(x_g, y_g)

    sigma_max = fea["stress_healthy"][2]   # 5.14e9 Pa @ 30kPa

    # Cantilever bending distribution
    base = sigma_max * np.exp(-3.5 * XX / Lx)
    base *= (1 + 0.25 * np.cos(np.pi * YY / Ly))

    # Stress concentration at notch (from SimScale SCF = 182.7)
    nx, ny, nr = fea["panel"]["notch_pos"], Ly/2, 0.018
    dist_n = np.sqrt((XX - nx)**2 + (YY - ny)**2)
    # Log-scale SCF to avoid dominating the field
    scf_field = 1 + np.log10(fea["scf"][2]) * np.exp(-dist_n**2 / (2*nr**2))
    base *= scf_field

    noise = sigma_max * 0.01 * np.random.randn(Ny, Nx)
    field = gaussian_filter(base + noise, sigma=1.5)
    return np.clip(field, 0, None), XX, YY, x_g, y_g


def greedy_placement(stress_norm, x_g, y_g, n_sensors=6, R=R_SENSOR):
    """Place sensors greedily to maximise stress-weighted coverage."""
    XX, YY = np.meshgrid(x_g, y_g)
    placed    = []
    remaining = stress_norm.copy()

    for s in range(n_sensors):
        best_gain, best_pos = -1, None
        for iy in range(0, len(y_g), 2):
            for ix in range(0, len(x_g), 4):
                sx, sy = x_g[ix], y_g[iy]
                dist   = np.sqrt((XX - sx)**2 + (YY - sy)**2)
                gain   = np.sum((dist <= R).astype(float) * remaining)
                if gain > best_gain:
                    best_gain, best_pos = gain, (sx, sy)

        placed.append(best_pos)
        sx, sy = best_pos
        dist   = np.sqrt((XX - sx)**2 + (YY - sy)**2)
        remaining[dist <= R] = 0.0

    return placed


def compute_coverage(sensor_positions, stress_norm, x_g, y_g, R=R_SENSOR):
    XX, YY = np.meshgrid(x_g, y_g)
    cov = np.zeros_like(stress_norm)
    for (sx, sy) in sensor_positions:
        dist = np.sqrt((XX - sx)**2 + (YY - sy)**2)
        cov  = np.maximum(cov, (dist <= R).astype(float))
    return np.sum(cov * stress_norm) / (np.sum(stress_norm) + 1e-12) * 100


def optimize_sensors(fea, n_sensors=6):
    np.random.seed(7)
    field, XX, YY, x_g, y_g = build_stress_field(fea)
    stress_norm = field / field.max()

    positions = greedy_placement(stress_norm, x_g, y_g, n_sensors)
    coverage  = compute_coverage(positions, stress_norm, x_g, y_g)

    # Uniform grid for comparison
    uniform   = [(x, y) for x in np.linspace(0.08, 0.55, 3)
                         for y in np.linspace(0.04, 0.16, 2)]
    uni_cov   = compute_coverage(uniform, stress_norm, x_g, y_g)

    return {
        "positions":    positions,
        "coverage":     coverage,
        "uniform_pos":  uniform,
        "uniform_cov":  uni_cov,
        "improvement":  (coverage - uni_cov) / uni_cov * 100,
        "stress_field": field,
        "stress_norm":  stress_norm,
        "XX": XX, "YY": YY,
        "x_g": x_g, "y_g": y_g,
    }


def plot_sensor_placement(cfg, fea):
    cmap = LinearSegmentedColormap.from_list("vm",
        ["#0a0e1a","#0d3b6b","#0077cc","#00cc88","#ffdd00","#ff6600","#ff0000"])

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), facecolor="#0a0e1a")
    fig.suptitle(
        "SENSOR PLACEMENT OPTIMIZATION — GREEDY ALGORITHM\n"
        f"Stress field from SimScale | {len(cfg['positions'])} PZT sensors | "
        f"Coverage: {cfg['coverage']:.1f}% vs Uniform: {cfg['uniform_cov']:.1f}% "
        f"(+{cfg['improvement']:.1f}%)",
        color="white", fontsize=12, fontweight="bold")

    XX, YY = cfg["XX"], cfg["YY"]
    field  = cfg["stress_field"]
    notch  = fea["panel"]["notch_pos"]

    for ax, (positions, title, color) in zip(axes, [
        (cfg["positions"], f"Optimized Placement ({cfg['coverage']:.1f}% coverage)", "#00ffaa"),
        (cfg["uniform_pos"], f"Uniform Grid ({cfg['uniform_cov']:.1f}% coverage)",   "#ffaa00"),
    ]):
        im = ax.contourf(XX*1000, YY*1000, field/1e9, levels=40, cmap=cmap)
        fig.colorbar(im, ax=ax, shrink=0.7).set_label("Von Mises (GPa)",
                                                        color="#aaa", fontsize=8)

        # Notch
        ax.axvline(notch*1000, color="#ff4444", lw=2, ls="--", alpha=0.8)
        ax.text(notch*1000+3, 185, "Notch\n200mm", color="#ff4444", fontsize=7)

        for i, (sx, sy) in enumerate(positions):
            circ = plt.Circle((sx*1000, sy*1000), R_SENSOR*1000,
                               color=color, alpha=0.15, fill=True)
            ax.add_patch(circ)
            circ2= plt.Circle((sx*1000, sy*1000), R_SENSOR*1000,
                               color=color, fill=False, lw=1.5, ls="--")
            ax.add_patch(circ2)
            ax.plot(sx*1000, sy*1000, "D", color=color, markersize=8, zorder=5)
            ax.text(sx*1000+3, sy*1000+5, f"PZT-{i+1}",
                    color="white", fontsize=7, fontweight="bold",
                    bbox=dict(facecolor="#1a1a2e", alpha=0.6, boxstyle="round,pad=0.1"))

        ax.set_xlim(0, 600); ax.set_ylim(0, 200)
        ax.set_aspect("equal")
        ax.set_xlabel("X (mm)", color="#aaaaaa", fontsize=8)
        ax.set_ylabel("Y (mm)", color="#aaaaaa", fontsize=8)
        ax.set_facecolor("#0d1117")
        ax.tick_params(colors="#aaaaaa", labelsize=8)
        ax.set_title(title, color="white", fontsize=10, fontweight="bold")
        ax.spines[:].set_color("#333344")
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_color("#aaaaaa")

        # Fixed support marker
        ax.text(5, 100, "Fixed\nSupport", color="#aaaaaa", fontsize=7,
                ha="left", va="center",
                bbox=dict(facecolor="#223", alpha=0.7, boxstyle="round,pad=0.2"))

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig("outputs/03_sensor_placement.png", dpi=150,
                bbox_inches="tight", facecolor="#0a0e1a")
    plt.close()
    print("        ✓ Saved: outputs/03_sensor_placement.png")

    print(f"\n  Optimized placement positions:")
    for i, (sx, sy) in enumerate(cfg["positions"]):
        print(f"    PZT-{i+1}: ({sx*1000:.0f} mm, {sy*1000:.0f} mm)")
    print(f"\n  Stress-weighted coverage : {cfg['coverage']:.1f}%")
    print(f"  Uniform grid coverage    : {cfg['uniform_cov']:.1f}%")
    print(f"  Improvement              : +{cfg['improvement']:.1f}%")
