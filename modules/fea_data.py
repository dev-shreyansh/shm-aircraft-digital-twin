"""
modules/fea_data.py
Real SimScale FEA results — SHM for Aircraft
All values recorded directly from SimScale post-processor, March 4 2026
"""

import numpy as np

# ─────────────────────────────────────────────────────────────────
# REAL SIMSCALE DATA — DO NOT MODIFY
# ─────────────────────────────────────────────────────────────────

# Applied pressures (Pa)
PRESSURES = [5000, 15000, 30000]
PRESSURE_LABELS = ["5 kPa (Cruise)", "15 kPa (Turbulence)", "30 kPa (Max Load)"]

# Von Mises Stress — max values (Pa)
STRESS_HEALTHY = [8.566e8,  2.57e9,  5.14e9 ]
STRESS_DAMAGED = [1.565e11, 4.695e11, 9.391e11]

# Displacement Magnitude — max values (m)
DISP_HEALTHY   = [7.762e-1, 2.329,  4.657 ]
DISP_DAMAGED   = [3.092e-1, 9.275e-1, 1.855]

# Panel geometry (m)
PANEL_LENGTH    = 0.60
PANEL_WIDTH     = 0.20
PANEL_THICKNESS = 0.003
NOTCH_POSITION  = 0.20   # from fixed support

# Material — Generic Aluminium
E   = 70e9    # Young's modulus (Pa)
rho = 2700    # Density (kg/m³)
nu  = 0.33    # Poisson's ratio


def load_fea_results():
    """Return dictionary of all real FEA results."""
    scf = [sd / sh for sh, sd in zip(STRESS_HEALTHY, STRESS_DAMAGED)]
    disp_ratio = [dh / dd for dh, dd in zip(DISP_HEALTHY, DISP_DAMAGED)]

    return {
        "pressures":       PRESSURES,
        "labels":          PRESSURE_LABELS,
        "stress_healthy":  STRESS_HEALTHY,
        "stress_damaged":  STRESS_DAMAGED,
        "disp_healthy":    DISP_HEALTHY,
        "disp_damaged":    DISP_DAMAGED,
        "scf":             scf,
        "disp_ratio":      disp_ratio,
        "panel": {
            "length":    PANEL_LENGTH,
            "width":     PANEL_WIDTH,
            "thickness": PANEL_THICKNESS,
            "notch_pos": NOTCH_POSITION,
        },
        "material": {
            "E": E, "rho": rho, "nu": nu,
            "name": "Generic Aluminium"
        }
    }


def print_fea_summary(fea):
    print(f"\n  {'Load Case':<24} {'σ_H (MPa)':>12} {'σ_D (MPa)':>12} "
          f"{'SCF':>8} {'d_H (mm)':>10} {'d_D (mm)':>10}")
    print("  " + "-" * 78)
    for i, lbl in enumerate(fea["labels"]):
        sh = fea["stress_healthy"][i] / 1e6
        sd = fea["stress_damaged"][i] / 1e6
        dh = fea["disp_healthy"][i]   * 1e3
        dd = fea["disp_damaged"][i]   * 1e3
        sc = fea["scf"][i]
        print(f"  {lbl:<24} {sh:>12.2f} {sd:>12.1f} {sc:>8.1f} {dh:>10.1f} {dd:>10.1f}")
