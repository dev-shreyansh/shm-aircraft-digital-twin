"""
╔══════════════════════════════════════════════════════════════════╗
║         SHM FOR AIRCRAFT — COMPLETE SIGNAL PROCESSING PIPELINE  ║
║         Team: Sripradeep Nekkanti, Shubhanshu Singh Patel       ║
║               Tanishq Katoch, Shreyansh Gaur                    ║
║         Date: March 4, 2026                                     ║
╚══════════════════════════════════════════════════════════════════╝

HOW TO RUN:
    1. Install dependencies:  pip install numpy scipy matplotlib
    2. Run this file:         python main.py
    3. All plots saved to:    ./outputs/

WHAT THIS DOES:
    Step 1 — Load real SimScale FEA results
    Step 2 — Generate physics-based Lamb wave signals (healthy & damaged)
    Step 3 — Run FFT analysis and extract damage-sensitive features
    Step 4 — Optimize sensor placement using stress field from FEA
    Step 5 — Compute Damage Index and detect anomaly
    Step 6 — Plot everything and save outputs
"""

import numpy as np
import os
import sys

# Create output directory
os.makedirs("outputs", exist_ok=True)

print("=" * 65)
print("  SHM FOR AIRCRAFT — COMPLETE PIPELINE")
print("=" * 65)
print("  Running all modules...\n")

# ── Run all modules in sequence ──────────────────────────────────
from modules.fea_data        import load_fea_results, print_fea_summary
from modules.lamb_wave       import generate_all_signals, plot_lamb_waves
from modules.signal_features import extract_all_features, plot_features
from modules.sensor_placement import optimize_sensors, plot_sensor_placement
from modules.damage_index    import compute_damage_index, plot_damage_index
from modules.report          import print_final_report

# STEP 1: FEA Data
print("  [1/5] Loading SimScale FEA results...")
fea = load_fea_results()
print_fea_summary(fea)

# STEP 2: Lamb Wave Signals
print("\n  [2/5] Generating Lamb wave signals...")
signals = generate_all_signals()
plot_lamb_waves(signals)
print("        ✓ Signals generated")

# STEP 3: Feature Extraction
print("\n  [3/5] Extracting damage-sensitive features (FFT)...")
features = extract_all_features(signals)
plot_features(features)
print("        ✓ Features extracted")

# STEP 4: Sensor Placement
print("\n  [4/5] Optimizing sensor placement (greedy algorithm)...")
sensor_config = optimize_sensors(fea)
plot_sensor_placement(sensor_config, fea)
print(f"        ✓ 6 sensors placed — coverage: {sensor_config['coverage']:.1f}%")

# STEP 5: Damage Index
print("\n  [5/5] Computing Damage Index...")
di_results = compute_damage_index(features, fea)
plot_damage_index(di_results)

# STEP 6: Final Report
print_final_report(fea, features, sensor_config, di_results)

print("\n  ✓ All outputs saved to ./outputs/")
print("  ✓ Pipeline complete.\n")
