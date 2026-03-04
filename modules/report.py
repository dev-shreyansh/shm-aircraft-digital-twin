"""
modules/report.py
Final summary report printed to console.
"""


def print_final_report(fea, features, sensor_config, di_results):
    print("\n" + "=" * 65)
    print("  FINAL PROJECT SUMMARY — SHM FOR AIRCRAFT")
    print("=" * 65)

    print("\n  ── DIGITAL TWIN (SimScale FEA) ──────────────────────────")
    print(f"  Panel          : {fea['panel']['length']*1000:.0f} × "
          f"{fea['panel']['width']*1000:.0f} × "
          f"{fea['panel']['thickness']*1000:.0f} mm")
    print(f"  Material       : {fea['material']['name']} "
          f"(E = {fea['material']['E']/1e9:.0f} GPa)")
    print(f"  Notch position : {fea['panel']['notch_pos']*1000:.0f} mm from support")
    print(f"  Load cases     : 5 kPa, 15 kPa, 30 kPa")
    print(f"  Max stress (H) : {fea['stress_healthy'][2]/1e9:.3f} GPa @ 30 kPa")
    print(f"  Max stress (D) : {fea['stress_damaged'][2]/1e9:.1f} GPa @ 30 kPa")
    print(f"  SCF (notch)    : {fea['scf'][2]:.1f}× (SimScale verified)")

    print("\n  ── SENSOR PLACEMENT ────────────────────────────────────")
    print(f"  Algorithm      : Greedy stress-weighted coverage")
    print(f"  Sensors        : 6 × PZT piezoelectric")
    print(f"  Optimized cov  : {sensor_config['coverage']:.1f}%")
    print(f"  Uniform cov    : {sensor_config['uniform_cov']:.1f}%")
    print(f"  Improvement    : +{sensor_config['improvement']:.1f}%")

    print("\n  ── SIGNAL PROCESSING ───────────────────────────────────")
    print(f"  Wave type      : S0 Lamb wave")
    print(f"  Centre freq    : 150 kHz (Hann tone burst, 5 cycles)")
    print(f"  Wave speed     : ~4,968 m/s (S0, Generic Al)")
    print(f"  Features used  : RMS, Kurtosis, Crest Factor,")
    print(f"                   Spectral Centroid, Peak Freq, Out-band ratio")

    print("\n  ── DAMAGE DETECTION ────────────────────────────────────")
    detected_sensors = [sk for sk, det in di_results["detections"].items() if det]
    print(f"  Threshold (3σ) : {di_results['threshold']:.4f}")
    print(f"  FEA-expected DI: {di_results['fea_expected']:.4f}")
    if detected_sensors:
        print(f"  ⚠ DAMAGE DETECTED at: {', '.join(detected_sensors)}")
    else:
        print(f"  ✓ No damage detected above threshold")

    print("\n  ── OUTPUTS ─────────────────────────────────────────────")
    print("  outputs/01_lamb_waves.png      — Time domain signals")
    print("  outputs/02_fft_features.png    — FFT feature analysis")
    print("  outputs/03_sensor_placement.png — Optimized vs uniform")
    print("  outputs/04_damage_index.png    — DI gauge & detection")
    print("=" * 65)
