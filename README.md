# SHM for Aircraft & Spacecraft — Digital Twin + Lamb Wave Detection

This project implements a complete Structural Health Monitoring (SHM) pipeline for aircraft panels using:

- SimScale Digital Twin (FEA)
- Lamb Wave Signal Simulation
- FFT Feature Extraction
- Greedy Sensor Placement Optimization
- Composite Damage Index Detection

## Pipeline

1. Load SimScale FEA results
2. Generate Lamb wave signals
3. Extract FFT damage features
4. Optimize sensor placement
5. Detect structural damage

## Run

Install dependencies:

pip install -r requirements.txt

Run pipeline:

python main.py

## Outputs

Generated plots:

- Lamb wave signals
- FFT feature comparison
- Sensor placement optimization
- Damage Index detection

All outputs saved in:

outputs/
