# UAV Telemetry & Anomaly Detection

A lightweight, modular Python pipeline for generating synthetic Unmanned Aerial Vehicle (UAV) flight telemetry, preprocessing sensor streams, detecting anomalies with `Isolation Forest`, persisting results in `SQLite`, and generating a summary chart.

## Overview

In UAV operations and flight testing, abnormal sensor behavior—such as sudden battery voltage drops, motor overheating, or GPS drift spikes—can indicate subsystem degradation or fault conditions. This project demonstrates an end-to-end local pipeline designed for clarity, reproducibility, and easy inspection:

1. **Synthetic Telemetry Generation (`src/generate_telemetry.py`)**: Generates a 1 Hz flight dataset (`altitude_m`, `groundspeed_mps`, `battery_v`, `motor_temp_c`, `gps_drift_m`) with injected anomaly windows and minor missing sensor readings.
2. **Preprocessing & Anomaly Detection (`src/preprocess_and_detect.py`)**: Sorts records chronologically, interpolates missing values, computes step-wise rate features (`battery_drop`, `temp_jump`), standardizes features with `StandardScaler`, and flags anomalies using `IsolationForest`.
3. **SQLite Storage & SQL Queries (`src/store_and_query.py`)**: Writes anomalous records and summary statistics to `data/telemetry_results.db` and runs SQL queries to inspect flight summary metrics and top-scoring anomalies.
4. **Visualization (`src/visualize.py`)**: Produces a multi-panel summary plot saved to `outputs/anomaly_summary.png`.

## Project Structure

```text
uav-telemetry-anomaly-detector/
├── data/
│   ├── uav_telemetry.csv
│   ├── uav_telemetry_scored.csv
│   └── telemetry_results.db
├── outputs/
│   └── anomaly_summary.png
├── src/
│   ├── generate_telemetry.py
│   ├── preprocess_and_detect.py
│   ├── store_and_query.py
│   └── visualize.py
├── run_pipeline.py
├── README.md
└── requirements.txt
