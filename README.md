# UAV Telemetry & Anomaly Detection

A lightweight, modular Python pipeline for generating synthetic Unmanned Aerial Vehicle (UAV) flight telemetry, engineering temporal sensor features, benchmarking anomaly detection models, persisting results in `SQLite`, and rendering diagnostic charts.

## Diagnostic Output

![UAV Telemetry Diagnostics](outputs/anomaly_summary.png)

## Overview

In UAV flight testing and operations, abnormal sensor behavior—such as sudden battery voltage sags, progressive motor overheating, or GPS drift spikes—can indicate subsystem degradation or fault conditions. This project implements an end-to-end local pipeline designed for clarity, reproducibility, and post-flight analysis:

1. **Synthetic Telemetry Generation (`src/generate_telemetry.py`)**: Generates a 1 Hz flight dataset (`flight_phase`, `altitude_m`, `groundspeed_mps`, `battery_v`, `motor_temp_c`, `gps_drift_m`) across `takeoff`, `cruise`, and `landing` phases with injected fault scenarios and missing sensor readings.
2. **Preprocessing, Benchmarking & Anomaly Detection (`src/preprocess_and_detect.py`)**: Sorts records chronologically, interpolates missing values, computes step-wise rate features (`battery_drop`, `temp_jump`) and rolling-window statistics (`temp_rolling_mean`, `altitude_rolling_std`, `gps_rolling_mean`), benchmarks `Isolation Forest` against `Local Outlier Factor (LOF)` and a `Z-Score` baseline, and assigns interpretable `fault_type` root-cause labels.
3. **SQLite Storage & SQL Queries (`src/store_and_query.py`)**: Writes flagged anomalies, fault-type breakdowns, and summary statistics to `data/telemetry_results.db` and executes SQL queries to inspect flight metrics and top-severity events.
4. **Diagnostic Visualization (`src/visualize.py`)**: Generates a 4-panel diagnostic chart highlighting anomaly intervals and Isolation Forest anomaly scores in `outputs/anomaly_summary.png`.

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
├── tests/
│   └── test_pipeline.py
├── run_pipeline.py
├── README.md
└── requirements.txt
