import pandas as pd
from src.generate_telemetry import generate_uav_telemetry
from src.preprocess_and_detect import detect_anomalies, preprocess_telemetry


def test_telemetry_generation_shape_and_columns():
    df = generate_uav_telemetry(num_samples=200, seed=1)
    assert len(df) == 200
    expected_cols = {"timestamp", "flight_phase", "altitude_m", "battery_v", "motor_temp_c", "gps_drift_m"}
    assert expected_cols.issubset(set(df.columns))


def test_preprocessing_imputes_all_nans():
    df = generate_uav_telemetry(num_samples=300, seed=2)
    assert df.isna().sum().sum() > 0  # Verify raw data has injected NaNs
    cleaned = preprocess_telemetry(df)
    assert cleaned.isna().sum().sum() == 0
    assert "temp_rolling_mean" in cleaned.columns


def test_anomaly_detection_flags_faults():
    df = generate_uav_telemetry(num_samples=600, seed=42)
    cleaned = preprocess_telemetry(df)
    scored = detect_anomalies(cleaned, contamination=0.06)
    assert "is_anomaly" in scored.columns
    assert "fault_type" in scored.columns
    assert scored["is_anomaly"].sum() > 0