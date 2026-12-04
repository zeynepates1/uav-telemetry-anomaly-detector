from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

BASE_FEATURES = [
    "altitude_m",
    "groundspeed_mps",
    "battery_v",
    "motor_temp_c",
    "gps_drift_m",
]


def preprocess_telemetry(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """Impute missing readings and engineer rolling-window temporal features."""
    cleaned = df.copy()
    cleaned["timestamp"] = pd.to_datetime(cleaned["timestamp"])
    cleaned = cleaned.sort_values("timestamp").reset_index(drop=True)

    for col in BASE_FEATURES:
        cleaned[col] = cleaned[col].interpolate(method="linear").bfill().ffill()

    # Step-to-step rate of change
    cleaned["battery_drop"] = cleaned["battery_v"].diff().fillna(0.0)
    cleaned["temp_jump"] = cleaned["motor_temp_c"].diff().fillna(0.0)

    # Rolling window statistics to capture sustained drift or thermal buildup
    cleaned["temp_rolling_mean"] = cleaned["motor_temp_c"].rolling(window=window, min_periods=1).mean()
    cleaned["altitude_rolling_std"] = cleaned["altitude_m"].rolling(window=window, min_periods=1).std().fillna(0.0)
    cleaned["gps_rolling_mean"] = cleaned["gps_drift_m"].rolling(window=window, min_periods=1).mean()

    return cleaned


def classify_fault_type(row: pd.Series) -> str:
    """Assign an interpretable fault root-cause label to flagged anomalies."""
    if row["is_anomaly"] == 0:
        return "nominal"

    deviations = {
        "battery_voltage_sag": max(0.0, (22.0 - row["battery_v"]) / 2.0) + max(0.0, -row["battery_drop"] / 0.5),
        "motor_overheat": max(0.0, (row["motor_temp_c"] - 62.0) / 10.0) + max(0.0, row["temp_jump"] / 4.0),
        "gps_or_altitude_shift": max(0.0, (row["gps_drift_m"] - 4.5) / 5.0) + max(0.0, (105.0 - row["altitude_m"]) / 15.0),
    }
    best_fault = max(deviations, key=deviations.get)
    return best_fault if deviations[best_fault] > 0 else "multi_sensor_outlier"


def benchmark_models(X_scaled: np.ndarray, y_true: pd.Series, contamination: float) -> pd.DataFrame:
    """Compare Isolation Forest against Local Outlier Factor and Z-Score baseline."""
    results = []

    # 1. Isolation Forest
    iso = IsolationForest(n_estimators=150, contamination=contamination, random_state=42)
    iso_preds = (iso.fit_predict(X_scaled) == -1).astype(int)

    # 2. Local Outlier Factor (LOF)
    lof = LocalOutlierFactor(n_neighbors=20, contamination=contamination)
    lof_preds = (lof.fit_predict(X_scaled) == -1).astype(int)

    # 3. Statistical Z-Score Baseline (any feature > 3.0 std devs)
    z_preds = (np.abs(X_scaled).max(axis=1) > 3.0).astype(int)

    for name, preds in [
        ("Isolation Forest", iso_preds),
        ("Local Outlier Factor", lof_preds),
        ("Z-Score Baseline (>3σ)", z_preds),
    ]:
        results.append({
            "Model": name,
            "Precision": round(precision_score(y_true, preds, zero_division=0), 3),
            "Recall": round(recall_score(y_true, preds, zero_division=0), 3),
            "F1-Score": round(f1_score(y_true, preds, zero_division=0), 3),
            "Flagged_Count": int(preds.sum()),
        })

    return pd.DataFrame(results)


def detect_anomalies(df: pd.DataFrame, contamination: float = 0.06, random_state: int = 42) -> pd.DataFrame:
    """Detect anomalies using engineered temporal features and Isolation Forest."""
    model_features = BASE_FEATURES + [
        "battery_drop",
        "temp_jump",
        "temp_rolling_mean",
        "altitude_rolling_std",
        "gps_rolling_mean",
    ]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[model_features])

    if "injected_anomaly" in df.columns:
        bench_df = benchmark_models(X_scaled, df["injected_anomaly"].astype(int), contamination)
        print("\n--- Anomaly Detection Model Benchmark ---")
        print(bench_df.to_string(index=False))

    model = IsolationForest(n_estimators=150, contamination=contamination, random_state=random_state)
    preds = model.fit_predict(X_scaled)
    scores = -model.decision_function(X_scaled)

    result = df.copy()
    result["is_anomaly"] = (preds == -1).astype(int)
    result["anomaly_score"] = scores.round(4)
    result["fault_type"] = result.apply(classify_fault_type, axis=1)
    return result


def run_preprocessing_and_detection(
    input_csv: Path = Path("data/uav_telemetry.csv"),
    output_csv: Path = Path("data/uav_telemetry_scored.csv"),
    contamination: float = 0.06,
) -> pd.DataFrame:
    raw_df = pd.read_csv(input_csv)
    processed_df = preprocess_telemetry(raw_df)
    scored_df = detect_anomalies(processed_df, contamination=contamination)

    scored_df.to_csv(output_csv, index=False)
    print(f"\nSaved scored telemetry to {output_csv} (Detected: {scored_df['is_anomaly'].sum()} anomalies)")
    return scored_df


def main() -> None:
    run_preprocessing_and_detection()


if __name__ == "__main__":
    main()