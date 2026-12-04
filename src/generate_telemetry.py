from pathlib import Path
import numpy as np
import pandas as pd


def generate_uav_telemetry(num_samples: int = 600, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic UAV flight telemetry with distinct flight phases and fault scenarios."""
    rng = np.random.default_rng(seed)

    # Create a 1 Hz telemetry timeline across a 10-minute mission
    timestamps = pd.date_range(start="2026-12-04 10:00:00", periods=num_samples, freq="1s")
    flight_phase_ratio = np.linspace(0, 1, num_samples)

    # Assign mission flight phases: Takeoff (0-15%), Cruise (15-85%), Landing (85-100%)
    phases = np.where(
        flight_phase_ratio < 0.15,
        "takeoff",
        np.where(flight_phase_ratio > 0.85, "landing", "cruise"),
    )

    # Model realistic altitude profile across phases
    altitude_m = 120.0 + 45.0 * np.sin(flight_phase_ratio * np.pi) + rng.normal(0, 2.0, num_samples)
    altitude_m = np.clip(altitude_m, 5.0, None)

    groundspeed_mps = 18.0 + 2.0 * np.cos(flight_phase_ratio * 2 * np.pi) + rng.normal(0, 0.7, num_samples)
    groundspeed_mps = np.clip(groundspeed_mps, 5.0, None)

    # Battery discharge curve with slight thermal load during takeoff
    battery_v = np.linspace(24.8, 21.6, num_samples) + rng.normal(0, 0.07, num_samples)
    motor_temp_c = 42.0 + 14.0 * flight_phase_ratio + np.where(phases == "takeoff", 3.5, 0.0) + rng.normal(0, 1.0, num_samples)
    gps_drift_m = np.abs(rng.normal(1.6, 0.5, num_samples))

    df = pd.DataFrame({
        "timestamp": timestamps,
        "flight_phase": phases,
        "altitude_m": np.round(altitude_m, 2),
        "groundspeed_mps": np.round(groundspeed_mps, 2),
        "battery_v": np.round(battery_v, 2),
        "motor_temp_c": np.round(motor_temp_c, 2),
        "gps_drift_m": np.round(gps_drift_m, 2),
        "injected_anomaly": 0,
    })

    # Fault Scenario 1: Sudden battery voltage sag during early cruise
    s1_start, s1_end = min(110, num_samples - 1), min(119, num_samples)
    if s1_start < s1_end:
        df.loc[s1_start : s1_end - 1, "battery_v"] -= 3.6
        df.loc[s1_start : s1_end - 1, "injected_anomaly"] = 1

    # Fault Scenario 2: Progressive motor overheating in mid-cruise
    s2_start, s2_end = min(270, num_samples - 1), min(283, num_samples)
    if s2_start < s2_end:
        count_2 = s2_end - s2_start
        df.loc[s2_start : s2_end - 1, "motor_temp_c"] += np.linspace(15.0, 32.0, count_2)
        df.loc[s2_start : s2_end - 1, "injected_anomaly"] = 1

    # Fault Scenario 3: GPS drift spike coupled with sudden altitude loss
    s3_start, s3_end = min(430, num_samples - 1), min(439, num_samples)
    if s3_start < s3_end:
        df.loc[s3_start : s3_end - 1, "gps_drift_m"] += 16.5
        df.loc[s3_start : s3_end - 1, "altitude_m"] -= 35.0
        df.loc[s3_start : s3_end - 1, "injected_anomaly"] = 1

    # Inject minor sensor dropouts to test imputation pipeline
    if num_samples > 200:
        df.loc[50, "motor_temp_c"] = np.nan
        df.loc[200, "gps_drift_m"] = np.nan

    return df


def main() -> None:
    output_path = Path("data/uav_telemetry.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_uav_telemetry()
    df.to_csv(output_path, index=False)
    print(f"Saved synthetic telemetry with flight phases to {output_path} ({len(df)} rows).")


if __name__ == "__main__":
    main()