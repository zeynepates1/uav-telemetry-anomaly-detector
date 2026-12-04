from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def _highlight_anomaly_windows(ax, df: pd.DataFrame) -> None:
    """Shade contiguous anomaly timestamps so fault intervals stand out visually."""
    flagged = df[df["is_anomaly"] == 1]["timestamp"]
    if flagged.empty:
        return

    # Group adjacent 1-second anomaly timestamps into continuous intervals
    gaps = flagged.diff() > pd.Timedelta(seconds=2)
    groups = gaps.cumsum()

    for _, window in flagged.groupby(groups):
        start_t = window.iloc[0]
        end_t = window.iloc[-1] + pd.Timedelta(seconds=1)
        ax.axvspan(start_t, end_t, color="crimson", alpha=0.12)


def create_anomaly_chart(
    scored_csv: Path = Path("data/uav_telemetry_scored.csv"),
    output_png: Path = Path("outputs/anomaly_summary.png"),
) -> None:
    """Render a 4-panel diagnostic chart of UAV telemetry and Isolation Forest scores."""
    df = pd.read_csv(scored_csv)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    anomalies = df[df["is_anomaly"] == 1]

    output_png.parent.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    fig.suptitle(
        "UAV Flight Telemetry & Isolation Forest Anomaly Diagnostics",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Battery voltage and flagged anomalies
    axes[0].plot(df["timestamp"], df["battery_v"], color="#1f77b4", label="Battery Voltage (V)", linewidth=1.5)
    axes[0].scatter(anomalies["timestamp"], anomalies["battery_v"], color="#d62728", s=24, label="Flagged Anomaly", zorder=5)
    _highlight_anomaly_windows(axes[0], df)
    axes[0].set_ylabel("Battery (V)")
    axes[0].legend(loc="upper right", fontsize=8)

    # Panel 2: Motor temperature
    axes[1].plot(df["timestamp"], df["motor_temp_c"], color="#ff7f0e", label="Motor Temp (C)", linewidth=1.5)
    axes[1].scatter(anomalies["timestamp"], anomalies["motor_temp_c"], color="#d62728", s=24, label="Flagged Anomaly", zorder=5)
    _highlight_anomaly_windows(axes[1], df)
    axes[1].set_ylabel("Motor Temp (C)")
    axes[1].legend(loc="upper left", fontsize=8)

    # Panel 3: GPS drift on left axis and altitude on right axis
    axes[2].plot(df["timestamp"], df["gps_drift_m"], color="#2ca02c", label="GPS Drift (m)", linewidth=1.5)
    axes[2].scatter(anomalies["timestamp"], anomalies["gps_drift_m"], color="#d62728", s=24, label="Flagged Anomaly", zorder=5)
    _highlight_anomaly_windows(axes[2], df)
    axes[2].set_ylabel("GPS Drift (m)")

    ax_alt = axes[2].twinx()
    ax_alt.plot(df["timestamp"], df["altitude_m"], color="#17becf", linestyle="--", alpha=0.8, label="Altitude (m)", linewidth=1.3)
    ax_alt.set_ylabel("Altitude (m)")
    ax_alt.grid(False)

    lines_1, labels_1 = axes[2].get_legend_handles_labels()
    lines_2, labels_2 = ax_alt.get_legend_handles_labels()
    axes[2].legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper left", fontsize=8)

    # Panel 4: Isolation Forest anomaly score over time
    axes[3].plot(df["timestamp"], df["anomaly_score"], color="#4a4e69", label="Anomaly Score", linewidth=1.4)
    axes[3].scatter(anomalies["timestamp"], anomalies["anomaly_score"], color="#d62728", s=24, label="Flagged Anomaly", zorder=5)
    _highlight_anomaly_windows(axes[3], df)
    axes[3].set_ylabel("Anomaly Score")
    axes[3].set_xlabel("Timestamp (UTC)")
    axes[3].legend(loc="upper left", fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_png, dpi=200)
    plt.close(fig)
    print(f"Saved diagnostic chart to {output_png}")


def main() -> None:
    create_anomaly_chart()


if __name__ == "__main__":
    main()