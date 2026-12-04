from pathlib import Path
import sqlite3
import pandas as pd

ANOMALIES_TABLE = "telemetry_anomalies"
SUMMARY_TABLE = "flight_anomaly_summary"
BREAKDOWN_TABLE = "fault_type_breakdown"


def store_and_query_results(
    scored_csv: Path = Path("data/uav_telemetry_scored.csv"),
    db_path: Path = Path("data/telemetry_results.db"),
) -> None:
    """Persist detected anomalies, fault breakdowns, and flight summary to SQLite."""
    df = pd.read_csv(scored_csv)
    anomalies_df = df[df["is_anomaly"] == 1].copy()

    total_records = int(len(df))
    anomaly_count = int(len(anomalies_df))
    anomaly_rate_pct = round((anomaly_count / total_records) * 100.0, 2) if total_records else 0.0
    max_score = float(df["anomaly_score"].max()) if total_records else 0.0

    summary_df = pd.DataFrame([{
        "total_records": total_records,
        "anomaly_count": anomaly_count,
        "anomaly_rate_pct": anomaly_rate_pct,
        "max_anomaly_score": round(max_score, 4),
    }])

    breakdown_df = (
        anomalies_df.groupby("fault_type", as_index=False)
        .agg(
            event_count=("is_anomaly", "count"),
            avg_anomaly_score=("anomaly_score", "mean"),
        )
        .sort_values("event_count", ascending=False)
    )
    breakdown_df["avg_anomaly_score"] = breakdown_df["avg_anomaly_score"].round(4)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        anomalies_df.to_sql(ANOMALIES_TABLE, conn, if_exists="replace", index=False)
        summary_df.to_sql(SUMMARY_TABLE, conn, if_exists="replace", index=False)
        breakdown_df.to_sql(BREAKDOWN_TABLE, conn, if_exists="replace", index=False)

        # Query summary metrics, fault counts, and top-severity anomaly events from SQLite
        summary_query = f"SELECT * FROM {SUMMARY_TABLE};"
        breakdown_query = f"SELECT * FROM {BREAKDOWN_TABLE} ORDER BY event_count DESC;"
        top_anomalies_query = f"""
            SELECT
                timestamp,
                fault_type,
                ROUND(altitude_m, 2) AS altitude_m,
                ROUND(battery_v, 2) AS battery_v,
                ROUND(motor_temp_c, 2) AS motor_temp_c,
                ROUND(gps_drift_m, 2) AS gps_drift_m,
                anomaly_score
            FROM {ANOMALIES_TABLE}
            ORDER BY anomaly_score DESC
            LIMIT 5;
        """

        queried_summary = pd.read_sql_query(summary_query, conn)
        queried_breakdown = pd.read_sql_query(breakdown_query, conn)
        top_anomalies = pd.read_sql_query(top_anomalies_query, conn)

    print(f"\nStored SQLite results in {db_path}")
    print("\n--- SQLite Flight Summary ---")
    print(queried_summary.to_string(index=False))
    print("\n--- SQLite Fault Type Breakdown ---")
    print(queried_breakdown.to_string(index=False))
    print("\n--- Top 5 Anomalies by Score (SQL Query) ---")
    print(top_anomalies.to_string(index=False))


def main() -> None:
    store_and_query_results()


if __name__ == "__main__":
    main()