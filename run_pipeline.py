import argparse
from src.generate_telemetry import main as generate_main
from src.preprocess_and_detect import run_preprocessing_and_detection
from src.store_and_query import main as store_main
from src.visualize import main as visualize_main


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the UAV Telemetry Anomaly Detection pipeline.")
    parser.add_argument(
        "--contamination",
        type=float,
        default=0.06,
        help="Expected proportion of anomalies in telemetry stream (default: 0.06)",
    )
    return parser.parse_args()


def run_all(contamination: float = 0.06) -> None:
    """Execute the end-to-end UAV telemetry anomaly detection pipeline."""
    generate_main()
    run_preprocessing_and_detection(contamination=contamination)
    store_main()
    visualize_main()
    print("\nEnd-to-end pipeline completed successfully.")


if __name__ == "__main__":
    args = parse_args()
    run_all(contamination=args.contamination)