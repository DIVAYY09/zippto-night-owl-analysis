"""Run the Zippto Night Owl pipeline: cleaning, M1/M2/M3 reports, M4/robustness notebooks, Parquet."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipeline import run_full_pipeline


def main() -> None:
    summary = run_full_pipeline()
    parquet_mb = summary["parquet_path"].stat().st_size / (1024 * 1024)
    print(f"orders_fact rows   : {summary['orders_fact_rows']:,}")
    print(f"Parquet written    : {summary['parquet_path']} ({parquet_mb:.2f} MB)")
    print(f"Assigned counts    : {summary['assigned_counts_path']}")
    print(f"Bootstrap cache    : {summary['bootstrap_path']}")
    print(f"Forecast Parquet   : {summary['forecast_path']}")
    print(f"Backtest Parquet   : {summary['backtest_path']}")
    print(f"Data quality (M1)  : {summary['data_quality_path']}")
    print(f"Unit economics (M2): {summary['unit_economics_path']}")
    print(f"Decision checks    : {summary['decision_checks_path']}")
    print(f"Answers (M3)       : {summary['answers_path']}")
    print(f"Bonus report       : {summary['bonus_path']}")
    print(f"Robustness nb      : {summary['robustness_nb_path']}")
    print(f"Experiment nb (M4) : {summary['experiment_nb_path']}")


if __name__ == "__main__":
    main()
