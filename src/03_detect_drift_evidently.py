"""Обнаружение дрейфа с помощью Evidently (API 0.7.x)."""
import os
import pandas as pd
from evidently import Report, Dataset, DataDefinition, BinaryClassification
from evidently.presets import DataDriftPreset
from evidently.metrics import ValueDrift

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
REPORTS_DIR = os.path.join(os.path.dirname(__file__), "..", "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)


def main():
    ref_df = pd.read_parquet(os.path.join(DATA_DIR, "reference.parquet"))
    prod_df = pd.read_parquet(os.path.join(DATA_DIR, "production_drifted.parquet"))

    numerical_features = ref_df.select_dtypes(include=["number"]).columns.drop(
        ["target", "prediction"], errors="ignore"
    ).tolist()

    categorical_features = (
        ref_df.select_dtypes(include=["object", "category"]).columns.tolist()
        + ["target", "prediction"]
    )

    data_def = DataDefinition(
        numerical_columns=numerical_features,
        categorical_columns=categorical_features,
        classification=[
            BinaryClassification(
                target="target",
                prediction_labels="prediction",
            )
        ],
    )

    ref_ds = Dataset.from_pandas(ref_df, data_definition=data_def)
    prod_ds = Dataset.from_pandas(prod_df, data_definition=data_def)

    # 3.1 Data Drift
    data_report = Report([DataDriftPreset()])
    data_snapshot = data_report.run(reference_data=ref_ds, current_data=prod_ds)
    data_snapshot.save_html(os.path.join(REPORTS_DIR, "data_drift_report.html"))

    # 3.2 Target Drift
    target_report = Report([ValueDrift(column="target")])
    target_snapshot = target_report.run(reference_data=ref_ds, current_data=prod_ds)
    target_snapshot.save_html(os.path.join(REPORTS_DIR, "target_drift_report.html"))

    # Извлечение результатов Data Drift
    result = data_snapshot.dict()
    metric = result["metrics"][0]["value"]
    share = metric.get("share", "n/a")
    count = metric.get("count", "n/a")
    print(f"Drift share: {share:.2%}" if isinstance(share, (int, float)) else f"Drift share: {share}")
    print(f"Drifted columns count: {count}")
    print(f"Dataset drift detected: {bool(share >= 0.5) if isinstance(share, (int, float)) else 'n/a'}")

    # Извлечение результатов Target Drift
    target_result = target_snapshot.dict()
    target_value = target_result["metrics"][0]["value"]
    print(f"Target drift score: {target_value}")
    print(f"Target drift detected: {bool(target_value < 0.05) if isinstance(target_value, (int, float)) else 'n/a'}")

    print("Отчёты сохранены в reports/data_drift_report.html и reports/target_drift_report.html")


if __name__ == "__main__":
    main()