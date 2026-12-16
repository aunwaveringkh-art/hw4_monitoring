"""Экспорт F1 в Prometheus (Gauge + HTTP endpoint :8000)."""
import os
import time
import pandas as pd
from sklearn.metrics import f1_score
from prometheus_client import start_http_server, Gauge

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

F1_GAUGE = Gauge(
    "model_f1_score",
    "Current F1 score of the credit risk model",
)


def main():
    prod = pd.read_parquet(os.path.join(DATA_DIR, "production_drifted.parquet"))
    current_f1 = f1_score(prod["target"], prod["prediction"])
    F1_GAUGE.set(current_f1)
    print(f"F1 exported: {current_f1:.4f}")

    start_http_server(8000)
    print("Prometheus endpoint: http://localhost:8000/metrics")
    print("Ctrl+C для остановки")

    try:
        while True:
            time.sleep(60)
            # В реальной системе здесь — пересчёт F1 на свежих данных
    except KeyboardInterrupt:
        print("Остановлено.")


if __name__ == "__main__":
    main()