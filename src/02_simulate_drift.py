"""Имитация дрейфа — сдвиг age (+5) и изменение распределения классов."""
import os
import pandas as pd
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def main():
    prod = pd.read_parquet(os.path.join(DATA_DIR, "production_clean.parquet"))

    # 2.1 Data drift: сдвиг age на +5 лет
    if "age" in prod.columns:
        age_before = prod["age"].mean()
        prod["age"] = prod["age"] + 5
        print(f"Age mean: {age_before:.1f} -> {prod['age'].mean():.1f}")

    # 2.2 Concept drift: инвертируем 30% меток target
    np.random.seed(42)
    flip_mask = np.random.random(len(prod)) < 0.3
    prod.loc[flip_mask, "target"] = 1 - prod.loc[flip_mask, "target"]

    print("Class distribution before/after drift:")
    print("  after:", prod["target"].value_counts(normalize=True).to_dict())

    prod.to_parquet(os.path.join(DATA_DIR, "production_drifted.parquet"))
    print("Сохранено: data/production_drifted.parquet")


if __name__ == "__main__":
    main()