"""Загрузка credit-g, обучение CatBoost, сохранение reference-данных."""
import os
import pandas as pd
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(DATA_DIR, exist_ok=True)


def main():
    data = fetch_openml("credit-g", version=1, as_frame=True)
    df = data.frame

    X = df.drop(columns=["class"])
    y = (df["class"] == "good").astype(int)

    X_ref, X_prod, y_ref, y_prod = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    cat_features = X.select_dtypes(include=["object", "category"]).columns.tolist()

    model = CatBoostClassifier(
        iterations=300,
        learning_rate=0.1,
        depth=6,
        verbose=0,
        random_seed=42,
    )
    model.fit(X_ref, y_ref, cat_features=cat_features)

    y_pred_ref = model.predict(X_ref)
    y_pred_prod = model.predict(X_prod)

    print(f"F1 reference:  {f1_score(y_ref, y_pred_ref):.4f}")
    print(f"F1 production: {f1_score(y_prod, y_pred_prod):.4f}")

    # Сохраняем reference и production (без дрейфа) для следующих шагов
    ref = X_ref.copy()
    ref["target"] = y_ref.values
    ref["prediction"] = y_pred_ref

    prod = X_prod.copy()
    prod["target"] = y_prod.values
    prod["prediction"] = y_pred_prod

    ref.to_parquet(os.path.join(DATA_DIR, "reference.parquet"))
    prod.to_parquet(os.path.join(DATA_DIR, "production_clean.parquet"))
    model.save_model(os.path.join(DATA_DIR, "catboost_model.cbm"))
    print("Сохранено: data/reference.parquet, data/production_clean.parquet, data/catboost_model.cbm")


if __name__ == "__main__":
    main()