"""Расчёт fairness (Demographic Parity, Equal Opportunity) по sex."""
import os
import pandas as pd
from sklearn.metrics import confusion_matrix

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def extract_sex(df: pd.DataFrame) -> pd.Series:
    """Возвращает пол: из колонки sex или парсит personal_status."""
    if "sex" in df.columns:
        return df["sex"].astype(str).reset_index(drop=True)

    if "personal_status" in df.columns:
        return (
            df["personal_status"]
            .astype(str)
            .str.contains("female", case=False, na=False)
            .map({True: "female", False: "male"})
            .reset_index(drop=True)
        )

    raise KeyError(
        "Нет колонки 'sex' или 'personal_status'. "
        f"Доступные колонки: {list(df.columns)}"
    )


def calculate_fairness(y_true, y_pred, sensitive_col, sensitive_values):
    results = {}
    for val in sensitive_values:
        mask = (sensitive_col == val).values
        y_t = y_true[mask]
        y_p = y_pred[mask]

        if len(y_t) == 0:
            continue

        positive_rate = y_p.mean()
        tn, fp, fn, tp = confusion_matrix(y_t, y_p, labels=[0, 1]).ravel()
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        results[val] = {
            "positive_rate": float(positive_rate),
            "tpr": float(tpr),
            "n_samples": int(mask.sum()),
        }

    vals = list(results.keys())
    if len(vals) < 2:
        raise ValueError(f"Для расчёта fairness нужны 2 группы, получено: {results}")

    dp_gap = abs(
        results[vals[0]]["positive_rate"] - results[vals[1]]["positive_rate"]
    )
    eo_gap = abs(results[vals[0]]["tpr"] - results[vals[1]]["tpr"])

    return {
        "group_stats": results,
        "demographic_parity_gap": float(dp_gap),
        "equal_opportunity_gap": float(eo_gap),
    }


def main():
    prod = pd.read_parquet(os.path.join(DATA_DIR, "production_drifted.parquet"))

    y_true = pd.Series(prod["target"].values)
    y_pred = pd.Series(prod["prediction"].values)
    sex_col = extract_sex(prod)  # <-- здесь больше нет prod["sex"]

    fairness = calculate_fairness(y_true, y_pred, sex_col, ["male", "female"])

    print("=== Fairness по sex (после дрейфа) ===")
    print(f"Demographic Parity gap: {fairness['demographic_parity_gap']:.4f}")
    print(f"Equal Opportunity gap:  {fairness['equal_opportunity_gap']:.4f}")
    for group, stats in fairness["group_stats"].items():
        print(
            f"  {group}: positive_rate={stats['positive_rate']:.3f}, "
            f"TPR={stats['tpr']:.3f}, n={stats['n_samples']}"
        )


if __name__ == "__main__":
    main()