"""
Model evaluation (Implementation Guide section 10).

Loads the two saved models and the cleaned data, re-splits by event
(GroupShuffleSplit, same seed as train.py, so the test set is identical),
and prints accuracy, precision, recall, F1-score, the classification
report and the confusion matrix for each model. Also draws the two
confusion matrices as PNG files in plots/ for the README and the video.

Run:  python src/evaluate.py
"""

import json
import os

import joblib
import matplotlib
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import GroupShuffleSplit

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES = ["elevation_m", "slope_deg", "rainfall_mm", "distance_river_km"]
TARGET = "flooded"


def main():
    df = pd.read_csv(os.path.join(BASE, "data", "processed", "cleaned_data.csv"))
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    _, test_idx = next(gss.split(df, groups=df["event_id"]))
    test_df = df.iloc[test_idx]
    X_test, y_test = test_df[FEATURES], test_df[TARGET]

    os.makedirs(os.path.join(BASE, "plots"), exist_ok=True)
    results = {}
    for name, label in [("logistic_regression", "Logistic Regression"),
                        ("random_forest", "Random Forest")]:
        model = joblib.load(os.path.join(BASE, "models", f"{name}.pkl"))
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        results[name] = {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "confusion_matrix": cm.tolist(),
        }
        print(f"\n{label}:")
        print(f"  Accuracy:  {results[name]['accuracy']:.4f}")
        print(f"  Precision: {results[name]['precision']:.4f}")
        print(f"  Recall:    {results[name]['recall']:.4f}")
        print(f"  F1-Score:  {results[name]['f1_score']:.4f}")
        print(classification_report(y_test, y_pred, zero_division=0))
        print(cm)

        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Not flooded", "Flooded"],
                    yticklabels=["Not flooded", "Flooded"])
        plt.title(f"Confusion Matrix - {label}")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()
        plt.savefig(os.path.join(BASE, "plots", f"confusion_matrix_{name}.png"))
        plt.close()

    # Keep the best-model / test-set info that train.py wrote.
    metrics_path = os.path.join(BASE, "data", "processed", "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            existing = json.load(f)
        for key in ["best_model", "test_events", "test_size",
                    "train_size", "features"]:
            if key in existing:
                results[key] = existing[key]
    with open(metrics_path, "w") as f:
        json.dump(results, f, indent=2)
    print("\nConfusion-matrix plots saved to plots/. Metrics saved to "
          "data/processed/metrics.json")


if __name__ == "__main__":
    main()
