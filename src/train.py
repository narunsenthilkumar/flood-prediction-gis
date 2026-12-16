"""
Train and compare two ML models (Implementation Guide sections 9-11).

Models: Logistic Regression (simple, interpretable baseline) and
Random Forest (ensemble, usually more accurate).

Features (all real, from data/processed/cleaned_data.csv):
    elevation_m, slope_deg, rainfall_mm, distance_river_km
Target: flooded (0 = not flooded, 1 = flooded)

Split: GroupShuffleSplit by event_id (guide section 9.3). Points from
the same flood event are near each other and look alike, so a random
split would leak information from train to test. Splitting by event
means the test set is whole flood events the model has never seen -
a fairer test of whether it generalises to a new flood.

Class imbalance: the data has about 2 flooded points for every
non-flooded one, so both models use class_weight="balanced" - without
it, a model can score well just by predicting "flooded" almost every
time (the plain Logistic Regression did exactly that: recall 0.98 but
only 25 of 294 non-flooded test points caught). Balanced weights make
the model pay attention to both classes.

The best model (highest F1-score, then recall) is used to score every
location. Scores are turned into risk levels with the guide's
thresholds: 0.00-0.33 Low, 0.33-0.66 Moderate, above 0.66 High.

Outputs:
    models/logistic_regression.pkl, models/random_forest.pkl
    data/processed/predictions.csv  (all locations + flood_probability + risk)
    data/processed/metrics.json     (test-set metrics for both models)

Run:  python src/train.py
"""

import json
import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE, "data", "processed", "cleaned_data.csv")

FEATURES = ["elevation_m", "slope_deg", "rainfall_mm", "distance_river_km"]
TARGET = "flooded"


def evaluate(name, y_true, y_pred):
    """Accuracy, precision, recall, F1 and confusion matrix for one model."""
    metrics = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    print(f"\n{name}:")
    for key in ["accuracy", "precision", "recall", "f1_score"]:
        print(f"  {key}: {metrics[key]:.4f}")
    print(classification_report(y_true, y_pred, zero_division=0))
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print(confusion_matrix(y_true, y_pred))
    return metrics


def classify_risk(probability):
    """Guide thresholds: <=0.33 Low, <=0.66 Moderate, else High."""
    if probability <= 0.33:
        return "Low"
    if probability <= 0.66:
        return "Moderate"
    return "High"


def main():
    df = pd.read_csv(DATA_PATH)
    print(f"Training on {len(df)} locations from {df['event_id'].nunique()} events")

    # Split by event so the test set holds whole unseen flood events.
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(df, groups=df["event_id"]))
    train_df, test_df = df.iloc[train_idx], df.iloc[test_idx]
    print(f"Train events: {sorted(train_df['event_id'].unique())}")
    print(f"Test events:  {sorted(test_df['event_id'].unique())}")
    X_train, y_train = train_df[FEATURES], train_df[TARGET]
    X_test, y_test = test_df[FEATURES], test_df[TARGET]

    # Logistic Regression - needs scaled features.
    lr_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(random_state=42, max_iter=1000,
                                          class_weight="balanced")),
    ])
    lr_pipeline.fit(X_train, y_train)
    y_pred_lr = lr_pipeline.predict(X_test)

    # Random Forest - no scaling needed.
    rf_pipeline = Pipeline([
        ("classifier", RandomForestClassifier(
            n_estimators=200, random_state=42,
            class_weight="balanced_subsample")),
    ])
    rf_pipeline.fit(X_train, y_train)
    y_pred_rf = rf_pipeline.predict(X_test)

    metrics = {
        "logistic_regression": evaluate("Logistic Regression", y_test, y_pred_lr),
        "random_forest": evaluate("Random Forest", y_test, y_pred_rf),
        "test_events": sorted(test_df["event_id"].unique().tolist()),
        "test_size": int(len(test_df)),
        "train_size": int(len(train_df)),
        "features": FEATURES,
    }

    # Best model = highest F1-score, then highest recall (guide section 10.4).
    best_name = max(
        ["logistic_regression", "random_forest"],
        key=lambda n: (metrics[n]["f1_score"], metrics[n]["recall"]))
    metrics["best_model"] = best_name
    print(f"\nBest model (by F1-score, then recall): {best_name}")

    best_model = lr_pipeline if best_name == "logistic_regression" else rf_pipeline

    # Score every location with the best model and classify the risk.
    df["flood_probability"] = best_model.predict_proba(df[FEATURES])[:, 1]
    df["risk"] = df["flood_probability"].apply(classify_risk)
    print("\nRisk counts (all locations):")
    print(df["risk"].value_counts().to_string())

    os.makedirs(os.path.join(BASE, "models"), exist_ok=True)
    joblib.dump(lr_pipeline, os.path.join(BASE, "models", "logistic_regression.pkl"))
    joblib.dump(rf_pipeline, os.path.join(BASE, "models", "random_forest.pkl"))
    print("Models saved to models/")

    df.to_csv(os.path.join(BASE, "data", "processed", "predictions.csv"), index=False)
    with open(os.path.join(BASE, "data", "processed", "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("Predictions saved to data/processed/predictions.csv")
    print("Metrics saved to data/processed/metrics.json")


if __name__ == "__main__":
    main()
