"""
train.py
--------
Trains and compares regression models for house price prediction,
picks the best by cross-validated R^2, evaluates on a held-out test set,
and serializes the winning pipeline + metrics to /models.

Run:
    python src/train.py --data data/houses.csv
"""

import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from features import ALL_FEATURES, TARGET, build_preprocessor

CANDIDATE_MODELS = {
    "ridge": Ridge(alpha=1.0),
    "random_forest": RandomForestRegressor(
        n_estimators=300, max_depth=None, min_samples_leaf=2,
        random_state=42, n_jobs=-1,
    ),
    "gradient_boosting": GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=3, random_state=42,
    ),
}


def build_pipeline(model) -> Pipeline:
    return Pipeline([
        ("preprocess", build_preprocessor()),
        ("model", model),
    ])


def main():
    parser = argparse.ArgumentParser(description="Train house price regression models")
    parser.add_argument("--data", type=str, default="data/houses.csv")
    parser.add_argument("--models_dir", type=str, default="models")
    parser.add_argument("--test_size", type=float, default=0.2)
    args = parser.parse_args()

    os.makedirs(args.models_dir, exist_ok=True)

    df = pd.read_csv(args.data)
    X = df[ALL_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42
    )

    results = {}
    best_name, best_pipe, best_cv_r2 = None, None, -np.inf

    for name, model in CANDIDATE_MODELS.items():
        pipe = build_pipeline(model)
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring="r2", n_jobs=-1)
        cv_r2_mean = cv_scores.mean()

        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        test_r2 = r2_score(y_test, preds)
        test_mae = mean_absolute_error(y_test, preds)
        test_mape = mean_absolute_percentage_error(y_test, preds)

        results[name] = {
            "cv_r2_mean": float(cv_r2_mean),
            "cv_r2_std": float(cv_scores.std()),
            "test_r2": float(test_r2),
            "test_mae": float(test_mae),
            "test_mape": float(test_mape),
        }

        print(f"\n=== {name} ===")
        print(f"CV R^2 (train): {cv_r2_mean:.4f} +/- {cv_scores.std():.4f}")
        print(f"Test R^2: {test_r2:.4f} | Test MAE: ${test_mae:,.0f} | Test MAPE: {test_mape*100:.2f}%")

        if cv_r2_mean > best_cv_r2:
            best_name, best_pipe, best_cv_r2 = name, pipe, cv_r2_mean

    print(f"\nBest model by CV R^2: {best_name} ({best_cv_r2:.4f})")

    # Feature importances (only meaningful for tree-based models)
    feature_importance = None
    model_step = best_pipe.named_steps["model"]
    if hasattr(model_step, "feature_importances_"):
        feature_names = best_pipe.named_steps["preprocess"].get_feature_names_out()
        importances = model_step.feature_importances_
        feature_importance = sorted(
            zip(feature_names.tolist(), importances.tolist()),
            key=lambda x: x[1], reverse=True,
        )

    joblib.dump(best_pipe, os.path.join(args.models_dir, "house_price_model.joblib"))

    metrics = {
        "best_model": best_name,
        "all_models": results,
        "feature_importance": feature_importance,
        "features_used": ALL_FEATURES,
    }
    with open(os.path.join(args.models_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved best model ({best_name}) + metrics to '{args.models_dir}/'")


if __name__ == "__main__":
    main()
