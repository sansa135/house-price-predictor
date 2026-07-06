"""
evaluate.py
-----------
Regenerates evaluation plots from the trained model + test data:
  1. Predicted vs Actual scatter plot
  2. Feature importance bar chart (for the winning tree-based model)

Run:
    python src/evaluate.py --data ../data/houses.csv --models_dir ../models
"""

import argparse
import json
import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split

from features import ALL_FEATURES, TARGET


def plot_predicted_vs_actual(model, X_test, y_test, out_path):
    preds = model.predict(X_test)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(y_test, preds, alpha=0.4, s=15, color="#2563eb")
    lims = [min(y_test.min(), preds.min()), max(y_test.max(), preds.max())]
    ax.plot(lims, lims, "--", color="gray", linewidth=1, label="Perfect prediction")
    ax.set_xlabel("Actual Price ($)")
    ax.set_ylabel("Predicted Price ($)")
    ax.set_title("Predicted vs. Actual House Prices (Test Set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved -> {out_path}")


def plot_feature_importance(metrics, out_path, top_n=12):
    fi = metrics.get("feature_importance")
    if not fi:
        print("No feature_importance in metrics.json (best model wasn't tree-based); skipping.")
        return

    top = fi[:top_n]
    names = [n.replace("num__", "").replace("cat__", "") for n, _ in top][::-1]
    values = [v for _, v in top][::-1]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(names, values, color="#16a34a")
    ax.set_xlabel("Importance")
    ax.set_title(f"Top {top_n} Feature Importances ({metrics['best_model']})")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="../data/houses.csv")
    parser.add_argument("--models_dir", type=str, default="../models")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    X = df[ALL_FEATURES]
    y = df[TARGET]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = joblib.load(os.path.join(args.models_dir, "house_price_model.joblib"))
    with open(os.path.join(args.models_dir, "metrics.json")) as f:
        metrics = json.load(f)

    plot_predicted_vs_actual(
        model, X_test, y_test, os.path.join(args.models_dir, "predicted_vs_actual.png")
    )
    plot_feature_importance(
        metrics, os.path.join(args.models_dir, "feature_importance.png")
    )


if __name__ == "__main__":
    main()
