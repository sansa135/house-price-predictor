"""
predict.py
----------
Loads the trained pipeline and predicts a house price from raw feature
inputs. This is the module the Flask API (api.py) calls.

CLI usage:
    python src/predict.py --sqft 1800 --bedrooms 3 --bathrooms 2 \\
        --city Riverdale --condition Good --year_built 2005 \\
        --lot_size_sqft 5500 --garage_spaces 2 --stories 2 \\
        --has_pool 0 --has_basement 1 --school_rating 7 \\
        --crime_index 35 --distance_to_city_center_km 6.2
"""

import argparse
import json
import os

import joblib
import pandas as pd

from features import ALL_FEATURES, CATEGORICAL_FEATURES

VALID_CITIES = ["Springfield", "Riverdale", "Fairview", "Clinton", "Georgetown", "Madison"]
VALID_CONDITIONS = ["Poor", "Fair", "Good", "Excellent"]


class HousePricePredictor:
    def __init__(self, models_dir: str = "models"):
        self.model = joblib.load(os.path.join(models_dir, "house_price_model.joblib"))

    def predict(self, features: dict) -> dict:
        missing = [f for f in ALL_FEATURES if f not in features]
        if missing:
            raise ValueError(f"Missing required fields: {missing}")

        row = {f: features[f] for f in ALL_FEATURES}
        X = pd.DataFrame([row])

        price = float(self.model.predict(X)[0])

        # A simple, transparent uncertainty band. If the underlying model is a
        # forest, use the spread across trees for a data-driven interval;
        # otherwise fall back to a flat +/-10% band so the API always returns
        # something usable.
        from sklearn.ensemble import RandomForestRegressor

        model_step = self.model.named_steps["model"]
        low, high = price * 0.9, price * 1.1
        if isinstance(model_step, RandomForestRegressor):
            # Each tree in a random forest predicts the actual target directly,
            # so the spread across trees is a meaningful, data-driven interval.
            X_transformed = self.model.named_steps["preprocess"].transform(X)
            tree_preds = [float(est.predict(X_transformed)[0]) for est in model_step.estimators_]
            low, high = float(min(tree_preds)), float(max(tree_preds))
        # Note: for GradientBoostingRegressor, individual trees predict residuals
        # (not the raw target), so their spread isn't a valid uncertainty interval.
        # We fall back to the flat +/-10% band for that model instead.

        return {
            "input_features": row,
            "predicted_price": round(price, 2),
            "estimated_range": {"low": round(low, 2), "high": round(high, 2)},
        }


def _parse_args():
    parser = argparse.ArgumentParser(description="Predict a house price from feature inputs")
    parser.add_argument("--models_dir", type=str, default="models")
    parser.add_argument("--city", type=str, required=True, choices=VALID_CITIES)
    parser.add_argument("--condition", type=str, required=True, choices=VALID_CONDITIONS)
    parser.add_argument("--sqft", type=float, required=True)
    parser.add_argument("--bedrooms", type=int, required=True)
    parser.add_argument("--bathrooms", type=float, required=True)
    parser.add_argument("--lot_size_sqft", type=float, required=True)
    parser.add_argument("--year_built", type=int, required=True)
    parser.add_argument("--garage_spaces", type=int, required=True)
    parser.add_argument("--stories", type=float, required=True)
    parser.add_argument("--has_pool", type=int, choices=[0, 1], required=True)
    parser.add_argument("--has_basement", type=int, choices=[0, 1], required=True)
    parser.add_argument("--school_rating", type=int, required=True)
    parser.add_argument("--crime_index", type=float, required=True)
    parser.add_argument("--distance_to_city_center_km", type=float, required=True)
    return parser.parse_args()


def main():
    args = _parse_args()
    predictor = HousePricePredictor(models_dir=args.models_dir)

    features = vars(args).copy()
    features.pop("models_dir")
    features["house_age_years"] = 2026 - features["year_built"]

    result = predictor.predict(features)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
