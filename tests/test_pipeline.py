"""
tests/test_pipeline.py
-----------------------
Basic sanity tests. Run with: pytest -v

Assumes models/ already exists (run generate_data.py + train.py first),
which the CI workflow does automatically.
"""

import os
import sys

import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
MODEL_EXISTS = os.path.exists(os.path.join(MODELS_DIR, "house_price_model.joblib"))


def test_generate_data_produces_expected_columns():
    from generate_data import generate

    df = generate(200)
    expected = {
        "city", "sqft", "bedrooms", "bathrooms", "lot_size_sqft", "year_built",
        "house_age_years", "garage_spaces", "stories", "condition", "has_pool",
        "has_basement", "school_rating", "crime_index",
        "distance_to_city_center_km", "price",
    }
    assert expected.issubset(df.columns)
    assert len(df) == 200
    assert (df["price"] > 0).all()


def test_generate_data_price_correlates_with_sqft():
    """Sanity check: bigger houses should, on average, cost more."""
    from generate_data import generate

    df = generate(2000)
    corr = df["sqft"].corr(df["price"])
    assert corr > 0.5


@pytest.mark.skipif(not MODEL_EXISTS, reason="Trained model artifacts not found; run train.py first.")
def test_predictor_returns_expected_keys():
    from predict import HousePricePredictor

    predictor = HousePricePredictor(models_dir=MODELS_DIR)
    features = {
        "city": "Riverdale", "condition": "Good", "sqft": 1800, "bedrooms": 3,
        "bathrooms": 2, "lot_size_sqft": 5500, "house_age_years": 21,
        "garage_spaces": 2, "stories": 2, "has_pool": 0, "has_basement": 1,
        "school_rating": 7, "crime_index": 35, "distance_to_city_center_km": 6.2,
    }
    result = predictor.predict(features)

    assert "predicted_price" in result
    assert "estimated_range" in result
    assert result["predicted_price"] > 0
    assert result["estimated_range"]["low"] <= result["predicted_price"] <= result["estimated_range"]["high"]


@pytest.mark.skipif(not MODEL_EXISTS, reason="Trained model artifacts not found; run train.py first.")
def test_predictor_raises_on_missing_field():
    from predict import HousePricePredictor

    predictor = HousePricePredictor(models_dir=MODELS_DIR)
    with pytest.raises(ValueError):
        predictor.predict({"city": "Riverdale"})


@pytest.mark.skipif(not MODEL_EXISTS, reason="Trained model artifacts not found; run train.py first.")
def test_predictor_more_sqft_generally_costs_more():
    """Directional sanity check on the trained model, holding other features fixed."""
    from predict import HousePricePredictor

    predictor = HousePricePredictor(models_dir=MODELS_DIR)
    base = {
        "city": "Riverdale", "condition": "Good", "bedrooms": 3,
        "bathrooms": 2, "lot_size_sqft": 5500, "house_age_years": 21,
        "garage_spaces": 2, "stories": 2, "has_pool": 0, "has_basement": 1,
        "school_rating": 7, "crime_index": 35, "distance_to_city_center_km": 6.2,
    }
    small = predictor.predict({**base, "sqft": 1000})
    large = predictor.predict({**base, "sqft": 3500})
    assert large["predicted_price"] > small["predicted_price"]
