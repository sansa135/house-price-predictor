"""
features.py
-----------
Defines the preprocessing pipeline shared by training and inference:
numeric scaling + one-hot encoding of categoricals, wrapped in a
ColumnTransformer so it can be serialized as part of the sklearn Pipeline.
"""

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "sqft", "bedrooms", "bathrooms", "lot_size_sqft", "house_age_years",
    "garage_spaces", "stories", "has_pool", "has_basement",
    "school_rating", "crime_index", "distance_to_city_center_km",
]

CATEGORICAL_FEATURES = ["city", "condition"]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

TARGET = "price"


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
