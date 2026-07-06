"""
generate_data.py
-----------------
Generates a synthetic but realistic house-price dataset.

In a real project you would swap this for actual listings data (Zillow,
Kaggle's "House Prices" / Ames Housing dataset, a real-estate API, or an
MLS export). This generator exists so the whole project is reproducible
without needing an internet connection or a license to redistribute data.

The price is built from a real (non-trivial) formula over the features
plus noise, so the model has genuine signal to learn — unlike a purely
random target, this lets you sanity-check feature importances against
intuition (more sqft -> higher price, more crime -> lower price, etc).

Run:
    python src/generate_data.py --n 5000 --out data/houses.csv
"""

import argparse
import numpy as np
import pandas as pd

RNG_SEED = 42


def generate(n_rows: int, seed: int = RNG_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    cities = ["Springfield", "Riverdale", "Fairview", "Clinton", "Georgetown", "Madison"]
    city_base_price = {  # $/sqft baseline that differs by city desirability
        "Springfield": 145, "Riverdale": 210, "Fairview": 175,
        "Clinton": 130, "Georgetown": 260, "Madison": 190,
    }

    condition_labels = ["Poor", "Fair", "Good", "Excellent"]
    condition_multiplier = {"Poor": 0.85, "Fair": 0.95, "Good": 1.05, "Excellent": 1.18}

    city = rng.choice(cities, size=n_rows)
    sqft = rng.normal(1800, 650, size=n_rows).clip(400, 6000)
    bedrooms = rng.integers(1, 6, size=n_rows)
    bathrooms = (rng.integers(1, 5, size=n_rows) + rng.choice([0, 0.5], size=n_rows))
    lot_size = rng.normal(6000, 2500, size=n_rows).clip(500, 30000)
    year_built = rng.integers(1930, 2024, size=n_rows)
    house_age = 2026 - year_built
    garage_spaces = rng.integers(0, 4, size=n_rows)
    stories = rng.choice([1, 1.5, 2, 2.5, 3], size=n_rows, p=[0.35, 0.1, 0.35, 0.1, 0.1])
    condition = rng.choice(condition_labels, size=n_rows, p=[0.08, 0.27, 0.45, 0.20])
    has_pool = rng.choice([0, 1], size=n_rows, p=[0.85, 0.15])
    has_basement = rng.choice([0, 1], size=n_rows, p=[0.55, 0.45])
    school_rating = rng.integers(1, 11, size=n_rows)          # 1-10, higher is better
    crime_index = rng.normal(50, 20, size=n_rows).clip(0, 100)  # higher = more crime
    distance_to_city_center_km = rng.exponential(8, size=n_rows).clip(0.2, 60)

    base_price_per_sqft = np.array([city_base_price[c] for c in city])
    cond_mult = np.array([condition_multiplier[c] for c in condition])

    price = (
        sqft * base_price_per_sqft * cond_mult
        + bedrooms * 4500
        + bathrooms * 7000
        + garage_spaces * 6000
        + has_pool * 18000
        + has_basement * 12000
        + school_rating * 3200
        - crime_index * 900
        - house_age * 550
        - distance_to_city_center_km * 1100
        + (stories - 1) * 5000
    )

    # Multiplicative noise (bigger homes have proportionally bigger noise, like real markets)
    noise = rng.normal(1.0, 0.08, size=n_rows)
    price = (price * noise).clip(40000, None)

    df = pd.DataFrame({
        "city": city,
        "sqft": sqft.round(0).astype(int),
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "lot_size_sqft": lot_size.round(0).astype(int),
        "year_built": year_built,
        "house_age_years": house_age,
        "garage_spaces": garage_spaces,
        "stories": stories,
        "condition": condition,
        "has_pool": has_pool,
        "has_basement": has_basement,
        "school_rating": school_rating,
        "crime_index": crime_index.round(1),
        "distance_to_city_center_km": distance_to_city_center_km.round(2),
        "price": price.round(0).astype(int),
    })

    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic house price dataset")
    parser.add_argument("--n", type=int, default=5000, help="Number of houses to generate")
    parser.add_argument("--out", type=str, default="data/houses.csv", help="Output CSV path")
    args = parser.parse_args()

    df = generate(args.n)
    df.to_csv(args.out, index=False)
    print(f"Generated {len(df)} houses -> {args.out}")
    print(df.describe(include="all").T[["count", "mean", "min", "max"]] if False else df.head())
    print("\nPrice stats:")
    print(df["price"].describe())
