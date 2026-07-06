# 🏠 House Price Predictor

An end-to-end regression project that predicts a house's market price from
its features (square footage, location, condition, amenities, etc.), served
behind a Flask API and ready to deploy on Render with or without Docker.

![Predicted vs Actual](models/predicted_vs_actual.png)

---

## Project structure

```
house-price-predictor/
├── api.py                    # Flask API + web form (deployment entrypoint)
├── app/
│   └── streamlit_app.py      # Interactive slider-based demo
├── src/
│   ├── generate_data.py      # Synthetic housing dataset generator
│   ├── features.py           # Shared feature list + preprocessing pipeline
│   ├── train.py               # Trains + compares Ridge / RF / GBM, saves best
│   ├── predict.py            # HousePricePredictor class — inference logic
│   └── evaluate.py           # Predicted-vs-actual + feature importance plots
├── tests/
│   └── test_pipeline.py      # Unit tests
├── data/                     # Generated dataset
├── models/                   # Trained model + metrics + plots
├── Dockerfile                # Docker deployment path
├── render.yaml                # No-Docker deployment path (Render Blueprint)
├── DEPLOYMENT.md             # Full deployment instructions
├── .github/workflows/ci.yml  # GitHub Actions: generate -> train -> test
└── requirements.txt
```

---

## Quickstart

```bash
git clone https://github.com/<your-username>/house-price-predictor.git
cd house-price-predictor
pip install -r requirements.txt

# 1. Generate the synthetic housing dataset
python src/generate_data.py --n 5000 --out data/houses.csv

# 2. Train + compare models, save the best one
python src/train.py --data data/houses.csv --models_dir models

# 3. (optional) Regenerate evaluation plots
python src/evaluate.py --data ../data/houses.csv --models_dir ../models

# 4. Predict from the CLI
python src/predict.py --sqft 1800 --bedrooms 3 --bathrooms 2 \
  --city Riverdale --condition Good --year_built 2005 \
  --lot_size_sqft 5500 --garage_spaces 2 --stories 2 \
  --has_pool 0 --has_basement 1 --school_rating 7 \
  --crime_index 35 --distance_to_city_center_km 6.2

# 5. Launch the Flask API
python api.py
# then in another terminal:
curl -X POST http://localhost:5000/predict -H "Content-Type: application/json" \
  -d '{"city":"Riverdale","condition":"Good","sqft":1800,"bedrooms":3,"bathrooms":2,"lot_size_sqft":5500,"house_age_years":21,"garage_spaces":2,"stories":2,"has_pool":0,"has_basement":1,"school_rating":7,"crime_index":35,"distance_to_city_center_km":6.2}'

# 6. Or launch the Streamlit demo
streamlit run app/streamlit_app.py
```

---

## Data

`src/generate_data.py` builds a synthetic but non-trivial dataset: price is a
function of square footage, city (different $/sqft baselines), condition,
bedrooms/bathrooms, lot size, house age, garage, pool, basement, school
rating, crime index, and distance to city center — plus realistic noise. This
keeps the whole project reproducible with no external download or data
license required. Swap in a real dataset (Kaggle's Ames Housing / House
Prices, an MLS export, a real-estate API) by matching the column names in
`src/features.py`.

## Model

`train.py` compares three models via 5-fold cross-validated R² on the
training set, then reports held-out test metrics:

| Model | CV R² | Test R² | Test MAE | Test MAPE |
|---|---|---|---|---|
| Ridge Regression | ~0.92 | ~0.92 | ~$32.7k | ~13.0% |
| Random Forest | ~0.93 | ~0.93 | ~$32.0k | ~11.3% |
| **Gradient Boosting (winner)** | **~0.95** | **~0.95** | **~$25.4k** | **~8.3%** |

(Run `python src/train.py` yourself — exact numbers vary slightly by random seed / data regeneration.)

These numbers are realistic, not suspiciously perfect, because real noise is
baked into the price generation — that's intentional, since a portfolio
project claiming R²=1.00 on a "real-world" prediction task is a red flag in
an interview, not a strength.

`src/evaluate.py` regenerates `models/predicted_vs_actual.png` (shown above)
and `models/feature_importance.png`. Feature importances line up with
intuition: square footage dominates, followed by city (location effects),
condition, and crime index — a useful sanity check that the model learned
something sensible rather than overfitting noise.

## Prediction API

`predict.py`'s `HousePricePredictor.predict()` returns a point estimate plus
an **estimated range**:
- If the winning model is a Random Forest, the range comes from the spread
  across individual trees' predictions (a genuine, data-driven interval).
- Otherwise (e.g. the Gradient Boosting winner), it falls back to a flat
  ±10% band — individual boosting-stage trees predict residuals, not the
  raw price, so their spread isn't a meaningful interval. This is called out
  explicitly in the code rather than silently returning something misleading.

A cleaner solution for production would be `GradientBoostingRegressor` with
quantile loss (predicting the 10th/90th percentile directly) or a proper
conformal prediction wrapper — noted here as a known simplification, not
hidden.

---

## Deployment

See [DEPLOYMENT.md](DEPLOYMENT.md) for full instructions to deploy on
**Render**, both **with Docker** and **without Docker**.

---

## What I'd add for a production version

- Real listings data instead of synthetic, with proper train/validation/test
  splits by time (to avoid leaking future market trends into training)
- Quantile regression or conformal prediction for real uncertainty intervals
- Geocoding real addresses instead of a fixed city list, with actual
  lat/long-based distance and neighborhood features
- Monitoring for feature/price drift as the market changes, with scheduled retraining
- SHAP values per-prediction so an end user sees *why* a specific price was estimated
- A/B testing against a simple comparable-sales baseline before trusting the model in production

---

## Tech stack

`Python` · `scikit-learn` · `pandas` · `Flask` · `Streamlit` · `pytest` · `Docker` · `Render` · `GitHub Actions`

---

## License

MIT — see [LICENSE](LICENSE).
