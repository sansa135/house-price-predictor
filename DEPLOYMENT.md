# Deploying to Render

This project supports two deployment paths on [Render](https://render.com):

| | No Docker (native Python runtime) | Docker |
|---|---|---|
| Config file | `render.yaml` | `Dockerfile` |
| Best for | Quick deploys, portfolio demos | Reproducible builds, custom system deps |

Either way, the deployed app is `api.py` — a Flask service exposing:
- `GET /` — an HTML form to manually test the model
- `POST /predict` — JSON API (feature dict → prediction JSON)
- `GET /health` — health check endpoint

---

## Option A — Deploy WITHOUT Docker

1. Push this repo to GitHub.
2. Render Dashboard → **New** → **Blueprint** → connect your repo.
3. Render reads `render.yaml` and shows the service it will create. Click **Apply**.
4. Render installs dependencies, regenerates the synthetic dataset, trains the
   model, then starts `gunicorn api:app --bind 0.0.0.0:$PORT`.

**Manual setup instead of Blueprint:**
- Build Command:
  ```
  pip install -r requirements.txt && python src/generate_data.py --n 5000 --out data/houses.csv && python src/train.py --data data/houses.csv --models_dir models
  ```
- Start Command:
  ```
  gunicorn api:app --bind 0.0.0.0:$PORT
  ```

**Free tier note:** spins down after 15 minutes idle; next request takes ~30–60s to wake up.

---

## Option B — Deploy WITH Docker

Test locally first:
```bash
docker build -t house-price-predictor .
docker run -p 10000:10000 -e PORT=10000 house-price-predictor
# visit http://localhost:10000
```

Deploy: push to GitHub → Render → **New** → **Web Service** → connect repo.
Render auto-detects the `Dockerfile` and sets Runtime to Docker — no build/start
commands needed.

---

## Testing the deployed API

```bash
curl -X POST https://<your-app>.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{
    "city": "Riverdale", "condition": "Good", "sqft": 1800, "bedrooms": 3,
    "bathrooms": 2, "lot_size_sqft": 5500, "house_age_years": 21,
    "garage_spaces": 2, "stories": 2, "has_pool": 0, "has_basement": 1,
    "school_rating": 7, "crime_index": 35, "distance_to_city_center_km": 6.2
  }'
```

Expected response:
```json
{
  "predicted_price": 397026.85,
  "estimated_range": {"low": 357324.17, "high": 436729.54},
  "input_features": { "...": "..." }
}
```

## Common failure modes

| Symptom | Likely cause | Fix |
|---|---|---|
| 502 Bad Gateway | Start command can't find the Flask app object | Confirm start command is exactly `gunicorn api:app --bind 0.0.0.0:$PORT` |
| `/predict` returns 503 | Model artifacts weren't generated during build | Confirm build command runs both `generate_data.py` and `train.py` |
| 400 "Missing required fields" | Request JSON doesn't include all 13 features | See `src/features.py: ALL_FEATURES` for the full required list |
| Long cold start on first request | Render free-tier spin-down | Expected on free tier; upgrade to Starter to keep it warm |
