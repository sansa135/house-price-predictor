"""
api.py
------
Production entrypoint for deployment (Render, Docker, anywhere).
Wraps HousePricePredictor behind a small Flask REST API + a web form.

Endpoints:
    GET  /                 -> HTML form for manual testing
    POST /predict          -> JSON API: feature dict -> prediction JSON
    GET  /health           -> health check for uptime monitors / Render

Local run:
    python api.py
    # or, production-style:
    gunicorn api:app --bind 0.0.0.0:$PORT
"""

import os
import sys

from flask import Flask, jsonify, request, render_template_string

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from predict import HousePricePredictor, VALID_CITIES, VALID_CONDITIONS  # noqa: E402
from features import ALL_FEATURES  # noqa: E402

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")

app = Flask(__name__)

try:
    predictor = HousePricePredictor(models_dir=MODELS_DIR)
    MODEL_LOADED = True
except FileNotFoundError:
    predictor = None
    MODEL_LOADED = False

FORM_FIELDS = [
    ("sqft", "number", 1800, "Square footage"),
    ("bedrooms", "number", 3, "Bedrooms"),
    ("bathrooms", "number", 2, "Bathrooms (0.5 for a half-bath)"),
    ("lot_size_sqft", "number", 5500, "Lot size (sqft)"),
    ("year_built", "number", 2005, "Year built"),
    ("garage_spaces", "number", 2, "Garage spaces"),
    ("stories", "number", 2, "Stories"),
    ("school_rating", "number", 7, "School rating (1-10)"),
    ("crime_index", "number", 35, "Crime index (0-100, higher = more crime)"),
    ("distance_to_city_center_km", "number", 6.2, "Distance to city center (km)"),
]

PAGE = """
<!doctype html>
<html>
<head>
  <title>House Price Predictor</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 640px; margin: 40px auto; padding: 0 16px; }
    label { display:block; font-size: 13px; color:#444; margin-top: 10px; }
    input, select { width: 100%; padding: 8px; font-size: 14px; box-sizing: border-box; }
    .row { display: flex; gap: 12px; }
    .row > div { flex: 1; }
    button { margin-top: 20px; padding: 10px 18px; font-size: 15px; cursor: pointer; }
    .result { margin-top: 24px; padding: 18px; background: #f4f6f8; border-radius: 8px; }
    .price { font-size: 28px; font-weight: 700; color: #15803d; }
    .range { color: #555; font-size: 14px; }
  </style>
</head>
<body>
  <h2>🏠 House Price Predictor</h2>
  <form method="POST" action="/">
    <div class="row">
      <div>
        <label>City</label>
        <select name="city">
          {% for c in cities %}<option value="{{c}}" {{ 'selected' if form.get('city')==c }}>{{c}}</option>{% endfor %}
        </select>
      </div>
      <div>
        <label>Condition</label>
        <select name="condition">
          {% for c in conditions %}<option value="{{c}}" {{ 'selected' if form.get('condition')==c }}>{{c}}</option>{% endfor %}
        </select>
      </div>
    </div>

    {% for name, type, default, label in fields %}
    <label>{{ label }}</label>
    <input type="{{ type }}" step="any" name="{{ name }}" value="{{ form.get(name, default) }}">
    {% endfor %}

    <label>
      <input type="checkbox" name="has_pool" value="1" {{ 'checked' if form.get('has_pool') }} style="width:auto;display:inline;">
      Has pool
    </label>
    <label>
      <input type="checkbox" name="has_basement" value="1" {{ 'checked' if form.get('has_basement') }} style="width:auto;display:inline;">
      Has basement
    </label>

    <button type="submit">Estimate Price</button>
  </form>

  {% if result %}
  <div class="result">
    <div class="price">${{ "{:,.0f}".format(result.predicted_price) }}</div>
    <div class="range">Estimated range: ${{ "{:,.0f}".format(result.estimated_range.low) }} – ${{ "{:,.0f}".format(result.estimated_range.high) }}</div>
  </div>
  {% endif %}

  {% if error %}
  <p style="color:red;">{{ error }}</p>
  {% endif %}

  {% if not model_loaded %}
  <p style="color:red;">No trained model found. Run
    <code>python src/generate_data.py</code> then <code>python src/train.py</code> first.</p>
  {% endif %}
</body>
</html>
"""


def _parse_form(form) -> dict:
    features = {
        "city": form.get("city", VALID_CITIES[0]),
        "condition": form.get("condition", VALID_CONDITIONS[0]),
        "sqft": float(form.get("sqft", 0)),
        "bedrooms": int(float(form.get("bedrooms", 0))),
        "bathrooms": float(form.get("bathrooms", 0)),
        "lot_size_sqft": float(form.get("lot_size_sqft", 0)),
        "garage_spaces": int(float(form.get("garage_spaces", 0))),
        "stories": float(form.get("stories", 1)),
        "has_pool": 1 if form.get("has_pool") else 0,
        "has_basement": 1 if form.get("has_basement") else 0,
        "school_rating": int(float(form.get("school_rating", 5))),
        "crime_index": float(form.get("crime_index", 50)),
        "distance_to_city_center_km": float(form.get("distance_to_city_center_km", 5)),
    }
    year_built = int(float(form.get("year_built", 2000)))
    features["house_age_years"] = 2026 - year_built
    return features


@app.route("/", methods=["GET", "POST"])
def index():
    result, error = None, None
    form_data = request.form if request.method == "POST" else {}

    if request.method == "POST" and MODEL_LOADED:
        try:
            features = _parse_form(request.form)
            result = predictor.predict(features)
        except (ValueError, TypeError) as e:
            error = f"Invalid input: {e}"

    return render_template_string(
        PAGE, fields=FORM_FIELDS, cities=VALID_CITIES, conditions=VALID_CONDITIONS,
        form=form_data, result=result, error=error, model_loaded=MODEL_LOADED,
    )


@app.route("/predict", methods=["POST"])
def predict():
    if not MODEL_LOADED:
        return jsonify({"error": "Model artifacts not found on server."}), 503

    data = request.get_json(silent=True) or {}
    missing = [f for f in ALL_FEATURES if f not in data]
    if missing:
        return jsonify({"error": f"Missing required fields: {missing}"}), 400

    try:
        result = predictor.predict(data)
    except (ValueError, TypeError) as e:
        return jsonify({"error": str(e)}), 400

    return jsonify(result)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": MODEL_LOADED})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
