"""
app/streamlit_app.py
---------------------
Interactive demo: adjust house features with sliders, see the predicted
price and estimated range update live.

Run:
    streamlit run app/streamlit_app.py
"""

import os
import sys

import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from predict import HousePricePredictor, VALID_CITIES, VALID_CONDITIONS  # noqa: E402

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="centered")

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

st.title("🏠 House Price Predictor")
st.caption("Estimates a house's market price from its features using a trained regression model.")


@st.cache_resource
def load_predictor():
    return HousePricePredictor(models_dir=MODELS_DIR)


try:
    predictor = load_predictor()
except FileNotFoundError:
    st.error(
        "No trained model found. Run `python src/generate_data.py` then "
        "`python src/train.py` first to create the `models/` artifacts."
    )
    st.stop()

col1, col2 = st.columns(2)
with col1:
    city = st.selectbox("City", VALID_CITIES, index=1)
    condition = st.selectbox("Condition", VALID_CONDITIONS, index=2)
    sqft = st.slider("Square footage", 400, 6000, 1800, step=50)
    bedrooms = st.slider("Bedrooms", 1, 6, 3)
    bathrooms = st.slider("Bathrooms", 1.0, 5.0, 2.0, step=0.5)
    lot_size_sqft = st.slider("Lot size (sqft)", 500, 30000, 5500, step=100)

with col2:
    year_built = st.slider("Year built", 1930, 2024, 2005)
    garage_spaces = st.slider("Garage spaces", 0, 4, 2)
    stories = st.selectbox("Stories", [1, 1.5, 2, 2.5, 3], index=2)
    school_rating = st.slider("School rating (1-10)", 1, 10, 7)
    crime_index = st.slider("Crime index (0-100, higher = more crime)", 0, 100, 35)
    distance_to_city_center_km = st.slider("Distance to city center (km)", 0.2, 60.0, 6.2)

c1, c2 = st.columns(2)
has_pool = c1.checkbox("Has pool")
has_basement = c2.checkbox("Has basement", value=True)

if st.button("Estimate Price", type="primary", use_container_width=True):
    features = {
        "city": city,
        "condition": condition,
        "sqft": sqft,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "lot_size_sqft": lot_size_sqft,
        "house_age_years": 2026 - year_built,
        "garage_spaces": garage_spaces,
        "stories": stories,
        "has_pool": int(has_pool),
        "has_basement": int(has_basement),
        "school_rating": school_rating,
        "crime_index": crime_index,
        "distance_to_city_center_km": distance_to_city_center_km,
    }
    result = predictor.predict(features)

    st.subheader("Estimated Price")
    st.markdown(f"## ${result['predicted_price']:,.0f}")
    st.caption(
        f"Estimated range: ${result['estimated_range']['low']:,.0f} "
        f"– ${result['estimated_range']['high']:,.0f}"
    )

    with st.expander("Raw JSON output"):
        st.json(result)

with st.sidebar:
    st.header("About this model")
    st.markdown(
        "- Trained on synthetic housing data (see `src/generate_data.py`)\n"
        "- Model selection: Ridge vs Random Forest vs Gradient Boosting, "
        "picked by cross-validated R²\n"
        "- See `models/metrics.json` after training for full evaluation results"
    )
