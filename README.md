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
