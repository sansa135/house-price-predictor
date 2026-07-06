# Dockerfile for the House Price Predictor API
# Build:  docker build -t house-price-predictor .
# Run:    docker run -p 5000:5000 house-price-predictor
# Deploy: push this repo to GitHub, then on Render choose
#         "New Web Service" -> select this repo -> Runtime: Docker.
#         Render auto-detects the Dockerfile; no build/start commands needed.

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY . .

# Train the model at build time so the image is self-contained.
RUN python src/generate_data.py --n 5000 --out data/houses.csv && \
    python src/train.py --data data/houses.csv --models_dir models

EXPOSE 10000

CMD ["sh", "-c", "gunicorn api:app --bind 0.0.0.0:${PORT:-10000}"]
