# AI-Powered Recommendation System

A production-grade recommendation system using supervised machine learning (scikit-learn) deployed via FastAPI REST endpoints. Generates personalized recommendations with real-time prediction, cross-validation evaluation, and structured logging.

## Architecture

```
ai-recommendation-system/
├── ml/
│   ├── preprocessing.py    # Data generation, feature engineering, encoding, scaling
│   └── model.py            # RecommendationModel (train, evaluate, predict, save/load)
├── api/
│   └── main.py             # FastAPI endpoints (train, predict, batch predict, model info)
└── tests/
    └── test_recommendation.py  # Unit + integration tests
```

## ML Pipeline

```
Raw Data (user + item features)
      ↓
Preprocessing
  → Label encoding (location, segment, category)
  → StandardScaler (age, price, rating, etc.)
      ↓
Model Training
  → GradientBoosting / RandomForest / LogisticRegression
  → StratifiedKFold cross-validation (5-fold)
  → AUC-ROC evaluation on held-out test set
      ↓
Model Serialized to disk (model.pkl)
      ↓
FastAPI REST endpoint serves real-time predictions
```

## Quick Start

```bash
pip install -r requirements.txt

# Start the API
uvicorn api.main:app --reload --port 8000
```

API docs at `http://localhost:8000/docs`

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/train` | Train the model on synthetic data |
| `POST` | `/predict` | Get recommendation score for one user-item pair |
| `POST` | `/predict/batch` | Batch predictions for multiple pairs |
| `GET` | `/model/info` | Model metrics and feature importances |
| `GET` | `/health` | Health check + model status |

## Example Requests

```bash
# Train the model
curl -X POST http://localhost:8000/train \
  -H "Content-Type: application/json" \
  -d '{"algorithm": "gradient_boosting", "n_samples": 2500}'

# Get a recommendation
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "user_age": 35,
    "user_location": "USA",
    "user_segment": "Enterprise",
    "item_category": "Software",
    "item_price": 299.99,
    "item_rating": 4.5,
    "past_purchases": 10,
    "days_since_last_activity": 30
  }'
```

## Running Tests

```bash
pytest tests/ -v
```

## Supported Algorithms

| Algorithm | Notes |
|---|---|
| `gradient_boosting` | Default — best accuracy |
| `random_forest` | Fast training, good performance |
| `logistic_regression` | Lightweight baseline |

## Tech Stack
- **scikit-learn** — ML models, cross-validation, preprocessing
- **FastAPI** — REST API with automatic OpenAPI docs
- **Pandas / NumPy** — Data manipulation and feature engineering
- **Pydantic** — Request/response validation
