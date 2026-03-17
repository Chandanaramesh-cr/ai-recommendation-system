"""
FastAPI Application
REST API for the AI-Powered Recommendation System.
Exposes endpoints for training, prediction, and model info.
"""

import os
import logging
from typing import List, Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from ml.preprocessing import generate_sample_dataset, preprocess, get_features_and_labels, split_data
from ml.model import RecommendationModel, MODEL_PATH

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# Global model instance
_model: Optional[RecommendationModel] = None
_encoders: Optional[dict] = None


def get_model() -> RecommendationModel:
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not trained yet. POST /train first.")
    return _model


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup if it exists."""
    global _model
    if os.path.exists(MODEL_PATH):
        try:
            _model = RecommendationModel.load(MODEL_PATH)
            logger.info("Pre-trained model loaded on startup")
        except Exception as e:
            logger.warning(f"Could not load model: {e}")
    yield


app = FastAPI(
    title="AI-Powered Recommendation System",
    description="REST API for real-time personalized recommendations using supervised ML.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


# ─── Request / Response Models ─────────────────────────────────────────────────

class TrainRequest(BaseModel):
    algorithm: str = Field(default="gradient_boosting",
                           description="gradient_boosting | random_forest | logistic_regression")
    n_samples: int = Field(default=2500, ge=100, le=50000)
    cv_folds: int = Field(default=5, ge=2, le=10)


class TrainResponse(BaseModel):
    algorithm: str
    metrics: dict
    test_metrics: dict
    trained_at: str
    message: str


class PredictRequest(BaseModel):
    user_age: int = Field(..., ge=18, le=100)
    user_location: str = Field(..., description="USA | UK | Canada | Germany | France")
    user_segment: str = Field(..., description="Enterprise | SMB | Consumer")
    item_category: str = Field(..., description="Electronics | Software | Books | Clothing | Food")
    item_price: float = Field(..., ge=0.0)
    item_rating: float = Field(..., ge=1.0, le=5.0)
    past_purchases: int = Field(..., ge=0)
    days_since_last_activity: int = Field(..., ge=0)


class PredictResponse(BaseModel):
    recommendation_score: float
    recommended: bool
    confidence: str
    message: str


class BatchPredictRequest(BaseModel):
    items: List[PredictRequest]


# ─── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "model_loaded": _model is not None and _model.is_fitted,
        "algorithm": _model.algorithm if _model else None,
    }


@app.post("/train", response_model=TrainResponse)
async def train(request: TrainRequest):
    """Train the recommendation model on synthetic data."""
    global _model, _encoders

    logger.info(f"Training request: algorithm={request.algorithm}, n={request.n_samples}")

    # Generate and preprocess data
    df = generate_sample_dataset(n_users=request.n_samples // 5)
    processed_df, _encoders = preprocess(df)
    X, y = get_features_and_labels(processed_df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Train
    _model = RecommendationModel(algorithm=request.algorithm)
    train_metrics = _model.train(X_train, y_train, cv_folds=request.cv_folds)
    test_metrics = _model.evaluate(X_test, y_test)

    # Save
    _model.save()

    return TrainResponse(
        algorithm=request.algorithm,
        metrics=train_metrics,
        test_metrics=test_metrics,
        trained_at=_model.trained_at,
        message=f"Model trained on {len(X_train)} samples. Test AUC: {test_metrics['test_roc_auc']}",
    )


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """Get a recommendation score for a user-item pair."""
    import pandas as pd
    from sklearn.preprocessing import LabelEncoder, StandardScaler

    model = get_model()

    # Build input DataFrame
    data = pd.DataFrame([{
        "user_age": request.user_age,
        "user_location": request.user_location,
        "user_segment": request.user_segment,
        "item_category": request.item_category,
        "item_price": request.item_price,
        "item_rating": request.item_rating,
        "past_purchases": request.past_purchases,
        "days_since_last_activity": request.days_since_last_activity,
    }])

    # Encode using saved encoders
    if _encoders:
        for col in ["user_location", "user_segment", "item_category"]:
            le = _encoders.get(col)
            if le:
                try:
                    data[col] = le.transform(data[col].astype(str))
                except ValueError:
                    data[col] = 0  # unseen label fallback

        scaler = _encoders.get("scaler")
        numeric_cols = ["user_age", "item_price", "item_rating", "past_purchases", "days_since_last_activity"]
        if scaler:
            data[numeric_cols] = scaler.transform(data[numeric_cols])

    score = float(model.predict_proba(data)[0])
    recommended = score >= 0.5
    confidence = "High" if score > 0.75 or score < 0.25 else "Medium"

    return PredictResponse(
        recommendation_score=round(score, 4),
        recommended=recommended,
        confidence=confidence,
        message=f"{'✅ Recommended' if recommended else '❌ Not recommended'} (score: {score:.2%})",
    )


@app.post("/predict/batch")
async def predict_batch(request: BatchPredictRequest):
    """Get recommendation scores for multiple user-item pairs."""
    results = []
    for item in request.items:
        result = await predict(item)
        results.append(result)
    return {"predictions": results, "count": len(results)}


@app.get("/model/info")
async def model_info():
    """Return model metadata, metrics, and feature importances."""
    model = get_model()
    fi = model.feature_importance()
    return {
        "algorithm": model.algorithm,
        "trained_at": model.trained_at,
        "metrics": model.metrics,
        "feature_importances": fi.to_dict("records") if not fi.empty else [],
    }
