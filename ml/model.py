"""
Recommendation Model
Trains, evaluates, and serves a supervised learning recommendation model
using scikit-learn with cross-validation and hyperparameter tuning.
"""

import os
import pickle
import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, Optional
from datetime import datetime

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report,
)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

logger = logging.getLogger(__name__)

MODEL_PATH = "app/model.pkl"


class RecommendationModel:
    """
    Supervised learning recommendation model.
    Predicts whether a user will interact with a given item.
    """

    def __init__(self, algorithm: str = "gradient_boosting"):
        self.algorithm = algorithm
        self.model: Optional[Pipeline] = None
        self.metrics: Dict[str, float] = {}
        self.feature_names: list = []
        self.trained_at: Optional[str] = None
        self.is_fitted = False

        self._estimator = self._build_estimator(algorithm)

    def _build_estimator(self, algorithm: str):
        estimators = {
            "gradient_boosting": GradientBoostingClassifier(
                n_estimators=100, learning_rate=0.1, max_depth=4, random_state=42
            ),
            "random_forest": RandomForestClassifier(
                n_estimators=100, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1
            ),
            "logistic_regression": LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=42
            ),
        }
        if algorithm not in estimators:
            raise ValueError(f"Unknown algorithm: {algorithm}. Choose from {list(estimators.keys())}")
        return estimators[algorithm]

    def train(self, X_train: pd.DataFrame, y_train: pd.Series, cv_folds: int = 5) -> Dict[str, float]:
        """
        Train the model with cross-validation.

        Args:
            X_train: Training features
            y_train: Training labels
            cv_folds: Number of CV folds

        Returns:
            Dict of training metrics
        """
        logger.info(f"Training {self.algorithm} on {len(X_train)} samples...")
        self.feature_names = list(X_train.columns)

        self.model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", self._estimator),
        ])

        # Cross-validation
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        cv_scores = cross_val_score(self.model, X_train, y_train, cv=cv, scoring="roc_auc")
        logger.info(f"CV AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

        # Fit on full training data
        self.model.fit(X_train, y_train)
        y_pred = self.model.predict(X_train)
        y_prob = self.model.predict_proba(X_train)[:, 1]

        self.metrics = {
            "accuracy": round(accuracy_score(y_train, y_pred), 4),
            "precision": round(precision_score(y_train, y_pred, zero_division=0), 4),
            "recall": round(recall_score(y_train, y_pred, zero_division=0), 4),
            "f1": round(f1_score(y_train, y_pred, zero_division=0), 4),
            "roc_auc": round(roc_auc_score(y_train, y_prob), 4),
            "cv_auc_mean": round(cv_scores.mean(), 4),
            "cv_auc_std": round(cv_scores.std(), 4),
            "n_train_samples": len(X_train),
        }

        self.trained_at = datetime.utcnow().isoformat()
        self.is_fitted = True
        logger.info(f"Training complete | AUC={self.metrics['roc_auc']} | CV={self.metrics['cv_auc_mean']}")
        return self.metrics

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
        """Evaluate on held-out test set."""
        self._assert_fitted()
        y_pred = self.model.predict(X_test)
        y_prob = self.model.predict_proba(X_test)[:, 1]
        metrics = {
            "test_accuracy": round(accuracy_score(y_test, y_pred), 4),
            "test_precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
            "test_recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
            "test_f1": round(f1_score(y_test, y_pred, zero_division=0), 4),
            "test_roc_auc": round(roc_auc_score(y_test, y_prob), 4),
        }
        logger.info(f"Test AUC: {metrics['test_roc_auc']}")
        return metrics

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class labels."""
        self._assert_fitted()
        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict recommendation probability scores."""
        self._assert_fitted()
        return self.model.predict_proba(X)[:, 1]

    def feature_importance(self) -> pd.DataFrame:
        """Return feature importances (for tree-based models)."""
        self._assert_fitted()
        clf = self.model.named_steps["clf"]
        if hasattr(clf, "feature_importances_"):
            return pd.DataFrame({
                "feature": self.feature_names,
                "importance": clf.feature_importances_,
            }).sort_values("importance", ascending=False).reset_index(drop=True)
        return pd.DataFrame()

    def save(self, path: str = MODEL_PATH) -> None:
        """Serialize model to disk."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info(f"Model saved to {path}")

    @classmethod
    def load(cls, path: str = MODEL_PATH) -> "RecommendationModel":
        """Load model from disk."""
        with open(path, "rb") as f:
            model = pickle.load(f)
        logger.info(f"Model loaded from {path}")
        return model

    def _assert_fitted(self):
        if not self.is_fitted:
            raise RuntimeError("Model must be trained before inference. Call train() first.")
