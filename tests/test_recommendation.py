"""Tests for AI-Powered Recommendation System."""

import pytest
import pandas as pd
import numpy as np
from ml.preprocessing import generate_sample_dataset, preprocess, get_features_and_labels, split_data
from ml.model import RecommendationModel


@pytest.fixture(scope="module")
def dataset():
    return generate_sample_dataset(n_users=200, seed=42)


@pytest.fixture(scope="module")
def processed(dataset):
    df, encoders = preprocess(dataset)
    return df, encoders


@pytest.fixture(scope="module")
def trained_model(processed):
    df, _ = processed
    X, y = get_features_and_labels(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    model = RecommendationModel(algorithm="random_forest")
    model.train(X_train, y_train, cv_folds=3)
    return model, X_test, y_test


class TestPreprocessing:
    def test_dataset_has_correct_columns(self, dataset):
        expected = ["user_id", "item_id", "user_age", "label"]
        for col in expected:
            assert col in dataset.columns

    def test_dataset_has_binary_labels(self, dataset):
        assert set(dataset["label"].unique()).issubset({0, 1})

    def test_preprocessing_encodes_categoricals(self, processed):
        df, _ = processed
        for col in ["user_location", "user_segment", "item_category"]:
            assert df[col].dtype in [np.int32, np.int64, int]

    def test_encoders_saved(self, processed):
        _, encoders = processed
        assert "scaler" in encoders
        assert "user_location" in encoders

    def test_feature_label_split(self, processed):
        df, _ = processed
        X, y = get_features_and_labels(df)
        assert len(X) == len(y)
        assert "label" not in X.columns

    def test_train_test_split_sizes(self, processed):
        df, _ = processed
        X, y = get_features_and_labels(df)
        X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2)
        assert len(X_train) > len(X_test)
        assert abs(len(X_test) / len(X) - 0.2) < 0.05


class TestModel:
    def test_training_returns_metrics(self, trained_model):
        model, _, _ = trained_model
        assert model.is_fitted
        assert "roc_auc" in model.metrics
        assert "cv_auc_mean" in model.metrics

    def test_auc_above_random(self, trained_model):
        model, _, _ = trained_model
        assert model.metrics["roc_auc"] > 0.5

    def test_predict_returns_binary(self, trained_model):
        model, X_test, _ = trained_model
        preds = model.predict(X_test)
        assert set(preds).issubset({0, 1})

    def test_predict_proba_in_range(self, trained_model):
        model, X_test, _ = trained_model
        scores = model.predict_proba(X_test)
        assert (scores >= 0).all() and (scores <= 1).all()

    def test_evaluate_returns_test_metrics(self, trained_model):
        model, X_test, y_test = trained_model
        metrics = model.evaluate(X_test, y_test)
        assert "test_roc_auc" in metrics
        assert metrics["test_roc_auc"] > 0.5

    def test_feature_importance_sorted(self, trained_model):
        model, _, _ = trained_model
        fi = model.feature_importance()
        assert not fi.empty
        scores = fi["importance"].tolist()
        assert scores == sorted(scores, reverse=True)

    def test_unfitted_model_raises(self):
        model = RecommendationModel()
        with pytest.raises(RuntimeError):
            model.predict(pd.DataFrame())

    def test_unknown_algorithm_raises(self):
        with pytest.raises(ValueError):
            RecommendationModel(algorithm="invalid_algo")


class TestFastAPI:
    def test_health_endpoint(self):
        from fastapi.testclient import TestClient
        from api.main import app
        client = TestClient(app)
        res = client.get("/health")
        assert res.status_code == 200
        assert "status" in res.json()

    def test_train_endpoint(self):
        from fastapi.testclient import TestClient
        from api.main import app
        client = TestClient(app)
        res = client.post("/train", json={"algorithm": "random_forest", "n_samples": 300, "cv_folds": 2})
        assert res.status_code == 200
        data = res.json()
        assert "metrics" in data
        assert "test_metrics" in data

    def test_predict_endpoint_after_training(self):
        from fastapi.testclient import TestClient
        from api.main import app
        client = TestClient(app)
        client.post("/train", json={"algorithm": "random_forest", "n_samples": 300, "cv_folds": 2})
        res = client.post("/predict", json={
            "user_age": 35,
            "user_location": "USA",
            "user_segment": "Enterprise",
            "item_category": "Software",
            "item_price": 299.99,
            "item_rating": 4.5,
            "past_purchases": 10,
            "days_since_last_activity": 30,
        })
        assert res.status_code == 200
        data = res.json()
        assert "recommendation_score" in data
        assert 0.0 <= data["recommendation_score"] <= 1.0
        assert "recommended" in data
