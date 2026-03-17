"""
Data Preprocessing & Feature Engineering
Handles data loading, cleaning, and feature preparation
for the recommendation model.
"""

import pandas as pd
import numpy as np
import logging
from typing import Tuple
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


def generate_sample_dataset(n_users: int = 500, n_items: int = 50, seed: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic user-item interaction dataset for training.

    Features:
        - user_id, item_id
        - user_age, user_location, user_segment
        - item_category, item_price, item_rating
        - past_purchases, days_since_last_activity
        - label: 1 if user would interact, 0 otherwise
    """
    rng = np.random.default_rng(seed)

    n_records = n_users * 5  # 5 interactions per user on average

    user_ids = rng.integers(1, n_users + 1, n_records)
    item_ids = rng.integers(1, n_items + 1, n_records)
    ages = rng.integers(18, 65, n_records)
    locations = rng.choice(["USA", "UK", "Canada", "Germany", "France"], n_records)
    segments = rng.choice(["Enterprise", "SMB", "Consumer"], n_records, p=[0.3, 0.4, 0.3])
    categories = rng.choice(["Electronics", "Software", "Books", "Clothing", "Food"], n_records)
    prices = rng.uniform(5.0, 500.0, n_records).round(2)
    ratings = rng.uniform(1.0, 5.0, n_records).round(1)
    past_purchases = rng.integers(0, 50, n_records)
    days_since_active = rng.integers(0, 365, n_records)

    # Label: probability influenced by rating, past purchases, recency
    label_prob = (
        0.2
        + (ratings / 5.0) * 0.3
        + (past_purchases / 50.0) * 0.3
        + (1 - days_since_active / 365.0) * 0.2
    )
    labels = (rng.random(n_records) < label_prob).astype(int)

    df = pd.DataFrame({
        "user_id": user_ids,
        "item_id": item_ids,
        "user_age": ages,
        "user_location": locations,
        "user_segment": segments,
        "item_category": categories,
        "item_price": prices,
        "item_rating": ratings,
        "past_purchases": past_purchases,
        "days_since_last_activity": days_since_active,
        "label": labels,
    })

    logger.info(f"Generated dataset: {len(df)} records, {df['label'].mean():.1%} positive")
    return df


def preprocess(df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """
    Full preprocessing pipeline:
    - Handle missing values
    - Encode categorical features
    - Scale numeric features

    Returns:
        (processed_df, encoders_dict)
    """
    df = df.copy()
    encoders = {}

    # Encode categoricals
    for col in ["user_location", "user_segment", "item_category"]:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le

    # Scale numerics
    numeric_cols = ["user_age", "item_price", "item_rating", "past_purchases", "days_since_last_activity"]
    scaler = StandardScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    encoders["scaler"] = scaler

    logger.info(f"Preprocessing complete: {df.shape[0]} rows, {df.shape[1]} columns")
    return df, encoders


def get_features_and_labels(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Split DataFrame into features (X) and labels (y)."""
    feature_cols = [
        "user_age", "user_location", "user_segment",
        "item_category", "item_price", "item_rating",
        "past_purchases", "days_since_last_activity",
    ]
    X = df[[col for col in feature_cols if col in df.columns]]
    y = df["label"]
    return X, y


def split_data(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, seed: int = 42):
    """Split into train/validation sets."""
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
