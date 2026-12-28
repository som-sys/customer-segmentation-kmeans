"""Reusable data preparation, evaluation, and clustering utilities."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


@dataclass
class SegmentationResult:
    """Fitted clustering output and the objects needed to reproduce it."""

    customers: pd.DataFrame
    scaled_features: np.ndarray
    scaler: StandardScaler
    model: KMeans
    feature_columns: list[str]


def prepare_features(
    dataframe: pd.DataFrame, feature_columns: Iterable[str]
) -> tuple[pd.DataFrame, np.ndarray, StandardScaler]:
    """Clean selected numeric features and return their standardized values.

    Rows missing any selected feature are excluded. Duplicate records are
    removed before scaling. The returned cleaned frame keeps its original
    columns and index.
    """
    columns = list(feature_columns)
    if len(columns) < 2:
        raise ValueError("Select at least two numeric features.")
    if len(set(columns)) != len(columns):
        raise ValueError("Feature columns must be unique.")
    missing = [column for column in columns if column not in dataframe.columns]
    if missing:
        raise ValueError(f"Columns not found: {', '.join(missing)}")

    cleaned = dataframe.drop_duplicates().copy()
    for column in columns:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
    cleaned = cleaned.dropna(subset=columns).copy()

    if len(cleaned) < 3:
        raise ValueError("At least three complete, unique rows are required.")
    values = cleaned[columns].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Selected features must contain finite numeric values.")
    if any(cleaned[column].nunique() < 2 for column in columns):
        raise ValueError("Each selected feature must contain at least two distinct values.")

    scaler = StandardScaler()
    scaled = scaler.fit_transform(values)
    return cleaned, scaled, scaler


def evaluate_cluster_counts(
    scaled_features: np.ndarray, min_k: int = 2, max_k: int = 8, random_state: int = 42
) -> pd.DataFrame:
    """Calculate inertia and silhouette score for candidate cluster counts."""
    n_samples = len(scaled_features)
    upper = min(max_k, n_samples - 1, len(np.unique(scaled_features, axis=0)))
    lower = max(2, min_k)
    if lower > upper:
        raise ValueError("Not enough rows for the requested cluster-count range.")

    rows = []
    for k in range(lower, upper + 1):
        model = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = model.fit_predict(scaled_features)
        score = silhouette_score(scaled_features, labels) if len(np.unique(labels)) > 1 else np.nan
        rows.append({"k": k, "inertia": float(model.inertia_), "silhouette_score": float(score)})
    return pd.DataFrame(rows)


def fit_kmeans(
    dataframe: pd.DataFrame,
    feature_columns: Iterable[str],
    n_clusters: int = 5,
    random_state: int = 42,
) -> SegmentationResult:
    """Fit K-Means and return a copy of the cleaned data with segment labels."""
    cleaned, scaled, scaler = prepare_features(dataframe, feature_columns)
    if not 2 <= n_clusters < len(cleaned):
        raise ValueError("Number of clusters must be at least 2 and less than the row count.")

    if n_clusters > len(np.unique(scaled, axis=0)):
        raise ValueError("Number of clusters cannot exceed distinct selected feature combinations.")

    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = model.fit_predict(scaled)
    output = cleaned.copy()
    output["Segment"] = labels
    return SegmentationResult(
        customers=output,
        scaled_features=scaled,
        scaler=scaler,
        model=model,
        feature_columns=list(feature_columns),
    )


def segment_profile(result: SegmentationResult) -> pd.DataFrame:
    """Summarize segment sizes and selected feature means."""
    grouped = result.customers.groupby("Segment")[result.feature_columns]
    profile = grouped.mean().round(2)
    profile.insert(0, "Customer Count", grouped.size())
    profile.insert(1, "Share (%)", (grouped.size() / len(result.customers) * 100).round(1))
    return profile.reset_index()
