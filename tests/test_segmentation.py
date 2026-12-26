import numpy as np
import pandas as pd
import pytest

from src.segmentation import evaluate_cluster_counts, fit_kmeans, prepare_features, segment_profile


@pytest.fixture
def customers():
    rng = np.random.default_rng(7)
    first = rng.normal(loc=[25, 25], scale=3, size=(30, 2))
    second = rng.normal(loc=[70, 75], scale=4, size=(30, 2))
    values = np.vstack([first, second])
    return pd.DataFrame(values, columns=["income", "spending"])


def test_prepare_features_scales_and_drops_missing(customers):
    data = pd.concat([customers, pd.DataFrame([{"income": np.nan, "spending": 5}])], ignore_index=True)
    cleaned, scaled, scaler = prepare_features(data, ["income", "spending"])
    assert len(cleaned) == 60
    assert scaled.shape == (60, 2)
    assert np.allclose(scaled.mean(axis=0), 0, atol=1e-10)


def test_fit_kmeans_assigns_requested_segments(customers):
    result = fit_kmeans(customers, ["income", "spending"], n_clusters=2)
    assert set(result.customers["Segment"].unique()) == {0, 1}
    assert len(result.customers) == len(customers)
    assert len(segment_profile(result)) == 2


def test_evaluation_returns_metrics(customers):
    _, scaled, _ = prepare_features(customers, ["income", "spending"])
    scores = evaluate_cluster_counts(scaled, min_k=2, max_k=4)
    assert list(scores.columns) == ["k", "inertia", "silhouette_score"]
    assert len(scores) == 3
    assert scores["silhouette_score"].between(-1, 1).all()


def test_requires_two_features(customers):
    with pytest.raises(ValueError, match="at least two"):
        prepare_features(customers, ["income"])


def test_prepare_features_rejects_non_finite_values():
    data = pd.DataFrame({"income": [10, 20, np.inf], "spending": [1, 2, 3]})
    with pytest.raises(ValueError, match="finite numeric"):
        prepare_features(data, ["income", "spending"])


def test_prepare_features_rejects_duplicate_feature_names(customers):
    with pytest.raises(ValueError, match="unique"):
        prepare_features(customers, ["income", "income"])


def test_fit_kmeans_rejects_too_many_clusters(customers):
    with pytest.raises(ValueError, match="less than the row count"):
        fit_kmeans(customers, ["income", "spending"], n_clusters=len(customers))


def test_evaluate_cluster_counts_rejects_invalid_range(customers):
    _, scaled, _ = prepare_features(customers, ["income", "spending"])
    with pytest.raises(ValueError, match="Not enough rows"):
        evaluate_cluster_counts(scaled, min_k=61, max_k=70)
