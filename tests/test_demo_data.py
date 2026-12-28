from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from demo_data import SAMPLES
from src.segmentation import evaluate_cluster_counts, fit_kmeans, prepare_features

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["recency", "frequency", "monetary"]


@pytest.mark.parametrize("path", SAMPLES.values(), ids=lambda p: p.name)
def test_every_demo_csv(path):
    data = pd.read_csv(path)
    result = fit_kmeans(data, FEATURES, n_clusters=3)
    assert len(result.customers) == len(data)
    assert result.customers.Segment.nunique() == 3


def test_cluster_count_never_overstates_distinct_points():
    data = pd.DataFrame({"customer": range(6),
                         "frequency": [2, 2, 2, 8, 8, 8],
                         "monetary": [10, 10, 10, 100, 100, 100]})
    with pytest.raises(ValueError, match="distinct selected"):
        fit_kmeans(data, FEATURES[1:], n_clusters=3)
    _, scaled, _ = prepare_features(data, FEATURES[1:])
    assert evaluate_cluster_counts(scaled)["k"].tolist() == [2]


def test_streamlit_can_explore_every_sample():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    for label, path in SAMPLES.items():
        app.selectbox[0].select(label).run()
        assert not app.exception and not app.error
        assert app.multiselect[0].value == FEATURES
        metrics = {metric.label: metric.value for metric in app.metric}
        assert int(metrics["Customers segmented"].replace(",", "")) == len(pd.read_csv(path))
        assert metrics["Customer groups"] == "3"
        assert len(app.get("download_button")) == 2
    app.multiselect[0].set_value(["recency"]).run()
    assert any("at least two" in message.value for message in app.info)
