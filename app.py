from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.segmentation import evaluate_cluster_counts, fit_kmeans, prepare_features, segment_profile


ROOT = Path(__file__).parent
DEFAULT_DATA = ROOT / "data" / "mall_customers.csv"

st.set_page_config(page_title="Customer Segmentation | K-Means", page_icon="🧩", layout="wide")
st.title("Customer Segmentation")
st.caption("Discover customer groups with unsupervised machine learning — powered by K-Means.")

with st.sidebar:
    st.header("1. Choose your data")
    uploaded_file = st.file_uploader("Upload a customer CSV", type=["csv"])
    st.caption("No file? The included illustrative customer dataset loads automatically.")

try:
    data = pd.read_csv(uploaded_file) if uploaded_file else pd.read_csv(DEFAULT_DATA)
except Exception as exc:
    st.error(f"Could not read the dataset: {exc}")
    st.stop()

if data.empty:
    st.error("The selected CSV has no rows.")
    st.stop()

st.subheader("Dataset overview")
metric1, metric2, metric3 = st.columns(3)
metric1.metric("Rows", f"{len(data):,}")
metric2.metric("Columns", len(data.columns))
metric3.metric("Missing values", f"{int(data.isna().sum().sum()):,}")
with st.expander("Preview customer data"):
    st.dataframe(data.head(20), use_container_width=True)

numeric_columns = data.select_dtypes(include="number").columns.tolist()
if len(numeric_columns) < 2:
    st.warning("Your CSV needs at least two numeric columns to run K-Means.")
    st.stop()

with st.sidebar:
    st.header("2. Configure clustering")
    default_features = [c for c in ["Annual Income (k$)", "Spending Score (1-100)", "Age"] if c in numeric_columns]
    if len(default_features) < 2:
        default_features = numeric_columns[: min(3, len(numeric_columns))]
    features = st.multiselect("Features used for clustering", numeric_columns, default=default_features)
    max_allowed = max(2, min(10, len(data.drop_duplicates()) - 1))
    n_clusters = st.slider("Number of clusters (k)", min_value=2, max_value=max_allowed, value=min(5, max_allowed))
    run_button = st.button("Run customer segmentation", type="primary", use_container_width=True)

if len(features) < 2:
    st.info("Select at least two numeric features in the sidebar.")
    st.stop()

try:
    clean_data, scaled, _ = prepare_features(data, features)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

if len(clean_data) <= n_clusters:
    st.warning("There must be more complete unique rows than the selected number of clusters.")
    st.stop()

data_fingerprint = int(pd.util.hash_pandas_object(data, index=True).sum())
config = (tuple(features), n_clusters, data_fingerprint)

if run_button or "segmentation_result" not in st.session_state or st.session_state.get("last_config") != config:
    try:
        st.session_state["segmentation_result"] = fit_kmeans(data, features, n_clusters=n_clusters)
        st.session_state["last_config"] = config
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

result = st.session_state["segmentation_result"]
profile = segment_profile(result)

st.divider()
st.subheader("3. Cluster evaluation")
with st.spinner("Comparing candidate cluster counts..."):
    evaluation = evaluate_cluster_counts(scaled, min_k=2, max_k=min(10, len(clean_data) - 1))

left, right = st.columns(2)
with left:
    fig_elbow = px.line(evaluation, x="k", y="inertia", markers=True, title="Elbow Method")
    fig_elbow.update_layout(xaxis_title="Number of clusters (k)", yaxis_title="Inertia")
    st.plotly_chart(fig_elbow, use_container_width=True)
with right:
    fig_sil = px.line(evaluation, x="k", y="silhouette_score", markers=True, title="Silhouette Score")
    fig_sil.update_layout(xaxis_title="Number of clusters (k)", yaxis_title="Silhouette score")
    st.plotly_chart(fig_sil, use_container_width=True)

st.caption("Use both charts as guidance. The best k also depends on whether the resulting customer profiles are useful and interpretable.")

st.subheader("4. Customer segments")
count_col, score_col = st.columns(2)
count_col.metric("Customers clustered", f"{len(result.customers):,}")
score_col.metric("Selected clusters", n_clusters)

if len(features) >= 2:
    scatter = px.scatter(
        result.customers, x=features[0], y=features[1], color=result.customers["Segment"].astype(str),
        hover_data=[c for c in result.customers.columns if c not in [features[0], features[1], "Segment"]],
        title=f"Customer groups: {features[0]} vs {features[1]}",
        labels={"color": "Segment"},
    )
    scatter.update_layout(legend_title_text="Segment")
    st.plotly_chart(scatter, use_container_width=True)

st.markdown("**Segment profile** — averages are calculated from the selected features.")
st.dataframe(profile, use_container_width=True, hide_index=True)

bar_data = profile.melt(id_vars=["Segment"], value_vars=features, var_name="Feature", value_name="Average")
profile_chart = px.bar(bar_data, x="Segment", y="Average", color="Feature", barmode="group", title="Average feature values by segment")
st.plotly_chart(profile_chart, use_container_width=True)

with st.expander("View assigned customer segments"):
    st.dataframe(result.customers, use_container_width=True, hide_index=True)

csv = result.customers.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download segmented customers (CSV)", data=csv,
    file_name="customer_segments.csv", mime="text/csv",
    type="primary",
)

st.info("Segment IDs are arbitrary labels. Review the feature averages and your business context before assigning names or taking action.")
