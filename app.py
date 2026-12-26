from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.segmentation import (
    evaluate_cluster_counts,
    fit_kmeans,
    prepare_features,
    segment_profile,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "mall_customers.csv"

st.set_page_config(
    page_title="Customer Segmentation | K-Means",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# A restrained visual style: simple surfaces, one accent colour, and readable spacing.
st.markdown(
    """
    <style>
    :root {
        --ink: #202b3c;
        --muted: #667085;
        --accent: #4263eb;
        --line: #e6eaf0;
        --surface: #ffffff;
    }
    html, body, [class*="css"] { font-family: Arial, sans-serif; }
    .stApp { background: #f6f8fb; color: var(--ink); }
    .block-container { max-width: 1240px; padding-top: 2rem; padding-bottom: 3rem; }
    [data-testid="stHeader"] { background: rgba(246,248,251,.9); }
    [data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid var(--line); }
    h1, h2, h3 { color: var(--ink); letter-spacing: -.35px; }
    h1 { font-size: 2rem !important; font-weight: 700 !important; }
    [data-testid="stMetric"] {
        background: var(--surface); border: 1px solid var(--line);
        border-radius: 12px; padding: 15px 17px;
    }
    [data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {
        background: white; border: 1px solid var(--line);
        border-radius: 12px; padding: 6px;
    }
    [data-testid="stExpander"] {
        background: white; border: 1px solid var(--line); border-radius: 10px;
    }
    div.stButton > button, div.stDownloadButton > button {
        border-radius: 8px; min-height: 40px; font-weight: 600;
    }
    div.stButton > button[kind="primary"],
    div.stDownloadButton > button[kind="primary"] {
        background: var(--accent); border-color: var(--accent);
    }
    .page-intro {
        background: white; border: 1px solid var(--line); border-left: 4px solid var(--accent);
        border-radius: 10px; padding: 18px 22px; margin: 0 0 22px 0;
    }
    .eyebrow { color: var(--accent); font-size: .72rem; font-weight: 700; letter-spacing: 1.2px; text-transform: uppercase; }
    .muted { color: var(--muted); font-size: .9rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_sample_data() -> pd.DataFrame:
    """Load the bundled example dataset using a path relative to this file."""
    if not DEFAULT_DATA.is_file():
        raise FileNotFoundError(
            "The sample dataset is missing. Make sure data/mall_customers.csv "
            "is included in the deployed repository."
        )
    sample = pd.read_csv(DEFAULT_DATA)
    sample = sample.dropna(how="all")
    if sample.empty:
        raise ValueError("The bundled sample dataset contains no customer rows.")
    return sample


def read_uploaded_data(upload) -> pd.DataFrame:
    """Read a user CSV and remove completely blank rows."""
    try:
        frame = pd.read_csv(upload)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("The uploaded CSV is empty or has no header row.") from exc
    except (UnicodeDecodeError, pd.errors.ParserError) as exc:
        raise ValueError(f"Could not read this CSV: {exc}") from exc

    frame = frame.dropna(how="all")
    if frame.empty:
        raise ValueError("The uploaded CSV has column headings but no customer rows.")
    return frame


st.markdown(
    """
    <div class="page-intro">
      <div class="eyebrow">Machine learning · Unsupervised learning</div>
      <h1 style="margin:6px 0 4px 0;">Customer Segmentation with K-Means</h1>
      <p class="muted" style="margin:0;">Explore customer groups, compare cluster quality, and understand the behaviour of each segment.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.title("Project controls")
    st.caption("Choose a dataset and configure the clustering model.")
    st.subheader("1. Customer data")
    uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])
    st.caption("If no file is uploaded, the included sample dataset is used.")

try:
    if uploaded_file is not None:
        try:
            data = read_uploaded_data(uploaded_file)
            dataset_name = uploaded_file.name
        except ValueError as exc:
            st.warning(f"{exc} Using the bundled sample dataset instead.")
            data = load_sample_data()
            dataset_name = "Bundled sample dataset"
    else:
        data = load_sample_data()
        dataset_name = "Bundled sample dataset"
except (OSError, ValueError, pd.errors.ParserError) as exc:
    st.error(f"Dataset loading failed: {exc}")
    st.stop()

st.subheader("Dataset overview")
overview_a, overview_b, overview_c = st.columns(3)
overview_a.metric("Customers in file", f"{len(data):,}")
overview_b.metric("Columns", f"{len(data.columns):,}")
overview_c.metric("Missing cells", f"{int(data.isna().sum().sum()):,}")

with st.expander("Preview customer data"):
    st.dataframe(data.head(15), use_container_width=True, hide_index=True)

numeric_columns = data.select_dtypes(include="number").columns.tolist()
if len(numeric_columns) < 2:
    st.warning("This dataset needs at least two numeric columns for K-Means. Please upload a suitable CSV.")
    st.stop()

with st.sidebar:
    st.divider()
    st.subheader("2. Clustering settings")
    suggested = [
        column
        for column in ["Annual Income (k$)", "Spending Score (1-100)", "Age"]
        if column in numeric_columns
    ]
    if len(suggested) < 2:
        suggested = numeric_columns[: min(3, len(numeric_columns))]
    features = st.multiselect(
        "Features to use",
        options=numeric_columns,
        default=suggested,
        help="Choose at least two numeric columns. Avoid IDs because they do not describe customer behaviour.",
    )

if len(features) < 2:
    st.info("Choose at least two numeric features in the sidebar to continue.")
    st.stop()

try:
    clean_data, scaled_features, _ = prepare_features(data, features)
except ValueError as exc:
    st.error(f"These features cannot be used: {exc}")
    st.stop()

# Derive the slider range from rows that actually survive feature cleaning.
max_k = min(10, len(clean_data) - 1)
if max_k < 2:
    st.error("At least three complete, unique customer rows are required after cleaning the selected features.")
    st.stop()

with st.sidebar:
    n_clusters = st.slider(
        "Number of clusters (k)",
        min_value=2,
        max_value=max_k,
        value=min(5, max_k),
        help="Try a few values and compare the Elbow and Silhouette charts.",
    )
    run_button = st.button("Run segmentation", type="primary", use_container_width=True)

data_hash = int(pd.util.hash_pandas_object(data, index=True).sum())
config = (tuple(features), n_clusters, data_hash)
if (
    run_button
    or "segmentation_result" not in st.session_state
    or st.session_state.get("last_config") != config
):
    try:
        st.session_state["segmentation_result"] = fit_kmeans(
            data, features, n_clusters=n_clusters
        )
        st.session_state["last_config"] = config
    except ValueError as exc:
        st.error(f"Could not fit K-Means: {exc}")
        st.stop()

result = st.session_state["segmentation_result"]
profile = segment_profile(result)

# Keep a short, session-only record of explicit runs. Use Streamlit text elements
# rather than injecting uploaded filenames into custom HTML.
if "analysis_history" not in st.session_state:
    st.session_state["analysis_history"] = []

if run_button:
    st.session_state["analysis_history"].insert(
        0,
        {
            "Dataset": dataset_name,
            "Features": ", ".join(features),
            "k": n_clusters,
            "Customers": len(result.customers),
            "Time": pd.Timestamp.now().strftime("%d %b %Y, %I:%M %p"),
        },
    )
    st.session_state["analysis_history"] = st.session_state["analysis_history"][:8]

st.divider()
st.subheader("Cluster evaluation")
st.caption("Use these charts as guidance when choosing k. Neither metric alone determines the best business segmentation.")

try:
    evaluation = evaluate_cluster_counts(
        scaled_features, min_k=2, max_k=max_k
    )
except ValueError as exc:
    st.error(f"Could not evaluate cluster counts: {exc}")
    st.stop()

chart_left, chart_right = st.columns(2)
with chart_left:
    elbow = px.line(evaluation, x="k", y="inertia", markers=True, title="Elbow method")
    elbow.update_traces(line=dict(color="#4263eb", width=2.5), marker=dict(size=7))
    elbow.update_layout(template="plotly_white", margin=dict(l=18, r=18, t=55, b=18),
                        xaxis_title="Number of clusters (k)", yaxis_title="Inertia")
    st.plotly_chart(elbow, use_container_width=True)
with chart_right:
    silhouette = px.line(evaluation, x="k", y="silhouette_score", markers=True,
                         title="Silhouette score")
    silhouette.update_traces(line=dict(color="#159a8c", width=2.5), marker=dict(size=7))
    silhouette.update_layout(template="plotly_white", margin=dict(l=18, r=18, t=55, b=18),
                             xaxis_title="Number of clusters (k)", yaxis_title="Silhouette score")
    st.plotly_chart(silhouette, use_container_width=True)

st.divider()
st.subheader("Segmentation results")
selected_score = evaluation.loc[
    evaluation["k"] == n_clusters, "silhouette_score"
]
result_a, result_b, result_c = st.columns(3)
result_a.metric("Customers segmented", f"{len(result.customers):,}")
result_b.metric("Customer groups", n_clusters)
result_c.metric(
    "Silhouette score",
    f"{selected_score.iloc[0]:.3f}" if not selected_score.empty and pd.notna(selected_score.iloc[0]) else "Not available",
    help="A higher score generally indicates better-separated clusters.",
)

if len(features) >= 2:
    scatter = px.scatter(
        result.customers,
        x=features[0],
        y=features[1],
        color=result.customers["Segment"].astype(str),
        hover_data=[column for column in result.customers.columns
                    if column not in [features[0], features[1], "Segment"]],
        title=f"{features[0]} vs {features[1]}",
        labels={"color": "Segment"},
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    scatter.update_layout(template="plotly_white", margin=dict(l=18, r=18, t=55, b=18))
    st.plotly_chart(scatter, use_container_width=True)

st.subheader("Segment profile")
st.caption("Average selected feature values and customer counts for each group.")
st.dataframe(profile, use_container_width=True, hide_index=True)

profile_long = profile.melt(
    id_vars=["Segment"],
    value_vars=features,
    var_name="Feature",
    value_name="Average",
)
profile_chart = px.bar(
    profile_long,
    x="Segment",
    y="Average",
    color="Feature",
    barmode="group",
    title="Average feature values by segment",
)
profile_chart.update_layout(template="plotly_white", margin=dict(l=18, r=18, t=55, b=18))
st.plotly_chart(profile_chart, use_container_width=True)

download_col, note_col = st.columns([1, 2])
with download_col:
    csv_data = result.customers.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download segmented CSV",
        data=csv_data,
        file_name="customer_segments.csv",
        mime="text/csv",
        type="primary",
        use_container_width=True,
    )
with note_col:
    st.caption("Segment numbers are labels, not rankings. Interpret groups using their feature averages and your knowledge of the data.")

with st.expander("Recent analyses"):
    history = st.session_state["analysis_history"]
    if not history:
        st.caption("No manual runs in this browser session yet.")
    else:
        history_top, history_clear = st.columns([4, 1])
        with history_top:
            st.caption("Recent runs are stored only for this active browser session.")
        with history_clear:
            if st.button("Clear", key="clear_history"):
                st.session_state["analysis_history"] = []
                st.rerun()
        st.dataframe(pd.DataFrame(history), use_container_width=True, hide_index=True)
