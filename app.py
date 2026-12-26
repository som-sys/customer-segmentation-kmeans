import pandas as pd
import plotly.express as px
import streamlit as st

from src.segmentation import (
    evaluate_cluster_counts,
    fit_kmeans,
    prepare_features,
    segment_profile,
)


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
    :root { --ink:#e8edf5; --muted:#b5c0d0; --accent:#7895f5; --line:#344258; }
    html, body, [class*="css"] { font-family:"Segoe UI",Arial,sans-serif; }
    .stApp, [data-testid="stAppViewContainer"] {
      background-color:#111923 !important;
      background-image:
        linear-gradient(rgba(125,148,185,.035) 1px, transparent 1px),
        linear-gradient(90deg,rgba(125,148,185,.035) 1px, transparent 1px),
        radial-gradient(ellipse at 76% 0%,#1b2a40 0%,#111923 58%);
      background-size:36px 36px,36px 36px,auto;
      color:var(--ink) !important;
    }
    [data-testid="stMain"] { background:transparent !important; }
    .block-container { max-width:1240px; padding-top:2rem; padding-bottom:3rem; }
    [data-testid="stHeader"] { background:rgba(17,25,35,.94) !important; }

    /* Keep Streamlit's sidebar rail invisible. The user-content area is the floating card. */
    /* Hide Streamlit's built-in sidebar separator and resize handle. */
    [data-testid="stSidebar"],
    section[data-testid="stSidebar"] {
      border-right:0 !important;
      outline:0 !important;
    }
    [data-testid="stSidebar"]::after,
    [data-testid="stSidebar"]::before,
    [data-testid="stSidebarResizer"],
    [data-testid="stSidebarResizeHandle"] {
      display:none !important;
      border:0 !important;
      box-shadow:none !important;
    }
    section[data-testid="stSidebar"] {
      background:transparent !important;
      border:0 !important;
      box-shadow:none !important;
    }
    section[data-testid="stSidebar"] > div:first-child {
      background:transparent !important;
      border:0 !important;
      box-shadow:none !important;
      padding:14px 12px !important;
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
      background:transparent !important;
      border:0 !important;
      box-shadow:none !important;
      padding:0 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {
      background:transparent !important;
      border:0 !important;
      box-shadow:none !important;
      min-height:0 !important;
      padding:0 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
      box-sizing:border-box !important;
      background:#182333 !important;
      border:1px solid #344258 !important;
      border-radius:16px !important;
      box-shadow:0 12px 30px rgba(0,0,0,.28) !important;
      margin:8px 0 20px 0 !important;
      padding:18px 16px 22px !important;
      min-height:360px !important;
      overflow-y:auto !important;
    }
    section[data-testid="stSidebar"] * { color:#e7edf6; }
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
      color:#b5c0d0 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stFileUploader"] section {
      background:#202d40 !important;
      border:1px dashed #52647d !important;
      border-radius:9px !important;
    }
    section[data-testid="stSidebar"] [data-testid="stFileUploader"] button {
      background:#30435e !important;
      color:#f3f6fc !important;
      border:1px solid #536985 !important;
    }

    h1,h2,h3 { color:#edf2fa !important; letter-spacing:-.25px; }
    h1 { font-size:1.9rem !important; font-weight:700 !important; }
    h2 { font-size:1.3rem !important; }
    p, label, [data-testid="stMarkdownContainer"] { color:#dce4ef; }
    [data-testid="stCaptionContainer"] p { color:#b5c0d0 !important; font-size:.92rem; }
    [data-testid="stMetric"] {
      background:#1a2738 !important;
      color:#edf2fa !important;
      border:1px solid #344258 !important;
      border-radius:10px;
      padding:14px 16px;
      box-shadow:0 4px 14px rgba(0,0,0,.12);
    }
    [data-testid="stMetric"] label,
    [data-testid="stMetric"] [data-testid="stMetricValue"] { color:#edf2fa !important; }
    [data-testid="stPlotlyChart"],[data-testid="stDataFrame"] {
      background:#fff !important;
      border:1px solid #dce3ed;
      border-radius:10px;
      padding:6px;
    }
    [data-testid="stExpander"] {
      background:#1a2738 !important;
      border:1px solid #344258 !important;
      border-radius:10px;
    }
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary p { color:#e8edf5 !important; }
    div.stButton > button,div.stDownloadButton > button {
      border-radius:8px;
      min-height:39px;
      font-weight:600;
    }
    div.stButton > button[kind="primary"],
    div.stDownloadButton > button[kind="primary"] {
      background:#637fe0 !important;
      border:1px solid #637fe0 !important;
      color:#fff !important;
    }
    .page-intro {
      background:#1b293c;
      border:1px solid #34445c;
      border-left:4px solid #7895f5;
      border-radius:12px;
      padding:21px 24px;
      margin:0 0 18px 0;
    }
    .page-intro h1 { color:#f0f4fb !important; }
    .page-intro .muted { color:#b8c5d8 !important; }
    .eyebrow {
      color:#91a9ff;
      font-size:.7rem;
      font-weight:700;
      letter-spacing:1px;
      text-transform:uppercase;
    }
    [data-testid="stAlert"] {
      border-radius:9px !important;
      background:#1c2c42 !important;
      border:1px solid #3a506d !important;
      color:#e2ebf8 !important;
    }
    [data-testid="stAlert"] * { color:#e2ebf8 !important; }
    hr { border-color:#344258 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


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
    st.caption("Upload your own customer data and configure the clustering model.")
    st.subheader("1. Customer data")
    uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])
    st.caption("No sample dataset is bundled. Upload a CSV to begin.")

if uploaded_file is None:
    st.info("Upload a customer CSV in the sidebar to start the analysis. Your file should contain at least two useful numeric columns.")
    st.stop()

try:
    data = read_uploaded_data(uploaded_file)
    dataset_name = uploaded_file.name
except ValueError as exc:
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
