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
    /* Warm forest-charcoal palette: deliberately no grid, glow, or layered gradients. */
    .stApp, [data-testid="stAppViewContainer"] {
      background:#182522 !important;
      color:#e8eee9;
      font-family:"Segoe UI",Arial,sans-serif;
    }
    [data-testid="stHeader"] { background:#182522 !important; }
    [data-testid="stMain"] { background:transparent !important; }
    .block-container { max-width:1240px; padding-top:2rem; padding-bottom:3rem; }

    /* Each sidebar section is its own compact floating card. */
    section[data-testid="stSidebar"],
    section[data-testid="stSidebar"] > div:first-child,
    section[data-testid="stSidebar"] [data-testid="stSidebarContent"],
    section[data-testid="stSidebar"] [data-testid="stSidebarHeader"],
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
      background:transparent !important;
      border:0 !important;
      box-shadow:none !important;
    }
    section[data-testid="stSidebar"],
    section[data-testid="stSidebar"] > div,
    section[data-testid="stSidebar"] [data-testid="stSidebarContent"],
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
      border-right:0 !important;
      border-inline-end:0 !important;
      outline:0 !important;
      box-shadow:none !important;
    }
    [data-testid="stSidebarResizer"],
    [data-testid="stSidebarResizeHandle"] {
      width:0 !important;
      border:0 !important;
      background:transparent !important;
      box-shadow:none !important;
    }
    section[data-testid="stSidebar"] > div:first-child { padding:16px 12px !important; }
    .st-key-project_controls_panel,
    .st-key-clustering_settings_panel,
    .st-key-cluster_run_panel,
    .st-key-recent_panel {
      box-sizing:border-box;
      background:#22332d !important;
      border:1px solid #40564a !important;
      border-radius:15px !important;
      box-shadow:0 8px 22px rgba(0,0,0,.18) !important;
      padding:16px 14px !important;
      margin:8px 0 14px !important;
    }
    .st-key-recent_panel { background:#263a32 !important; }
    section[data-testid="stSidebar"] * { color:#e8eee9; }
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color:#b8c8be !important; }
    section[data-testid="stSidebar"] [data-testid="stFileUploader"] section {
      background:#293c34 !important;
      border:1px dashed #63796b !important;
      border-radius:8px !important;
    }
    section[data-testid="stSidebar"] [data-testid="stFileUploader"] button {
      background:#3b5548 !important;
      color:#f2f6f2 !important;
      border:1px solid #6b8475 !important;
    }

    h1,h2,h3 { color:#edf3ee !important; }
    p,label { color:#dce6df; }
    [data-testid="stCaptionContainer"] p { color:#b8c8be !important; }
    .page-intro {
      background:rgba(34,51,45,.58);
      border:0;
      border-left:3px solid #a6b99a;
      border-radius:12px;
      padding:22px 26px;
      margin:0 0 18px;
      box-shadow:0 10px 28px rgba(0,0,0,.10);
    }
    .page-title {
      color:#f0f4ef !important;
      font-size:2rem;
      line-height:1.25;
      font-weight:700;
      margin:6px 0 4px 0;
    }
    .page-intro .muted { color:#c0cec4 !important; }
    .eyebrow { color:#bdcdae; font-size:.7rem; font-weight:700; letter-spacing:1px; text-transform:uppercase; }

    [data-testid="stMetric"],[data-testid="stExpander"] {
      background:#22332d !important;
      color:#edf3ee !important;
      border:1px solid #40564a !important;
      border-radius:9px;
    }
    [data-testid="stMetric"] label,[data-testid="stMetric"] [data-testid="stMetricValue"],
    [data-testid="stExpander"] summary,[data-testid="stExpander"] summary p {
      color:#edf3ee !important;
    }
    [data-testid="stPlotlyChart"],[data-testid="stDataFrame"] {
      background:#fff !important;
      border:1px solid #dce3ed;
      border-radius:9px;
      padding:6px;
    }
    div.stButton > button,div.stDownloadButton > button {
      border-radius:7px;
      min-height:38px;
    }
    div.stButton > button[kind="primary"],div.stDownloadButton > button[kind="primary"] {
      background:#587764 !important;
      border:1px solid #587764 !important;
      color:#fff !important;
    }
    [data-testid="stAlert"] {
      background:#263a32 !important;
      border:1px solid #496252 !important;
      border-radius:8px !important;
      color:#e6eee8 !important;
    }
    [data-testid="stAlert"] * { color:#e6eee8 !important; }
    hr { border-color:#40564a !important; }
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
      <div class="page-title">Customer Segmentation with K-Means</div>
      <p class="muted" style="margin:0;">Explore customer groups, compare cluster quality, and understand the behaviour of each segment.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if "analysis_history" not in st.session_state:
    st.session_state["analysis_history"] = []


def render_recent_panel():
    """Show recent manual segmentation runs in a separate sidebar card."""
    with st.sidebar:
        with st.container(border=True, key="recent_panel"):
            st.markdown("**Recent runs**")
            history = st.session_state["analysis_history"]
            if not history:
                st.caption("Your completed analyses will appear here.")
            else:
                if st.button("Clear history", key="clear_history", use_container_width=True):
                    st.session_state["analysis_history"] = []
                    st.rerun()
                for item in history[:5]:
                    st.write(f"**{item['Dataset']}**")
                    st.caption(
                        f"k = {item['k']} · {item['Customers']} customers"
                    )
                    st.caption(item["Time"])


with st.sidebar:
    with st.container(border=True, key="project_controls_panel"):
        st.title("Project controls")
        st.caption("Upload your own customer data and configure the clustering model.")
        st.subheader("1. Customer data")
        uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])
        st.caption("No sample dataset is bundled. Upload a CSV to begin.")

if uploaded_file is None:
    render_recent_panel()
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
    with st.container(border=True, key="clustering_settings_panel"):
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
    with st.container(border=True, key="cluster_run_panel"):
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

# Keep a short, session-only record of explicit runs.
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

render_recent_panel()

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

