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
    :root { --ink:#18243a; --muted:#596780; --accent:#5b5ce2; --line:#d9def0; }
    html, body, [class*="css"] { font-family:Inter,"Segoe UI",Arial,sans-serif; }
    .stApp {
      background: radial-gradient(ellipse at 82% 8%,rgba(177,161,255,.30),transparent 34%),
                  radial-gradient(ellipse at 8% 88%,rgba(113,207,206,.22),transparent 32%),
                  linear-gradient(135deg,#edf1ff 0%,#f7f3ff 48%,#eaf8f8 100%);
      color:var(--ink);
    }
    .block-container { max-width:1360px; padding-top:2rem; padding-bottom:3.5rem; }
    [data-testid="stHeader"] { background:rgba(239,243,255,.72); }
    section[data-testid="stSidebar"] { background:transparent !important; border:0 !important; min-width:18rem; }
    section[data-testid="stSidebar"] > div { background:transparent !important; padding:1rem .65rem 1rem 1rem; }
    [data-testid="stSidebar"] [data-testid="stSidebarContent"] {
      background:linear-gradient(155deg,#fff 0%,#f0efff 55%,#e9f8f8 100%) !important;
      border:1px solid rgba(143,151,199,.38); border-radius:20px;
      box-shadow:0 14px 38px rgba(48,56,112,.15); padding:1.1rem .95rem 1.4rem;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"],
    [data-testid="stSidebar"] label,[data-testid="stSidebar"] p,
    [data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,[data-testid="stSidebar"] span { color:#202b48 !important; }
    [data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3 { font-weight:700; }
    [data-testid="stSidebar"] [data-testid="stFileUploader"] section {
      background:#fff !important; border:1px dashed #9299dc !important; border-radius:12px;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] > div { background:#fff; border-color:#cbd2e8; }
    h1,h2,h3 { color:#18243a; letter-spacing:-.4px; }
    h1 { font-size:2.05rem !important; font-weight:750 !important; }
    h2 { font-size:1.35rem !important; }
    [data-testid="stMetric"] {
      background:linear-gradient(145deg,#fff 0%,#f1f3ff 100%);
      border:1px solid #dce1f2; border-radius:15px; padding:17px 19px;
      box-shadow:0 7px 20px rgba(55,65,125,.075);
    }
    [data-testid="stPlotlyChart"],[data-testid="stDataFrame"] {
      background:rgba(255,255,255,.96); border:1px solid #dce1f2;
      border-radius:15px; padding:9px; box-shadow:0 7px 20px rgba(55,65,125,.065);
    }
    [data-testid="stExpander"] { background:rgba(255,255,255,.94); border:1px solid #dce1f2; border-radius:13px; }
    div.stButton > button,div.stDownloadButton > button { border-radius:10px; min-height:42px; font-weight:650; }
    div.stButton > button[kind="primary"],div.stDownloadButton > button[kind="primary"] {
      background:linear-gradient(110deg,#5558dc 0%,#7660e8 100%); border:0; color:white;
      box-shadow:0 5px 13px rgba(91,92,226,.2);
    }
    .page-intro {
      background:linear-gradient(112deg,#fff 0%,#f1f1ff 58%,#eaf9f8 100%);
      border:1px solid rgba(159,166,211,.4); border-left:5px solid #6263df;
      border-radius:17px; padding:23px 27px; margin:0 0 25px 0;
      box-shadow:0 10px 28px rgba(55,65,125,.085);
    }
    .eyebrow { color:#5558d5; font-size:.72rem; font-weight:750; letter-spacing:1.25px; text-transform:uppercase; }
    .muted { color:#596780; font-size:.94rem; }
    [data-testid="stAlert"] { border-radius:12px; border:1px solid rgba(125,139,190,.25); }
    hr { border-color:rgba(126,137,183,.24); }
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
