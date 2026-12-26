from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.segmentation import evaluate_cluster_counts, fit_kmeans, prepare_features, segment_profile


ROOT = Path(__file__).parent
DEFAULT_DATA = ROOT / "data" / "mall_customers.csv"

st.set_page_config(
    page_title="Segment Studio | Customer Intelligence",
    page_icon="✳️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Visual layer only: the segmentation workflow and calculations remain unchanged.
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');

    :root {
        --ink: #17243a;
        --muted: #718096;
        --accent: #6658e8;
        --accent-soft: #eeecff;
        --line: #e8edf5;
        --surface: #ffffff;
    }
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background:
          radial-gradient(ellipse at 8% 0%, rgba(126,112,255,.17), transparent 34%),
          radial-gradient(ellipse at 94% 18%, rgba(47,190,183,.13), transparent 30%),
          linear-gradient(135deg, #f7f8ff 0%, #eef2ff 48%, #f8faff 100%);
        color: var(--ink);
    }
    [data-testid="stHeader"] { background: rgba(247,248,255,.72); }
    /* Turn Streamlit's standard sidebar into a floating glass panel. */
    [data-testid="stSidebar"] {
        background: linear-gradient(165deg, #17243d 0%, #202f50 58%, #403b79 100%);
        border: 1px solid rgba(255,255,255,.14);
        border-radius: 22px;
        box-shadow: 0 18px 50px rgba(27,38,75,.24);
        margin: 14px 0 14px 12px;
        overflow: hidden;
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.3rem; }
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: .8rem; }
    [data-testid="stSidebar"] * { color: #e8edfa; }
    [data-testid="stSidebar"] [data-testid="stFileUploader"] {
        background: #1b2940; border: 1px dashed #53627d; border-radius: 12px; padding: 10px;
    }
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
        color: #aebbd2 !important; font-size: .82rem; font-weight: 600;
    }
    [data-testid="stSidebar"] hr { border-color: #34435b; }
    .block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1440px; }
    h1, h2, h3 { font-family: 'Manrope', sans-serif !important; color: var(--ink); }
    h1 { letter-spacing: -1.4px; font-weight: 800 !important; }
    h2, h3 { letter-spacing: -.4px; }
    [data-testid="stMetric"] {
        background: var(--surface); border: 1px solid var(--line);
        padding: 17px 19px; border-radius: 15px;
        box-shadow: 0 5px 18px rgba(31,48,79,.035);
    }
    [data-testid="stMetricLabel"] p { color: var(--muted) !important; font-weight: 600; }
    [data-testid="stMetricValue"] { color: var(--ink); font-family: 'Manrope', sans-serif; }
    [data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {
        background: white; border: 1px solid var(--line);
        border-radius: 15px; padding: 8px;
        box-shadow: 0 5px 18px rgba(31,48,79,.035);
    }
    [data-testid="stExpander"] {
        background: white; border: 1px solid var(--line); border-radius: 12px;
    }
    .hero {
        position: relative; overflow: hidden;
        background:
          radial-gradient(circle at 82% 12%, rgba(129,119,255,.55), transparent 28%),
          radial-gradient(circle at 8% 100%, rgba(32,194,183,.28), transparent 34%),
          linear-gradient(118deg, #121d34 0%, #293d68 48%, #6656c9 100%);
        border: 1px solid rgba(255,255,255,.2);
        border-radius: 24px; padding: 34px 36px; color: white;
        margin: 0 0 26px 0; box-shadow: 0 20px 48px rgba(48,55,119,.2);
    }
    .hero:after {
        content: ""; position: absolute; width: 220px; height: 220px;
        right: -55px; top: -95px; border-radius: 50%;
        border: 1px solid rgba(255,255,255,.18);
        box-shadow: 0 0 0 22px rgba(255,255,255,.035), 0 0 0 48px rgba(255,255,255,.025);
        pointer-events: none;
    }
    .history-card {
        background: linear-gradient(120deg, rgba(255,255,255,.96), rgba(244,246,255,.92));
        border: 1px solid rgba(113,128,150,.18); border-radius: 17px;
        padding: 16px 18px; box-shadow: 0 10px 28px rgba(40,54,100,.07);
        margin: 8px 0;
    }
    .history-title { color: #1d2b45; font-weight: 700; font-size: .94rem; }
    .history-meta { color: #718096; font-size: .78rem; margin-top: 4px; }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #fff 0%, #f7f8ff 100%);
        border: 1px solid rgba(113,128,150,.18);
        box-shadow: 0 10px 28px rgba(40,54,100,.06);
    }
    .hero-kicker {
        color: #c8c5ff; font-size: .72rem; font-weight: 700;
        letter-spacing: 2px; text-transform: uppercase; margin-bottom: 8px;
    }
    .hero-title {
        color: white; font: 800 2rem 'Manrope', sans-serif;
        letter-spacing: -1px; margin: 0 0 7px 0;
    }
    .hero-copy { color: #d7deef; font-size: .98rem; margin: 0; }
    .section-label {
        color: var(--accent); font-size: .72rem; font-weight: 700;
        letter-spacing: 1.6px; text-transform: uppercase; margin-bottom: 3px;
    }
    .section-heading {
        font: 800 1.28rem 'Manrope', sans-serif; color: var(--ink);
        letter-spacing: -.5px; margin: 0 0 13px 0;
    }
    .hint {
        color: var(--muted); font-size: .86rem; margin: -5px 0 14px 0;
    }
    div.stButton > button, div.stDownloadButton > button {
        border-radius: 10px; font-weight: 700; min-height: 42px;
    }
    div.stButton > button[kind="primary"], div.stDownloadButton > button[kind="primary"] {
        background: var(--accent); border-color: var(--accent);
    }
    div.stButton > button:hover, div.stDownloadButton > button:hover {
        border-color: #5146c9; color: #5146c9;
    }
    [data-testid="stAlert"] { border-radius: 12px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">Customer intelligence · Unsupervised learning</div>
      <div class="hero-title">Understand your customers.</div>
      <p class="hero-copy">Find meaningful customer groups, explore their behaviour, and turn raw data into clearer decisions.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## ✳️ Segment Studio")
    st.caption("CUSTOMER ANALYTICS WORKSPACE")
    st.divider()
    st.header("01 · Your data")
    uploaded_file = st.file_uploader("Upload a customer CSV", type=["csv"])
    st.caption("Your data stays in this local app. Without an upload, the included sample dataset loads automatically.")

def load_sample_data():
    if not DEFAULT_DATA.exists():
        st.error("The built-in sample dataset is missing. Check that data/mall_customers.csv is included in the deployment.")
        st.stop()
    sample = pd.read_csv(DEFAULT_DATA)
    if sample.empty:
        st.error("The built-in sample dataset is empty. Please restore data/mall_customers.csv in the repository.")
        st.stop()
    return sample


try:
    if uploaded_file is not None:
        try:
            data = pd.read_csv(uploaded_file)
        except pd.errors.EmptyDataError:
            data = pd.DataFrame()

        if data.empty:
            st.warning(
                "The uploaded CSV contains no customer rows. The dashboard is using "
                "the included sample dataset instead. Upload a CSV with data rows to analyse your own customers."
            )
            uploaded_file = None
            data = load_sample_data()
    else:
        data = load_sample_data()
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.stop()

st.markdown('<div class="section-label">At a glance</div><div class="section-heading">Dataset overview</div>', unsafe_allow_html=True)
metric1, metric2, metric3 = st.columns(3)
metric1.metric("Total customers", f"{len(data):,}", help="Number of rows in the selected dataset.")
metric2.metric("Available attributes", len(data.columns), help="Number of columns in the selected dataset.")
metric3.metric("Missing values", f"{int(data.isna().sum().sum()):,}", help="Total blank cells across the dataset.")

with st.expander("Explore raw customer data"):
    st.dataframe(data.head(20), use_container_width=True)

numeric_columns = data.select_dtypes(include="number").columns.tolist()
if len(numeric_columns) < 2:
    st.warning("Your CSV needs at least two numeric columns to run K-Means.")
    st.stop()

with st.sidebar:
    st.divider()
    st.header("02 · Model setup")
    default_features = [c for c in ["Annual Income (k$)", "Spending Score (1-100)", "Age"] if c in numeric_columns]
    if len(default_features) < 2:
        default_features = numeric_columns[: min(3, len(numeric_columns))]
    features = st.multiselect("Attributes for clustering", numeric_columns, default=default_features)
    max_allowed = max(2, min(10, len(data.drop_duplicates()) - 1))
    n_clusters = st.slider("Number of customer groups (k)", min_value=2, max_value=max_allowed, value=min(5, max_allowed))
    run_button = st.button("✦  Run segmentation", type="primary", use_container_width=True)
    st.caption("K-Means groups customers based on similarity across the selected numeric attributes.")

if len(features) < 2:
    st.info("Select at least two numeric attributes in the sidebar to continue.")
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

# Keep a lightweight per-session history of explicit analysis runs.
if "analysis_history" not in st.session_state:
    st.session_state["analysis_history"] = []

if run_button:
    history_item = {
        "Dataset": uploaded_file.name if uploaded_file else "Built-in mall customers sample",
        "Attributes": ", ".join(features),
        "Groups (k)": n_clusters,
        "Customers": len(result.customers),
        "Run time": pd.Timestamp.now().strftime("%d %b %Y, %I:%M %p"),
    }
    st.session_state["analysis_history"].insert(0, history_item)
    st.session_state["analysis_history"] = st.session_state["analysis_history"][:12]

st.markdown('<div class="section-label">Workspace activity</div><div class="section-heading">Recent analyses</div>', unsafe_allow_html=True)
st.markdown('<p class="hint">A private activity trail of the datasets and clustering setups run in this browser session.</p>', unsafe_allow_html=True)
with st.container():
    history = st.session_state["analysis_history"]
    if history:
        history_left, history_right = st.columns([5, 1])
        with history_left:
            st.caption(f"{len(history)} recent run(s) · newest first")
        with history_right:
            if st.button("Clear history", key="clear_analysis_history", use_container_width=True):
                st.session_state["analysis_history"] = []
                st.rerun()
        for item in history:
            st.markdown(
                f'<div class="history-card"><div class="history-title">{item["Dataset"]}</div>'
                f'<div class="history-meta">{item["Run time"]} &nbsp;·&nbsp; {item["Customers"]:,} customers '
                f'&nbsp;·&nbsp; k = {item["Groups (k)"]}</div>'
                f'<div class="history-meta">Attributes: {item["Attributes"]}</div></div>',
                unsafe_allow_html=True,
            )
    else:
        st.info("No analysis runs saved yet. Choose your attributes and click “Run segmentation” to add the first entry.")

st.divider()
st.markdown('<div class="section-label">Model quality</div><div class="section-heading">Find a useful number of segments</div>', unsafe_allow_html=True)
st.markdown('<p class="hint">Compare compactness and separation to understand which cluster count may work best for your data.</p>', unsafe_allow_html=True)
with st.spinner("Comparing candidate cluster counts..."):
    evaluation = evaluate_cluster_counts(scaled, min_k=2, max_k=min(10, len(clean_data) - 1))

left, right = st.columns(2)
with left:
    fig_elbow = px.line(evaluation, x="k", y="inertia", markers=True, title="Elbow method")
    fig_elbow.update_traces(line=dict(color="#6658e8", width=3), marker=dict(size=8))
    fig_elbow.update_layout(template="plotly_white", xaxis_title="Number of clusters (k)", yaxis_title="Inertia", title_font=dict(size=16))
    st.plotly_chart(fig_elbow, use_container_width=True)
with right:
    fig_sil = px.line(evaluation, x="k", y="silhouette_score", markers=True, title="Silhouette score")
    fig_sil.update_traces(line=dict(color="#16a6a0", width=3), marker=dict(size=8))
    fig_sil.update_layout(template="plotly_white", xaxis_title="Number of clusters (k)", yaxis_title="Silhouette score", title_font=dict(size=16))
    st.plotly_chart(fig_sil, use_container_width=True)

st.caption("Use both charts as guidance. The best k also depends on whether the resulting customer profiles are useful and interpretable.")

st.divider()
st.markdown('<div class="section-label">Your results</div><div class="section-heading">Customer segments</div>', unsafe_allow_html=True)
count_col, cluster_col, score_col = st.columns(3)
count_col.metric("Customers segmented", f"{len(result.customers):,}")
cluster_col.metric("Customer groups", n_clusters)
selected_score = evaluation.loc[evaluation["k"] == n_clusters, "silhouette_score"]
score_col.metric("Silhouette score", f"{selected_score.iloc[0]:.3f}" if not selected_score.empty else "—", help="A higher score generally indicates better-separated clusters.")

if len(features) >= 2:
    scatter = px.scatter(
        result.customers, x=features[0], y=features[1], color=result.customers["Segment"].astype(str),
        hover_data=[c for c in result.customers.columns if c not in [features[0], features[1], "Segment"]],
        title=f"{features[0]} vs {features[1]}",
        labels={"color": "Customer group", "Segment": "Customer group"},
        color_discrete_sequence=["#6658e8", "#16a6a0", "#f2a541", "#e36b91", "#4d91c6", "#8a70b8", "#7b9b68", "#d17c49", "#5d718b", "#b4a044"],
    )
    scatter.update_layout(template="plotly_white", title_font=dict(size=16), legend_title_text="Customer group")
    st.plotly_chart(scatter, use_container_width=True)

st.markdown('<div class="section-heading">What each group looks like</div>', unsafe_allow_html=True)
st.markdown('<p class="hint">Average values across the attributes used to build the clusters.</p>', unsafe_allow_html=True)
st.dataframe(profile, use_container_width=True, hide_index=True)

bar_data = profile.melt(id_vars=["Segment"], value_vars=features, var_name="Attribute", value_name="Average")
profile_chart = px.bar(
    bar_data, x="Segment", y="Average", color="Attribute", barmode="group",
    title="Average attribute values by customer group",
    color_discrete_sequence=["#6658e8", "#16a6a0", "#f2a541", "#e36b91", "#4d91c6"],
)
profile_chart.update_layout(template="plotly_white", title_font=dict(size=16), xaxis_title="Customer group", yaxis_title="Average value")
st.plotly_chart(profile_chart, use_container_width=True)

with st.expander("View every customer's assigned group"):
    st.dataframe(result.customers, use_container_width=True, hide_index=True)

csv = result.customers.to_csv(index=False).encode("utf-8")
st.download_button(
    "↓  Download segmented customers (CSV)", data=csv,
    file_name="customer_segments.csv", mime="text/csv",
    type="primary",
)

st.caption("Note: Segment IDs are arbitrary labels, not rankings. Review the feature averages and your business context before assigning names or taking action.")
