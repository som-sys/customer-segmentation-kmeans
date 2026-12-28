"""Built-in, synthetic examples; the clustering engine stays independent."""
from io import BytesIO
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
SAMPLES = {
    "Original retail example (180 customers)": ROOT / "customers.csv",
    "Online retail (108 customers)": ROOT / "data/samples/online_retail.csv",
    "Local grocery (150 customers)": ROOT / "data/samples/local_grocery.csv",
}


def choose_customer_file():
    source = st.selectbox("Data source", [*SAMPLES, "Upload your own CSV"])
    if source == "Upload your own CSV":
        return st.file_uploader("Choose a customer CSV file", type=["csv"])
    path = SAMPLES[source]
    content = path.read_bytes()
    st.download_button("Download sample CSV", content, path.name, mime="text/csv")
    file = BytesIO(content)
    file.name = path.name
    file.is_demo = True
    return file
