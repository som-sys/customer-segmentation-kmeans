# Portfolio update

The original datasets, RFM script, K-Means algorithm and Git history are retained. This update adds supporting materials and fixes one reproducible correctness issue.

## Existing source changes

- `app.py`: one import/call connects the new sample selector; the dashboard now defaults to the original RFM features rather than including the customer ID, and uses three clusters for built-in demos while preserving the original five-cluster default for uploads. The candidate cluster range is limited to distinct feature combinations. For datasets with only two possible clusters, no invalid single-value slider is constructed.
- `src/segmentation.py`: evaluation now caps k at the number of distinct feature vectors, and fitting rejects an impossible k. Before the fix, six customer rows containing two distinct selected feature vectors could request three clusters and silently receive two. The existing scaling, K-Means implementation, labels, and profile calculation are unchanged.

## Added or updated support

- Two labelled synthetic datasets and three built-in demo choices, each with a CSV download.
- A dark Streamlit theme matching the original dashboard; no model changes.
- Expanded README, corrected guide, and local application screenshots.
- Regression and app sample tests; tested direct dependency versions pinned in requirements.txt.

Run `python -m pytest -q` for verification.

## Cloud deployment

The [live Streamlit app](https://customer-segmentation-kmeans-kligj846zjarm8lyxpzppd.streamlit.app/) was verified after updating Python-version-specific dependency pins. The original Python 3.12 test pins are retained; the existing Python 3.14 cloud runtime uses the compatible pandas, NumPy and scikit-learn versions observed in its installation logs. The deployed sample workflows were exercised in the browser.
