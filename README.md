# Customer segmentation with K-Means

Explore how customers shop, not just how much they spend. This project uses unsupervised learning to group customers with similar purchase patterns. It includes a Streamlit dashboard that can run on included synthetic customer data or a CSV of your own.

**Live demo:** [Open the Streamlit application](https://customer-segmentation-kmeans-kligj846zjarm8lyxpzppd.streamlit.app/)

## Business question

A shop might send the same offer to two customers who spend the same amount, even if one shops weekly and another has not returned for months. Segmenting customers by recency, frequency and monetary value (RFM) lets a marketing team explore more relevant retention or repeat-purchase campaigns.

## Explore the dashboard

- Select a built-in sample or upload a CSV with at least two useful numeric features.
- Leave out customer IDs; select recency, frequency and monetary for the RFM examples.
- Compare candidate group counts using the elbow and silhouette charts.
- Inspect the scatter plot, customer counts, share and mean features for each segment.
- Download the labelled customer rows for further reporting.

![Dashboard showing the original retail example and cluster evaluation](assets/screenshots/customer-dashboard.png)

![Customer groups and silhouette score](assets/screenshots/customer-groups.png)

![Group sizes and feature averages](assets/screenshots/segment-profile.png)

Screenshots show the running local Streamlit app using synthetic data.

## Included data

All three examples are synthetic and contain no real customer records. Download any of them from the application or from this repository. The frequency column is an order count, recency is days since the last purchase, and monetary is total spend in illustrative currency units.

| CSV | Records | Scenario |
|---|---:|---|
| [customers.csv](customers.csv) | 180 | Original example with three deliberately separate shopping patterns, derived from [orders.csv](orders.csv) |
| [online_retail.csv](data/samples/online_retail.csv) | 108 | Online store with active, infrequent and moderately engaged shoppers |
| [local_grocery.csv](data/samples/local_grocery.csv) | 150 | Grocery customers whose purchase patterns overlap more |

## How the grouping works

The original code removes duplicate records, converts the selected features to numeric values, excludes incomplete rows, validates finite values and standardizes the remaining data. K-Means is then fitted using a fixed random seed. The dashboard reports inertia and silhouette scores for valid cluster counts and summarizes the chosen groups.

The separate `rfm.py` experiment compares K-Means with DBSCAN using the original synthetic order history. The interactive app uses K-Means, not DBSCAN.

## Findings from the sample runs

With three clusters, the original sample produces a silhouette score of **0.853**. The group averages below come from the actual run, rounded for display.

| Shopping pattern | Customers | Recency (days) | Frequency (orders) | Monetary |
|---|---:|---:|---:|---:|
| Frequent | 60 | 19.3 | 16.7 | 15,055 |
| Lapsed | 60 | 106.6 | 6.6 | 4,029 |
| Occasional | 60 | 26.0 | 2.4 | 748 |

The two additional examples produced silhouette scores of 0.645 (online retail) and 0.608 (local grocery) with the same three features and group count. The difference illustrates that greater overlap makes grouping less clear. These are results on simulated data, not measured marketing outcomes. Segment IDs are arbitrary; the names in the table are interpretations of the feature averages.

## Run locally

Tested with Python 3.12. From a fresh clone:

```bash
git clone https://github.com/som-sys/customer-segmentation-kmeans.git
cd customer-segmentation-kmeans
python -m venv .venv
```

Activate with `source .venv/bin/activate` on macOS/Linux or `.venv\Scripts\Activate.ps1` in Windows PowerShell.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

For the automated checks:

```bash
python -m pytest -q
```

## Project structure

| File or folder | Role |
|---|---|
| `app.py` | Original interactive dashboard, with a built-in sample-data selector |
| `src/segmentation.py` | Feature preparation, K-Means, evaluation and profiling |
| `rfm.py` | Original RFM and DBSCAN comparison |
| `customers.csv`, `orders.csv` | Original datasets |
| `demo_data.py`, `data/samples/` | Additional sample data and loading controls |
| `tests/` | Model checks, regression checks and app sample tests |
| `assets/screenshots/` | Screenshots captured from the running app |

## Tools and limitations

Python, pandas, NumPy, scikit-learn, Plotly and Streamlit.

K-Means assumes reasonably compact numeric groups and can be sensitive to outliers, feature selection and cluster count. Scores do not measure campaign profitability. On real data I would test stability over different dates, verify the treatment of returns and inactive customers, and evaluate any campaign using a control group.

[Detailed methodology and guide](GUIDE.md) · [Source change notes](PORTFOLIO_CHANGES.md)
