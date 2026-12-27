# Customer segmentation with K-Means

[Download sample customers](customers.csv) · [Synthetic orders](orders.csv)

![Customer groups](results.png)

Run `python rfm.py` to rebuild the example or upload customers.csv and select recency, frequency and monetary value. These measure days since the last purchase as of 1 January 2026, order count and total spend. Exclude the customer ID.

| Group | Days since purchase | Orders | Total spend per shopper | What I'd test |
|---|---:|---:|---:|---|
| Frequent | 19.3 | 16.7 | 15,055 | Early access to new products |
| Lapsed | 106.6 | 6.6 | 4,029 | A reminder against a control group |
| Occasional | 26.0 | 2.4 | 748 | A second-order offer |

K-Means (k=3) and DBSCAN (epsilon 0.45, minimum 5 samples) both found three groups of 60 with a silhouette score of 0.853. DBSCAN flagged no noise. I deliberately generated three distinct buying patterns, so the agreement is a check on the workflow. Real shoppers may overlap.

```mermaid
flowchart LR
  A[Transactions] --> B[RFM per customer] --> C[Standardise] --> D[K-Means and DBSCAN] --> E[Group profiles]
```

Two customers can spend the same amount over a year, even if one shops every week and the other makes a single large purchase. I built this app to explore how the groups change when I include purchase frequency as well as spending.

## Try it with your data

Upload a CSV with one row per customer. Choose numeric features and leave out customer IDs. Compare a few cluster counts, then look at the size and average values of each group. The scatter plot shows two features at a time. You can download the labelled rows for further analysis.

## Run locally

Requires Python 3.10 or newer.

```bash
git clone https://github.com/som-sys/customer-segmentation-kmeans.git
cd customer-segmentation-kmeans
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.venv\\Scripts\\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install dependencies and launch:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Input data

Upload a CSV containing at least two useful numeric columns and at least three complete, unique rows after cleaning. Rows with missing values in the selected features are excluded. Duplicate records are removed.

Avoid using customer IDs as features: an ID does not describe customer behaviour. No sample customer dataset is included, so use data you have permission to analyse.

## How the analysis works

1. Convert the selected features to numeric values and remove rows that cannot be used.
2. Standardize the features so differences in their original scales do not dominate Euclidean distance.
3. Fit K-Means for candidate values of *k* and calculate inertia and silhouette scores.
4. Fit the selected number of clusters and summarize each segment.

The charts are decision aids, not an automatic answer. Segment numbers are labels, not rankings. K-Means works best when numeric features and compact, reasonably separated groups are appropriate for the problem.

## Tests

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

The test suite covers feature cleaning, scaling, clustering output, segment summaries and invalid input cases. GitHub Actions runs the tests on pushes and pull requests.

## Project structure

| Path | Purpose |
|---|---|
| `app.py` | Streamlit interface and session history |
| `src/segmentation.py` | Reusable cleaning, evaluation and K-Means functions |
| `tests/` | Automated tests |
| `.github/workflows/tests.yml` | Continuous integration |
