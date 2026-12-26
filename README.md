# Customer Segmentation with K-Means

A small Streamlit application that groups customers with similar numeric characteristics. I built it to practise unsupervised learning and make clustering results easier to inspect.

## What it does

- Upload a customer dataset as a CSV file.
- Choose numeric features to compare (leave out IDs).
- Clean incomplete rows, remove duplicate records and standardize selected features.
- Compare candidate cluster counts with the Elbow Method and Silhouette Score.
- Explore segment sizes, averages and a two-feature scatter plot.
- Download the rows with their assigned segment labels.
- Keep a short, session-only list of recent analyses.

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

## Built with

Python, pandas, NumPy, scikit-learn, Streamlit, Plotly and pytest.
