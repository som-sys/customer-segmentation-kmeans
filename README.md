# Customer Segmentation using K-Means

A focused unsupervised machine-learning project that groups customers by purchasing behaviour. It includes a Streamlit dashboard, reproducible preprocessing, K-Means model evaluation, segment profiles, and downloadable results.

## What this project does

- Loads the included sample customer dataset or a CSV uploaded by the user.
- Lets users choose numeric features and scales them before clustering.
- Uses the Elbow Method (inertia) and Silhouette Score to compare candidate cluster counts.
- Fits K-Means and assigns each customer a segment.
- Visualizes customer groups and summarizes their characteristics.
- Exports the segmented customer data as CSV.

**This is a segmentation project, not a supervised prediction or customer-churn model.** Cluster labels are discovered from the selected data; they are not pre-existing target labels.

## Project structure

```text
customer-segmentation-kmeans/
├── app.py
├── data/
│   └── mall_customers.csv
├── src/
│   ├── __init__.py
│   └── segmentation.py
├── tests/
│   └── test_segmentation.py
├── requirements.txt
└── README.md
```

## Run locally

Python 3.10 or newer is recommended.

1. Clone the repository:
   ```bash
   git clone https://github.com/som-sys/customer-segmentation-kmeans.git
   cd customer-segmentation-kmeans
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```
3. Install dependencies and start the app:
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```

## Run tests

```bash
pytest -q
```

## Dataset

The included `data/mall_customers.csv` is a generated, illustrative dataset with customer ID, age, annual income, and spending score fields. It is provided so the project runs immediately; it is not a real company's customer data.

For your own dataset, upload a CSV with at least two useful numeric features. Exclude identifiers and columns that should not influence similarity. The dashboard lets you select the features used for clustering.

## Methodology

1. **Prepare:** remove duplicate rows, handle missing selected values, and select numeric behaviour/demographic features.
2. **Scale:** standardize features with `StandardScaler` so large numeric ranges do not dominate Euclidean distance.
3. **Evaluate:** fit candidate K-Means models for a range of k values and inspect inertia and silhouette score.
4. **Cluster:** fit the selected number of clusters with a fixed random seed for reproducibility.
5. **Interpret:** compare segment sizes and feature averages. Segment numbers are arbitrary identifiers, not rankings.

## Important interpretation notes

- K-Means works best when numeric features and roughly compact, similarly scaled clusters make sense for the problem.
- The Elbow Method is a heuristic, not proof that one k is objectively correct.
- Silhouette scores measure separation under the chosen distance representation; they do not establish business value.
- Review segment profiles and domain context before making business decisions.
- Results can change when features, scaling, data quality, or k changes.

## Tech stack

Python · pandas · NumPy · scikit-learn · Streamlit · Plotly · pytest
