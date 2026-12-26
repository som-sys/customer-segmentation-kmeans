# Customer Segmentation

A small machine-learning project that groups customers with similar characteristics using K-Means clustering. I built it to practise unsupervised learning and make the results easier to explore through a simple Streamlit app.

## What it does

- Upload a customer dataset as a CSV file.
- Choose which numeric columns should be used to compare customers.
- Scale the selected columns before clustering.
- Compare possible group counts with the Elbow Method and Silhouette Score.
- View the customer groups and a summary of each group.
- Download the results as a CSV file.

This project finds groups in the data. It does not predict a known outcome, and the group numbers are labels rather than rankings.

## Run it on your computer

You’ll need Python 3.10 or newer.

1. Clone the repository and open the project folder:

   ```bash
   git clone https://github.com/som-sys/customer-segmentation-kmeans.git
   cd customer-segmentation-kmeans
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   ```

   On Windows PowerShell:

   ```powershell
   .venv\Scripts\Activate.ps1
   ```

   On macOS or Linux:

   ```bash
   source .venv/bin/activate
   ```

3. Install the packages and start the app:

   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```

## Using your own data

There’s no sample dataset included. Upload a CSV with at least two useful numeric columns. Avoid using customer IDs as features, because an ID does not describe customer behaviour.

Rows with missing values in the selected columns are left out of the clustering. Completely blank rows are ignored when the file is read.

## How the clustering works

1. Clean the selected columns and remove duplicate rows.
2. Standardize the values so columns with larger number ranges do not dominate the distance calculation.
3. Compare a range of cluster counts using inertia and silhouette score.
4. Fit K-Means using the selected number of groups.
5. Summarize each group so its characteristics can be explored.

The charts are guides, not automatic answers. The best number of groups depends on the data and on whether the resulting groups are useful. K-Means works best when the groups are reasonably compact and numeric features are appropriate for comparing customers.

## Run the tests

```bash
pytest -q
```

## Built with

Python, pandas, NumPy, scikit-learn, Streamlit, Plotly and pytest.
