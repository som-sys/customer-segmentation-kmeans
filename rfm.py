"""Create a synthetic order history, then compare two ways to group shoppers."""
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score
from src.segmentation import prepare_features


def make_orders():
    rng = np.random.default_rng(42)
    rows = []
    for customer in range(180):
        days, count, spend = [(8, 16, 900), (95, 6, 620), (14, 2, 310)][customer % 3]
        for i in range(int(rng.integers(count-1, count+3))):
            age = int(rng.integers(days, days+25)) + 12*i
            rows.append((customer+1, pd.Timestamp('2026-01-01')-pd.Timedelta(days=age),
                         int(rng.uniform(.6,1.4)*spend)))
    return pd.DataFrame(rows, columns=['customer','date','amount'])


if __name__ == '__main__':
    orders = make_orders()
    orders.to_csv('orders.csv', index=False)
    rfm = orders.groupby('customer').agg(last=('date','max'), frequency=('date','size'),
                                         monetary=('amount','sum'))
    rfm['recency'] = (pd.Timestamp('2026-01-01')-rfm.pop('last')).dt.days
    rfm.to_csv('customers.csv')
    fields = ['recency','frequency','monetary']
    clean, x, _ = prepare_features(rfm.reset_index(),fields)
    for model in [KMeans(n_clusters=3,n_init=10,random_state=42), DBSCAN(eps=.45,min_samples=5)]:
        labels = model.fit_predict(x)
        keep = labels >= 0
        print(model, 'noise', sum(~keep), 'silhouette', silhouette_score(x[keep],labels[keep]))
        print(clean.groupby(labels)[fields].mean().round(1), np.unique(labels,return_counts=True))

