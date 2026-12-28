# Day 05 — Customer Segmentation with K-Means Clustering 🛍️

After four days of supervised learning, this is the first unsupervised project — there is no label and no target column. 200 mall customers were grouped into 5 segments using only Annual Income and Spending Score, so a business can understand who its premium customers are and who needs a nudge.

## What it does
- Generates data for 200 customers (seeded and reproducible — `random_state=42`) and saves it to `data/customers.csv`
- Finds the right number of clusters with the Elbow method — checking inertia from k = 1 to 10
- Verifies the choice with the Silhouette score (highest at k=5)
- Creates 5 segments with K-Means (k=5) and profiles each segment — average income, average spending, and number of customers
- Shows which segment a new customer belongs to
- Creates 2 charts: Elbow Method and Customer Segments scatter plot

## Results (tested)
- **Elbow clearly at k=5** — inertia falls from 400 (k=1) to 67 (k=4) to 29 (k=5), then stays almost flat (17 at k=10)
- **Silhouette score: 0.660 at k=5** — the highest from k=2 to k=10, meaning the clusters are clearly separated
- **5 segments, 39–42 customers each:**

| Segment | Customers | Avg Income | Avg Spending Score |
| --- | --- | --- | --- |
| Premium Customers | 39 | $85.8k | 81.0 |
| Careful Spenders | 40 | $25.4k | 75.1 |
| Average Customers | 42 | $56.7k | 49.1 |
| Savers | 39 | $85.7k | 24.8 |
| Cautious Shoppers | 40 | $23.5k | 24.5 |

- **Example:** a new customer with income $70k and spending score 85 → **Premium Customers** segment
- **Most interesting finding:** high income does not mean high spending — Savers ($85.7k income, only 24.8 spending) and Careful Spenders ($25.4k income, 75.1 spending) prove the opposite. You cannot judge a customer by income alone.

## How to run
```bash
pip install -r requirements.txt
python customer_segmentation.py
```

## Output
- `elbow.png` — inertia vs k, with the elbow at k=5
- `clusters.png` — scatter plot of the 5 segments, with cluster centres
- `segments.csv` — every customer and their segment
- `data/customers.csv` — data for the 200 customers

## What I learned
- K-Means is an unsupervised algorithm — it finds patterns in data without labels
- The Elbow method shows how many clusters are right — the elbow is where the fall in inertia slows down
- The Silhouette score (0.66 here) shows how cleanly separated the clusters are — the closer to 1, the better
- Scaling features is essential (`StandardScaler`) — otherwise income (15–140) would dominate spending score (1–100)
- Segmentation is real marketing work — not one offer for everyone, but an offer matched to each segment's behaviour

Day 5 of my daily Python / Data Science projects 🚀
