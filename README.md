# Day 05 (Rewrite) — Customer Segmentation with K-Means Clustering

A rewrite of the Day 5 daily project in plain Node.js — no dependencies, no Python. The same 200 mall customers are grouped into 5 segments using only Annual Income and Spending Score, so a business can understand who its premium customers are and who needs a nudge. K-Means is implemented from scratch in JavaScript: k-means++ initialisation, Lloyd's algorithm, and 10 restarts keeping the lowest-inertia run.

## What it does
- Reads the same 200 customers from `data/customers.csv` (annual income and spending score)
- Standardises both features (mean 0, unit variance) before clustering, so income does not dominate spending score
- Finds the right number of clusters with the Elbow method — checking inertia and silhouette score from k = 2 to 10
- Creates 5 segments with K-Means (k = 5) and profiles each segment — average income, average spending, and number of customers
- Shows which segment a new customer belongs to
- Creates an HTML report with two inline SVG charts: the Elbow Method curve and the Customer Segments scatter plot

## Results (tested — from this run)
- **Elbow clearly at k = 5** — inertia falls from 234.5 (k = 2) to 66.8 (k = 4) to 29.5 (k = 5), then stays almost flat (17.5 at k = 10)
- **Silhouette score: 0.660 at k = 5** — the highest from k = 2 to k = 10, meaning the clusters are clearly separated
- **5 segments:**

| Segment | Customers | Avg Income | Avg Spending Score |
| --- | --- | --- | --- |
| Premium Customers | 39 | $85.8k | 81.0 |
| Careful Spenders | 40 | $25.4k | 75.1 |
| Average Customers | 42 | $56.7k | 49.1 |
| Savers | 39 | $85.7k | 24.8 |
| Cautious Shoppers | 40 | $23.5k | 24.5 |

- **Example:** a new customer with income $70k and spending score 85 → **Premium Customers** segment
- **Most interesting finding:** high income does not mean high spending — Savers ($85.7k income, only 24.8 spending) and Careful Spenders ($25.4k income, 75.1 spending) prove the opposite. You cannot judge a customer by income alone.

## Same results as the original
This rewrite reproduces the original project's results exactly: the same silhouette score (0.660), the same elbow at k = 5, the same segment sizes and averages, and the same segment for every one of the 200 customers (verified customer by customer). The only difference is the stack — the clustering is now done by hand-written JavaScript instead of a library.

## How to run
```bash
node customer_segmentation.js
```

No installation step and no dependencies — plain Node.js only.

## Output
- `report.html` — results with inline SVG charts: Elbow Method curve and Customer Segments scatter plot
- `segments.csv` — every customer and their segment
- `results.txt` — the elbow inertia values, silhouette scores, and segment profiles
- `data/customers.csv` — data for the 200 customers

## What I learned
- K-Means is an unsupervised algorithm — it finds patterns in data without labels
- The Elbow method shows how many clusters are right — the elbow is where the fall in inertia slows down
- The Silhouette score (0.660 here) shows how cleanly separated the clusters are — the closer to 1, the better
- Scaling features is essential — otherwise income (15–140) would dominate spending score (1–100)
- Writing K-Means from scratch shows what the algorithm really does: pick starting centres, assign each point to the nearest centre, move the centres, repeat — plus how k-means++ picks better starting centres and why several restarts help
- Segmentation is real marketing work — not one offer for everyone, but an offer matched to each segment's behaviour

Day 5 of my daily projects — rewritten in Node.js
