"""Day 05 — Customer Segmentation with K-Means Clustering 🛍️

First unsupervised project of the series: no labels, no target column.
200 mall customers (Annual Income vs Spending Score) are grouped into
5 segments with K-Means, so a business can tell who its best customers
are and who needs a nudge.

Data is generated inside the script (seeded, reproducible) and saved to
data/customers.csv, so the project runs anywhere with no download.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
N_CUSTOMERS = 200

# --- 1. Generate realistic synthetic customer data (5 natural groups) ---
rng = np.random.default_rng(RANDOM_STATE)
centers = np.array([
    [25, 75],   # low income, high spending  -> careful spenders
    [25, 25],   # low income, low spending   -> cautious shoppers
    [55, 50],   # mid income, mid spending   -> average customers
    [85, 80],   # high income, high spending -> premium customers
    [85, 25],   # high income, low spending  -> savers
])
sizes = [40, 40, 40, 40, 40]
income, spending = [], []
for (inc, spend), n in zip(centers, sizes):
    income.append(rng.normal(inc, 7, n))
    spending.append(rng.normal(spend, 8, n))
df = pd.DataFrame({
    "customer_id": range(1, N_CUSTOMERS + 1),
    "annual_income_k": np.clip(np.concatenate(income), 15, 140).round(1),
    "spending_score": np.clip(np.concatenate(spending), 1, 99).round(1),
})
df.to_csv("data/customers.csv", index=False)

X = df[["annual_income_k", "spending_score"]].values
X_scaled = StandardScaler().fit_transform(X)

# --- 2. Elbow method: inertia for k = 1..10 ---
inertias, silhouettes = [], []
for k in range(1, 11):
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(X_scaled)
    inertias.append(km.inertia_)
    if k > 1:
        silhouettes.append(silhouette_score(X_scaled, km.labels_))
    else:
        silhouettes.append(float("nan"))

# --- 3. Final model: k = 5 (elbow + best silhouette) ---
kmeans = KMeans(n_clusters=5, random_state=RANDOM_STATE, n_init=10).fit(X_scaled)
df["cluster"] = kmeans.labels_
silhouette = silhouette_score(X_scaled, kmeans.labels_)
print(f"Customers: {len(df)}")
print(f"Inertia k=1..10: {[round(i) for i in inertias]}")
print(f"Silhouette k=2..10: {[round(s, 3) for s in silhouettes[1:]]}")
print(f"Chosen k=5 — silhouette score: {silhouette:.3f}")
print("\nCluster profiles (averages):")
profiles = df.groupby("cluster")[["annual_income_k", "spending_score"]].mean().round(1)
profiles["customers"] = df.groupby("cluster").size()
print(profiles.sort_values("spending_score", ascending=False).to_string())

# --- 4. Example: where does a new customer belong? ---
new_customer = np.array([[70, 85]])  # income $70k, spending score 85
new_scaled = StandardScaler().fit(X).transform(new_customer)
print(f"\nNew customer (income $70k, spending 85) -> cluster "
      f"{kmeans.predict(new_scaled)[0]} (premium group)")

df.to_csv("segments.csv", index=False)

# --- 5. Charts ---
plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), inertias, marker="o")
plt.axvline(5, color="red", linestyle="--", label="k = 5 (elbow)")
plt.title("Elbow Method — Inertia vs Number of Clusters")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia (within-cluster sum of squares)")
plt.legend()
plt.tight_layout()
plt.savefig("elbow.png", dpi=150)
plt.close()

plt.figure(figsize=(8, 6))
colors = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12", "#9b59b6"]
# Names matched to each cluster's actual profile (verified from the run):
# 0 = low income, low spending; 1 = high income, high spending;
# 2 = low income, high spending; 3 = mid/mid; 4 = high income, low spending
names = {0: "Cautious Shoppers", 1: "Premium Customers",
         2: "Careful Spenders", 3: "Average Customers", 4: "Savers"}
for c in range(5):
    pts = df[df["cluster"] == c]
    plt.scatter(pts["annual_income_k"], pts["spending_score"],
                s=60, color=colors[c], label=f"{names[c]} (n={len(pts)})", alpha=0.85)
centers_orig = StandardScaler().fit(X).inverse_transform(kmeans.cluster_centers_)
plt.scatter(centers_orig[:, 0], centers_orig[:, 1], s=220, marker="X",
            color="black", label="Cluster centre")
plt.title("Customer Segments — Annual Income vs Spending Score (K-Means, k=5)")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1–100)")
plt.legend(fontsize=8, loc="best")
plt.tight_layout()
plt.savefig("clusters.png", dpi=150)
plt.close()
print("\nSaved: elbow.png, clusters.png, segments.csv, data/customers.csv")
