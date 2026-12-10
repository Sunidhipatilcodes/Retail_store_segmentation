"""
train.py
Runs the full pipeline once and saves charts + tables into the results/ folder
(use these images in your slides and report).

Run:  python train.py
"""
import os

import matplotlib
matplotlib.use("Agg")  # lets matplotlib save images without opening windows
import matplotlib.pyplot as plt
import pandas as pd

from model import (cluster_profiles, elbow_scores, find_elbow, fit_kmeans,
                   fit_pca, name_and_strategy, preprocess)

os.makedirs("results", exist_ok=True)

# 1. Load data
df = pd.read_csv("data/stores.csv")
print(f"Loaded {len(df)} stores")

# 2. Preprocess
pre, X = preprocess(df)

# 3. Elbow method + silhouette
scores = elbow_scores(X)
print("\nElbow / silhouette scores:\n", scores.round(3))
best_k = find_elbow(scores)
sil = scores.set_index("k").silhouette[best_k]
print(f"\nElbow found at k = {best_k} (silhouette score there: {sil:.2f})")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(scores.k, scores.inertia, marker="o")
ax[0].axvline(best_k, ls="--", c="grey")
ax[0].set(title="Elbow Method", xlabel="Number of clusters (k)", ylabel="Inertia")
ax[1].plot(scores.k[1:], scores.silhouette[1:], marker="o", c="green")
ax[1].set(title="Silhouette Score", xlabel="Number of clusters (k)", ylabel="Score")
plt.tight_layout()
plt.savefig("results/elbow_silhouette.png", dpi=150)

# 4. K-Means with chosen k
km = fit_kmeans(X, best_k)
df["cluster"] = km.labels_

# 5. PCA for 2D visualisation
pca, coords = fit_pca(X)
var = pca.explained_variance_ratio_
print(f"PCA: PC1 explains {var[0]:.0%}, PC2 explains {var[1]:.0%} (total {var.sum():.0%})")

plt.figure(figsize=(7, 5))
sc = plt.scatter(coords[:, 0], coords[:, 1], c=df.cluster, cmap="tab10", s=35)
plt.legend(*sc.legend_elements(), title="Cluster")
plt.title(f"Store clusters (PCA view, {var.sum():.0%} variance shown)")
plt.xlabel("PC1"); plt.ylabel("PC2")
plt.tight_layout()
plt.savefig("results/pca_clusters.png", dpi=150)

# 6. Profiles and business strategy
prof = cluster_profiles(df.drop(columns="cluster"), km.labels_)
strategy = name_and_strategy(prof, df)
summary = prof.join(strategy)
summary.to_csv("results/cluster_summary.csv")
df.to_csv("results/stores_with_clusters.csv", index=False)
print("\nCluster summary:\n", summary[["name", "stores", "avg_sales",
                                       "avg_footfall", "avg_basket"]])
print("\nSaved charts and tables in results/")
