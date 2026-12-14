import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

HERE = Path(__file__).parent
res_dir = HERE / "results"
os.makedirs(res_dir, exist_ok=True)

# B1. Load and hide labels
wine = load_wine(as_frame=True)
X = wine.data.copy()
cultivar = wine.target.copy()

print("=== B1: WINE DATASET DESCRIPTION ===")
print(wine.DESCR[:1200])
print("\n=== B1: X.describe() ===")
print(X.describe().round(2))

ranges = X.max() - X.min()
stds = X.std()
print("\nLargest ranges:", ranges.sort_values(ascending=False).head(3).round(2).to_dict())
print("Smallest ranges:", ranges.sort_values(ascending=True).head(3).round(2).to_dict())
print("Largest stds:", stds.sort_values(ascending=False).head(3).round(2).to_dict())
print("Smallest stds:", stds.sort_values(ascending=True).head(3).round(2).to_dict())

# B2. PCA on raw data
pca_raw = PCA(n_components=None)
pca_raw.fit(X)
pc1_loadings_raw = pd.Series(pca_raw.components_[0], index=X.columns).sort_values(
    key=abs, ascending=False
)
print("\n=== B2: PCA ON RAW DATA ===")
print(f"PC1 explained variance ratio: {pca_raw.explained_variance_ratio_[0]:.4f}")
print("PC1 loadings (sorted by |loading|):")
print(pc1_loadings_raw.round(4))

# B3. Scale, then PCA again
scaler = StandardScaler(with_mean=True, with_std=True)
Z = scaler.fit_transform(X)
print("\n=== B3: SCALED DATA & PCA ===")
print("Z mean max abs:", np.max(np.abs(Z.mean(axis=0))))
print("Z std min/max:", Z.std(axis=0).min().round(4), Z.std(axis=0).max().round(4))

pca_scaled = PCA(n_components=None)
scores_scaled = pca_scaled.fit_transform(Z)
evr = pca_scaled.explained_variance_ratio_
cum_evr = np.cumsum(evr)

evr_table = pd.DataFrame({
    "PC": [f"PC{i+1}" for i in range(len(evr))],
    "explained_var_ratio": evr,
    "cumulative_var": cum_evr,
})
print("\nExplained variance ratio & cumulative sum (scaled PCA):")
print(evr_table.round(4).to_string(index=False))

n_comp_90 = int(np.argmax(cum_evr >= 0.90) + 1)
print(f"Components needed for >=90% variance: {n_comp_90}")
print(f"PC1-PC2 cumulative variance: {cum_evr[1]:.4f}")

loadings_12 = pd.DataFrame({
    "PC1": pca_scaled.components_[0],
    "PC2": pca_scaled.components_[1],
}, index=X.columns).sort_values(by="PC1", ascending=False)
print("\nPC1 & PC2 loadings (sorted by PC1):")
print(loadings_12.round(4))

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
pcs_idx = np.arange(1, len(evr) + 1)
axes[0].bar(pcs_idx, evr, alpha=0.75, label="Individual EVR")
axes[0].plot(pcs_idx, cum_evr, marker="o", label="Cumulative EVR")
axes[0].axhline(0.90, linestyle="--", label="0.90 threshold")
axes[0].set_xlabel("Principal Component")
axes[0].set_ylabel("Explained Variance Ratio")
axes[0].set_title("Scree Plot (Scaled Wine Data)")
axes[0].set_xticks(pcs_idx)
axes[0].legend(fontsize=8)

axes[1].scatter(scores_scaled[:, 0], scores_scaled[:, 1], alpha=0.75, edgecolor="none")
axes[1].set_xlabel("PC1")
axes[1].set_ylabel("PC2")
axes[1].set_title("Wines on PC1-PC2 Plane (Single Colour)")

plt.tight_layout()
plt.savefig(res_dir / "B3_pca_scree_and_plane.png", dpi=150)
plt.close()

# B4. K-Means
print("\n=== B4: K-MEANS ===")
inertias_rs = []
for rs in range(8):
    km_tmp = KMeans(n_clusters=3, init="k-means++", n_init=1, max_iter=300, random_state=rs)
    km_tmp.fit(Z)
    inertias_rs.append((rs, float(km_tmp.inertia_)))
print("k=3, n_init=1 across random_state 0..7:", [(r, round(val, 2)) for r, val in inertias_rs])

ks = list(range(1, 11))
inertias_k = []
for k in ks:
    km_k = KMeans(n_clusters=k, init="k-means++", n_init=10, max_iter=300, random_state=0)
    km_k.fit(Z)
    inertias_k.append(float(km_k.inertia_))

print("Inertia for k=1..10 (n_init=10, random_state=0):")
for k_val, inh in zip(ks, inertias_k):
    print(f"  k={k_val:2d}: inertia={inh:.2f}")

fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.plot(ks, inertias_k, marker="o")
ax.set_xticks(ks)
ax.set_xlabel("Number of clusters k")
ax.set_ylabel("Inertia")
ax.set_title("K-Means Elbow Curve (Scaled Wine Data)")
plt.tight_layout()
plt.savefig(res_dir / "B4_kmeans_elbow.png", dpi=150)
plt.close()

# B5. Clusters
chosen_k = 3
km = KMeans(n_clusters=chosen_k, init="k-means++", n_init=10, max_iter=300, random_state=0)
km.fit(Z)

print("\n=== B5: CLUSTER SIZES & CENTERS ===")
print("Cluster sizes (bincount):", np.bincount(km.labels_))
centers_real = pd.DataFrame(
    scaler.inverse_transform(km.cluster_centers_),
    columns=X.columns,
    index=[f"cluster_{i}" for i in range(chosen_k)],
)
print("\nCluster centers in real units:")
print(centers_real.round(2).to_string())

fig, ax = plt.subplots(figsize=(6.4, 4.4))
scatter = ax.scatter(scores_scaled[:, 0], scores_scaled[:, 1], c=km.labels_, alpha=0.8)
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_title("Wines on PC1-PC2 Plane Colored by K-Means Cluster (k=3)")
ax.legend(*scatter.legend_elements(), title="Cluster")
plt.tight_layout()
plt.savefig(res_dir / "B5_clusters_pc1_pc2.png", dpi=150)
plt.close()

# B6. The reveal: agreement across three representations
print("\n=== B6: CROSSTAB & AGREEMENT ===")
def agreement_score(y_true, labels) -> float:
    ct = pd.crosstab(y_true, labels)
    return float(ct.max(axis=0).sum() / len(y_true))

# (i) scaled Z
ct_scaled = pd.crosstab(cultivar, km.labels_)
agr_scaled = agreement_score(cultivar, km.labels_)

# (ii) raw X
km_raw = KMeans(n_clusters=3, init="k-means++", n_init=10, max_iter=300, random_state=0).fit(X)
ct_raw = pd.crosstab(cultivar, km_raw.labels_)
agr_raw = agreement_score(cultivar, km_raw.labels_)

# (iii) first two PCs of scaled Z
Z_pc2 = scores_scaled[:, :2]
km_pc2 = KMeans(n_clusters=3, init="k-means++", n_init=10, max_iter=300, random_state=0).fit(Z_pc2)
ct_pc2 = pd.crosstab(cultivar, km_pc2.labels_)
agr_pc2 = agreement_score(cultivar, km_pc2.labels_)

print("\nCrosstab (scaled Z):")
print(ct_scaled)
print("\nCrosstab (raw X):")
print(ct_raw)
print("\nCrosstab (scaled PC1-PC2):")
print(ct_pc2)

agr_df = pd.DataFrame([
    {"representation": "scaled_data (Z, 13 features)", "agreement": agr_scaled},
    {"representation": "raw_unscaled_data (X, 13 features)", "agreement": agr_raw},
    {"representation": "scaled_PC1_PC2 (2 components)", "agreement": agr_pc2},
])
print("\nAgreement Table:")
print(agr_df.round(4).to_string(index=False))
agr_df.to_csv(res_dir / "B_agreement.csv", index=False)
print("Saved PW4/results/B_agreement.csv")

# Bonus: supervised KNN with and without PCA on stratified split
print("\n=== BONUS: SUPERVISED KNN VS UNSUPERVISED AGREEMENT ===")
Xw_tr, Xw_te, cw_tr, cw_te = train_test_split(
    X, cultivar, test_size=0.25, random_state=42, stratify=cultivar
)
pipe_knn_full = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
pipe_knn_full.fit(Xw_tr, cw_tr)
acc_full = accuracy_score(cw_te, pipe_knn_full.predict(Xw_te))

pipe_knn_pca2 = make_pipeline(
    StandardScaler(), PCA(n_components=2), KNeighborsClassifier(n_neighbors=5)
)
pipe_knn_pca2.fit(Xw_tr, cw_tr)
acc_pca2 = accuracy_score(cw_te, pipe_knn_pca2.predict(Xw_te))

print(f"Supervised KNN(5) on scaled features test accuracy : {acc_full:.4f}")
print(f"Supervised KNN(5) on scaled + PCA(2) test accuracy: {acc_pca2:.4f}")
