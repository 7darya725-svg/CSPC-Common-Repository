import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

HERE = Path(__file__).parent
res_dir = HERE / "results"
os.makedirs(res_dir, exist_ok=True)


def adj_r2(r2: float, n: int, p: int) -> float:
    return 1.0 - (1.0 - r2) * (n - 1) / (n - p - 1)


# A1. Load
df = pd.read_csv(HERE / "data" / "concrete.csv")
print("=== A1: LOADED DATA ===")
print("Shape:", df.shape)
print(df.head())

# A2. Clean and look
dup_count = int(df.duplicated().sum())
na_counts = df.isna().sum()
print("\n=== A2: CLEANING & EXPLORATION ===")
print("Duplicate rows:", dup_count)
print("Missing values per column:\n", na_counts.to_dict())

df_clean = df.drop_duplicates().reset_index(drop=True)
print("Cleaned shape:", df_clean.shape)
print("\nDescribe cleaned dataset:")
print(df_clean.describe().round(2))

feature_cols = [
    "cement",
    "slag",
    "ash",
    "water",
    "superplastic",
    "coarse_agg",
    "fine_agg",
    "age",
]
X = df_clean[feature_cols]
y = df_clean["strength"]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
axes[0].scatter(df_clean["cement"], df_clean["strength"], alpha=0.5, edgecolor="none")
axes[0].set_xlabel("cement (kg/m^3)")
axes[0].set_ylabel("strength (MPa)")
axes[0].set_title("Strength vs. Cement")

axes[1].scatter(df_clean["age"], df_clean["strength"], alpha=0.5, edgecolor="none")
axes[1].set_xlabel("age (days)")
axes[1].set_ylabel("strength (MPa)")
axes[1].set_title("Strength vs. Age")

plt.tight_layout()
plt.savefig(res_dir / "A2_strength_relationships.png", dpi=150)
plt.close()

# A3. Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print("\n=== A3: SPLIT ===")
print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")

# A4. Linear regression
lin = LinearRegression(fit_intercept=True)
lin.fit(X_train, y_train)
pred_tr = lin.predict(X_train)
pred_te = lin.predict(X_test)

n_tr, p_lin = X_train.shape
r2_tr = r2_score(y_train, pred_tr)
r2_te = r2_score(y_test, pred_te)
rmse_tr = float(np.sqrt(mean_squared_error(y_train, pred_tr)))
rmse_te = float(np.sqrt(mean_squared_error(y_test, pred_te)))
mae_te = float(mean_absolute_error(y_test, pred_te))
ar2_tr = adj_r2(r2_tr, n_tr, p_lin)

print("\n=== A4: LINEAR REGRESSION ===")
print(f"Intercept: {lin.intercept_:.4f}")
for col, coef in zip(feature_cols, lin.coef_):
    print(f"  {col:14s}: {coef:+.6f}")

lin_table = pd.DataFrame([{
    "train_RMSE": rmse_tr,
    "test_RMSE": rmse_te,
    "test_MAE": mae_te,
    "train_R2": r2_tr,
    "train_adj_R2": ar2_tr,
    "test_R2": r2_te,
}])
print("\nA4 Metrics Table:")
print(lin_table.round(4).to_string(index=False))

residuals_test = y_test - pred_te
fig, ax = plt.subplots(figsize=(6.5, 4.3))
ax.scatter(X_test["age"], residuals_test, alpha=0.6, edgecolor="none")
ax.axhline(0.0, linestyle="--", linewidth=1.2)
ax.set_xscale("log")
ax.set_xlabel("age (days, log scale)")
ax.set_ylabel("Residual: y_true - y_pred (MPa)")
ax.set_title("Test Residuals vs. Age (log scale)")
plt.tight_layout()
plt.savefig(res_dir / "A4_residuals_vs_age.png", dpi=150)
plt.close()

# A5. Polynomial regression (degrees 1..4)
print("\n=== A5: POLYNOMIAL REGRESSION (DEGREES 1..4) ===")
poly_rows = []
for deg in [1, 2, 3, 4]:
    pipe = make_pipeline(
        PolynomialFeatures(degree=deg, include_bias=False),
        StandardScaler(),
        LinearRegression(),
    )
    pipe.fit(X_train, y_train)
    p_feat = int(pipe[0].n_output_features_)
    p_tr_pred = pipe.predict(X_train)
    p_te_pred = pipe.predict(X_test)
    r2_p_tr = r2_score(y_train, p_tr_pred)
    r2_p_te = r2_score(y_test, p_te_pred)
    poly_rows.append({
        "degree": deg,
        "p_features": p_feat,
        "train_RMSE": float(np.sqrt(mean_squared_error(y_train, p_tr_pred))),
        "test_RMSE": float(np.sqrt(mean_squared_error(y_test, p_te_pred))),
        "train_R2": r2_p_tr,
        "train_adj_R2": adj_r2(r2_p_tr, n_tr, p_feat),
        "test_R2": r2_p_te,
    })

poly_df = pd.DataFrame(poly_rows)
print(poly_df.round(4).to_string(index=False))

# Bonus: physics-informed features
X_phys = X.copy()
X_phys["log_age"] = np.log(np.maximum(X_phys["age"], 1.0))
X_phys = X_phys.drop(columns=["age"])
X_phys["w_to_binder"] = X_phys["water"] / (
    X_phys["cement"] + X_phys["slag"] + X_phys["ash"] + 1e-9
)
X_phys = X_phys.drop(columns=["water"])
Xp_tr, Xp_te, yp_tr, yp_te = train_test_split(
    X_phys, y, test_size=0.2, random_state=42
)
phys_model = LinearRegression().fit(Xp_tr, yp_tr)
yp_te_pred = phys_model.predict(Xp_te)
print(
    f"\nBonus physics LinearRegression (p={X_phys.shape[1]}): "
    f"test_RMSE={np.sqrt(mean_squared_error(yp_te, yp_te_pred)):.4f}, "
    f"test_R2={r2_score(yp_te, yp_te_pred):.4f}"
)

# A6. Classification: KNN & Decision Tree
y_class = (df_clean["strength"] >= 40.0).astype(int)
print("\n=== A6: CLASSIFICATION (strength >= 40 MPa) ===")
print("Class proportions:\n", y_class.value_counts(normalize=True).round(4).to_dict())

Xc_train, Xc_test, c_train, c_test = train_test_split(
    X, y_class, test_size=0.2, random_state=42, stratify=y_class
)

k_values = [1, 3, 5, 7, 15, 25, 51, 101]
knn_rows = []
for k in k_values:
    knn_pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    knn_pipe.fit(Xc_train, c_train)
    knn_rows.append({
        "K": k,
        "train_acc": knn_pipe.score(Xc_train, c_train),
        "test_acc": knn_pipe.score(Xc_test, c_test),
    })

knn_df = pd.DataFrame(knn_rows)
print("\nKNN K-sweep:")
print(knn_df.round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(6.5, 4.3))
ax.plot(knn_df["K"], knn_df["train_acc"], marker="o", label="Train accuracy")
ax.plot(knn_df["K"], knn_df["test_acc"], marker="s", label="Test accuracy")
ax.set_xscale("log")
ax.set_xticks(k_values)
ax.set_xticklabels([str(k) for k in k_values])
ax.set_xlabel("K (n_neighbors, log scale)")
ax.set_ylabel("Accuracy")
ax.set_title("KNN Accuracy vs. K (Scaled)")
ax.legend()
plt.tight_layout()
plt.savefig(res_dir / "A6_knn_k_sweep.png", dpi=150)
plt.close()

chosen_k = 7
knn_scaled = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=chosen_k)).fit(
    Xc_train, c_train
)
knn_unscaled = KNeighborsClassifier(n_neighbors=chosen_k).fit(Xc_train, c_train)
print(
    f"\nAt K={chosen_k}: scaled test_acc={knn_scaled.score(Xc_test, c_test):.4f} "
    f"vs. unscaled test_acc={knn_unscaled.score(Xc_test, c_test):.4f}"
)

split_accs = []
for rs in [0, 1, 2, 3, 4]:
    Xtr_s, Xte_s, ctr_s, cte_s = train_test_split(
        X, y_class, test_size=0.2, random_state=rs, stratify=y_class
    )
    m_s = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=chosen_k)).fit(
        Xtr_s, ctr_s
    )
    acc_s = m_s.score(Xte_s, cte_s)
    split_accs.append(acc_s)

print(
    f"5 splits (random_state 0..4) test accuracies: {[round(a, 4) for a in split_accs]} | "
    f"mean={np.mean(split_accs):.4f}, range={np.max(split_accs) - np.min(split_accs):.4f}"
)

depths = [1, 2, 3, 4, 5, 6, 8, None]
tree_rows = []
for d in depths:
    clf = DecisionTreeClassifier(
        criterion="entropy", max_depth=d, min_samples_leaf=1, random_state=0
    )
    clf.fit(Xc_train, c_train)
    tree_rows.append({
        "max_depth": str(d),
        "n_leaves": clf.get_n_leaves(),
        "train_acc": clf.score(Xc_train, c_train),
        "test_acc": clf.score(Xc_test, c_test),
    })

tree_df = pd.DataFrame(tree_rows)
print("\nDecision Tree depth sweep:")
print(tree_df.round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(6.8, 4.3))
x_pos = np.arange(len(depths))
ax.plot(x_pos, tree_df["train_acc"], marker="o", label="Train accuracy")
ax.plot(x_pos, tree_df["test_acc"], marker="s", label="Test accuracy")
ax.set_xticks(x_pos)
ax.set_xticklabels([str(d) for d in depths])
ax.set_xlabel("max_depth")
ax.set_ylabel("Accuracy")
ax.set_title("Decision Tree Accuracy vs. max_depth")
ax.legend()
plt.tight_layout()
plt.savefig(res_dir / "A6_tree_depth_sweep.png", dpi=150)
plt.close()

chosen_depth = 4
tree_chosen = DecisionTreeClassifier(
    criterion="entropy", max_depth=chosen_depth, min_samples_leaf=1, random_state=0
).fit(Xc_train, c_train)
print(f"\nTop of Decision Tree (max_depth={chosen_depth}, showing top 2 levels):")
print(export_text(tree_chosen, feature_names=feature_cols, max_depth=2))

# A7. Metrics & thresholds
print("\n=== A7: METRICS & THRESHOLDS ===")
metrics_rows = []
for name, mdl in [("KNN_K7", knn_scaled), ("Tree_d4", tree_chosen)]:
    y_hat = mdl.predict(Xc_test)
    tn, fp, fn, tp = confusion_matrix(c_test, y_hat).ravel()
    metrics_rows.append({
        "model": name,
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "accuracy": float(accuracy_score(c_test, y_hat)),
        "precision": float(precision_score(c_test, y_hat, zero_division=0)),
        "recall": float(recall_score(c_test, y_hat, zero_division=0)),
        "f1": float(f1_score(c_test, y_hat, zero_division=0)),
    })

metrics_df = pd.DataFrame(metrics_rows)
print(metrics_df.round(4).to_string(index=False))
metrics_df.to_csv(res_dir / "A_metrics.csv", index=False)
print("Saved PW4/results/A_metrics.csv")

proba_tree = tree_chosen.predict_proba(Xc_test)[:, 1]
print("\nThreshold sweep on Tree_d4:")
for thr in [0.3, 0.5, 0.7, 0.9]:
    y_thr = (proba_tree >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(c_test, y_thr).ravel()
    print(
        f"  t={thr:.1f} -> CM=[[TN={tn}, FP={fp}], [FN={fn}, TP={tp}]], "
        f"prec={precision_score(c_test, y_thr, zero_division=0):.3f}, "
        f"rec={recall_score(c_test, y_thr, zero_division=0):.3f}"
    )

# A8. Feature importance
print("\n=== A8: FEATURE IMPORTANCE ===")
std_pipe = make_pipeline(StandardScaler(), LinearRegression()).fit(X_train, y_train)
std_coefs = std_pipe[-1].coef_

perm_knn = permutation_importance(
    knn_scaled, Xc_test, c_test, scoring="f1", n_repeats=20, random_state=0
)
perm_tree = permutation_importance(
    tree_chosen, Xc_test, c_test, scoring="f1", n_repeats=20, random_state=0
)

imp_df = pd.DataFrame({
    "feature": feature_cols,
    "raw_coef": lin.coef_,
    "std_coef": std_coefs,
    "tree_imp": tree_chosen.feature_importances_,
    "perm_knn_f1": perm_knn.importances_mean,
    "perm_tree_f1": perm_tree.importances_mean,
})
print(imp_df.round(4).to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
axes[0].barh(feature_cols, std_coefs)
axes[0].set_title("Standardised Coef (Linear)")
axes[0].set_xlabel("MPa per 1 SD")

axes[1].barh(feature_cols, tree_chosen.feature_importances_)
axes[1].set_title("Tree Feature Importance")
axes[1].set_xlabel("Normalized entropy gain")

axes[2].barh(feature_cols, perm_tree.importances_mean)
axes[2].set_title("Permutation Importance (Tree, F1)")
axes[2].set_xlabel("Mean F1 drop")

plt.tight_layout()
plt.savefig(res_dir / "A8_feature_importances.png", dpi=150)
plt.close()
print("Saved Session A figures and results.")
