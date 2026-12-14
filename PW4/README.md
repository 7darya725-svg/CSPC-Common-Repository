# Practical Work 4 (PW4): Machine Learning — Supervised and Unsupervised

## Session A: Concrete Compressive Strength (Supervised Learning)

### A1. Dataset & Variables (UCI Concrete Compressive Strength, Yeh, 1998)
Downloaded via `fetch_concrete.py` (`id=165`, 1,030 samples) and saved to `PW4/data/concrete.csv`:
- `cement` — `kg/m^3` (input)
- `slag` (blast furnace slag) — `kg/m^3` (input)
- `ash` (fly ash) — `kg/m^3` (input)
- `water` — `kg/m^3` (input)
- `superplastic` (superplasticizer) — `kg/m^3` (input)
- `coarse_agg` (coarse aggregate) — `kg/m^3` (input)
- `fine_agg` (fine aggregate) — `kg/m^3` (input)
- `age` — `days` (input)
- `strength` (compressive strength) — `MPa` (target)

### A2 & A3. Cleaning, Exploration, and Train/Test Split
- Duplicate rows are removed before splitting so identical mixes cannot appear in both `train` and `test` and leak performance optimistically into test scores.
- Numerical scales vary substantially across inputs (`coarse_agg` and `fine_agg` reach hundreds of `kg/m^3`, whereas `age` and `superplastic` have much smaller values/spread), which motivates scaling for distance-based models (`KNN`) and polynomial expansions.
- `strength` rises broadly with higher `cement` and longer curing `age` (with diminishing returns at later ages).
- Split with `train_test_split(..., test_size=0.2, random_state=42)` into `804` training rows and `201` test rows (`8` features).

### A4. Linear Regression & Residuals
- Fitted `LinearRegression(fit_intercept=True)` on the training split:
  $$\widehat{\text{strength}} = \beta_0 + \beta_1\,\text{cement} + \beta_2\,\text{slag} + \beta_3\,\text{ash} + \beta_4\,\text{water} + \beta_5\,\text{superplastic} + \beta_6\,\text{coarse\_agg} + \beta_7\,\text{fine\_agg} + \beta_8\,\text{age}$$
  with coefficients in $\text{MPa}$ per unit of each feature ($\text{MPa}/(\text{kg/m}^3)$ for ingredients and $\text{MPa}/\text{day}$ for `age`).
- Test residuals (`y_true - y_pred`) plotted against `age` on a logarithmic x-axis (`results/A4_residuals_vs_age.png`) show a curved/non-random pattern across curing ages because strength grows nonlinearly (roughly logarithmically) with age rather than linearly. A systematic residual pattern indicates functional misspecification (underfitting nonlinear relationships).

### A5. Polynomial Regression (Degrees 1–4) & Physics Bonus
- Expanding features up to degree $d \in \{1, 2, 3, 4\}$ with `PolynomialFeatures(include_bias=False)`, `StandardScaler()`, and `LinearRegression()` rapidly increases the number of features $p$ while training sample size stays fixed at $n = 804$.
- At higher degrees (especially degree 4), feature count grows large relative to training rows, increasing overfitting risk and variance. Adjusted $R^2$ penalizes adding features on the training set, but it does **not** replace out-of-sample validation because it still measures fit on training data rather than true generalization on unseen test data.
- In the physics bonus (`log(age)` and water-to-binder ratio $w/b = \text{water}/(\text{cement}+\text{slag}+\text{ash})$), domain features capture nonlinear hydration and Abrams' law compactly without exploding feature dimensionality.

### A6 & A7. Classification (`strength >= 40 MPa`), KNN, Decision Tree, and Thresholds
- Swept `K` in `{1, 3, 5, 7, 15, 25, 51, 101}` with `StandardScaler() + KNeighborsClassifier` (`A6_knn_k_sweep.png`) and checked stability across 5 splits (`random_state` `0..4`). Scaling is essential for Euclidean KNN so large-scale aggregates do not dominate distances.
- Swept `max_depth` in `{1, 2, 3, 4, 5, 6, 8, None}` for `DecisionTreeClassifier(criterion="entropy", random_state=0)` (`A6_tree_depth_sweep.png`). Deeper/unlimited trees increase train accuracy and can widen the train–test gap (overfitting), whereas a moderate depth balances accuracy with interpretability (`export_text(..., max_depth=2)`).
- Saved final model comparison (`TP`, `FP`, `FN`, `TN`, `accuracy`, `precision`, `recall`, `F1`) to `results/A_metrics.csv`.
- On a construction site, **False Negatives (FN)** (predicting `< 40 MPa` when true strength is `>= 40 MPa`, or conversely misclassifying weak concrete as safe when grading for structural load) are critical depending on safety framing: if class `1` is safe/grade-passing concrete, predicting `1` when it is actually below target (`FP`) risks structural under-strength, whereas lowering the probability threshold `t` raises `recall` (fewer missed positives) at the cost of more false alarms (`FP`) and lower `precision`.

### A8. Feature Importance
- Compared raw linear coefficients, standardised coefficients ($\text{MPa}$ per 1 SD), decision tree feature importances, and `permutation_importance(..., scoring="f1", n_repeats=20, random_state=0)` (`A8_feature_importances.png`).
- Raw coefficients depend on feature units and scales, whereas standardised coefficients put inputs on a common SD scale. High importance shows predictive association in the dataset/model, **not** automatic causal effect (as emphasized in PW3: correlation/importance alone does not prove intervention effect).

---

## Session B: Wine Chemistry (Unsupervised Learning, 178 samples, 13 features)

### B1–B3. Raw vs. Scaled PCA
- Unscaled measurements have vastly different numerical ranges and standard deviations (for example, `proline` is on the order of hundreds, whereas phenols/flavanoids/nonflavanoid phenols are small numbers).
- On raw data (`pca_raw`), `PC1` is dominated by the largest-scale variable (`proline`) simply because of variance magnitude rather than overall chemical structure—so it should **not** be accepted as the main chemical difference without scaling.
- After `StandardScaler()` (`Z`), PCA (`B3_pca_scree_and_plane.png`) distributes variance across components much more evenly; the scree plot and cumulative variance show how many PCs reach `0.90` variance and how much variance `PC1–PC2` captures.

### B4–B6. K-Means Clustering & Cultivar Agreement
- With `n_init=1`, different `random_state` seeds (`0..7`) can produce different initial centroids and different local minima (inertia values), whereas `n_init=10` runs multiple starts and keeps the lowest-inertia solution.
- Choosing `k` via the elbow curve (`k=1..10`, `B4_kmeans_elbow.png`) avoids simply minimizing inertia (which always drops to `0` when `k = n`, losing grouping structure).
- At `k=3`, cluster centers transformed back to real units (`scaler.inverse_transform`) show distinct chemical profiles across clusters (`B5_clusters_pc1_pc2.png`), and comparing agreement (`table.max(axis=0).sum() / len(cultivar)`) across scaled data, raw data, and `PC1–PC2` (`results/B_agreement.csv`) shows that scaling preserves multi-feature separation and aligns strongly with the three grape cultivars.
- In the bonus comparison (`test_size=0.25, random_state=42, stratify=cultivar`), supervised `KNeighborsClassifier(5)` uses true cultivar labels during training, whereas K-Means in B6 is unsupervised (never sees labels during clustering) and agreement in B6 is evaluated on the full dataset rather than a held-out test split—so comparing raw accuracy to B6 agreement is not a like-for-like comparison.

---

## B7. Snakemake Automation
- Reproducible command from `PW4/`:
  ```bash
  snakemake --cores 1
cd /home/ufaz/Downloads/CSPC/CSPC-Common-Repository
cat PW4/Snakefile
git status
git add PW4/ README.md
git commit -m "Complete PW4 Session A, Session B, Snakemake workflow, and README"
git push origin main
