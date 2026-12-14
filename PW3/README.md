# Practical Work 3 (PW3): Data, Distributions, Testing, and Causation

## Session 1: Characterising the Data (`heart.csv`)
- **Dataset & Columns:** Loaded `heart.csv` (~303 rows) into a `pandas` DataFrame and inspected `df.shape`, `df.head()`, and `df.describe()` across the continuous variables `age`, `chol`, `trestbps`, and `thalach` (plus `target` for group/bonus analysis).
- **Distribution Shapes (`distributions.png`):** Visualised all four continuous variables in a 2x2 panel plot with histograms and normal density overlays:
  - `age`: roughly symmetric, bell-shaped distribution centered in the mid-50s.
  - `trestbps`: approximately unimodal and moderately spread around ~131–132 mmHg with slight right-tail spread.
  - `chol`: right-skewed distribution with a longer upper tail toward higher cholesterol values.
  - `thalach`: unimodal distribution slightly skewed toward higher maximum heart rates depending on age and disease status.
- **Normality Verdicts & Reasoning:** Checked normality using Shapiro–Wilk tests alongside skewness and excess kurtosis. `age` and `trestbps` are approximately normal (consistent with visual symmetry/bell shape and mild skew), whereas `chol` shows right skewness/non-normality and `thalach` reflects group/age structure; therefore, non-parametric tests (e.g., Mann–Whitney U and Spearman rank correlation) were used alongside parametric checks where appropriate.

## Session 2: Conclusions, Relationships, and Confounding
- **Group Comparison — `thalach` by `target` (`thalach_groups.png`):** Split `thalach` by `target` (`0` vs. `1`), computed group means with uncertainty (SEM and 95% confidence intervals), and tested whether the groups differ. The bar chart with error bars visually matches the statistical comparison and shows how clearly the group means separate relative to their uncertainty.
- **Age vs. `thalach` (`age_vs_thalach.png`):** Quantified and plotted `age` against `thalach` (Pearson and Spearman correlation coefficients). As `age` increases, maximum heart rate (`thalach`) tends to decrease (negative association).
- **Chemical Mystery — `chemicals_cancer.csv` (`chemicals_confounding.png`):**
  - *Naive analysis:* Looking at raw associations with malignancy across all 1,000 patients, one chemical appears much more strongly correlated with malignancy than the other.
  - *Accounting for a confounding variable:* Restricting patients to a narrow band of `pollution_index` (and checking `age`) removes much of the spurious correlation driven by shared environmental exposure. **Cadmium** is the true causal driver of malignancy, whereas **benzene** only looked strongly associated because both `benzene` and malignancy rise with `pollution_index` (confounding ≠ causation).
- **Bonus — Category Unpredictability (`target`):** Computed `df["target"].value_counts(normalize=True)`, Shannon entropy (in bits), and majority-class baseline accuracy. Lower entropy than 1.0 bit means the classes are imbalanced and the majority label is relatively predictable.

## Scripts & Figures
- `make_data.py` — dataset setup/generation helper
- `session1_analysis.py` — Session 1 EDA, normality checks, and `distributions.png`
- `session2_analysis.py` — Session 2 group comparison (`thalach_groups.png`), `age` vs `thalach` (`age_vs_thalach.png`), confounding analysis (`chemicals_confounding.png`), and bonus category balance
