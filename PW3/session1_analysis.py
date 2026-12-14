from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

HERE = Path(__file__).parent
df = pd.read_csv(HERE / "heart.csv")

print("=== SESSION 1: HEART DISEASE EDA & NORMALITY ===")
print("Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

cont_cols = ["age", "chol", "trestbps", "thalach"]
sub = df[cont_cols]

print("\nSummary statistics (continuous columns):")
print(sub.describe())

print("\nNormality check (Shapiro-Wilk, skew, kurtosis):")
for col in cont_cols:
    s = sub[col].dropna()
    w_stat, p_val = stats.shapiro(s)
    skew_v = stats.skew(s)
    kurt_v = stats.kurtosis(s)
    verdict = "approx. normal" if p_val > 0.05 else "not normal (p <= 0.05)"
    print(f"  {col:10s}: W={w_stat:.4f}, p={p_val:.4e}, skew={skew_v:.3f}, kurt={kurt_v:.3f} -> {verdict}")

fig, axes = plt.subplots(2, 2, figsize=(10, 7))
for ax, col in zip(axes.flat, cont_cols):
    s = sub[col].dropna()
    ax.hist(s, bins=20, density=True, alpha=0.7, edgecolor="black")
    xs = np.linspace(s.min(), s.max(), 200)
    mu, sd = s.mean(), s.std(ddof=1)
    ax.plot(xs, stats.norm.pdf(xs, mu, sd), linewidth=2, label="Normal fit")
    ax.set_title(f"{col} (mean={mu:.1f}, sd={sd:.1f})")
    ax.set_xlabel(col)
    ax.set_ylabel("Density")
    ax.legend()

plt.tight_layout()
plt.savefig(HERE / "distributions.png", dpi=150)
plt.close()
print("Saved PW3/distributions.png")
