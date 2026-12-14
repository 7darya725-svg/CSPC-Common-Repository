from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

HERE = Path(__file__).parent
heart = pd.read_csv(HERE / "heart.csv")
chem = pd.read_csv(HERE / "chemicals_cancer.csv")

print("=== SESSION 2.4: THALACH BY TARGET ===")
g0 = heart.loc[heart["target"] == 0, "thalach"].dropna()
g1 = heart.loc[heart["target"] == 1, "thalach"].dropna()

for label, grp in [("target=0 (no disease)", g0), ("target=1 (disease)", g1)]:
    n = len(grp)
    mean = grp.mean()
    sd = grp.std(ddof=1)
    sem = sd / np.sqrt(n)
    ci95 = stats.t.ppf(0.975, df=n - 1) * sem
    print(f"  {label:22s}: n={n}, mean={mean:.2f}, sd={sd:.2f}, sem={sem:.2f}, 95% CI=[{mean - ci95:.2f}, {mean + ci95:.2f}]")

u_stat, u_p = stats.mannwhitneyu(g0, g1, alternative="two-sided")
t_stat, t_p = stats.ttest_ind(g0, g1, equal_var=False)
print(f"  Mann-Whitney U: U={u_stat:.1f}, p={u_p:.4e}")
print(f"  Welch t-test  : t={t_stat:.3f}, p={t_p:.4e}")

fig, ax = plt.subplots(figsize=(6, 4.5))
means = [g0.mean(), g1.mean()]
cis = [
    stats.t.ppf(0.975, df=len(g0) - 1) * (g0.std(ddof=1) / np.sqrt(len(g0))),
    stats.t.ppf(0.975, df=len(g1) - 1) * (g1.std(ddof=1) / np.sqrt(len(g1))),
]
ax.bar(["target=0\n(healthy)", "target=1\n(disease)"], means, yerr=cis, capsize=6, alpha=0.8, edgecolor="black")
ax.set_ylabel("thalach (mean ± 95% CI)")
ax.set_title("Max Heart Rate (thalach) by Target Group")
plt.tight_layout()
plt.savefig(HERE / "thalach_groups.png", dpi=150)
plt.close()
print("Saved PW3/thalach_groups.png")

print("\n=== SESSION 2.5: AGE VS THALACH ===")
r_pear, p_pear = stats.pearsonr(heart["age"], heart["thalach"])
rho_spear, p_spear = stats.spearmanr(heart["age"], heart["thalach"])
print(f"  Pearson r  = {r_pear:.4f} (p={p_pear:.4e})")
print(f"  Spearman r = {rho_spear:.4f} (p={p_spear:.4e})")

fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.scatter(heart["age"], heart["thalach"], alpha=0.65, edgecolor="none")
m_slope, b_int = np.polyfit(heart["age"], heart["thalach"], 1)
x_grid = np.linspace(heart["age"].min(), heart["age"].max(), 100)
ax.plot(x_grid, m_slope * x_grid + b_int, linewidth=2, label=f"Linear fit (r={r_pear:.2f})")
ax.set_xlabel("age")
ax.set_ylabel("thalach")
ax.set_title("Age vs. Maximum Heart Rate (thalach)")
ax.legend()
plt.tight_layout()
plt.savefig(HERE / "age_vs_thalach.png", dpi=150)
plt.close()
print("Saved PW3/age_vs_thalach.png")

print("\n=== SESSION 2.6-2.7: CHEMICALS & CONFOUNDING ===")
for name in ["benzene", "cadmium"]:
    r, p = stats.pearsonr(chem[name], chem["malignancy_score"])
    rho, pr = stats.spearmanr(chem[name], chem["malignancy_score"])
    print(f"  Naive {name:8s}: Pearson r={r:.4f} (p={p:.4e}), Spearman rho={rho:.4f} (p={pr:.4e})")

# Restrict to patients with similar pollution_index (45 to 55)
sub_poll = chem[(chem["pollution_index"] > 45) & (chem["pollution_index"] < 55)]
print(f"\n  Restricted to pollution_index in (45, 55): n={len(sub_poll)}")
for name in ["benzene", "cadmium"]:
    r, p = stats.pearsonr(sub_poll[name], sub_poll["malignancy_score"])
    rho, pr = stats.spearmanr(sub_poll[name], sub_poll["malignancy_score"])
    print(f"  Restricted {name:8s}: Pearson r={r:.4f} (p={p:.4e}), Spearman rho={rho:.4f} (p={pr:.4e})")

# Also check restricting age to (47, 57)
sub_age = chem[(chem["age"] > 47) & (chem["age"] < 57)]
print(f"\n  Restricted to age in (47, 57): n={len(sub_age)}")
for name in ["benzene", "cadmium"]:
    r, p = stats.pearsonr(sub_age[name], sub_age["malignancy_score"])
    print(f"  Age-restricted {name:8s}: Pearson r={r:.4f} (p={p:.4e})")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, col in zip(axes, ["benzene", "cadmium"]):
    ax.scatter(chem[col], chem["malignancy_score"], alpha=0.25, label="All patients")
    ax.scatter(sub_poll[col], sub_poll["malignancy_score"], alpha=0.7, label="pollution_index in (45, 55)")
    ax.set_xlabel(col)
    ax.set_ylabel("malignancy_score")
    ax.set_title(f"{col} vs. malignancy_score")
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(HERE / "chemicals_confounding.png", dpi=150)
plt.close()
print("Saved PW3/chemicals_confounding.png")

print("\n=== BONUS: CATEGORY UNPREDICTABILITY (target) ===")
props = heart["target"].value_counts(normalize=True)
entropy_bits = float(stats.entropy(props, base=2))
majority_guess_acc = float(props.max())
print(props)
print(f"  Shannon entropy = {entropy_bits:.4f} bits (max for binary = 1.0000 bit)")
print(f"  Majority-class baseline accuracy = {majority_guess_acc:.4f}")
