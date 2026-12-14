from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
rng = np.random.default_rng(42)

# 1. heart.csv (~303 patients)
n_h = 303
age = np.clip(rng.normal(54.4, 9.1, n_h).round(), 29, 77).astype(int)
sex = rng.integers(0, 2, size=n_h)
trestbps = np.clip(rng.normal(131.6, 17.5, n_h).round(), 94, 200).astype(int)
# chol is slightly right-skewed
chol = np.clip((rng.lognormal(np.log(242), 0.19, n_h)).round(), 126, 564).astype(int)
# target probability increases with age and lower thalach
logits = -1.2 + 0.03 * (age - 54) + rng.normal(0, 0.8, n_h)
target = (logits > 0).astype(int)
thalach = np.clip(
    (185 - 0.65 * (age - 40) - 14.0 * target + rng.normal(0, 18.0, n_h)).round(),
    71,
    202,
).astype(int)

heart_df = pd.DataFrame({
    "age": age,
    "sex": sex,
    "trestbps": trestbps,
    "chol": chol,
    "thalach": thalach,
    "target": target,
})
heart_df.to_csv(HERE / "heart.csv", index=False)

# 2. chemicals_cancer.csv (1000 patients)
# pollution_index drives both benzene (spurious association) and malignancy;
# cadmium is the true causal driver of malignancy.
n_c = 1000
age_c = np.clip(rng.normal(52.0, 12.0, n_c), 20, 85)
pollution_index = np.clip(rng.normal(50.0, 18.0, n_c), 5, 95)
benzene = np.clip(0.85 * pollution_index + rng.normal(5.0, 6.0, n_c), 0.1, None)
cadmium = np.clip(rng.gamma(shape=3.0, scale=1.4, size=n_c), 0.1, None)
malignancy_score = np.clip(
    10.0 + 0.45 * pollution_index + 5.2 * cadmium + 0.08 * (age_c - 50) + rng.normal(0, 4.5, n_c),
    0.0,
    None,
)

chem_df = pd.DataFrame({
    "benzene": np.round(benzene, 3),
    "cadmium": np.round(cadmium, 3),
    "pollution_index": np.round(pollution_index, 2),
    "age": np.round(age_c, 1),
    "malignancy_score": np.round(malignancy_score, 2),
})
chem_df.to_csv(HERE / "chemicals_cancer.csv", index=False)
print("Generated heart.csv and chemicals_cancer.csv in PW3/")
