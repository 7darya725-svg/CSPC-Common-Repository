import os
from pathlib import Path
from ucimlrepo import fetch_ucirepo

HERE = Path(__file__).parent
data_dir = HERE / "data"
os.makedirs(data_dir, exist_ok=True)

concrete = fetch_ucirepo(id=165)
print("=== METADATA ===")
print(concrete.metadata)
print("\n=== VARIABLES ===")
print(concrete.variables)

X = concrete.data.features.copy()
y = concrete.data.targets.iloc[:, 0].rename("strength")

expected_cols = [
    "cement",
    "slag",
    "ash",
    "water",
    "superplastic",
    "coarse_agg",
    "fine_agg",
    "age",
]
print("\nOriginal feature columns:", list(X.columns))
print("Renaming to:", expected_cols)
X.columns = expected_cols

df = X.assign(strength=y)
df.to_csv(data_dir / "concrete.csv", index=False)
print(f"\nSaved {len(df)} rows to {data_dir / 'concrete.csv'}")
