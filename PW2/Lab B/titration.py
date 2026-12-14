from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).parent

# Read titration.csv (columns: volume_base, pH)
data = np.loadtxt(HERE / "titration.csv", delimiter=",", skiprows=1)
V = data[:, 0]
pH = data[:, 1]

# Compute slope dpH/dV and locate maximum slope (equivalence point)
slope = np.gradient(pH, V)
idx_eq = int(np.argmax(slope))
V_eq = V[idx_eq]
pH_eq = pH[idx_eq]
max_slope = slope[idx_eq]

print(f"Equivalence point volume: {V_eq:.2f} mL (pH = {pH_eq:.2f}, max dpH/dV = {max_slope:.4f})")

# Two plots side by side: pH curve and slope curve
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

axes[0].plot(V, pH, marker="o", markersize=3, label="pH curve")
axes[0].axvline(V_eq, color="red", linestyle="--", label=f"Equivalence (~{V_eq:.1f} mL)")
axes[0].set_xlabel("Base volume V (mL)")
axes[0].set_ylabel("pH")
axes[0].set_title("Titration Curve")
axes[0].legend()

axes[1].plot(V, slope, marker="o", markersize=3, label="dpH / dV")
axes[1].axvline(V_eq, color="red", linestyle="--", label=f"Peak at {V_eq:.1f} mL")
axes[1].set_xlabel("Base volume V (mL)")
axes[1].set_ylabel("dpH / dV")
axes[1].set_title("First Derivative (Slope)")
axes[1].legend()

plt.tight_layout()
plt.savefig(HERE / "titration.png", dpi=150)
plt.close()
