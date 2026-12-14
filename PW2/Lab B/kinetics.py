from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

HERE = Path(__file__).parent

# TODO 1: read kinetics.csv (columns time, concentration) into arrays t, C.
# Set C0 = the first concentration.
data = np.loadtxt(HERE / "kinetics.csv", delimiter=",", skiprows=1)
t = data[:, 0]
C = data[:, 1]
C0 = C[0]

# TODO 2: write total_error(k) = sum of (measured - C0*exp(-k*t))^2.
# This is the "how bad" number: small when the model matches the data.
def total_error(k):
    k_val = float(np.asarray(k).item())
    predicted = C0 * np.exp(-k_val * t)
    return float(np.sum((C - predicted) ** 2))

# TODO 3: minimise total_error with scipy.optimize.minimize (method "SLSQP",
# bounds [(0, 5)], start x0=0.5). Print the fitted k.
res = minimize(total_error, x0=[0.5], method="SLSQP", bounds=[(0, 5)])
k_fit = float(res.x[0])
print(f"Fitted rate constant k: {k_fit:.6f}")

# TODO 4: plot the measured data (points) and your fitted curve (line) together.
# Save as kinetics.png.
t_smooth = np.linspace(t.min(), t.max(), 200)
C_fit = C0 * np.exp(-k_fit * t_smooth)

plt.figure(figsize=(7, 4.5))
plt.scatter(t, C, label="Measured data")
plt.plot(t_smooth, C_fit, label=f"Fitted curve (k = {k_fit:.4f})")
plt.xlabel("Time")
plt.ylabel("Concentration")
plt.title("First-Order Reaction Kinetics Fit")
plt.legend()
plt.tight_layout()
plt.savefig(HERE / "kinetics.png", dpi=150)
plt.close()
