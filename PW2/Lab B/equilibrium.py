from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import newton, minimize

HERE = Path(__file__).parent
K = 16.0  # equilibrium constant K = [HI]^2 / ([H2]*[I2])

# TODO 1: write k_imbalance(x) = (2*x)**2 / ((1 - x)*(1 - x)) - K
def k_imbalance(x):
    x_val = float(np.asarray(x).item())
    return (2.0 * x_val) ** 2 / ((1.0 - x_val) ** 2) - K

# TODO 2 (method 1): solve k_imbalance(x) = 0 using scipy.optimize.newton
x_newton = float(newton(k_imbalance, x0=0.5))

# TODO 3 (method 2): minimise k_imbalance(x)**2 using SLSQP
res_slsqp = minimize(
    lambda x_arr: k_imbalance(x_arr[0]) ** 2,
    x0=[0.5],
    method="SLSQP",
    bounds=[(0.0, 0.999)],
)
x_slsqp = float(res_slsqp.x[0])

print(f"Newton extent x: {x_newton:.6f}")
print(f"SLSQP extent x:  {x_slsqp:.6f}")
print(f"Agree (|diff| < 1e-4): {abs(x_newton - x_slsqp) < 1e-4}")

# TODO 4: equilibrium amounts (H2, I2, HI) and plot vs extent x
x_eq = x_newton
n_h2_eq = 1.0 - x_eq
n_i2_eq = 1.0 - x_eq
n_hi_eq = 2.0 * x_eq

print(f"Equilibrium amounts -> H2: {n_h2_eq:.4f} mol, I2: {n_i2_eq:.4f} mol, HI: {n_hi_eq:.4f} mol")

x_grid = np.linspace(0.0, 0.95, 200)
n_h2 = 1.0 - x_grid
n_i2 = 1.0 - x_grid
n_hi = 2.0 * x_grid

plt.figure(figsize=(7, 4.5))
plt.plot(x_grid, n_h2, label="H2 (1 - x)")
plt.plot(x_grid, n_i2, linestyle="--", label="I2 (1 - x)")
plt.plot(x_grid, n_hi, label="HI (2x)")
plt.axvline(x_eq, color="gray", linestyle=":", label=f"Equilibrium x = {x_eq:.4f}")
plt.scatter([x_eq, x_eq, x_eq], [n_h2_eq, n_i2_eq, n_hi_eq], zorder=5)
plt.xlabel("Extent of reaction x")
plt.ylabel("Amount (mol)")
plt.title("Chemical Equilibrium: H2 + I2 <=> 2 HI")
plt.legend()
plt.tight_layout()
plt.savefig(HERE / "equilibrium.png", dpi=150)
plt.close()
