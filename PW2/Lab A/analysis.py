import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid
from pathlib import Path

HERE = Path(__file__).parent

# TODO 1 & 2: read freefall.csv, compute velocity and acceleration with np.gradient, print mean and std
data = np.loadtxt(HERE / "freefall.csv", delimiter=",", skiprows=1)
t = data[:, 0]
y = data[:, 1]

v = np.gradient(y, t)
a = np.gradient(v, t)

print(f"Mean acceleration: {a.mean():.4f} m/s^2")
print(f"Std acceleration:  {a.std():.4f} m/s^2")

# TODO 3: integrate a back up to recover velocity and position
v_rec = cumulative_trapezoid(a, t, initial=0) + v[0]
y_rec = cumulative_trapezoid(v_rec, t, initial=0) + y[0]

max_diff = np.max(np.abs(y - y_rec))
print(f"Max position difference: {max_diff:.4f} m")

# TODO 4: make a figure with 3 stacked panels: position, velocity, acceleration vs time
fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8, 8))

axes[0].plot(t, y)
axes[0].set_ylabel("y (m)")
axes[0].set_title("Freefall: Position, Velocity, and Acceleration")

axes[1].plot(t, v)
axes[1].set_ylabel("v (m/s)")

axes[2].plot(t, a, label="a")
axes[2].axhline(-9.81, linestyle="--", label="-9.81 m/s^2")
axes[2].set_ylabel("a (m/s^2)")
axes[2].set_xlabel("t (s)")
axes[2].legend()

plt.tight_layout()
plt.savefig(HERE / "motion.png", dpi=200)
plt.close()

# Bonus (if trajectory.csv exists): 2D path and speed over time
traj_path = HERE / "trajectory.csv"
if traj_path.exists():
    traj = np.loadtxt(traj_path, delimiter=",", skiprows=1)
    t_tr, x_tr, y_tr = traj[:, 0], traj[:, 1], traj[:, 2]
    vx = np.gradient(x_tr, t_tr)
    vy = np.gradient(y_tr, t_tr)
    speed = np.sqrt(vx**2 + vy**2)

    fig_b, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(x_tr, y_tr)
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    ax1.set_title("2D Trajectory (x vs y)")

    ax2.plot(t_tr, speed)
    ax2.set_xlabel("t (s)")
    ax2.set_ylabel("speed")
    ax2.set_title("Speed over time")

    plt.tight_layout()
    plt.savefig(HERE / "trajectory.png", dpi=200)
    plt.close()
