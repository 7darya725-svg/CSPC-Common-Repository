import numpy as np
from scipy.optimize import newton, minimize

# ----------- 2A: easy convex function -----------
def f(x):
    return (x - 3) ** 2 + 1

def df(x):
    return 2 * (x - 3)

def d2f(x):
    return 2.0

# TODO 2A: minimise f(x) from x0=0 three ways:
# (1) gradient descent by hand
x_gd = 0.0
lr = 0.1
for _ in range(200):
    x_gd = x_gd - lr * df(x_gd)

# (2) scipy.optimize.newton(df, x0, fprime=d2f)
x_newton = newton(df, 0.0, fprime=d2f)

# (3) scipy.optimize.minimize(f, x0, method="SLSQP")
res_slsqp = minimize(f, [0.0], method="SLSQP")
x_slsqp = float(res_slsqp.x[0])

print("=== 2A: f(x) = (x - 3)^2 + 1 from x0 = 0 ===")
print(f"Gradient Descent: {x_gd:.6f}, f(x) = {f(x_gd):.6f}")
print(f"Newton's method:  {x_newton:.6f}, f(x) = {f(x_newton):.6f}")
print(f"SLSQP:            {x_slsqp:.6f}, f(x) = {f(x_slsqp):.6f}")

# ----------- 2B: harder landscape -----------
def g(x):
    return x**4 - 3*x**2 + x + 5

def dg(x):
    return 4*x**3 - 6*x + 1

def d2g(x):
    return 12*x**2 - 6

# TODO 2B: run the same three methods on g, from x0=0 AND from x0=2.
# For Newton (which solves dg(x)=0), also check the sign of d2g at the answer:
#   d2g > 0 means a minimum, d2g < 0 means a maximum.
print("\n=== 2B: g(x) = x^4 - 3x^2 + x + 5 ===")
for x0 in [0.0, 2.0]:
    # (1) Gradient descent by hand
    xg = float(x0)
    step = 0.01
    for _ in range(2000):
        grad = dg(xg)
        if abs(grad) > 1e6:
            break
        xg = xg - step * grad

    # (2) Newton on dg(x) = 0
    xn = float(newton(dg, x0, fprime=d2g))
    curv = float(d2g(xn))
    kind = "minimum" if curv > 0 else ("maximum" if curv < 0 else "inflection/saddle")

    # (3) SLSQP
    res_g = minimize(g, [float(x0)], method="SLSQP")
    xs = float(res_g.x[0])

    print(f"\nStart x0 = {x0}:")
    print(f"  Gradient Descent: x = {xg:.6f}, g(x) = {g(xg):.6f}")
    print(f"  Newton:           x = {xn:.6f}, g(x) = {g(xn):.6f}, g''(x) = {curv:.6f} ({kind})")
    print(f"  SLSQP:            x = {xs:.6f}, g(x) = {g(xs):.6f}")
