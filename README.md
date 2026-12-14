# CSPC — Computer Science for Physics and Chemistry

My coursework repository for the course.
Each practical lives under `PW<n>/Lab <X>/`.

## Setup

Create and activate the environment for a given lab:

```bash
conda env create -f "PW<n>/Lab <X>/environment.yml"
conda activate cspc
```

Run the tests for a lab from inside its folder:

```bash
cd "PW<n>/Lab <X>"
pytest -v
```

---

## PW1 — Lab A: Reproducible Foundations

**What I built:**
- <one or two lines: the CSPC repo, the environment, the decay simulation, the tests>

**Speed comparison (loop vs NumPy):**

| version | time (s) |
|---------|----------|
| pure-Python loop | ... |
| NumPy (vectorised) | ... |

- Speed-up: **... × faster**

**Tests:** all passing? (yes / no)

**Conclusion:**
- <2–3 sentences: what worked, what you learned, any problems you hit and how you solved them>

---

<!-- Future sessions: add a new "## PW<n> — Lab <X>" section below. -->
## PW1 --- Lab B

- **Data summary:** The observed data shows the radioactive decay process over time, with the number of remaining nuclei decreasing exponentially.
- **Comparison:** The observed data points closely match the theoretical curve of the analytical decay law.
- **Snakemake pipeline:** The Snakemake pipeline automatically builds `figure.png` from `decay_observed.csv` using `plot.py` whenever the input data or script is updated.
## PW2 / Lab A
- **Mean acceleration:** `-8.5797 m/s^2`
- **Std acceleration:** `28.7161 m/s^2`
- **Max position difference (recovered vs. original):** `0.7846 m`
- **Generated plot:** `PW2/Lab A/motion.png`

## PW2 / Lab B
- **Warmup (`PW2/Lab B/warmup.py`):** Compared Gradient Descent, Newton's method (`dg(x) = 0` with `d2g` sign check), and SLSQP on $f(x) = (x - 3)^2 + 1$ (from $x_0 = 0$) and $g(x) = x^4 - 3x^2 + x + 5$ (from $x_0 = 0$ and $x_0 = 2$). On $g(x)$ from $x_0 = 2$, Gradient Descent and Newton converged to a local minimum near $x \approx 1.1309$ ($g''(x) \approx +9.3472 > 0$, $g(x) \approx 3.9298$), whereas SLSQP found a lower minimum near $x \approx -1.3006$ ($g(x) \approx 1.4861$).
- **Kinetics (`PW2/Lab B/kinetics.py`):** Fitted first-order decay to `kinetics.csv` using SLSQP (`bounds=[(0, 5)]`, `x0=0.5`), obtaining $k \approx 0.261761$ and saving `PW2/Lab B/kinetics.png`.
- **Equilibrium (`PW2/Lab B/equilibrium.py`):** Solved equilibrium extent $x$ for $\text{H}_2 + \text{I}_2 \rightleftharpoons 2\text{HI}$ using both Newton and SLSQP, obtaining $x \approx 0.666667$ ($0.3333\text{ mol}$ $\text{H}_2$, $0.3333\text{ mol}$ $\text{I}_2$, $1.3333\text{ mol}$ $\text{HI}$) and saving `PW2/Lab B/equilibrium.png`.
- **Titration (`PW2/Lab B/titration.py`):** Found the equivalence point from the maximum of $dpH/dV$ on `titration.csv` at $50.00\text{ mL}$ ($\text{pH} = 7.00$, max slope $4.0000$) and saved `PW2/Lab B/titration.png`.

## PW3
See [PW3/README.md](PW3/README.md) for the full analysis, plots, and conclusions.

## PW5
See [PW5/README.md](PW5/README.md) for seismogram signal processing, arrival times, distance and magnitude calculations, Snakemake workflow, and plots.
