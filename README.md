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
