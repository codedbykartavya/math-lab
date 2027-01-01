import itertools
import numpy as np

# ---- every sample of size 2 from {1, 2, 3} ----
population = [1, 2, 3]
results = []
for sample in itertools.product(population, repeat=2):
    s = np.array(sample, dtype=float)
    results.append([s.mean(), s.var(ddof=0), s.var(ddof=1)])
results = np.array(results)
print("averages over all 9 samples [mean, ÷n, ÷(n-1)]:", results.mean(axis=0))
print("true variance:", np.var(population))

# ---- ÷n vs ÷(n-1) vs ÷(n+1) on Gaussian data ----
rng = np.random.default_rng(0)
true_var = 4.0
samples = rng.normal(0, 2, size=(200_000, 5))
squared_dev = ((samples - samples.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
for divisor, label in [(5, "÷n"), (4, "÷(n-1)"), (6, "÷(n+1)")]:
    est = squared_dev / divisor
    print(
        f"{label:7s} average {est.mean():.3f}   MSE {((est - true_var) ** 2).mean():.3f}"
    )

# ---- bias–variance for polynomial fits ----
f = lambda x: np.sin(np.pi * x)
sigma, n = 0.3, 15
x = np.linspace(-1, 1, n)
grid = np.linspace(-1, 1, 200)

for degree in [0, 1, 3, 5, 9, 12]:
    V = np.vander(x, degree + 1)
    Vg = np.vander(grid, degree + 1)
    preds = []
    for _ in range(5000):
        y = f(x) + rng.normal(0, sigma, n)
        coef = np.linalg.lstsq(V, y, rcond=None)[0]
        preds.append(Vg @ coef)
    preds = np.array(preds)
    bias2 = ((preds.mean(axis=0) - f(grid)) ** 2).mean()
    var = preds.var(axis=0).mean()
    print(
        f"degree {degree:2d}: bias² {bias2:.4f}  variance {var:.4f}  test error {bias2 + var + sigma**2:.4f}"
    )
