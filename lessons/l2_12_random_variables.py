import numpy as np

rng = np.random.default_rng(0)

# A Fair Die
faces = np.arange(1, 7)
print("die theory: mean", faces.mean(), " var", ((faces - 3.5) ** 2).mean())
rolls = rng.integers(1, 7, size=100_000)
print("die sample: mean", rolls.mean(), " var", rolls.var())

# Bernoulli
clicks = rng.random(100_000) < 0.3
print("bernoulli: mean", clicks.mean(), " var", clicks.var(), " theory", 0.3 * 0.7)

# Uniform on [0, 10]
u = rng.uniform(0, 10, 100_000)
print("uniform std:", u.std(), " theory (b-a)/√12:", 10 / np.sqrt(12))

# Gaussian
g = rng.normal(loc=5, scale=2, size=100_000)
for k in (1, 2, 3):
    print(f"within {k}σ:", np.mean(np.abs(g - 5) < k * 2))

# Central Limit Theorem
for n in (1, 2, 12, 30):
    averages = rng.random((100_000, n)).mean(axis=1)
    print(
        f"n = {n:2d} measured {averages.std():.4f} predicted {np.sqrt(1 / 12 / n):.4f}"
    )

totals = np.add.outer(faces, faces).ravel()
print(np.unique(totals, return_counts=True))
