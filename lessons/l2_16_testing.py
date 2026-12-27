from math import comb

import numpy as np

rng = np.random.default_rng(0)


# ---- p-value for a coin, by counting ----
def two_sided_p(k: int, n: int) -> float:
    """Chance of a split at least as lopsided as k out of n, if the coin is fair."""
    big = max(k, n - k)
    tail = sum(comb(n, i) for i in range(big, n + 1)) / 2**n
    return min(1.0, 2 * tail)


print("8 heads in 10:", two_sided_p(8, 10), "  9 heads in 10:", two_sided_p(9, 10))

# ---- does a 95% interval really catch the truth 95% of the time? ----
true_acc, n = 0.8, 200
acc = rng.binomial(n, true_acc, size=10_000) / n
se = np.sqrt(acc * (1 - acc) / n)
caught = (acc - 1.96 * se <= true_acc) & (true_acc <= acc + 1.96 * se)
print("coverage:", caught.mean())

# ---- two models, same 200 test examples (1 = right, 0 = wrong) ----
#                 both right   only A right  only B right  both wrong
A = np.array([1] * 150 + [1] * 10 + [0] * 18 + [0] * 22)
B = np.array([1] * 150 + [0] * 10 + [1] * 18 + [0] * 22)
d = B - A
print("A:", A.mean(), " B:", B.mean(), " difference:", d.mean())

# ---- bootstrap interval for the difference ----
idx = rng.integers(0, len(d), size=(10_000, len(d)))
boot = d[idx].mean(axis=1)
print("bootstrap 95% CI:", np.percentile(boot, [2.5, 97.5]))

# ---- permutation test: if A and B are equal, the labels are swappable ----
signs = rng.choice([-1, 1], size=(10_000, len(d)))
null = (signs * d).mean(axis=1)
print("permutation p:", np.mean(np.abs(null) >= abs(d.mean()) - 1e-12))
print("exact p:", two_sided_p(18, 28))

# ---- the best of 20 identical models ----
scores = rng.binomial(200, 0.8, size=(10_000, 20)) / 200
print("average best of 20:", scores.max(axis=1).mean())
