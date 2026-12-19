import numpy as np

np.set_printoptions(precision=4, suppress=True)

# ---- Bayes: the disease test ----
prior, sensitivity, false_alarm = 0.01, 0.9, 0.09
evidence = prior * sensitivity + (1 - prior) * false_alarm
print("P(positive):", evidence, "  P(sick | positive):", prior * sensitivity / evidence)

# ---- MLE for a coin: 7 heads in 10 ----
ps = np.linspace(0.001, 0.999, 999)
log_lik = 7 * np.log(ps) + 3 * np.log(1 - ps)
print("MLE by grid search:", ps[np.argmax(log_lik)])

# ---- why logs: underflow ----
probs = np.full(2000, 0.1)
print("product:", np.prod(probs), "   sum of logs:", np.sum(np.log(probs)))

# ---- Gaussian MLE for the 2.3 line = least squares ----
A = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
y = np.array([1.0, 3.0, 4.0])


def gaussian_log_lik(theta: np.ndarray, sigma2: float) -> float:
    e = y - A @ theta
    n = len(y)
    return -n / 2 * np.log(2 * np.pi * sigma2) - (e @ e) / (2 * sigma2)


theta_ls = np.linalg.lstsq(A, y)[0]
residuals = y - A @ theta_ls
sigma2_hat = residuals @ residuals / len(y)
print("lstsq θ:", theta_ls, "  MLE σ²:", sigma2_hat)
print(
    "log-lik at θ:",
    gaussian_log_lik(theta_ls, sigma2_hat),
    "  nudged:",
    gaussian_log_lik(theta_ls + np.array([0.1, 0.0]), sigma2_hat),
)

# ---- MAP for a coin: 3 heads, 0 tails, 4 pretend flips per side ----
h, t, a = 3, 0, 4
print("MLE:", h / (h + t), "  MAP:", (h + a) / (h + t + 2 * a))

# ---- ridge rescues a duplicated feature ----
B = np.column_stack([np.ones(3), [0.0, 1, 2], [0.0, 1, 2]])
print("eigenvalues of BᵀB:", np.linalg.eigvalsh(B.T @ B))
lam = 0.1
penalty = lam * np.eye(3)
penalty[0, 0] = 0.0
print("ridge θ:", np.linalg.solve(B.T @ B + penalty, B.T @ y))
