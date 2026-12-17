import numpy as np

np.set_printoptions(precision=4, suppress=True)

J = np.array([[0.56, 0.14], [0.06, 0.24]])
p_rain = J.sum(axis=1)
p_umb = J.sum(axis=0)
print("marginals:", p_rain, p_umb)
print("P(U=1 | R=1):", J[1, 1] / p_rain[1], "  P(U=1 | R=0):", J[0, 1] / p_rain[0])
print("independent would give:", p_rain[1] * p_umb[1], "  actual:", J[1, 1])

cov = J[1, 1] - p_rain[1] * p_umb[1]
var_r, var_u = p_rain[1] * (1 - p_rain[1]), p_umb[1] * (1 - p_umb[1])
print("cov:", cov, "  correlation:", cov / np.sqrt(var_r * var_u))


# ---- zero covariance, yet completely dependent ----
x = np.array([-1.0, 0.0, 1.0])
print("cov(X, X²):", np.mean(x * x**2) - x.mean() * np.mean(x**2))

# ---- sampling the student-marks Gaussian with Cholesky ----
rng = np.random.default_rng(0)
mu = np.array([60.0, 70.0])
Sigma = np.array([[5.0, 3.0], [3.0, 5.0]])
L = np.linalg.cholesky(Sigma)
z = rng.standard_normal((100_000, 2))
X = mu + z @ L.T
print("L:\n", L)
print("sample mean:", X.mean(axis=0))
print("sample cov:\n", np.cov(X, rowvar=False, bias=True))

# ---- conditional mean: students with maths ≈ 65 ----
near_65 = np.abs(X[:, 0] - 65) < 0.25
print(
    near_65.sum(),
    "students; mean physics:",
    X[near_65, 1].mean(),
    "  predicted:",
    70 + 0.6 * 5,
)

# ---- correlation is the cosine of centred columns ----
a = X[:2000, 0] - X[:2000, 0].mean()
b = X[:2000, 1] - X[:2000, 1].mean()
print(
    "cosine:",
    a @ b / (np.linalg.norm(a) * np.linalg.norm(b)),
    "  corrcoef:",
    np.corrcoef(X[:2000], rowvar=False)[0, 1],
)
