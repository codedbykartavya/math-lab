import numpy as np

S = np.array([[5.0, 2.0], [2.0, 2.0]])

# ---- eigh: the symmetric-matrix version of eig ----
vals, Q = np.linalg.eigh(S)
print("eigenvalues (ascending):", vals)
print("Q (eigenvectors as columns):\n", Q)
print("Q is orthogonal:", np.allclose(Q.T @ Q, np.eye(2)))
print("S = Q Λ Qᵀ:", np.allclose(Q @ np.diag(vals) @ Q.T, S))

# ---- sum of weighted projections ----
q1 = np.array([2.0, 1.0]) / np.sqrt(5)
q2 = np.array([1.0, -2.0]) / np.sqrt(5)
print(6 * np.outer(q1, q1) + 1 * np.outer(q2, q2))

# ---- the quadratic form ----
x = np.array([1.0, -1.0])
print("xᵀSx:", x @ S @ x)

# ---- positive-definiteness tests ----
print(np.linalg.eigvalsh(np.array([[1.0, 0.0], [0.0, -1.0]])))  # saddle: one negative
print(np.linalg.cholesky(S))  # works: S is PD

# ---- the Module 1 mystery ----
rng = np.random.default_rng(0)
xs = np.linspace(0, 10, 100)
ys = 2 * xs + 3 + rng.normal(0, 1, 100)


def gd_steps(xv: np.ndarray, yv: np.ndarray) -> tuple[float, int]:
    A = np.column_stack([xv, np.ones_like(xv)])  # design matrix [x, 1]
    M = A.T @ A / len(xv)  # shape of the MSE bowl
    ev = np.linalg.eigvalsh(M)
    target = np.linalg.lstsq(A, yv)[0]  # the true bottom (2.3)
    lr = 0.9 / (2 * ev[-1])  # just under the explosion limit
    theta = np.zeros(2)
    steps = 0
    while np.linalg.norm(theta - target) > 1e-3:
        theta -= lr * 2 * (M @ theta - A.T @ yv / len(xv))
        steps += 1
    return ev[-1] / ev[0], steps


for name, xv in [
    ("raw", xs),
    ("centred", xs - xs.mean()),
    ("standardised", (xs - xs.mean()) / xs.std()),
]:
    kappa, steps = gd_steps(xv, ys)
    print(f"{name:13s} κ = {kappa:7.1f}   steps = {steps}")
