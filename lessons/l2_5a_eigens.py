import numpy as np

A = np.array([[2.0, 1.0], [1.0, 2.0]])

v = np.array([1.0, 0.0])
for k in range(1, 6):
    v = A @ v
    print(k, v, v[1] / v[0])

vals, vecs = np.linalg.eig(A)
print("eigenvalues:", vals)
print("eigenvectors (As COLUMNS):", vecs)

v0 = vecs[:, 0]
print(A @ v0, vals[0] * v0)

print("trace vs sum :", np.trace(A), vals.sum())
print("det vs product :", np.linalg.det(A), vals.prod())

# Diagonlisation

V = np.array([[1.0, 1.0], [1.0, -1.0]])
Lam = np.diag([3.0, 1.0])
print(V @ Lam @ np.linalg.inv(V))
A4 = V @ np.array([3.0**4, 1.0**4]) @ np.linalg.inv(V)
print(A4 @ np.array([1.0, 0.0]), np.linalg.matrix_power(A, 4) @ np.array([1.0, 0.0]))


def power_iteration(M: np.ndarray, steps: int = 50) -> tuple[float, np.ndarray]:
    v = np.ones(M.shape[0])
    v[0] = 0.3
    for _ in range(steps):
        v = M @ v
        v = v / np.linalg.norm(v)
    lam = v @ M @ v
    return lam, v


print(power_iteration(A))
