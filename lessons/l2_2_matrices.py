import numpy as np


def matvec_rows(A: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Row view: output i is (row i of A) · x."""
    m, n = A.shape
    out = np.zeros(m)
    for i in range(n):
        out[i] += A[i] @ x
    return out


def matvec_cols(A: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Column view: output is sum of x_j * (column j of A)"""
    m, n = A.shape
    out = np.zeros(m)
    for j in range(n):
        out += x[j] * A[:, j]
    return out


def matmul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Entry (i , j) is dot product of row i of A and column j of B"""
    m, n = A.shape
    n2, p = B.shape
    if n != n2:
        raise ValueError(f"Inner dims differ: {A.shape} @ {B.shape}")
    C = np.zeros((m, p))
    for i in range(m):
        for j in range(p):
            for k in range(n):
                C[i, j] += A[i, k] * B[k, j]
    return C


A = np.array([[2.0, 1.0], [1.0, 3.0]])
x = np.array([1.0, 2.0])
print(matvec_rows(A, x), matvec_cols(A, x), A @ x)

P = np.array([[1.0, 2.0], [3.0, 4.0]])
Q = np.array([[5.0, 6.0], [7.0, 8.0]])
print(matmul(P, Q))
print(Q @ P)
print(P * Q)  # (C) predict this one

R = np.array([[0.0, -1.0], [1.0, 0.0]])  # rotate 90°
S = np.array([[1.0, 1.0], [0.0, 1.0]])  # shear
e1 = np.array([1.0, 0.0])
print(R @ S @ e1, S @ R @ e1)

print(np.allclose((P @ Q).T, Q.T @ P.T), np.allclose((P @ Q).T, P.T @ Q.T))

th = np.radians(30)
Rt = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
v = np.array([3.0, 4.0])
print(Rt @ v, np.linalg.norm(Rt @ v))
