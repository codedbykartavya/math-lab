import numpy as np

np.set_printoptions(suppress=True, precision=4)

# ---------- running example 1: 2 × 2 by hand vs NumPy ----------
A = np.array([[3.0, 0.0], [4.0, 5.0]])

U, s, Vh = np.linalg.svd(A)
print("U:\n", U)
print("singular values:", s, "  vs √45, √5:", np.sqrt(45), np.sqrt(5))
print("Vh (rows are the v's):\n", Vh)
print("rebuilt:", np.allclose(U @ np.diag(s) @ Vh, A))

# the same SVD built from scratch through AᵀA (for understanding, not for production)
lam, V = np.linalg.eigh(A.T @ A)
lam, V = lam[::-1], V[:, ::-1]  # eigh sorts ascending; SVD wants largest first
sig = np.sqrt(lam)
U_mine = (A @ V) / sig  # column i = A vᵢ / σᵢ
print(sig, np.allclose(U_mine @ np.diag(sig) @ V.T, A))

# ---------- running example 2: hidden tastes ----------
R = np.array(
    [[5, 5, 1, 1], [4, 5, 1, 2], [5, 4, 2, 1], [1, 1, 5, 4], [2, 1, 4, 5]], dtype=float
)
U, s, Vh = np.linalg.svd(R, full_matrices=False)
print("σ:", s)
print("user tastes (U, 2nd col):", U[:, 1])
print("movie genres (Vh, 2nd row):", Vh[1])

k = 2
R_k = (U[:, :k] * s[:k]) @ Vh[:k]  # keep the top-k rank-1 layers
print(R_k.round(2))
print("error:", np.linalg.norm(R - R_k), " vs √(σ3²+σ4²):", np.sqrt((s[k:] ** 2).sum()))

# ---------- running example 3: least squares by pseudo-inverse ----------
D = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
y = np.array([1.0, 3.0, 4.0])
U, s, Vh = np.linalg.svd(D, full_matrices=False)
theta = Vh.T @ np.diag(1 / s) @ U.T @ y
print(theta, np.linalg.pinv(D) @ y)

# ---------- condition number squares ----------
X = np.array([[1.0, 1.0], [1.0, 1.001], [1.0, 0.999]])
print(np.linalg.cond(X), np.linalg.cond(X.T @ X), np.linalg.cond(X) ** 2)
