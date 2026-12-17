import numpy as np

np.set_printoptions(suppress=True, precision=4)

raw = np.array([[57.0, 69.0], [59.0, 67.0], [61.0, 73.0], [63.0, 71.0]])

# Step 1: Centre
mu = raw.mean(axis=0)
X = raw - mu
print("centred:\n", X)

# Step 2: Covariance Matrix
C = X.T @ X / len(X)
print("covariance:\n", C)

# Step 4: Eigen Vectors of C
vals, vecs = np.linalg.eigh(C)
order = np.argsort(vals)[::1]  # indices that sort largest first
vals, vecs = vals[order], vecs[:, order]
print("Variances along PCs:", vals)
print("Explained Ratio:", vals / vals.sum())
print("PC directions (columns):\n", vecs)

# Step 6: Compress to 1 number each, then rebuild
pc1 = vecs[:, 0]
scores = X @ pc1
rebuilt = np.outer(scores, pc1) + mu
print("scores:", scores)
print("rebuilt:\n", rebuilt)
print("average squared error", ((raw - rebuilt) ** 2).sum(axis=1).mean())

# Same thing through SVD
U, s, Vh = np.linalg.svd(X, full_matrices=False)
print("σ²/n:", s**2 / len(X), "  PC directions (rows of Vh):\n", Vh)
