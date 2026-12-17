import numpy as np

np.set_printoptions(precision=4, suppress=True)


def numerical_grad(F, x: np.ndarray, h: float = 1e-5) -> np.ndarray:
    g = np.zeros_like(x)
    for i in range(x.size):
        e = np.zeros_like(x)
        e[i] = h
        g[i] = (F(x + e) - F(x - e)) / (2 * h)
    return g


def numerical_hessian(F, x: np.ndarray, h: float = 1e-4) -> np.ndarray:
    n = x.size
    H = np.zeros((n, n))
    for j in range(n):
        e = np.zeros_like(x)
        e[j] = h
        H[:, j] = (numerical_grad(F, x + e) - numerical_grad(F, x - e)) / (2 * h)
    return (H + H.T) / 2


f = lambda v: v[0] ** 3 - 3 * v[0] + v[1] ** 2
for spot in [np.array([1.0, 0.0]), np.array([-1.0, 0.0])]:
    H = numerical_hessian(f, spot)
    eig = np.linalg.eigvalsh(H)
    kind = "minimum" if (eig > 0).all() else "maximum" if (eig < 0).all() else "saddle"
    print(spot, "grad:", numerical_grad(f, spot), "eigenvalues:", eig, "->", kind)

# Taylor Check
print("true:", f(np.array([1.1, 0.2])), " taylor:", -2 + 0.5 * (6 * 0.01 + 2 * 0.04))

# ---- Newton on the raw line-fitting data: one step ----
rng = np.random.default_rng(0)
xs = np.linspace(0, 10, 100)
ys = 2 * xs + 3 + rng.normal(0, 1, 100)
A = np.column_stack([xs, np.ones_like(xs)])
loss = lambda t: np.mean((A @ t - ys) ** 2)

theta = np.zeros(2)
H = 2 * A.T @ A / len(ys)
g = 2 * A.T @ (A @ theta - ys) / len(ys)
theta_newton = theta - np.linalg.solve(H, g)
print("Hessian eigenvalues:", np.linalg.eigvalsh(H), " κ:", np.linalg.cond(H))
print("one Newton step:", theta_newton, " lstsq:", np.linalg.lstsq(A, ys)[0])

# ---- Newton vs gradient descent on the two-flat-spot landscape ----
start = np.array([-0.2, 0.5])
p = start.copy()
for _ in range(6):
    p = p - np.linalg.solve(numerical_hessian(f, p), numerical_grad(f, p))
q = start.copy()
for _ in range(200):
    q = q - 0.05 * numerical_grad(f, q)
print("Newton ends at:", p, "   gradient descent ends at:", q)
