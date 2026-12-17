import numpy as np


def f(x: float, y: float) -> float:
    return x**2 + 3 * y**2


def grad_f(x: float, y: float) -> np.ndarray:
    return np.array([2 * x, 6 * y])


g = grad_f(2, 1)
print("gradient at (2,1):", g, "steepness:", np.linalg.norm(g))

u = g / np.linalg.norm(g)
h = 1e-4
print(
    "slope along gradient:",
    (f(2 + h * u[0], 1 + h * u[1]) - f(2, 1)) / h,
    " vs ∇f·u:",
    g @ u,
)

point = np.array([2.0, 1.0])
point = point - 0.1 * g
print("after one step:", point, " height:", f(*point))

A = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
y = np.array([1.0, 3.0, 4.0])


def loss(theta: np.ndarray) -> float:
    return np.mean((A @ theta - y) ** 2)


def grad_loss(theta: np.ndarray) -> np.ndarray:
    return (2 / len(y)) * A.T @ (A @ theta - y)


def numerical_grad(F, theta: np.ndarray, h: float = 1e-5) -> np.ndarray:
    grad = np.zeros_like(theta)
    for i in range(len(theta)):
        step = np.zeros_like(theta)
        step[i] = h
        grad[i] = (F(theta + step) - F(theta - step)) / (2 * h)
    return grad


theta0 = np.zeros(2)
print("analytic :", grad_loss(theta0))
print("numerical:", numerical_grad(loss, theta0))
print("at the best line:", grad_loss(np.array([7 / 6, 1.5])))
