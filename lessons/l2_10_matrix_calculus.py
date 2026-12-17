import numpy as np

np.set_printoptions(precision=4, suppress=True)


def numerical_grad(F, x: np.ndarray, h: float = 10e-6) -> np.ndarray:
    grad = np.zeros_like(x)
    for i in range(x.size):
        step = np.zeros_like(x)
        step.flat[i] = h
        grad.flat[i] = (F(x + step) - F(x - step)) / (2 * h)
    return grad


x = np.array([1.0, -1.0])

# Rule 1
a = np.array([3.0, -2.0])
print("rule 1:", a, numerical_grad(lambda v: a @ v, x))

# Rule 2, symmetric and non-symmetric
S = np.array([[5.0, 2.0], [2.0, 2.0]])
print("rule 2 sym:", 2 * S @ x, numerical_grad(lambda v: v @ S @ v, x))
A = np.array([[1.0, 2.0], [3.0, 4.0]])
print(
    "rule 2 any:",
    (A + A.T) @ x,
    numerical_grad(lambda v: v @ A @ v, x),
    " wrong:",
    2 * A @ x,
)

# Rule 3
D = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
y = np.array([1.0, 3.0, 4.0])
theta = np.zeros(2)
print(
    "rule 3:",
    2 * D.T @ (D @ theta - y),
    numerical_grad(lambda t: np.sum((D @ t - y) ** 2), theta),
)


# Softmax + cross-entropy
def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def cross_entropy(z: np.ndarray, true_class: int) -> float:
    return -np.log(softmax(z)[true_class])


z = np.array([2.0, 1.0, 0.0])
p = softmax(z)
y_onehot = np.array([1.0, 0.0, 0.0])
print("p:", p, " loss:", cross_entropy(z, 0))
print("p - y:", p - y_onehot)
print("numerical:", numerical_grad(lambda s: cross_entropy(s, 0), z))

J = np.diag(p) - np.outer(p, p)
print("via Jacobian:", (-y_onehot / p) @ J)

print("big scores:", softmax(np.array([1000.0, 999.0, 998.0])))
