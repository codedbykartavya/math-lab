import numpy as np


def dot(x: np.ndarray, y: np.ndarray) -> float:
    """Dot product straight from the definition: sum of x_i * y_i"""
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch: {x.shape} vs {y.shape}")
    total = 0.0
    for x1, y1 in zip(x, y):
        total += x1 * y1
    return total


def l2_norm(x: np.ndarray) -> float:
    return dot(x, x) ** 0.5


def cosine(x: np.ndarray, y: np.ndarray) -> float:
    return dot(x, y) / (l2_norm(x) * l2_norm(y))


x = np.array([3.0, 4.0])
y = np.array([4.0, 3.0])

print(x * y)
print(dot(x, y), x @ y)
print(l2_norm(x), np.linalg.norm(x))
c = cosine(x, y)
print(c, np.degrees(np.arccos(c)))

v = np.array([1.0, -2.0, 2.0])
print(np.linalg.norm(v, 1), np.linalg.norm(v), np.linalg.norm(v, np.inf))
