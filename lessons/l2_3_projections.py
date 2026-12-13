import numpy as np


# Part 1 : Project b onto a

a = np.array([2.0, 1.0])
b = np.array([1.0, 3.0])

t = (a @ b) / (a @ a)
p = t * a
e = b - p
print(t, p, e, e @ a)

P = np.outer(a, a) / (a @ a)  # projection matrix
print(P)
print(P @ b, np.allclose(P @ P, P))

# Part 2 : least-square lines

A = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])

y = np.array([1.0, 3.0, 4.0])

print(A.T @ A, A.T @ y)  # normal equation pieces

theta = np.linalg.solve(A.T @ A, A.T @ y)
print("normal equations ", theta)

theta_ls, *_ = np.linalg.lstsq(A, y)
print("lstsq: ", theta_ls)

pred = A @ theta
resid = y - pred
print(pred, resid)
print(A.T @ resid, resid.sum(), resid @ resid)

# Same answer by gradient descent
theta_gd = np.zeros(2)
lr = 0.1
for step in range(2000):
    grad = (2 / len(y)) * A.T @ (A @ theta_gd - y)
    theta_gd -= lr * grad
print("gradient descent:", theta_gd)
