import numpy as np

A = np.array([[2.0, 1.0], [1.0, 3.0]])
used = np.array([4.0, 7.0])

print("det:", np.linalg.det(A))
print("rank:", np.linalg.matrix_rank(A))
print("inverse:\n", np.linalg.inv(A))
print("via inverse:", np.linalg.inv(A) @ used)
print("via solve:", np.linalg.solve(A, used))
print("A⁻¹ A = I ?", np.allclose(np.linalg.inv(A) @ A, np.eye(2)))

B = np.array([[1.0, 2.0], [2.0, 4.0]])
print("det:", np.linalg.det(B), "rank:", np.linalg.matrix_rank(B))
print("invisible change:", B @ np.array([2.0, -1.0]))
for order in ([4, 0], [2, 1], [0, 2]):
    print(order, "->", B @ np.array(order, dtype=float))


N = np.array([[1.0, 1.0], [1.0, 1.0001]])
print(np.linalg.solve(N, [2.0, 2.0001]), np.linalg.solve(N, [2.0, 2.0002]))
print("det:", np.linalg.det(N), "cond:", np.linalg.cond(N))


H = 0.01 * np.eye(200)
print(
    "det:",
    np.linalg.det(H),
    "rank:",
    np.linalg.matrix_rank(H),
    "cond:",
    np.linalg.cond(H),
)
