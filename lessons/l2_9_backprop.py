import numpy as np

x, t = 2.0, 1.0
W1 = np.array([0.5, -1.0])
b1 = np.array([0.0, 1.0])
w2 = np.array([2.0, 1.0])
b2 = 0.5


def forward(W1, b1, w2, b2):
    z1 = W1 * x + b1
    h = np.maximum(z1, 0)
    y_hat = w2 @ h + b2
    loss = (y_hat - t) ** 2
    return z1, h, y_hat, loss


# forward pass : compute and REMEMBER
z1, h, y_hat, loss = forward(W1, b1, w2, b2)
print(f"z1: {z1} h: {h} y_hat: {y_hat} loss: {loss}")

# backward pass : upstream × local slope, right to left
d_yhat = 2 * (y_hat - t)
d_b2 = d_yhat * 1
d_w2 = d_yhat * h
d_h = d_yhat * w2
d_z1 = d_h * (z1 > 0)
d_b1 = d_z1 * 1
d_W1 = d_z1 * x
print(f"d_b2: {d_b2} d_w2: {d_w2} d_b1: {d_b1} d_W1: {d_W1}")


# check every gradient by nudging
def numerical(name: str, eps: float = 1e-6) -> np.ndarray:
    params = {"W1": W1, "b1": b1, "w2": w2, "b2": np.array([b2])}
    p = params[name]
    grad = np.zeros_like(p)
    for i in range(len(p)):
        up = {k: v.copy() for k, v in params.items()}
        down = {k: v.copy() for k, v in params.items()}
        up[name][i] += eps
        down[name][i] -= eps
        L_up = forward(up["W1"], up["b1"], up["w2"], up["b2"][0])[3]
        L_down = forward(down["W1"], down["b1"], down["w2"], down["b2"][0])[3]
        grad[i] = (L_up - L_down) / (2 * eps)
    return grad


for name in ["W1", "b1", "w2", "b2"]:
    print(name, numerical(name))

# with torch
import torch

W1t = torch.tensor([0.5, -1.0], requires_grad=True)
b1t = torch.tensor([0.0, 1.0], requires_grad=True)
w2t = torch.tensor([2.0, 1.0], requires_grad=True)
b2t = torch.tensor(0.5, requires_grad=True)

h_t = torch.relu(W1t * 2.0 + b1t)
loss_t = (w2t @ h_t + b2t - 1.0) ** 2
loss_t.backward()
print(W1t.grad, b1t.grad, w2t.grad, b2t.grad)
