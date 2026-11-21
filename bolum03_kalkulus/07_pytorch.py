"""Bölüm 3.8.5 — aynı türevleri PyTorch'un otomatik türeviyle hesaplama.

Kurulum: pip install torch   (CPU sürümü yeterlidir)
"""
import torch

# Örnek 3.7: L = (w x + b - y)^2
w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.5, requires_grad=True)
x, y = torch.tensor(2.0), torch.tensor(7.0)
L = (w * x + b - y) ** 2
L.backward()
print(f"L = {L.item():.2f}, dL/dw = {w.grad.item():.1f}, dL/db = {b.grad.item():.1f}")

# Örnek 3.8: f(x, y) = x*y + sin(x)
X = torch.tensor(2.0, requires_grad=True)
Y = torch.tensor(3.0, requires_grad=True)
f = X * Y + torch.sin(X)
f.backward()
print(f"f = {f.item():.4f}, df/dx = {X.grad.item():.4f}, df/dy = {Y.grad.item():.4f}")

# Örnek 3.6: tek nöron, ikili çapraz entropi
w = torch.tensor([0.5, -0.5], requires_grad=True)
b = torch.tensor(0.25, requires_grad=True)
x = torch.tensor([1.0, 1.0]); y = torch.tensor(1.0)
p = torch.sigmoid(w @ x + b)
L = torch.nn.functional.binary_cross_entropy(p, y)
L.backward()
print("nöron: dL/dw =", w.grad.numpy().round(4), " dL/db =", round(b.grad.item(), 4))

# Vektör fonksiyonun Jacobian'ı: kutupsal -> kartezyen
from torch.autograd.functional import jacobian, hessian


def kutupsal(v):
    r, t = v
    return torch.stack([r * torch.cos(t), r * torch.sin(t)])


J = jacobian(kutupsal, torch.tensor([2.0, torch.pi / 6]))
print("Jacobian:\n", J.numpy().round(4), " det =", round(torch.det(J).item(), 4))

# Hessian: f(x, y) = x^2 + 3y^2
H = hessian(lambda v: v[0] ** 2 + 3 * v[1] ** 2, torch.tensor([2.0, 1.0]))
print("Hessian:\n", H.numpy())
