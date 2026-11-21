"""★ Örnek Problem 5.14 — Muon'un çekirdeği: güncelleme matrisini dikleştirmek (Newton–Schulz).

G = U S V^T ise Muon'un yönü O = U V^T'dir (bütün tekil değerler 1'e eşitlenir).
"""
# %% 1) SVD ile tam dikleştirme
import numpy as np
import torch

G = np.array([[2.0, 1.0],
              [1.0, 2.0]])
U, S, Vt = np.linalg.svd(G)
print("tekil değerler:", S, " U V^T =\n", (U @ Vt).round(6))

# %% 2) Kübik Newton–Schulz: X <- 1.5 X - 0.5 X X^T X  (SVD'siz, yalnızca çarpma)
X = G / np.linalg.norm(G)          # Frobenius normuna böl: tekil değerler <= 1
print("başlangıç tekil değerleri:", np.linalg.svd(X, compute_uv=False).round(4))
for k in range(1, 9):
    X = 1.5 * X - 0.5 * X @ X.T @ X
    print(f"k={k}: tekil değerler = {np.linalg.svd(X, compute_uv=False).round(4)}")
print("son X =\n", X.round(4))


# %% 3) Muon'da kullanılan beşinci dereceden (quintic) yineleme, 5 adım
def newton_schulz5(G, adim=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / (np.linalg.norm(G) + 1e-7)
    for _ in range(adim):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X


rng = np.random.default_rng(0)
G_rastgele = rng.normal(size=(6, 4)) @ np.diag([10, 3, 1, 0.1])
print("rastgele G tekil değerleri:", np.linalg.svd(G_rastgele, compute_uv=False).round(3))
print("NS5 sonrası tekil değerler:  ", np.linalg.svd(newton_schulz5(G_rastgele), compute_uv=False).round(3))

# %% 4) Yeni PyTorch sürümlerindeki hazır Muon (sürümünüzde varsa)
if hasattr(torch.optim, "Muon"):
    W = torch.nn.Parameter(torch.zeros(6, 4))
    opt = torch.optim.Muon([W], lr=0.02)
    W.grad = torch.tensor(G_rastgele, dtype=torch.float32)
    opt.step()
    print("torch.optim.Muon bir adım sonra tekil değerler:",
          torch.linalg.svdvals(W.detach()).numpy().round(4))
