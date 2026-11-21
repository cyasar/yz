"""Örnek Problem 5.8 — Adam'ın ilk iki adımı (elle) ve PyTorch ile doğrulama.
Örnek Problem 5.9 — Adam + L2 cezası ile AdamW (ayrık ağırlık sönümü) arasındaki fark.
"""
# %% 1) Sıfırdan Adam
import numpy as np
import torch


def f(w):
    return w[0] ** 2 + 10 * w[1] ** 2


def grad_f(w):
    return np.array([2 * w[0], 20 * w[1]])


def adam(w0, eta=0.1, b1=0.9, b2=0.999, eps=1e-8, adim=2, sonum=0.0, ayrik=True,
         grad=grad_f, yazdir=True):
    """sonum: ağırlık sönümü katsayısı (lambda). ayrik=True -> AdamW, False -> Adam + L2."""
    w = np.array(w0, float)
    m, v = np.zeros_like(w), np.zeros_like(w)
    for t in range(1, adim + 1):
        g = grad(w)
        if not ayrik:                 # Adam + L2: ceza gradyana eklenir
            g = g + sonum * w
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g**2
        m_hat = m / (1 - b1**t)
        v_hat = v / (1 - b2**t)
        if ayrik:                     # AdamW: sönüm doğrudan ağırlığa uygulanır
            w = w - eta * sonum * w
        w = w - eta * m_hat / (np.sqrt(v_hat) + eps)
        if yazdir:
            print(f"t={t}: g={g.round(4)}, m={m.round(4)}, v={v.round(5)}, "
                  f"m_hat={m_hat.round(3)}, v_hat={v_hat.round(2)}, w={w.round(5)}")
    return w


w_bizim = adam([10.0, 1.0], adim=2)

# %% 2) PyTorch ile aynı iki adım
w_t = torch.tensor([10.0, 1.0], dtype=torch.float64, requires_grad=True)
opt = torch.optim.Adam([w_t], lr=0.1, betas=(0.9, 0.999), eps=1e-8)
for _ in range(2):
    opt.zero_grad()
    kayip = w_t[0] ** 2 + 10 * w_t[1] ** 2
    kayip.backward()
    opt.step()
print("PyTorch Adam:", w_t.detach().numpy().round(5), " fark:", np.abs(w_t.detach().numpy() - w_bizim).max())

# %% 3) Ölçekten bağımsızlık: gradyanı 1000 kat büyütsek de adım aynı
w_buyuk = adam([10.0, 1.0], adim=2, grad=lambda w: 1000 * grad_f(w), yazdir=False)
print("Gradyan x1000 ile Adam:", w_buyuk.round(5))

# %% 4) Örnek 5.9: veri sinyali yok (g = 0), yalnızca sönüm. lambda = 0.01, eta = 0.1
sifir = lambda w: np.zeros_like(w)  # noqa: E731
for ad, ayrik in (("Adam + L2", False), ("AdamW", True)):
    w = adam([1.0], eta=0.1, adim=1, sonum=0.01, ayrik=ayrik, grad=sifir, yazdir=False)
    w10 = adam([1.0], eta=0.1, adim=10, sonum=0.01, ayrik=ayrik, grad=sifir, yazdir=False)
    print(f"{ad:10s}: 1 adım sonra w = {w[0]:.4f}, 10 adım sonra w = {w10[0]:.4f}")
for lam in (0.001, 0.01, 0.1):
    w = adam([1.0], eta=0.1, adim=1, sonum=lam, ayrik=False, grad=sifir, yazdir=False)
    w2 = adam([1.0], eta=0.1, adim=1, sonum=lam, ayrik=True, grad=sifir, yazdir=False)
    print(f"lambda = {lam}: Adam+L2 -> {w[0]:.4f},  AdamW -> {w2[0]:.4f}")

# %% 5) PyTorch AdamW doğrulaması
p = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
opt = torch.optim.AdamW([p], lr=0.1, weight_decay=0.01)
p.grad = torch.zeros_like(p)
opt.step()
print("PyTorch AdamW (g=0, 1 adım):", p.item())
