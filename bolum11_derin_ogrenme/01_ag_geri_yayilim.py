"""Örnek Problem 11.1 (XOR), 11.2 (geri yayılım elle), sayısal türevle denetim ve Şekil 11.1."""
# %% Örnek 11.1: iki ReLU ile XOR
import numpy as np
import matplotlib.pyplot as plt

from ortak import sekil_kaydet

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
h1, h2 = np.maximum(X.sum(1), 0), np.maximum(X.sum(1) - 1, 0)
print("h1 =", h1, " h2 =", h2, " y =", h1 - 2 * h2)

# %% Örnek 11.2: 2-2-1 ağ, ReLU, kare kayıp
x, t = np.array([1.0, 2.0]), 1.0
W1, b1 = np.array([[0.5, 0.5], [1.0, -1.0]]), np.array([0.0, 0.5])
w2, b2 = np.array([1.0, 2.0]), 0.5


def ileri(W1, b1, w2, b2):
    z1 = W1 @ x + b1
    a1 = np.maximum(z1, 0)
    y = w2 @ a1 + b2
    return z1, a1, y, 0.5 * (y - t) ** 2


z1, a1, y, L = ileri(W1, b1, w2, b2)
d2 = y - t                                  # çıktı hatası
d1 = (z1 > 0) * (w2 * d2)                   # gizli katman hatası
print("z1 =", z1, " a1 =", a1, " y =", y, " L =", L)
print("delta2 =", d2, " delta1 =", d1, " dL/dw2 =", d2 * a1, " dL/dW1 =", np.outer(d1, x).tolist())
h = 1e-6
S = np.zeros_like(W1)
for i in np.ndindex(2, 2):
    A, B = W1.copy(), W1.copy()
    A[i] += h
    B[i] -= h
    S[i] = (ileri(A, b1, w2, b2)[3] - ileri(B, b1, w2, b2)[3]) / (2 * h)
print("sayısal dL/dW1 =", S.round(6).tolist())
eta = 0.1
print("bir adım sonra kayıp:", round(ileri(W1 - eta * np.outer(d1, x), b1 - eta * d1, w2 - eta * d2 * a1, b2 - eta * d2)[3], 4))

# %% Genişlikle yaklaşım: kırılma noktaları aralığa yayılmış ReLU'lar, çıktı katmanı en küçük karelerle
u = np.linspace(-np.pi, np.pi, 400)
tahmin = {}
for m in (3, 10, 30, 100):
    c = np.linspace(-np.pi, np.pi, m, endpoint=False)
    F = np.c_[np.ones_like(u), np.maximum(u[:, None] - c, 0)]
    tahmin[m] = F @ np.linalg.lstsq(F, np.sin(u), rcond=None)[0]
    print(f"{m} ReLU: en büyük hata = {np.abs(tahmin[m] - np.sin(u)).max():.5f}")

# %% Şekil 11.1
fig, eks = plt.subplots(1, 3, figsize=(12.5, 3.7))
z = np.linspace(-4, 4, 300)
for f, ad, c in ((1 / (1 + np.exp(-z)), "sigmoid", "#1F3A5F"), (np.tanh(z), "tanh", "#2E7D32"), (np.maximum(z, 0), "ReLU", "#C0392B")):
    eks[0].plot(z, f, label=ad, color=c)
eks[0].set(ylim=(-1.2, 2.5), title="Aktivasyonlar")
eks[1].scatter(h1, h2, c=["#1F3A5F", "#C0392B", "#C0392B", "#1F3A5F"], s=70, zorder=3)
eks[1].plot([0.25, 2.2], [-0.125, 0.85], "--", color="gray")
eks[1].set(xlabel="h1", ylabel="h2", title="XOR, gizli katmanda")
eks[2].plot(u, np.sin(u), color="gray", lw=3, alpha=0.5, label="sin x")
for m, c in ((3, "#2E7D32"), (10, "#C0392B")):
    eks[2].plot(u, tahmin[m], color=c, label=f"{m} ReLU")
eks[2].set_title("Evrensel yaklaşım")
for ax in (eks[0], eks[2]):
    ax.legend(fontsize=8)
for ax in eks:
    ax.grid(alpha=0.3)
sekil_kaydet(fig, "sekil_11_1_ag.png")
