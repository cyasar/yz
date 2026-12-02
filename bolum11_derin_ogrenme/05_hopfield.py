"""Örnek Problem 11.10 (Hopfield elle), sığa deneyi (Tablo 11.4), sabit noktalar ve Şekil 11.5."""
# %% Örnek 11.10
import numpy as np
import matplotlib.pyplot as plt

from ortak import sekil_kaydet

p = np.array([1, -1, 1, 1])
W = np.outer(p, p).astype(float)
np.fill_diagonal(W, 0)
E = lambda s: -0.5 * s @ W @ s
print("W =", W.tolist(), " E(p) =", E(p), " E(-p) =", E(-p))
s = np.array([1, 1, 1, 1])
print("bozuk örüntü:", s, " enerji:", E(s))
for i in range(4):
    z = W[i] @ s
    s[i] = 1 if z >= 0 else -1
    print(f"nöron {i + 1}: z = {z:+.0f}, s = {s.tolist()}, enerji = {E(s):.0f}")

# %% Tablo 11.4: sığa (N = 200, %10 bozuk başlangıç, 20 tekrar)
N = 200
for oran in (0.05, 0.10, 0.13, 0.16, 0.20):
    ort = []
    for t in range(20):
        r = np.random.default_rng(t)
        Q = r.choice([-1, 1], (int(round(oran * N)), N))
        W = (Q.T @ Q / N).astype(float)
        np.fill_diagonal(W, 0)
        s = Q[0].copy()
        s[r.choice(N, N // 10, replace=False)] *= -1
        for _ in range(30):
            once = s.copy()
            for i in r.permutation(N):
                s[i] = 1 if W[i] @ s >= 0 else -1
            if (s == once).all():
                break
        ort.append(s @ Q[0] / N)
    print(f"P/N = {oran}: ortalama örtüşme = {np.mean(ort):.3f}, hatırlama oranı (örtüşme > 0,95) = {np.mean(np.array(ort) > 0.95):.2f}")

# %% Tek nöronlu dinamik: h <- tanh(w h)
for w in (0.5, 1.5, 2.0):
    h = 0.1
    for _ in range(2000):
        h = np.tanh(w * h)
    print(f"w = {w}: h = {h:.4f}, sabit noktada türev = {w * (1 - np.tanh(w * h) ** 2):.4f}, sıfırda türev = {w}")

# %% Modern Hopfield: bir adımda dikkat
r = np.random.default_rng(0)
Q = r.choice([-1.0, 1.0], (100, 64))                   # 64 nöronda 100 örüntü
hedef = Q[0].copy()
hedef[:10] *= -1
a = hedef @ Q.T
p = np.exp(a - a.max())
p /= p.sum()
print("modern Hopfield: hedefin ağırlığı =", p[0].round(4), " örtüşme =", (np.sign(p @ Q) @ Q[0] / 64).round(3))

# %% Şekil 11.5
harf = {"T": ["11111", "00100", "00100", "00100", "00100"], "L": ["10000", "10000", "10000", "10000", "11111"],
        "X": ["10001", "01010", "00100", "01010", "10001"]}
K = np.array([[1 if c == "1" else -1 for c in "".join(v)] for v in harf.values()])
W = (K.T @ K).astype(float)
np.fill_diagonal(W, 0)
fig, eks = plt.subplots(1, 5, figsize=(11, 2.5))
for ax, k, ad in zip(eks, K, harf):
    ax.imshow(k.reshape(5, 5), cmap="gray_r")
    ax.set_title(f"kayıtlı {ad}", fontsize=10)
r = np.random.default_rng(2)
s = K[0].copy()
s[r.choice(25, 5, replace=False)] *= -1
eks[3].imshow(s.reshape(5, 5), cmap="gray_r")
eks[3].set_title("bozuk başlangıç", fontsize=10)
for _ in range(10):
    for i in range(25):
        s[i] = 1 if W[i] @ s >= 0 else -1
eks[4].imshow(s.reshape(5, 5), cmap="gray_r")
eks[4].set_title("hatırlanan", fontsize=10)
print("harf T: son örtüşme =", s @ K[0] / 25)
for ax in eks:
    ax.set_xticks([])
    ax.set_yticks([])
sekil_kaydet(fig, "sekil_11_5_hopfield.png")
