"""Örnek Problem 14.1 (getiri), 14.2 (Bellman elle), değer yinelemesi; Şekil 14.1."""
# %% Örnek 14.1 ve 14.2
import numpy as np
import matplotlib.pyplot as plt

from ortak import sekil_kaydet

g = 0.9
odul = [0, 0, 10]
print("getiri:", sum(g**k * r for k, r in enumerate(odul)), " sonsuz 1 ödülü:", 1 / (1 - g))

# İki durum (A, B): 'kal' ve 'git'. A'da kal: 1, A'da git: 0 (B'ye), B'de kal: 2, B'de git: 0 (A'ya)
R = np.array([[1.0, 0.0], [2.0, 0.0]])             # R[durum, eylem]
S = np.array([[0, 1], [1, 0]])                      # sonraki durum
V = np.zeros(2)
for k in range(1, 4):
    V = (R + g * V[S]).max(1)
    print(f"değer yinelemesi {k}: V = {V.round(3).tolist()}")
for _ in range(500):
    V = (R + g * V[S]).max(1)
print("V* =", V.round(3).tolist(), " Q* =", (R + g * V[S]).round(3).tolist())
P = np.array([[0.5, 0.5], [0.5, 0.5]])              # rastgele politika: (I - g P) V = r
print("rastgele politikanın değeri:", np.linalg.solve(np.eye(2) - g * P, R.mean(1)).round(3).tolist())

# %% Izgara dünyası: 5 x 5, hedef +1, çukur -1, hareket %80 istenen yöne, %10 + %10 yanlara
n, hedef, cukur = 5, (0, 4), (2, 2)
yon = [(-1, 0), (0, 1), (1, 0), (0, -1)]


def git(s, d):
    y = (s[0] + d[0], s[1] + d[1])
    return y if 0 <= y[0] < n and 0 <= y[1] < n else s


def yedekle(V):
    Q = np.zeros((n, n, 4))
    for i in range(n):
        for j in range(n):
            if (i, j) in (hedef, cukur):
                continue
            for a in range(4):
                for p, b in ((0.8, a), (0.1, (a + 1) % 4), (0.1, (a + 3) % 4)):
                    y = git((i, j), yon[b])
                    r = 1.0 if y == hedef else -1.0 if y == cukur else 0.0
                    Q[i, j, a] += p * (r + g * V[y])
    return Q


V, fark = np.zeros((n, n)), []
for k in range(60):
    Y = yedekle(V).max(2)
    fark.append(np.abs(Y - V).max())
    V = Y
print("V (ızgara):\n", V.round(3))
print("yineleme 1, 10, 20, 40'ta en büyük değişim:", [f"{fark[k - 1]:.2e}" for k in (1, 10, 20, 40)])
print("büzülme: ardışık değişim oranının en büyüğü =", round(max(b / a for a, b in zip(fark, fark[1:]) if a > 1e-12), 3))

# %% Şekil 14.1
fig, eks = plt.subplots(1, 2, figsize=(9, 3.8))
im = eks[0].imshow(V, cmap="RdYlGn", vmin=-1, vmax=1)
Q = yedekle(V)
ok = "↑→↓←"
for i in range(n):
    for j in range(n):
        ad = "+1" if (i, j) == hedef else "-1" if (i, j) == cukur else f"{V[i, j]:.2f}\n{ok[Q[i, j].argmax()]}"
        eks[0].text(j, i, ad, ha="center", va="center", fontsize=9)
eks[0].set(xticks=[], yticks=[], title="V* ve en iyi eylem")
eks[1].semilogy(fark, color="#1F3A5F", label="en büyük değişim")
eks[1].semilogy(fark[0] * g ** np.arange(60), ":", color="gray", label="0,9^k sınırı")
eks[1].set(xlabel="yineleme")
eks[1].legend()
eks[1].grid(alpha=0.3)
sekil_kaydet(fig, "sekil_14_1_mdp.png")
