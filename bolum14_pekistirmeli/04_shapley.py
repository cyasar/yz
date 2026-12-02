"""Örnek Problem 14.7 (Shapley elle), doğrusal modelde SHAP ve örneklemeyle yaklaşım; Şekil 14.3."""
# %% Örnek 14.7: üç oyuncu
from itertools import combinations, permutations
from math import factorial

import numpy as np
import matplotlib.pyplot as plt

from ortak import sekil_kaydet

v = {(): 0, (0,): 10, (1,): 20, (2,): 0, (0, 1): 50, (0, 2): 10, (1, 2): 20, (0, 1, 2): 50}


def shapley(f, n):
    fi = np.zeros(n)
    for i in range(n):
        kalan = [j for j in range(n) if j != i]
        for k in range(n):
            for S in combinations(kalan, k):
                w = factorial(k) * factorial(n - k - 1) / factorial(n)
                fi[i] += w * (f(tuple(sorted(S + (i,)))) - f(S))
    return fi


print("Shapley:", shapley(lambda S: v[S], 3).tolist())
for s in permutations(range(3)):
    once, kat = (), [0, 0, 0]
    for i in s:
        yeni = tuple(sorted(once + (i,)))
        kat[i] = v[yeni] - v[once]
        once = yeni
    print("sıra", [i + 1 for i in s], "katkılar", kat)

# %% Doğrusal modelde: phi_i = w_i (x_i - ort_i), bağımsız özelliklerle
r = np.random.default_rng(0)
Z = r.normal(size=(2000, 4)) * [1, 2, 1, 1] + [0, 1, 0, 2]
w, x = np.array([3.0, -1.0, 0.0, 2.0]), np.array([1.0, 3.0, 2.0, 2.0])


def deger(S, f):
    G = Z.copy()
    G[:, list(S)] = x[list(S)]
    return f(G).mean()


dogrusal = lambda G: G @ w
fi = shapley(lambda S: deger(S, dogrusal), 4)
print("doğrusal model:", fi.round(3).tolist(), " w (x - ort) =", (w * (x - Z.mean(0))).round(3).tolist())
print("toplam =", fi.sum().round(3), " f(x) - E f =", (x @ w - dogrusal(Z).mean()).round(3))

# %% Etkileşimli model ve permütasyon örneklemesi
etk = lambda G: 3 * G[:, 0] * (G[:, 1] > 1) + 2 * G[:, 3]
tam = shapley(lambda S: deger(S, etk), 4)
for m in (10, 100, 1000):
    T = np.zeros(4)
    for _ in range(m):
        z = Z[r.integers(2000)][None].copy()
        once = etk(z)[0]
        for i in r.permutation(4):
            z[0, i] = x[i]
            yeni = etk(z)[0]
            T[i] += yeni - once
            once = yeni
    print(f"{m} permütasyon: {np.round(T / m, 3).tolist()}, en büyük hata = {np.abs(T / m - tam).max():.3f}")
print("tam:", tam.round(3).tolist())

# %% Şekil 14.3
fig, ax = plt.subplots(figsize=(6.5, 3))
b = dogrusal(Z).mean()
bas = b
for i, c in enumerate(fi):
    ax.barh(3 - i, c, left=bas, color="#C0392B" if c > 0 else "#1F3A5F")
    bas += c
ax.axvline(b, ls=":", color="gray")
ax.axvline(x @ w, ls="--", color="black")
ax.set_xlim(2.85, 6.2)
ax.set(yticks=range(4), yticklabels=["x4", "x3", "x2", "x1"], xlabel="tahmin: ortalamadan f(x)'e")
sekil_kaydet(fig, "sekil_14_3_shapley.png")
