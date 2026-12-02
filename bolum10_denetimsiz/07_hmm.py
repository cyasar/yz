"""Örnek Problem 10.11 (ileri algoritma), 10.12 (Viterbi), ileri-geri ve Baum-Welch."""
# %% Model: ruh hâli gizli (iyi, yorgun), gözlem kahve sayısı (0, 1, 2)
from itertools import product

import numpy as np

pi = np.array([0.6, 0.4])
A = np.array([[0.7, 0.3], [0.4, 0.6]])
B = np.array([[0.5, 0.4, 0.1], [0.1, 0.3, 0.6]])
o = [0, 1, 2]

# %% Örnek 10.11: ileri algoritma ve bütün yolları sayma
a = [pi * B[:, o[0]]]
for k in o[1:]:
    a.append((a[-1] @ A) * B[:, k])
print("ileri:", [v.round(6).tolist() for v in a], " P(gözlem) =", round(a[-1].sum(), 6))


def yol_olasiligi(y):
    p = pi[y[0]] * B[y[0], o[0]]
    for t in (1, 2):
        p *= A[y[t - 1], y[t]] * B[y[t], o[t]]
    return p


yollar = {y: yol_olasiligi(y) for y in product((0, 1), repeat=3)}
print("8 yolun toplamı:", round(sum(yollar.values()), 6), {y: round(p, 6) for y, p in yollar.items()})

# %% Örnek 10.12: Viterbi
d, geri = pi * B[:, o[0]], []
print("delta:", d.round(6))
for k in o[1:]:
    M = d[:, None] * A
    geri.append(M.argmax(0))
    d = M.max(0) * B[:, k]
    print("delta:", d.round(6), " önceki:", geri[-1])
yol = [int(d.argmax())]
for g in reversed(geri):
    yol.insert(0, int(g[yol[0]]))
print("en olası yol (0 iyi, 1 yorgun):", yol, " olasılık:", round(d.max(), 6), " koşullu:", round(d.max() / a[-1].sum(), 4))

# %% İleri-geri: her anın sonsal olasılığı
b = [np.ones(2)]
for k in reversed(o[1:]):
    b.insert(0, A @ (B[:, k] * b[0]))
g = np.array([x * z for x, z in zip(a, b)]) / a[-1].sum()
print("P(yorgun | bütün gözlemler):", g[:, 1].round(4), " P(yorgun | o güne kadar):", [round(v[1] / v.sum(), 4) for v in a])

# %% Baum-Welch: etiketsiz uzun bir diziden öğrenme
r = np.random.default_rng(0)
gercek, dizi = [r.choice(2, p=pi)], []
for _ in range(3000):
    dizi.append(r.choice(3, p=B[gercek[-1]]))
    gercek.append(r.choice(2, p=A[gercek[-1]]))
dizi = np.array(dizi)
p_, A_, B_ = np.array([0.5, 0.5]), np.array([[0.6, 0.4], [0.5, 0.5]]), np.array([[0.4, 0.4, 0.2], [0.2, 0.4, 0.4]])
once = -np.inf
for tur in range(1, 501):
    n = len(dizi)
    al, be, c = np.zeros((n, 2)), np.ones((n, 2)), np.zeros(n)
    for t in range(n):
        al[t] = (p_ if t == 0 else al[t - 1] @ A_) * B_[:, dizi[t]]
        c[t] = al[t].sum()
        al[t] /= c[t]
    for t in range(n - 2, -1, -1):
        be[t] = A_ @ (B_[:, dizi[t + 1]] * be[t + 1]) / c[t + 1]
    ll = np.log(c).sum()
    if tur in (1, 2, 10, 100, 500):
        print(f"tur {tur}: log olabilirlik = {ll:.2f}")
    assert ll >= once - 1e-6                               # EM olabilirliği azaltmaz
    once = ll
    gam = al * be
    xi = np.einsum("ti,ij,tj->ij", al[:-1], A_, B_[:, dizi[1:]].T * be[1:] / c[1:, None])
    p_, A_ = gam[0], xi / xi.sum(1, keepdims=True)
    B_ = np.array([gam[dizi == k].sum(0) for k in range(3)]).T
    B_ /= B_.sum(1, keepdims=True)
print("öğrenilen A:", A_.round(3).tolist(), " B:", B_.round(3).tolist())
