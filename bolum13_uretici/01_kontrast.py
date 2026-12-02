"""Örnek Problem 13.1 (InfoNCE elle), 13.2 (çökme ve varyans cezası) ve hizalama-düzgünlük."""
# %% Örnek 13.1
import numpy as np


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


s = np.array([0.8, 0.2, -0.4])                 # pozitif ve iki negatifle kosinüs benzerliği
for tau in (1.0, 0.5, 0.1):
    p = softmax(s / tau)
    print(f"tau = {tau}: p = {p.round(4).tolist()}, kayıp = {-np.log(p[0]):.4f}")
for N in (3, 256):
    print(f"N = {N}: bütün benzerlikler eşitse kayıp = ln N = {np.log(N):.4f}")

# %% Örnek 13.2: çökme
r = np.random.default_rng(0)
Z = r.normal(size=(1000, 2))
Z /= np.linalg.norm(Z, axis=1, keepdims=True)
C = np.tile([1.0, 0.0], (1000, 1))             # bütün girdiler aynı noktaya


def olc(Z):
    hiz = 0.0                                  # iki görünüm aynı vektörse hizalama hatası 0
    d2 = ((Z[:, None] - Z[None]) ** 2).sum(-1)[np.triu_indices(len(Z), 1)]
    duz = np.log(np.exp(-2 * d2).mean())
    var = np.maximum(0, 1 - Z.std(0)).mean()   # VICReg'in varyans terimi (hedef sapma 1)
    return hiz, duz, var


for ad, M in (("çökmüş", C), ("çembere yayılmış", Z)):
    h, d, v = olc(M)
    print(f"{ad}: hizalama = {h}, düzgünlük = {d:.4f}, varyans cezası = {v:.4f}")
