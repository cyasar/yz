"""Örnek Problem 10.9 (çekirdek yoğunluk kestirimi), 10.10 (Mahalanobis ile anomali), Tablo 10.5 ve Şekil 10.6."""
# %% Örnek 10.9
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import chi2, norm
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KernelDensity, LocalOutlierFactor

from ortak import sekil_kaydet

v = np.array([1.0, 2.0, 2.5, 6.0])
for h in (0.5, 1.0, 3.0):
    print(f"h = {h}: f(2) = {norm.pdf((2 - v) / h).sum() / (4 * h):.4f}, f(4) = {norm.pdf((4 - v) / h).sum() / (4 * h):.4f}")

# %% Örnek 10.10
Si = np.linalg.inv(np.array([[1.0, 0.8], [0.8, 1.0]]))
for a in ([2, 2], [2, -2], [0, 3]):
    a = np.array(a, float)
    d2 = a @ Si @ a
    print(a, f": Öklid² = {a @ a:.1f}, Mahalanobis² = {d2:.3f}, p = {chi2.sf(d2, 2):.5f}")
print("%99 eşiği:", round(chi2.ppf(0.99, 2), 3))

# %% Tablo 10.5: üç veri, dört yöntem (20 tekrar, 300 normal + 15 anomali)
def veri(tur, r):
    if tur == "tek bulut":
        N = r.multivariate_normal([0, 0], [[1, 0.8], [0.8, 1]], 300)
        A = r.uniform(-4, 4, (200, 2))
        A = A[np.einsum("ij,jk,ik->i", A, Si, A) > 12][:15]
    elif tur == "iki yoğunluk":
        N = np.r_[r.normal(0, 0.2, (150, 2)), r.normal(6, 1.5, (150, 2))]
        ac = r.uniform(0, 2 * np.pi, 15)
        A = 1.3 * np.c_[np.cos(ac), np.sin(ac)] + r.normal(0, 0.1, (15, 2))
    else:
        ac = r.uniform(0, 2 * np.pi, 300)
        N = 3 * np.c_[np.cos(ac), np.sin(ac)] + r.normal(0, 0.2, (300, 2))
        A = r.normal(0, 0.6, (15, 2))
    return np.r_[N, A], np.r_[np.zeros(300), np.ones(15)]


def puanlar(X):
    m, S = X.mean(0), np.linalg.inv(np.cov(X.T))
    lof = LocalOutlierFactor(20).fit(X)
    return {"Mahalanobis": np.einsum("ij,jk,ik->i", X - m, S, X - m),
            "KDE (h = 0,5)": -KernelDensity(bandwidth=0.5).fit(X).score_samples(X),
            "LOF (20 komşu)": -lof.negative_outlier_factor_,
            "İzolasyon ormanı": -IsolationForest(n_estimators=200, random_state=0).fit(X).score_samples(X)}


for tur in ("tek bulut", "iki yoğunluk", "halka"):
    t = {}
    for s in range(20):
        X, y = veri(tur, np.random.default_rng(s))
        for ad, p in puanlar(X).items():
            t.setdefault(ad, []).append(roc_auc_score(y, p))
    print(tur, {ad: f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}" for ad, v in t.items()})

# %% Şekil 10.6
fig, eks = plt.subplots(1, 3, figsize=(12.5, 3.9))
for ax, tur in zip(eks, ("tek bulut", "iki yoğunluk", "halka")):
    X, y = veri(tur, np.random.default_rng(0))
    ax.scatter(*X[y == 0].T, s=9, color="#1F3A5F", label="normal")
    ax.scatter(*X[y == 1].T, s=26, color="#C0392B", marker="x", label="anomali")
    ax.set_title(tur, fontsize=11)
eks[0].legend()
sekil_kaydet(fig, "sekil_10_6_anomali.png")
