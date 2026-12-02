"""Örnek Problem 10.6 (EM'in bir turu), GMM ile K-means karşılaştırması, BIC, SOM ve Şekil 10.3."""
# %% Örnek 10.6
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.datasets import load_digits, make_blobs
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

from ortak import sekil_kaydet

x = np.array([0.0, 1, 4, 5])
pi, mu, s = np.array([0.5, 0.5]), np.array([1.0, 4.0]), np.array([1.0, 1.0])
for tur in range(1, 31):
    p = pi * norm.pdf(x[:, None], mu, s)                    # n x 2
    ll = np.log(p.sum(1)).sum()
    r = p / p.sum(1, keepdims=True)                         # E adımı
    N = r.sum(0)                                            # M adımı
    pi, mu = N / len(x), (r * x[:, None]).sum(0) / N
    s = np.sqrt((r * (x[:, None] - mu) ** 2).sum(0) / N)
    if tur in (1, 2, 3, 30):
        print(f"tur {tur}: log olabilirlik = {ll:.4f}, r(1) = {r[:, 0].round(4)}, N = {N.round(4)}, "
              f"mu = {mu.round(4)}, s = {s.round(4)}, pi = {pi.round(4)}")

# %% Uzatılmış kümeler: K-means ve GMM
V, g = make_blobs(600, centers=3, random_state=170)
V = V @ np.array([[0.6, -0.64], [-0.41, 0.85]])
km = KMeans(3, n_init=10, random_state=0).fit_predict(V)
gm = GaussianMixture(3, n_init=5, random_state=0).fit(V)
print("ARI: K-means =", round(adjusted_rand_score(g, km), 3), " GMM =", round(adjusted_rand_score(g, gm.predict(V)), 3))
print("BIC:", {k: round(GaussianMixture(k, n_init=5, random_state=0).fit(V).bic(V), 1) for k in range(1, 6)})

# %% SOM: 8 x 8 birimlik harita rakamlarda komşuluğu korur mu?
X, y = load_digits(return_X_y=True)
X = X / 16
r = np.random.default_rng(0)
izgara = np.array([(i, j) for i in range(8) for j in range(8)])
W = X[r.choice(len(X), 64, replace=False)].copy()
T = 20000
for t in range(T):
    v = X[r.integers(len(X))]
    kazanan = ((W - v) ** 2).sum(1).argmin()
    sigma, eta = 4 * (0.5 / 4) ** (t / T), 0.5 * (0.02 / 0.5) ** (t / T)
    h = np.exp(-((izgara - izgara[kazanan]) ** 2).sum(1) / (2 * sigma**2))
    W += eta * h[:, None] * (v - W)
d = ((X[:, None] - W[None]) ** 2).sum(-1)
ilk2 = np.argsort(d, 1)[:, :2]
komsu = np.abs(izgara[ilk2[:, 0]] - izgara[ilk2[:, 1]]).max(1) <= 1
print(f"SOM: en iyi iki birimi komşu olan görüntü oranı = {komsu.mean():.3f}")

# %% Şekil 10.3
fig, eks = plt.subplots(1, 3, figsize=(12.5, 3.9))
eks[0].scatter(*V.T, c=km, s=8, cmap="viridis")
eks[0].set_title("K-means", fontsize=11)
eks[1].scatter(*V.T, c=gm.predict(V), s=8, cmap="viridis")
eks[1].set_title("Gauss karışımı (GMM)", fontsize=11)
karo = np.pad(W.reshape(8, 8, 8, 8), ((0, 0), (0, 0), (1, 1), (1, 1)))          # karolar arasına boşluk
eks[2].imshow(karo.transpose(0, 2, 1, 3).reshape(80, 80), cmap="gray_r")
eks[2].set_title("Rakamlarda 8 × 8 SOM", fontsize=11)
eks[2].axis("off")
sekil_kaydet(fig, "sekil_10_3_gmm_som.png")
