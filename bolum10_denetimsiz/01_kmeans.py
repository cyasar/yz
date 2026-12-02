"""Örnek Problem 10.1 (K-means elle), 10.2 (K-means++), 10.3 (siluet), Tablo 10.2 ve Şekil 10.1."""
# %% Örnek 10.1
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score

from ortak import sekil_kaydet

X = np.array([[1, 1], [1, 3], [2, 2], [6, 5], [8, 5], [7, 8]], dtype=float)


def kmeans(X, M):
    while True:
        u = ((X[:, None] - M[None]) ** 2).sum(-1)
        z = u.argmin(1)
        yeni = np.array([X[z == k].mean(0) for k in range(len(M))])
        print("atama:", z, " J(atama sonrası) =", round(u.min(1).sum(), 3), " merkezler:", yeni.round(3).tolist(),
              " J =", round(((X - yeni[z]) ** 2).sum(), 3))
        if np.allclose(yeni, M):
            return z, yeni
        M = yeni


z, M = kmeans(X, X[[0, 2]].copy())

# %% Yerel minimum: dikdörtgenin köşeleri
D = np.array([[0, 0], [0, 2], [6, 0], [6, 2]], dtype=float)
for bas in ([0, 2], [0, 1]):
    m = KMeans(2, init=D[bas], n_init=1).fit(D)
    print("başlangıç", bas, " atama:", m.labels_, " J =", m.inertia_)

# %% Örnek 10.2: K-means++ olasılıkları
x = np.array([0.0, 1, 2, 9, 10])
d2 = (x - x[0]) ** 2
print("uzaklık kareleri:", d2, " olasılık:", (d2 / d2.sum()).round(4))

# %% Örnek 10.3: siluet
x, g = np.array([0.0, 1, 5, 6, 9]), np.array([0, 0, 1, 1, 1])
for i in range(5):
    ayni = (g == g[i]) & (np.arange(5) != i)
    a, b = abs(x[ayni] - x[i]).mean(), abs(x[g != g[i]] - x[i]).mean()
    print(f"x = {x[i]}: a = {a:.3f}, b = {b:.3f}, s = {(b - a) / max(a, b):.3f}")
print("ortalama siluet:", round(silhouette_score(x[:, None], g), 4))

# %% Tablo 10.2: K seçimi
V, _ = make_blobs(400, centers=4, cluster_std=1.0, random_state=3)
for k in range(2, 8):
    m = KMeans(k, n_init=10, random_state=0).fit(V)
    print(f"K = {k}: J = {m.inertia_:.1f}, siluet = {silhouette_score(V, m.labels_):.3f}")
for bas in ("random", "k-means++"):
    J = [KMeans(4, init=bas, n_init=1, random_state=s).fit(V).inertia_ for s in range(200)]
    print(f"{bas}: en iyiye ulaşma = {np.mean(np.array(J) < min(J) * 1.01):.3f}, ortalama J = {np.mean(J):.1f}, en iyi = {min(J):.1f}")

# %% Şekil 10.1
fig, eks = plt.subplots(1, 3, figsize=(12.5, 3.7))
m = KMeans(4, n_init=10, random_state=0).fit(V)
eks[0].scatter(*V.T, c=m.labels_, s=9, cmap="viridis")
eks[0].scatter(*m.cluster_centers_.T, marker="X", s=110, c="#C0392B", edgecolor="white")
eks[0].set_title("K-means, K = 4", fontsize=10)
ks = range(2, 8)
ms = [KMeans(k, n_init=10, random_state=0).fit(V) for k in ks]
eks[1].plot(ks, [m.inertia_ for m in ms], "o-", color="#1F3A5F")
eks[1].set(xlabel="K", title="J (dirsek)")
eks[2].plot(ks, [silhouette_score(V, m.labels_) for m in ms], "o-", color="#C0392B")
eks[2].set(xlabel="K", title="ortalama siluet")
for ax in eks[1:]:
    ax.grid(alpha=0.3)
sekil_kaydet(fig, "sekil_10_1_kmeans.png")
