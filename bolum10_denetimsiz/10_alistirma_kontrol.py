"""Bölüm 10 alıştırmalarının cevaplarını kontrol eden betik (önce kendiniz çözün!)."""
# %% 10.1 K-means: 1, 2, 3, 8, 9, 10, 25; merkezler 1 ve 2
import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.stats import norm
from sklearn.cluster import DBSCAN

x, M = np.array([1.0, 2, 3, 8, 9, 10, 25]), np.array([1.0, 2.0])
while True:
    z = abs(x[:, None] - M).argmin(1)
    yeni = np.array([x[z == k].mean() for k in (0, 1)])
    print("10.1:", z, yeni.round(3), " J =", round(((x - yeni[z]) ** 2).sum(), 3))
    if np.allclose(yeni, M):
        break
    M = yeni

# %% 10.2 K-means++ ikinci merkez
d2 = (np.array([2.0, 3, 5, 12]) - 3) ** 2
print("10.2:", (d2 / d2.sum()).round(4))

# %% 10.3 Siluet: {1, 2} ve {6, 8}, x = 2 ile x = 6
for a, b in ((1, (4 + 6) / 2), (2, (5 + 4) / 2)):
    print("10.3:", round((b - a) / max(a, b), 4))

# %% 10.4 Hiyerarşik
for t in ("single", "complete"):
    print("10.4", t, linkage(np.array([[0.0], [3], [5], [10]]), t)[:, :3].tolist())

# %% 10.5 DBSCAN
v = np.array([[1.0], [2], [3], [5], [9], [10], [11], [20]])
m = DBSCAN(eps=1.0, min_samples=3).fit(v)
print("10.5: eps = 1:", m.labels_, v[m.core_sample_indices_].ravel(), " eps = 2:", DBSCAN(eps=2.0, min_samples=3).fit(v).labels_)

# %% 10.6 EM'in E adımı
x = np.array([0.0, 2, 3])
p = np.array([0.5, 0.5]) * norm.pdf(x[:, None], [0, 4], 1)
r = p / p.sum(1, keepdims=True)
print("10.6: r1 =", r[:, 0].round(4), " yeni ortalamalar:", ((r * x[:, None]).sum(0) / r.sum(0)).round(4))

# %% 10.7 PCA: S = [[5, 2], [2, 2]]
w, V = np.linalg.eigh(np.array([[5.0, 2], [2, 2]]))
print("10.7:", w, np.abs(V[:, -1]).round(4), " oran:", w[-1] / w.sum())

# %% 10.9 KDE
v = np.array([0.0, 1, 5])
print("10.9:", [round(norm.pdf(1 - v).mean(), 4), round(norm.pdf(3 - v).mean(), 4)])

# %% 10.10 Mahalanobis
Si = np.linalg.inv(np.array([[4.0, 0], [0, 1]]))
print("10.10:", [float(np.array(a) @ Si @ np.array(a)) for a in ([4.0, 0], [0, 4.0])])

# %% 10.11 HMM: gözlem (2, 2)
pi, A, B = np.array([0.6, 0.4]), np.array([[0.7, 0.3], [0.4, 0.6]]), np.array([[0.5, 0.4, 0.1], [0.1, 0.3, 0.6]])
a1 = pi * B[:, 2]
a2 = (a1 @ A) * B[:, 2]
print("10.11: ileri =", a1.round(4), a2.round(6), " P =", round(a2.sum(), 6), " Viterbi =", ((a1[:, None] * A).max(0) * B[:, 2]).round(6),
      " önceki =", (a1[:, None] * A).argmax(0))
