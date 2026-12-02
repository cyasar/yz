"""Örnek Problem 8.8 (k-NN elle), 8.9 (ölçek), boyut laneti ve Şekil 8.4."""
# %% Örnek 8.8
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

from ortak import sekil_kaydet

X = np.array([[3, 2], [2, 4], [1, 4], [4, 4], [0, 3], [5, 4]], dtype=float)
y = np.array(["B", "A", "A", "B", "A", "B"])
q = np.array([2.0, 2.0])
uzaklik = np.linalg.norm(X - q, axis=1)
for i in np.argsort(uzaklik, kind="stable"):
    print(X[i], y[i], f"uzaklık = {uzaklik[i]:.3f}")

# %% Örnek 8.9: ölçek
A, B, s = np.array([31, 52000.0]), np.array([60, 50500.0]), np.array([30, 50000.0])
for ad, olcek in (("ham", np.ones(2)), ("ölçekli", np.array([10.0, 10000.0]))):
    print(ad, "A:", round(float(np.linalg.norm((A - s) / olcek)), 3), "B:", round(float(np.linalg.norm((B - s) / olcek)), 3))

# %% Boyut laneti
r = np.random.default_rng(0)
for boyut in (1, 2, 10, 100, 1000):
    P = r.random((1000, boyut))
    u = np.linalg.norm(P - r.random(boyut), axis=1)
    print(f"d = {boyut:4d}: kenar = {0.1 ** (1 / boyut):.3f}, en yakın / en uzak = {u.min() / u.max():.3f}")

# %% Şekil 8.4: k'nin etkisi
X, y = make_moons(400, noise=0.3, random_state=0)
Xe, Xt, ye, yt = train_test_split(X, y, test_size=0.5, random_state=0)
fig, eks = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
gx, gy = np.meshgrid(np.linspace(-2, 3, 200), np.linspace(-1.6, 2.1, 200))
for ax, k in zip(eks, (1, 15, 150)):
    m = KNeighborsClassifier(k).fit(Xe, ye)
    ax.contourf(gx, gy, m.predict(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape), alpha=0.25,
                levels=[-1, 0.5, 2], colors=["#1F3A5F", "#C0392B"])
    ax.scatter(*Xe.T, c=np.where(ye == 1, "#C0392B", "#1F3A5F"), s=10)
    e, t = 1 - m.score(Xe, ye), 1 - m.score(Xt, yt)
    ax.set_title(f"k = {k}: eğitim hatası {e:.3f}, test hatası {t:.3f}".replace(".", ","), fontsize=9)
    print(f"k = {k}: eğitim hatası = {e:.3f}, test hatası = {t:.3f}")
sekil_kaydet(fig, "sekil_8_4_knn.png")
