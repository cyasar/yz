"""Örnek Problem 8.12 (çekirdek hilesi), 8.13 (XOR), RBF matrisi ve Şekil 8.6."""
# %% Örnek 8.12
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from ortak import sekil_kaydet

x, z = np.array([1.0, 2.0]), np.array([3.0, 1.0])
fi = lambda v: np.array([v[0] ** 2, np.sqrt(2) * v[0] * v[1], v[1] ** 2])
print("çekirdek:", (x @ z) ** 2, " özellik uzayında:", round(float(fi(x) @ fi(z)), 6))

# %% Örnek 8.13: XOR'u ikinci derece çekirdekle ayırmak
X = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]], dtype=float)
y = np.array([-1, 1, 1, -1])
print("K =\n", (X @ X.T + 1) ** 2)
m = SVC(kernel="poly", degree=2, gamma=1, coef0=1, C=1e6).fit(X, y)
print("alfa*y =", m.dual_coef_[0].round(4), " f =", m.decision_function(X).round(4))

# %% RBF çekirdek matrisi ve özdeğerleri
P = np.array([[0.0], [1.0], [3.0]])
G = np.exp(-0.5 * (P - P.T) ** 2)
print("RBF:\n", G.round(4), "\nözdeğerler:", np.linalg.eigvalsh(G).round(4))

# %% Şekil 8.6: gamma'nın etkisi
X, y = make_circles(400, factor=0.45, noise=0.18, random_state=1)
Xe, Xt, ye, yt = train_test_split(X, y, test_size=0.5, random_state=0)
fig, eks = plt.subplots(1, 4, figsize=(15, 3.8), sharey=True)
gx, gy = np.meshgrid(np.linspace(-1.7, 1.7, 200), np.linspace(-1.7, 1.7, 200))
for ax, (ad, s) in zip(eks, (("doğrusal", SVC(kernel="linear")), ("RBF, γ = 0,1", SVC(gamma=0.1)),
                             ("RBF, γ = 1", SVC(gamma=1)), ("RBF, γ = 200", SVC(gamma=200)))):
    s.fit(Xe, ye)
    f = s.decision_function(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
    ax.contourf(gx, gy, f > 0, alpha=0.25, levels=[-1, 0.5, 2], colors=["#1F3A5F", "#C0392B"])
    ax.scatter(*Xe.T, c=np.where(ye == 1, "#C0392B", "#1F3A5F"), s=9)
    ax.set_title(f"{ad}\neğitim {s.score(Xe, ye):.3f}; test {s.score(Xt, yt):.3f}".replace(".", ","), fontsize=10)
    print(f"{ad}: eğitim = {s.score(Xe, ye):.3f}, test = {s.score(Xt, yt):.3f}, destek vektörü = {len(s.support_)} / {len(Xe)}")
sekil_kaydet(fig, "sekil_8_6_cekirdek.png")
