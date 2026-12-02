"""Örnek Problem 8.10 (sert pay), 8.11 (menteşe kaybı), alt gradyanla eğitim ve Şekil 8.5."""
# %% Örnek 8.10
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC

from ortak import sekil_kaydet

X = np.array([[2, 2], [3, 3], [4, 2], [0, 0], [0, -1], [-1, 0]], dtype=float)
y = np.array([1, 1, 1, -1, -1, -1])
m = SVC(kernel="linear", C=1e6).fit(X, y)
print("w =", m.coef_[0].round(4), " b =", m.intercept_.round(4))
print("destek vektörleri:", m.support_vectors_.tolist(), " alfa*y =", m.dual_coef_[0].round(4))
print("paylar:", (y * (X @ m.coef_[0] + m.intercept_)).round(3), " şerit =", round(float(2 / np.linalg.norm(m.coef_)), 4))

# %% Destek vektörü olmayan bir noktayı silmek sonucu değiştirmez
m2 = SVC(kernel="linear", C=1e6).fit(np.delete(X, 1, 0), np.delete(y, 1))
print("(3, 3) silinince: w =", m2.coef_[0].round(4), " b =", m2.intercept_.round(4))

# %% Örnek 8.11: menteşe, lojistik ve 0-1 kaybı
for pay in (2.0, 1.0, 0.4, -0.5):
    print(f"pay {pay:4}: 0-1 = {int(pay <= 0)}, menteşe = {max(0, 1 - pay):.1f}, lojistik = {np.logaddexp(0, -pay):.3f}")

# %% Yumuşak pay: C'nin etkisi ve alt gradyanla sıfırdan eğitim
r = np.random.default_rng(3)
Xs = np.vstack([r.normal([2, 2], 1.1, (40, 2)), r.normal([0, 0], 1.1, (40, 2))])
ys = np.repeat([1, -1], 40)


def svm_egit(X, y, C, adim=20000):
    w, b = np.zeros(2), 0.0
    for t in range(adim):
        eta = 0.01 / (1 + t / 1000)
        ihlal = y * (X @ w + b) < 1
        w = w - eta * (w - C * (y[ihlal, None] * X[ihlal]).sum(axis=0))
        b = b + eta * C * y[ihlal].sum()
    return w, b


for C in (0.01, 1, 100):
    s = SVC(kernel="linear", C=C).fit(Xs, ys)
    print(f"C = {C:6}: w = {s.coef_[0].round(3)}, şerit = {2 / np.linalg.norm(s.coef_):.3f}, "
          f"destek vektörü = {len(s.support_)}, eğitim doğruluğu = {s.score(Xs, ys):.3f}")
w, b = svm_egit(Xs, ys, 1.0)
print(f"alt gradyan (C = 1): w = {w.round(3)}, b = {b:.3f}")
print("scikit-learn  (C = 1): b =", SVC(kernel="linear", C=1).fit(Xs, ys).intercept_.round(3))

# %% Şekil 8.5
fig, eks = plt.subplots(1, 3, figsize=(12.5, 4))
for ax, (P, q, C, ad) in zip(eks, ((X, y, 1e6, "Sert pay (Örnek 8.10)"), (Xs, ys, 0.01, "Yumuşak pay, C = 0,01"),
                                   (Xs, ys, 100, "Yumuşak pay, C = 100"))):
    s = SVC(kernel="linear", C=C).fit(P, q)
    ax.scatter(*P.T, c=np.where(q == 1, "#C0392B", "#1F3A5F"), s=22)
    ax.scatter(*s.support_vectors_.T, s=95, facecolors="none", edgecolors="k", label="destek vektörü")
    a = ax.axis()
    gx, gy = np.meshgrid(np.linspace(a[0], a[1], 100), np.linspace(a[2], a[3], 100))
    f = s.decision_function(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
    ax.contour(gx, gy, f, levels=[-1, 0, 1], colors="k", linestyles=["--", "-", "--"])
    ax.set_title(ad, fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
sekil_kaydet(fig, "sekil_8_5_svm.png")
