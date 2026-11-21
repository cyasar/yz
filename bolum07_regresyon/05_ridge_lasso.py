"""Örnek 7.5 — Ridge ve Lasso: elle örnek, koordinat inişi ve katsayı yolları."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Lasso, lasso_path
from sklearn.preprocessing import StandardScaler

from ortak import SEKIL_DIZINI, calisma_saati as x, sinav_notu as y

# --- Elle örnek (merkezlenmiş tek değişken) ---
xc, yc = x - x.mean(), y - y.mean()
Sxy, Sxx = xc @ yc, xc @ xc
for lam in (0, 10, 40):
    print(f"Ridge  lambda={lam:3d}: beta1 = {Sxy/(Sxx+lam):.4f}")


def yumusak_esik(a, t):
    return np.sign(a) * max(abs(a) - t, 0.0)


for lam in (0, 100, 340, 400):
    print(f"Lasso  lambda={lam:3d}: beta1 = {yumusak_esik(Sxy, lam/2)/Sxx:.4f}")


# --- Sıfırdan koordinat inişi (Lasso) ---
def lasso_koordinat_inisi(X, y, lam, iter_sayisi=1000):
    """min (1/2n)||y - X b||^2 + lam ||b||_1  (X standart, y merkezli)"""
    n, p = X.shape
    b = np.zeros(p)
    r = y - X @ b
    for _ in range(iter_sayisi):
        for j in range(p):
            r += X[:, j] * b[j]                 # j. katkıyı çıkar
            rho = X[:, j] @ r / n
            b[j] = yumusak_esik(rho, lam) / (X[:, j] @ X[:, j] / n)
            r -= X[:, j] * b[j]
    return b


veri = load_diabetes()
Xd = StandardScaler().fit_transform(veri.data)
yd = veri.target - veri.target.mean()

b_bizim = lasso_koordinat_inisi(Xd, yd, lam=1.0)
b_sk = Lasso(alpha=1.0, fit_intercept=False, max_iter=100000, tol=1e-10).fit(Xd, yd).coef_
np.set_printoptions(precision=3, suppress=True)
print("Bizim CD  :", b_bizim)
print("sklearn   :", b_sk)
print("max fark  :", np.abs(b_bizim - b_sk).max())

# --- Şekil 7.4: katsayı yolları ---
alfalar = np.logspace(-2, 3, 100)
ridge_katsayi = []
for a in alfalar:
    # Ridge kapalı form (sklearn ölçeği: ||y-Xb||^2 + a||b||^2)
    ridge_katsayi.append(np.linalg.solve(Xd.T @ Xd + a * np.eye(Xd.shape[1]), Xd.T @ yd))
ridge_katsayi = np.array(ridge_katsayi)
lasso_alf, lasso_katsayi, _ = lasso_path(Xd, yd, alphas=np.logspace(-2, 1.7, 100))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for j, ad in enumerate(veri.feature_names):
    axes[0].semilogx(alfalar, ridge_katsayi[:, j], label=ad)
    axes[1].semilogx(lasso_alf, lasso_katsayi[j], label=ad)
axes[0].set_title(r"(a) Ridge: katsayılar sıfıra yaklaşır")
axes[1].set_title(r"(b) Lasso: katsayılar tam sıfır olur")
for ax in axes:
    ax.set_xlabel(r"Düzenlileştirme gücü $\lambda$")
    ax.axhline(0, color="black", lw=0.5)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Katsayı değeri")
axes[1].legend(fontsize=7, ncol=2)
fig.tight_layout()
fig.savefig(SEKIL_DIZINI / "sekil_7_4_ridge_lasso.png", dpi=200)
