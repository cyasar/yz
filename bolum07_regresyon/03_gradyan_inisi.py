"""Örnek 7.3 — Doğrusal regresyonun gradyan inişi ile eğitilmesi (sıfırdan NumPy)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ortak import SEKIL_DIZINI, calisma_saati as x, sinav_notu as y, tasarim_matrisi


def mse(X, y, beta):
    e = X @ beta - y
    return np.mean(e ** 2)


def gradyan(X, y, beta):
    """J(beta) = (1/n)||X beta - y||^2  =>  grad = (2/n) X^T (X beta - y)"""
    n = len(y)
    return (2.0 / n) * X.T @ (X @ beta - y)


def gradyan_inisi(X, y, eta, adim_sayisi):
    beta = np.zeros(X.shape[1])
    gecmis = [mse(X, y, beta)]
    for _ in range(adim_sayisi):
        beta = beta - eta * gradyan(X, y, beta)
        gecmis.append(mse(X, y, beta))
    return beta, np.array(gecmis)


X = tasarim_matrisi(x)

# Elle hesaplanan ilk adımın doğrulaması
g0 = gradyan(X, y, np.zeros(2))
print("beta=0 iken gradyan:", g0)
print("eta=0.01 ile ilk adım:", -0.01 * g0)

# Ham özelliklerle
for eta in (0.001, 0.01, 0.03):
    beta, J = gradyan_inisi(X, y, eta, 2000)
    print(f"ham x, eta={eta}: beta={beta}, son MSE={J[-1]:.4f}")

# Standartlaştırılmış özellikle (z = (x - ort)/std)
z = (x - x.mean()) / x.std()
Z = tasarim_matrisi(z)
beta_z, J_z = gradyan_inisi(Z, y, 0.1, 200)
b1 = beta_z[1] / x.std()
b0 = beta_z[0] - b1 * x.mean()
print(f"standart z, eta=0.1, 200 adım: beta_z={beta_z}, orijinal ölçekte b0={b0:.4f}, b1={b1:.4f}")
print(f"kond(X^T X) ham = {np.linalg.cond(X.T@X):.1f}, standart = {np.linalg.cond(Z.T@Z):.1f}")

# Şekil 7.2: öğrenme eğrileri
_, J_ham = gradyan_inisi(X, y, 0.01, 200)
fig, ax = plt.subplots(figsize=(6, 4))
ax.semilogy(J_ham, label=r"Ham $x$, $\eta=0{,}01$")
ax.semilogy(J_z, label=r"Standartlaştırılmış $x$, $\eta=0{,}1$")
ax.axhline(5.5, color="gray", ls=":", label="En küçük MSE (OLS) = 5,5")
ax.set_xlabel("İterasyon")
ax.set_ylabel("MSE (log ölçek)")
ax.legend()
ax.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(SEKIL_DIZINI / "sekil_7_2_gradyan_inisi.png", dpi=200)
