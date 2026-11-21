"""Örnek Problem 5.4 — Dar bir vadide gradyan inişi: f(w) = w1^2 + 10 w2^2.

Hessian H = diag(2, 20), koşul sayısı kappa = 10, yakınsama sınırı eta < 2/20 = 0.1.
"""
# %% 1) Fonksiyon, gradyan ve algoritma
import numpy as np

from ortak import plt, sekil_kaydet


def f(w):
    return w[0] ** 2 + 10 * w[1] ** 2


def grad_f(w):
    return np.array([2 * w[0], 20 * w[1]])


def gradyan_inisi(w0, eta, adim_sayisi):
    yol = [np.array(w0, dtype=float)]
    for _ in range(adim_sayisi):
        yol.append(yol[-1] - eta * grad_f(yol[-1]))
    return np.array(yol)


# %% 2) İlk üç adım (elle çözümle karşılaştırın)
yol = gradyan_inisi([10.0, 1.0], eta=0.08, adim_sayisi=3)
for k, w in enumerate(yol):
    print(f"k={k}: w = ({w[0]:.4f}, {w[1]:+.4f}), f = {f(w):.4f}")


# %% 3) Öğrenme oranının etkisi: f < 1e-6 için kaç adım?
def adim_say(eta, tol=1e-6, en_fazla=10000):
    w = np.array([10.0, 1.0])
    for k in range(1, en_fazla + 1):
        w = w - eta * grad_f(w)
        if f(w) < tol:
            return k
        if f(w) > 1e12:
            return None   # ıraksadı
    return en_fazla


for eta in (0.01, 0.05, 0.08, 2 / 22, 0.099, 0.101):
    k = adim_say(eta)
    oran = max(abs(1 - eta * 2), abs(1 - eta * 20))
    print(f"eta = {eta:.4f}: daralma oranı = {oran:.3f}, adım = {k if k else 'ıraksadı'}")
print("En iyi eta = 2/(2+20) =", 2 / 22, ", oran = (kappa-1)/(kappa+1) =", 9 / 11)

# %% Şekil 5.2: eş yükselti eğrileri üzerinde yollar
a, b = np.meshgrid(np.linspace(-11, 11, 300), np.linspace(-3, 3, 300))
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.contour(a, b, a**2 + 10 * b**2, levels=np.geomspace(0.5, 200, 12), colors="0.75", linewidths=0.8)
for eta, renk in ((0.02, "C0"), (0.08, "C3")):
    y = gradyan_inisi([10.0, 1.0], eta, 40)
    ax.plot(y[:, 0], y[:, 1], "o-", ms=3, color=renk, label=rf"$\eta={eta}$".replace(".", "{,}"))
ax.plot(0, 0, "k*", ms=12)
ax.set_xlabel("$w_1$")
ax.set_ylabel("$w_2$")
ax.set_ylim(-2.2, 2.2)
ax.legend()
ax.set_title(r"$f(\mathbf{w}) = w_1^2 + 10\,w_2^2$ üzerinde gradyan inişi")
sekil_kaydet(fig, "sekil_5_2_gradyan_yollari.png")
