"""Örnek Problem 5.7 — Momentum ve Nesterov: aynı dar vadide (f = w1^2 + 10 w2^2) yarış.

Ağır top (heavy ball) momentumu:  v <- beta*v + grad f(w),   w <- w - eta*v
Nesterov:                          v <- beta*v + grad f(w - eta*beta*v),  w <- w - eta*v
"""
# %% 1) Tanımlar
import numpy as np

from ortak import plt, sekil_kaydet


def f(w):
    return w[0] ** 2 + 10 * w[1] ** 2


def grad_f(w):
    return np.array([2 * w[0], 20 * w[1]])


def optimize_et(yontem, eta, beta=0.0, w0=(10.0, 1.0), adim=500, tol=1e-6):
    w, v = np.array(w0, float), np.zeros(2)
    yol = [w.copy()]
    for k in range(1, adim + 1):
        if yontem == "nesterov":
            v = beta * v + grad_f(w - eta * beta * v)
        else:  # beta=0 ise sade gradyan inişi
            v = beta * v + grad_f(w)
        w = w - eta * v
        yol.append(w.copy())
        if f(w) < tol:
            return np.array(yol), k
    return np.array(yol), None


# %% 2) İlk iki adım (elle çözümle karşılaştırın): eta=0.08, beta=0.5
yol, _ = optimize_et("momentum", eta=0.08, beta=0.5, adim=2, tol=-1)
for k, w in enumerate(yol):
    print(f"k={k}: w = ({w[0]:.4f}, {w[1]:+.4f}), f = {f(w):.4f}")

# %% 3) Yarış: f < 1e-6 için gereken adım sayısı
kappa = 10
beta_iyi = ((np.sqrt(kappa) - 1) / (np.sqrt(kappa) + 1)) ** 2
eta_iyi = (2 / (np.sqrt(2) + np.sqrt(20))) ** 2
print(f"Kuramsal en iyi momentum: eta = {eta_iyi:.4f}, beta = {beta_iyi:.4f}, "
      f"daralma oranı = {np.sqrt(beta_iyi):.3f}")
denemeler = [("GD (eta=2/22)", "momentum", 2 / 22, 0.0),
             ("Momentum (0.08, 0.5)", "momentum", 0.08, 0.5),
             ("Momentum (kuramsal)", "momentum", eta_iyi, beta_iyi),
             ("Momentum (0.08, 0.9)", "momentum", 0.08, 0.9),
             ("Momentum (0.06, 0.5)", "momentum", 0.06, 0.5),
             ("Nesterov (0.06, 0.5)", "nesterov", 0.06, 0.5)]
yollar = {}
for ad, yontem, eta, beta in denemeler:
    yol, k = optimize_et(yontem, eta, beta)
    yollar[ad] = yol
    print(f"{ad:22s}: {k} adım")

# %% Şekil 5.4: yollar
a, b = np.meshgrid(np.linspace(-11, 11, 300), np.linspace(-3, 3, 300))
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.contour(a, b, a**2 + 10 * b**2, levels=np.geomspace(0.5, 200, 12), colors="0.75", linewidths=0.8)
for ad, renk in (("GD (eta=2/22)", "C0"), ("Momentum (kuramsal)", "C3"), ("Momentum (0.08, 0.9)", "C2")):
    y = yollar[ad][:30]
    etiket = ad.replace("eta", r"$\eta$").replace(".", "{,}") if "GD" in ad else ad.replace(".", ",")
    ax.plot(y[:, 0], y[:, 1], "o-", ms=3, color=renk, label=etiket)
ax.plot(0, 0, "k*", ms=12)
ax.set_xlabel("$w_1$")
ax.set_ylabel("$w_2$")
ax.set_ylim(-2.2, 2.2)
ax.legend(fontsize=8)
ax.set_title("Momentum: ilk 30 adım")
sekil_kaydet(fig, "sekil_5_4_momentum.png")
