"""Örnek Problem 13.8 (ileri süreç), tam skorla örnekleme: DDPM ve DDIM (Tablo 13.3, Şekil 13.2)."""
# %% Örnek 13.8
import numpy as np
import matplotlib.pyplot as plt

from ortak import sekil_kaydet

b = np.array([0.1, 0.2, 0.3])
a = 1 - b
print("alfa çubuk:", np.cumprod(a).round(4).tolist(), " x0 = 2, t = 3: ortalama =", (2 * np.sqrt(np.prod(a))).round(4), " varyans =", (1 - np.prod(a)).round(4))
x = 2.0
for t, e in enumerate((0.5, -1.0, 0.0)):
    x = np.sqrt(a[t]) * x + np.sqrt(b[t]) * e
    print(f"adım {t + 1}: x = {x:.4f}")
xt = np.sqrt(0.504) * 2 + np.sqrt(0.496) * 0.8
print("x_t =", xt.round(4), " gürültü 0,8 bilinince x0 =", ((xt - np.sqrt(0.496) * 0.8) / np.sqrt(0.504)).round(4))

# %% İki tepeli veri: 0,7 N(-2; 0,2^2) + 0,3 N(2; 0,5^2). Her t'de skor kapalı biçimde bilinir.
w, mu, sd = np.array([0.7, 0.3]), np.array([-2.0, 2.0]), np.array([0.2, 0.5])
T = 1000
beta = np.linspace(1e-4, 0.02, T)
ab = np.cumprod(1 - beta)


def gurultu(x, t):
    """En iyi gürültü tahmini: eps*(x, t) = -sqrt(1 - ab) * skor."""
    m, v = np.sqrt(ab[t]) * mu, ab[t] * sd**2 + 1 - ab[t]
    lg = np.log(w) - 0.5 * np.log(v) - 0.5 * (x[:, None] - m) ** 2 / v
    g = np.exp(lg - lg.max(1, keepdims=True))
    g /= g.sum(1, keepdims=True)
    return -np.sqrt(1 - ab[t]) * (g * (m - x[:, None]) / v).sum(1)


def ornekle(adim, eta, n=20000):
    """eta = 1: DDPM, eta = 0: DDIM (rastgelelik yok)."""
    r = np.random.default_rng(0)
    ts = np.linspace(T - 1, 0, adim).round().astype(int)
    x = r.normal(size=n)
    for k, t in enumerate(ts):
        onceki = ab[ts[k + 1]] if k + 1 < adim else 1.0
        e = gurultu(x, t)
        x0 = (x - np.sqrt(1 - ab[t]) * e) / np.sqrt(ab[t])
        s = eta * np.sqrt((1 - onceki) / (1 - ab[t]) * (1 - ab[t] / onceki))
        x = np.sqrt(onceki) * x0 + np.sqrt(np.maximum(1 - onceki - s**2, 0)) * e + s * r.normal(size=n)
    return x


r = np.random.default_rng(1)
k = r.random(20000) < w[0]
gercek = np.where(k, mu[0] + sd[0] * r.normal(size=20000), mu[1] + sd[1] * r.normal(size=20000))
w1 = lambda a, b: np.abs(np.sort(a) - np.sort(b)).mean()
kume = {}
for adim in (5, 10, 50, 1000):
    for ad, eta in (("DDPM", 1.0), ("DDIM", 0.0)):
        x = ornekle(adim, eta)
        kume[(ad, adim)] = x
        print(f"{ad}, {adim} adım: W1 = {w1(x, gercek):.3f}, sol tepenin payı = {(x < 0).mean():.3f}, sol tepenin sapması = {x[x < 0].std():.3f}")
r2 = np.random.default_rng(2)
k = r2.random(20000) < w[0]
print("iki gerçek örneklem arasında W1 =", w1(gercek, np.where(k, mu[0] + sd[0] * r2.normal(size=20000), mu[1] + sd[1] * r2.normal(size=20000))).round(3))

# %% Şekil 13.2
fig, eks = plt.subplots(1, 3, figsize=(12, 3.4))
g = np.linspace(-5, 5, 400)
for t, c in ((0, "#1F3A5F"), (200, "#2E7D32"), (500, "#E08E0B"), (999, "#C0392B")):
    m, v = np.sqrt(ab[t]) * mu, ab[t] * sd**2 + 1 - ab[t]
    eks[0].plot(g, (w * np.exp(-0.5 * (g[:, None] - m) ** 2 / v) / np.sqrt(2 * np.pi * v)).sum(1), color=c, label=f"t = {t + 1}")
eks[0].set_title("ileri süreç")
eks[0].legend(fontsize=8)
for ax, anahtar in ((eks[1], ("DDIM", 5)), (eks[2], ("DDIM", 50))):
    ax.hist(gercek, 80, range=(-4, 4), density=True, color="gray", alpha=0.5, label="veri")
    ax.hist(kume[anahtar], 80, range=(-4, 4), density=True, histtype="step", color="#C0392B", label=f"DDIM, {anahtar[1]} adım")
    ax.legend(fontsize=8)
sekil_kaydet(fig, "sekil_13_2_difuzyon.png")
