"""Bölüm 5.10 Uygulama
Kısım A — Rosenbrock "muz vadisi"nde optimizasyon yöntemlerinin yarışı (sıfırdan NumPy).
Kısım B — Modern bir eğitim döngüsü: AdamW + ısınma/kosinüs + gradyan kırpma (PyTorch).
"""
# %% Kısım A: Rosenbrock fonksiyonu f(x, y) = (1 - x)^2 + 100 (y - x^2)^2, minimum (1, 1)
import math

import numpy as np
import torch
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

from ortak import plt, sekil_kaydet


def rosen(w):
    x, y = w
    return (1 - x) ** 2 + 100 * (y - x**2) ** 2


def rosen_grad(w):
    x, y = w
    return np.array([-2 * (1 - x) - 400 * x * (y - x**2), 200 * (y - x**2)])


def calistir(yontem, eta, adim=20_000, w0=(-1.2, 1.0), beta=0.9, b2=0.999, tol=1e-3):
    w = np.array(w0, float)
    v, m, s = np.zeros(2), np.zeros(2), np.zeros(2)
    yol = [w.copy()]
    for t in range(1, adim + 1):
        g = rosen_grad(w)
        if yontem == "GD":
            w = w - eta * g
        elif yontem == "Momentum":
            v = beta * v + g
            w = w - eta * v
        elif yontem == "Adam":
            m = beta * m + (1 - beta) * g
            s = b2 * s + (1 - b2) * g**2
            w = w - eta * (m / (1 - beta**t)) / (np.sqrt(s / (1 - b2**t)) + 1e-8)
        yol.append(w.copy())
        if np.linalg.norm(w - 1) < tol:
            return np.array(yol), t
        if not np.isfinite(w).all() or np.abs(w).max() > 1e6:
            return np.array(yol), None
    return np.array(yol), None


yollar = {}
for ad, eta in (("GD", 0.001), ("GD", 0.002), ("Momentum", 0.0002), ("Momentum", 0.0005),
                ("Adam", 0.01), ("Adam", 0.02)):
    yol, t = calistir(ad, eta)
    yollar[(ad, eta)] = yol
    print(f"{ad:9s} eta = {eta:<7}: (1,1)'e 0.001 yakınlık için {t if t else '>20000 / ıraksadı'} adım;"
          f" son nokta {yol[-1].round(4)}")

# Şekil 5.6
a, b = np.meshgrid(np.linspace(-1.6, 1.6, 400), np.linspace(-0.6, 1.8, 400))
fig, ax = plt.subplots(figsize=(7, 4.4))
ax.contour(a, b, (1 - a) ** 2 + 100 * (b - a**2) ** 2, levels=np.geomspace(0.05, 800, 18),
           colors="0.75", linewidths=0.8)
for (ad, eta), renk in ((("GD", 0.002), "C0"), (("Momentum", 0.0005), "C3"), (("Adam", 0.02), "C2")):
    y = yollar[(ad, eta)]
    ax.plot(y[:3000, 0], y[:3000, 1], "-", lw=1.5, color=renk, label=f"{ad}")
ax.plot(-1.2, 1.0, "ko")
ax.plot(1, 1, "k*", ms=13)
ax.set_xlabel("$x$")
ax.set_ylabel("$y$")
ax.legend()
ax.set_title("Rosenbrock vadisinde ilk 3000 adım")
sekil_kaydet(fig, "sekil_5_6_rosenbrock.png")

# %% Kısım B: iki ay (make_moons) verisinde küçük bir sinir ağı
X, y = make_moons(n_samples=2000, noise=0.25, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0)
X_tr, X_te = torch.tensor(X_tr, dtype=torch.float32), torch.tensor(X_te, dtype=torch.float32)
y_tr, y_te = torch.tensor(y_tr, dtype=torch.float32), torch.tensor(y_te, dtype=torch.float32)


def model_kur():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(2, 32), torch.nn.ReLU(),
                               torch.nn.Linear(32, 32), torch.nn.ReLU(),
                               torch.nn.Linear(32, 1))


def egit(optimizer_adi, lr, epok=60, B=64, isinma=50, kirp=1.0):
    model = model_kur()
    if optimizer_adi == "SGD":
        opt = torch.optim.SGD(model.parameters(), lr=lr)
    elif optimizer_adi == "SGD+momentum":
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    adim_epok = math.ceil(len(X_tr) / B)
    toplam = epok * adim_epok
    takvim = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: t / isinma if t < isinma else 0.5 * (1 + math.cos(math.pi * (t - isinma) / (toplam - isinma))))
    kayip_fn = torch.nn.BCEWithLogitsLoss()
    g = torch.Generator().manual_seed(0)
    for _ in range(epok):
        sira = torch.randperm(len(X_tr), generator=g)
        for bas in range(0, len(X_tr), B):
            i = sira[bas:bas + B]
            opt.zero_grad()
            kayip = kayip_fn(model(X_tr[i]).squeeze(1), y_tr[i])
            kayip.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), kirp)
            opt.step()
            takvim.step()
    with torch.no_grad():
        egitim_kaybi = kayip_fn(model(X_tr).squeeze(1), y_tr).item()
        dogruluk = ((model(X_te).squeeze(1) > 0).float() == y_te).float().mean().item()
    return egitim_kaybi, dogruluk


for ad, lr in (("SGD", 0.05), ("SGD+momentum", 0.05), ("AdamW", 0.01)):
    kayip, dog = egit(ad, lr)
    print(f"{ad:13s} (lr={lr}): eğitim kaybı = {kayip:.4f}, test doğruluğu = {dog:.3f}")
