"""Bölüm 3.9 uygulaması ve Şekil 3.6 — kendi otomatik türev kütüphanemizle XOR öğrenme."""
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from otodiff import Deger

SEKIL = Path(__file__).resolve().parents[2] / "kitap" / "sekiller"
random.seed(3)

# Veri: XOR
X = [(0, 0), (0, 1), (1, 0), (1, 1)]
Y = [0, 1, 1, 0]

# Ağ: 2 girdi -> 3 gizli nöron (tanh) -> 1 çıktı (sigmoid)
H = 3
W1 = [[Deger(random.uniform(-1, 1)) for _ in range(2)] for _ in range(H)]
b1 = [Deger(0.0) for _ in range(H)]
W2 = [Deger(random.uniform(-1, 1)) for _ in range(H)]
b2 = Deger(0.0)
parametreler = [p for satir in W1 for p in satir] + b1 + W2 + [b2]
print("parametre sayısı:", len(parametreler))


def ileri(x):
    h = [(W1[j][0] * x[0] + W1[j][1] * x[1] + b1[j]).tanh() for j in range(H)]
    z = sum((W2[j] * h[j] for j in range(H)), b2)
    return z.sigmoid()


def kayip():
    toplam = Deger(0.0)
    for x, y in zip(X, Y):
        p = ileri(x)
        toplam = toplam + (-(y * p.log() + (1 - y) * (1 - p).log()))
    return toplam * (1 / len(X))


eta, kayitlar = 0.5, []
for adim in range(2001):
    L = kayip()
    for p in parametreler:
        p.grad = 0.0                   # eski türevleri sıfırla
    L.geri()                           # otomatik türev
    for p in parametreler:
        p.veri -= eta * p.grad         # gradyan inişi
    kayitlar.append(L.veri)
    if adim in (0, 100, 500, 1000, 2000):
        tahmin = [round(ileri(x).veri, 3) for x in X]
        print(f"adım {adim:4d}: kayıp = {L.veri:.4f}, tahminler = {tahmin}")

fig, eksen = plt.subplots(1, 2, figsize=(10, 3.8))
eksen[0].plot(kayitlar, color="#1f77b4")
eksen[0].set_xlabel("Adım"); eksen[0].set_ylabel("Kayıp (çapraz entropi)"); eksen[0].grid(alpha=0.3)
g = np.linspace(-0.3, 1.3, 120)
Z = np.array([[ileri((a, c)).veri for a in g] for c in g])
cs = eksen[1].contourf(g, g, Z, levels=20, cmap="RdBu_r", alpha=0.8)
eksen[1].contour(g, g, Z, levels=[0.5], colors="k", linewidths=1.5)
for (a, c), y in zip(X, Y):
    eksen[1].scatter(a, c, s=120, c="white" if y == 0 else "black", edgecolors="k", zorder=3)
eksen[1].set_xlabel("x₁"); eksen[1].set_ylabel("x₂"); eksen[1].set_aspect("equal")
fig.colorbar(cs, ax=eksen[1], label="Çıktı olasılığı")
fig.tight_layout(); fig.savefig(SEKIL / "sekil_3_6_xor.png", dpi=200)
