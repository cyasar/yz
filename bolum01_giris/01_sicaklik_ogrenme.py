"""Örnek 1.3 — Bilgisayar, Celsius'tan Fahrenheit'a dönüşüm kuralını veriden öğreniyor.

Gerçek kural F = 1,8 C + 32'dir; ama modele bu kuralı söylemiyoruz.
Model yalnızca ölçüm çiftlerini görüyor ve w, b sayılarını gradyan inişiyle buluyor.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEKIL = Path(__file__).resolve().parents[2] / "kitap" / "sekiller"

# Bir öğrencinin termometrelerle yaptığı ölçümler (küçük ölçüm hataları var)
C = np.array([-10, 0, 10, 20, 30, 40], dtype=float)
F = np.array([14.2, 31.8, 50.3, 67.9, 86.1, 103.8])

w, b = 0.0, 0.0        # model: F_tahmin = w*C + b, başlangıçta hiçbir şey bilmiyor
eta = 0.001            # öğrenme oranı
n = len(C)
kayit = []
for adim in range(1, 20001):
    tahmin = w * C + b
    hata = tahmin - F
    mse = np.mean(hata ** 2)
    dw = (2 / n) * np.sum(hata * C)
    db = (2 / n) * np.sum(hata)
    w -= eta * dw
    b -= eta * db
    if adim in (1, 2, 3, 10, 100, 1000, 5000, 20000):
        kayit.append((adim, w, b, np.mean((w * C + b - F) ** 2)))

print("Adım |    w    |    b    |   MSE")
for a, ww, bb, m in kayit:
    print(f"{a:5d} | {ww:7.4f} | {bb:7.3f} | {m:9.3f}")

# Karşılaştırma: kapalı form (Bölüm 7)
X = np.column_stack([np.ones(n), C])
b_ekk, w_ekk = np.linalg.lstsq(X, F, rcond=None)[0]
print(f"En küçük kareler: w = {w_ekk:.4f}, b = {b_ekk:.3f}")
print(f"25 °C için model: {w*25+b:.2f} °F (gerçek 77,00 °F)")
print(f"-40 °C için model: {w*-40+b:.2f} °F (gerçek -40,00 °F)")

SEKIL.mkdir(parents=True, exist_ok=True)
fig, ax = plt.subplots(figsize=(6, 4))
cs = np.linspace(-20, 50, 100)
ax.plot(cs, 1.8 * cs + 32, "k--", lw=1, label="Gerçek kural: F = 1,8C + 32")
ax.plot(cs, w * cs + b, color="#1f77b4", lw=2, label=f"Öğrenilen: F = {w:.3f}C + {b:.2f}".replace(".", ","))
ax.scatter(C, F, color="#d62728", zorder=3, label="Ölçümler")
ax.set_xlabel("Sıcaklık (°C)")
ax.set_ylabel("Sıcaklık (°F)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(SEKIL / "sekil_1_2_sicaklik.png", dpi=200)
