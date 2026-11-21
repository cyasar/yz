"""Örnek 7.1 — Basit doğrusal regresyonun kapalı form çözümü (sıfırdan NumPy)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ortak import SEKIL_DIZINI, calisma_saati as x, r_kare, sinav_notu as y

x_ort, y_ort = x.mean(), y.mean()
Sxy = np.sum((x - x_ort) * (y - y_ort))
Sxx = np.sum((x - x_ort) ** 2)

beta1 = Sxy / Sxx
beta0 = y_ort - beta1 * x_ort
y_sapka = beta0 + beta1 * x
artik = y - y_sapka

print(f"x_ort = {x_ort}, y_ort = {y_ort}")
print(f"Sxy = {Sxy}, Sxx = {Sxx}")
print(f"beta1 = {beta1:.4f}, beta0 = {beta0:.4f}")
print("tahminler:", y_sapka)
print("artıklar :", artik)
print(f"SSE = {np.sum(artik**2):.4f}, SST = {np.sum((y-y_ort)**2):.4f}")
print(f"R^2 = {r_kare(y, y_sapka):.4f}")
print(f"7 saat çalışan öğrenci için tahmin: {beta0 + beta1*7:.2f}")

# Şekil 7.1: Veri, uydurulan doğru ve artıklar
SEKIL_DIZINI.mkdir(parents=True, exist_ok=True)
fig, ax = plt.subplots(figsize=(6, 4))
xs = np.linspace(0, 12, 100)
ax.plot(xs, beta0 + beta1 * xs, color="#1f77b4", lw=2,
        label=rf"$\hat y = {beta0:.1f} + {beta1:.2f}\,x$")
for xi, yi, yh in zip(x, y, y_sapka):
    ax.plot([xi, xi], [yi, yh], color="#d62728", ls="--", lw=1)
ax.scatter(x, y, color="black", zorder=3, label="Gözlemler")
ax.set_xlabel("Haftalık çalışma saati ($x$)")
ax.set_ylabel("Sınav notu ($y$)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(SEKIL_DIZINI / "sekil_7_1_basit_regresyon.png", dpi=200)
