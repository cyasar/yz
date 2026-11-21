"""Örnek 3.1 ve Şekil 3.1 — düşen topun anlık hızı: türevin sayısal yaklaşımı."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEKIL = Path(__file__).resolve().parents[2] / "kitap" / "sekiller"


def h(t):
    """80 m yükseklikten bırakılan topun t saniye sonraki yüksekliği (g = 10 m/s²)."""
    return 80 - 5 * t ** 2


t0 = 2.0
print("  Δt   | ileri fark | merkezî fark | ileri hata")
for dt in (1, 0.1, 0.01, 0.001):
    ileri = (h(t0 + dt) - h(t0)) / dt
    merkez = (h(t0 + dt) - h(t0 - dt)) / (2 * dt)
    print(f"{dt:6g} | {ileri:10.4f} | {merkez:12.4f} | {ileri + 20:9.4f}")

# Çok küçük adımda yuvarlama hatası: f(x) = sin x, x = 1
print("\nsin'in türevi x=1'de (gerçek cos 1 = %.10f)" % np.cos(1))
for dt in (1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12):
    ileri = (np.sin(1 + dt) - np.sin(1)) / dt
    merkez = (np.sin(1 + dt) - np.sin(1 - dt)) / (2 * dt)
    print(f"{dt:7.0e} | ileri hata {abs(ileri - np.cos(1)):.2e} | merkezî hata {abs(merkez - np.cos(1)):.2e}")

# Şekil 3.1: kesenlerin teğete yaklaşması
t = np.linspace(0, 4, 200)
fig, ax = plt.subplots(figsize=(6.2, 4.2))
ax.plot(t, h(t), "k", lw=2, label="h(t) = 80 − 5t²")
renkler = ["#9ecae1", "#4292c6", "#08519c"]
for dt, r in zip((1.5, 0.8, 0.3), renkler):
    egim = (h(t0 + dt) - h(t0)) / dt
    ax.plot(t, h(t0) + egim * (t - t0), color=r, lw=1.2, ls="--",
            label=f"kesen, Δt = {dt}: eğim {egim:.1f}".replace(".", ","))
ax.plot(t, h(t0) - 20 * (t - t0), color="#d62728", lw=2, label="teğet: eğim −20 (anlık hız)")
ax.scatter([t0], [h(t0)], color="#d62728", zorder=5)
ax.set_xlim(0, 4); ax.set_ylim(0, 100)
ax.set_xlabel("Zaman t (s)"); ax.set_ylabel("Yükseklik h (m)")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); SEKIL.mkdir(parents=True, exist_ok=True)
fig.savefig(SEKIL / "sekil_3_1_turev.png", dpi=200)
