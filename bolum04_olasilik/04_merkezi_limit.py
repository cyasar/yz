"""Şekil 4.3 ve Örnek 4.7 — merkezî limit teoremi ve Monte Carlo ile π kestirimi."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEKIL = Path(__file__).resolve().parents[2] / "kitap" / "sekiller"
rng = np.random.default_rng(42)

fig, eksen = plt.subplots(1, 4, figsize=(13, 3))
for ax, n in zip(eksen, (1, 2, 10, 30)):
    ort = rng.integers(1, 7, size=(100_000, n)).mean(axis=1)
    kutular = np.arange(1 - 0.5 / n, 6 + 0.5 / n + 1e-9, 1 / n)   # ortalamalar 1/n adımlı değerler alır
    ax.hist(ort, bins=kutular, density=True, color="#1f77b4", alpha=0.8, rwidth=0.85 if n <= 2 else 1)
    if n >= 10:
        s = np.sqrt(35 / 12 / n)
        x = np.linspace(0.5, 6.5, 300)
        ax.plot(x, np.exp(-(x - 3.5) ** 2 / (2 * s * s)) / (s * np.sqrt(2 * np.pi)), "r", lw=1.5)
    ax.set_title(f"{n} zarın ortalaması"); ax.set_xlim(0.4, 6.6); ax.grid(alpha=0.3)
    print(f"n = {n:2d}: ortalamaların std'si = {ort.std():.4f}, kuram = {np.sqrt(35/12/n):.4f}")
fig.tight_layout(); fig.savefig(SEKIL / "sekil_4_3_merkezi_limit.png", dpi=200)

# Örnek 4.7: Monte Carlo ile π
rng = np.random.default_rng(42)   # kitaptaki tablo bu tohumla üretildi
for n in (100, 10_000, 1_000_000):
    x, y = rng.random(n), rng.random(n)
    tahmin = 4 * np.mean(x * x + y * y <= 1)
    print(f"n = {n:>9,d}: π ≈ {tahmin:.4f}, hata = {abs(tahmin - np.pi):.4f}, "
          f"beklenen hata ölçeği ≈ {4 * np.sqrt(np.pi / 4 * (1 - np.pi / 4) / n):.4f}")
