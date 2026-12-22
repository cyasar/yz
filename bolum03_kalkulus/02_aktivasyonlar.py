"""Örnek 3.2 ve Şekil 3.2 — aktivasyon fonksiyonları ve türevleri, kaybolan gradyan."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEKIL = Path(__file__).resolve().parents[2] / "kitap" / "sekiller"

sigmoid = lambda z: 1 / (1 + np.exp(-z))
for z in (0, 1, 2, 5, 10):
    s = sigmoid(z)
    print(f"z = {z:2d}: σ = {s:.4f}, σ' = σ(1-σ) = {s*(1-s):.6f}, tanh' = {1-np.tanh(z)**2:.6f}")

# Sayısal kontrol
z, d = 1.0, 1e-6
print("sayısal σ'(1):", (sigmoid(z + d) - sigmoid(z - d)) / (2 * d))

# Kaybolan gradyan: 10 ve 20 katman boyunca en iyi durumda 0,25 çarpanı
for n in (5, 10, 20):
    print(f"{n} katman: 0,25^{n} = {0.25**n:.3e}")

z = np.linspace(-6, 6, 400)
fig, eksen = plt.subplots(1, 3, figsize=(11, 3.2))
s = sigmoid(z)
for ax, (ad, f, df) in zip(eksen, [("Sigmoid", s, s * (1 - s)),
                                   ("tanh", np.tanh(z), 1 - np.tanh(z) ** 2),
                                   ("ReLU", np.maximum(0, z), (z > 0).astype(float))]):
    ax.plot(z, f, color="#1f77b4", lw=2, label=ad)
    ax.plot(z, df, color="#d62728", lw=2, ls="--", label="türevi")
    ax.set_title(ad); ax.grid(alpha=0.3); ax.legend(fontsize=9)
    ax.axhline(0, color="k", lw=0.5); ax.axvline(0, color="k", lw=0.5)
fig.tight_layout(); fig.savefig(SEKIL / "sekil_3_2_aktivasyon.png", dpi=200)
