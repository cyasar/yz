"""Örnek Problem 9.5 (kalabalığın oyu), 9.6 (ilişkili modellerin ortalaması), 9.7 (torba dışı) ve Şekil 9.2."""
# %% Örnek 9.5: bağımsız üyelerin çoğunluk oyu
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binom

from ortak import sekil_kaydet

cogunluk = lambda n, p: binom.sf(n // 2, n, p)
for p in (0.6, 0.5, 0.45):
    print(f"p = {p}:", [f"n = {n}: {cogunluk(n, p):.3f}" for n in (1, 3, 11, 101)])

# %% Örnek 9.6: rho * s2 + (1 - rho) / B * s2
for rho in (0.0, 0.3, 0.7):
    print(f"rho = {rho}:", [round(rho + (1 - rho) / B, 4) for B in (1, 10, 100, 1000)])
r = np.random.default_rng(0)
B, rho = 10, 0.3
ortak, ayri = r.normal(size=(200000, 1)), r.normal(size=(200000, B))
print("simülasyon (rho = 0.3, B = 10):", (np.sqrt(rho) * ortak + np.sqrt(1 - rho) * ayri).mean(axis=1).var().round(4))

# %% Örnek 9.7: torbaya hiç girmeme olasılığı
for n in (5, 100, 1000):
    print(f"n = {n}: (1 - 1/n)^n = {(1 - 1 / n) ** n:.4f}")
print(f"1/e = {np.exp(-1):.4f}")

# %% Şekil 9.2
fig, eks = plt.subplots(1, 2, figsize=(10, 3.9))
n = np.arange(1, 102, 2)
for p, c in ((0.6, "#1F3A5F"), (0.55, "#2E7D32"), (0.45, "#C0392B")):
    eks[0].plot(n, cogunluk(n, p), color=c, label=f"tek üye p = {p}".replace(".", ","))
eks[0].set(xlabel="üye sayısı", ylabel="çoğunluğun doğru olma olasılığı", ylim=(0, 1))
Bs = np.arange(1, 101)
for q, c in ((0.0, "#2E7D32"), (0.3, "#1F3A5F"), (0.7, "#C0392B")):
    eks[1].plot(Bs, q + (1 - q) / Bs, color=c, label=f"ρ = {q}".replace(".", ","))
eks[1].set(xlabel="model sayısı B", ylabel="ortalamanın varyansı / σ²", ylim=(0, 1.05))
for ax in eks:
    ax.legend()
    ax.grid(alpha=0.3)
sekil_kaydet(fig, "sekil_9_2_topluluk.png")
