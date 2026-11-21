"""Örnek 4.3–4.5 ve Şekil 4.1 — beklenen değer, varyans ve temel dağılımlar."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

SEKIL = Path(__file__).resolve().parents[2] / "kitap" / "sekiller"

# Örnek 4.3: zar
yuz = np.arange(1, 7)
E = yuz.mean(); V = ((yuz - E) ** 2).mean()
print(f"zar: E = {E}, Var = {V:.4f} (35/12 = {35/12:.4f}), std = {np.sqrt(V):.4f}")
rng = np.random.default_rng(1)
for n in (10, 1000, 100000):
    print(f"  {n} atış ortalaması: {rng.integers(1, 7, n).mean():.4f}")

# Örnek 4.4: 10 soruluk test, şans ile (p = 0,25)
B = stats.binom(10, 0.25)
print(f"binom: E = {B.mean()}, Var = {B.var()}, P(X=0) = {B.pmf(0):.4f}, P(X=2) = {B.pmf(2):.4f}, "
      f"P(X>=5) = {B.sf(4):.4f}, P(X>=7) = {B.sf(6):.6f}")

# Örnek 4.5: normal dağılım, notlar N(70, 10^2)
N = stats.norm(70, 10)
print(f"normal: P(X>85) = {N.sf(85):.4f}, P(60<X<80) = {N.cdf(80)-N.cdf(60):.4f}, "
      f"P(50<X<90) = {N.cdf(90)-N.cdf(50):.4f}, üst %10 sınırı = {N.ppf(0.9):.2f}")

# Fizik: Poisson, ortalama 3 sayım/s
P = stats.poisson(3)
print(f"poisson: P(0) = {P.pmf(0):.4f}, P(3) = {P.pmf(3):.4f}, P(X>=6) = {P.sf(5):.4f}")

# Şekil 4.1
fig, eksen = plt.subplots(1, 4, figsize=(13, 3))
k = np.arange(0, 11)
eksen[0].bar(k, B.pmf(k), color="#1f77b4"); eksen[0].set_title("Binom (n = 10, p = 0,25)")
k = np.arange(0, 12)
eksen[1].bar(k, P.pmf(k), color="#2ca02c"); eksen[1].set_title("Poisson (λ = 3)")
x = np.linspace(30, 110, 300)
eksen[2].plot(x, N.pdf(x), color="#d62728", lw=2); eksen[2].set_title("Normal (μ = 70, σ = 10)")
eksen[2].fill_between(x, N.pdf(x), where=(x > 60) & (x < 80), alpha=0.3, color="#d62728")
x = np.linspace(0, 5, 300)
eksen[3].plot(x, stats.expon(scale=1).pdf(x), color="#9467bd", lw=2); eksen[3].set_title("Üstel (λ = 1)")
for ax in eksen:
    ax.grid(alpha=0.3)
fig.tight_layout(); SEKIL.mkdir(parents=True, exist_ok=True)
fig.savefig(SEKIL / "sekil_4_1_dagilimlar.png", dpi=200)
