"""Örnek 4.8–4.10 ve Şekil 4.4 — en çok olabilirlik, MAP ve Bayesçi güncelleme."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

SEKIL = Path(__file__).resolve().parents[2] / "kitap" / "sekiller"

# Örnek 4.8: 10 atış, 7 tura
n, k = 10, 7
p = np.linspace(0.001, 0.999, 999)
olab = p ** k * (1 - p) ** (n - k)
logolab = k * np.log(p) + (n - k) * np.log(1 - p)
print("MLE (ızgara):", p[np.argmax(logolab)], " formül k/n =", k / n)
for pp in (0.5, 0.6, 0.7, 0.8):
    print(f"  p = {pp}: olabilirlik = {pp**k*(1-pp)**(n-k):.6f}, log = {k*np.log(pp)+(n-k)*np.log(1-pp):.4f}")

# Örnek 4.9: normal dağılım MLE (ölçümler)
olcum = np.array([9.79, 9.83, 9.81, 9.77, 9.85, 9.80])   # g ölçümleri (m/s²)
mu = olcum.mean()
print(f"normal MLE: μ = {mu:.4f}, σ²(1/n) = {olcum.var():.6f}, s²(1/(n-1)) = {olcum.var(ddof=1):.6f}, "
      f"σ = {olcum.std():.4f}, s = {olcum.std(ddof=1):.4f}")

# Örnek 4.10: MAP ve Bayesçi güncelleme, önsel Beta(2, 2)
a, b = 2, 2
for nn, kk in ((10, 7), (3, 3), (100, 70)):
    mle = kk / nn
    map_ = (kk + a - 1) / (nn + a + b - 2)
    ort = (kk + a) / (nn + a + b)
    post = stats.beta(a + kk, b + nn - kk)
    alt, ust = post.ppf([0.025, 0.975])
    print(f"n={nn}, k={kk}: MLE = {mle:.3f}, MAP = {map_:.3f}, sonsal ort. = {ort:.3f}, %95 aralık = [{alt:.3f}, {ust:.3f}]")

fig, eksen = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, (nn, kk) in zip(eksen, ((3, 3), (100, 70))):
    onsel = stats.beta(a, b).pdf(p)
    ol = stats.beta(kk + 1, nn - kk + 1).pdf(p)      # olabilirlik (alanı 1'e ölçeklenmiş)
    sonsal = stats.beta(a + kk, b + nn - kk).pdf(p)
    ax.plot(p, onsel, "--", color="#7f7f7f", label="önsel Beta(2, 2)")
    ax.plot(p, ol, color="#1f77b4", label="olabilirlik (ölçekli)")
    ax.plot(p, sonsal, color="#d62728", lw=2, label="sonsal")
    ax.set_title(f"{nn} atış, {kk} tura"); ax.set_xlabel("p (tura olasılığı)")
    ax.legend(fontsize=8, loc="upper left"); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(SEKIL / "sekil_4_4_onsel_sonsal.png", dpi=200)
