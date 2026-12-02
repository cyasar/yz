"""Bölüm 9 alıştırmalarının cevaplarını kontrol eden betik (önce kendiniz çözün!)."""
# %% 9.1 Bilgi kazancı
import numpy as np
from scipy.stats import binom

H = lambda *s: float(-sum(p * np.log2(p) for p in np.array(s) / sum(s) if p > 0))
G = lambda *s: float(1 - sum((np.array(s) / sum(s)) ** 2))
print(f"9.1: kök entropi = {H(8, 4):.3f}, A kazancı = {H(8, 4) - 0.5 * H(6, 0) - 0.5 * H(2, 4):.3f}, "
      f"B kazancı = {H(8, 4) - 8 / 12 * H(6, 2) - 4 / 12 * H(2, 2):.3f}")

# %% 9.2 Yanlış sınıflandırma oranı ile Gini
for ad, sol, sag in (("A", (300, 100), (100, 300)), ("B", (200, 400), (200, 0))):
    n = [sum(sol), sum(sag)]
    print(f"9.2 {ad}: yanlış oranı = {(min(sol) + min(sag)) / 800:.3f}, Gini = {(n[0] * G(*sol) + n[1] * G(*sag)) / 800:.4f}")

# %% 9.3 Regresyon ağacı
x, y = np.array([1, 2, 3, 4, 5]), np.array([2.0, 3, 10, 11, 12])
sse = lambda v: ((v - v.mean()) ** 2).sum()
for e in (1.5, 2.5, 3.5, 4.5):
    print(f"9.3 eşik {e}: SSE = {sse(y[x <= e]) + sse(y[x > e]):.3f}")

# %% 9.4 Budama
yaprak, hata = np.array([1, 3, 5, 9]), np.array([0.30, 0.18, 0.14, 0.12])
print("9.4: geçiş alfaları =", ((hata[:-1] - hata[1:]) / (yaprak[1:] - yaprak[:-1])).round(4),
      " alfa = 0.03 için yaprak =", yaprak[(hata + 0.03 * yaprak).argmin()])

# %% 9.5 Çoğunluk oyu ve 9.6 varyans
print(f"9.5: n = 5, p = 0.7: {binom.sf(2, 5, 0.7):.4f}")
print("9.6:", [round(0.5 * 4 + 0.5 * 4 / B, 3) for B in (1, 25, 100)], " sınır = 2.0")

# %% 9.7 Torba dışı
print(f"9.7: n = 10: {(1 - 0.1) ** 10:.4f}; 500 ağaçta beklenen torba dışı oy = {500 * (1 - 0.1) ** 10:.1f}")

# %% 9.8 AdaBoost
for e in (0.1, 0.3, 0.5):
    print(f"9.8: hata {e}: alfa = {0.5 * np.log((1 - e) / e):.4f}")

# %% 9.9 Gradyan artırma
x, y = np.array([1.0, 2, 3]), np.array([2.0, 4, 9])
F = np.full(3, 5.0)
r = y - F
for e in (1.5, 2.5):
    print(f"9.9 eşik {e}: yapraklar = {r[x <= e].mean():.2f}, {r[x > e].mean():.2f}, SSE = {sse(r[x <= e]) + sse(r[x > e]):.2f}")
F = F + 0.1 * np.where(x <= 2.5, r[:2].mean(), r[2])
print("9.9: F1 =", F, f" MSE = {np.mean(r ** 2):.4f} -> {np.mean((y - F) ** 2):.4f}")

# %% 9.10 İkinci derece kazanç
gl, hl, gs, hs = -6.0, 3.0, 4.0, 2.0
for lam in (0, 1):
    k = 0.5 * (gl**2 / (hl + lam) + gs**2 / (hs + lam) - (gl + gs) ** 2 / (hl + hs + lam))
    print(f"9.10 lambda = {lam}: kazanç = {k:.3f}, yapraklar = {-gl / (hl + lam):.3f}, {-gs / (hs + lam):.3f}")
