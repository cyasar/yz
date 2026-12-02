"""Bölüm 14 alıştırmalarının cevaplarını kontrol eden betik (önce kendiniz çözün!)."""
# %% Alıştırmalar
import numpy as np

g = 0.8
print("14.1:", 1 + g * 0 + g**2 * 5, 2 / (1 - g))
V = 0.0
print("14.2: V = r/(1-g) =", 3 / (1 - 0.5), " iki yineleme:", 3, 3 + 0.5 * 3)
print("14.3:", 1.0 + 0.2 * (-1 + 0.9 * 4 - 1.0))
p = 1 / (1 + np.exp(-1.0))
print("14.4: p =", p.round(4), " yön =", ((1 - p) * 3).round(4))
print("14.5:", min(1.4 * 2, 1.2 * 2), min(0.7 * -1, 0.8 * -1))
v = {(): 0, (0,): 6, (1,): 2, (0, 1): 12}
print("14.6:", 0.5 * (6 + (12 - 2)), 0.5 * (2 + (12 - 6)))
w, x, m = np.array([2.0, -1.0]), np.array([3.0, 4.0]), np.array([1.0, 2.0])
print("14.7:", (w * (x - m)).tolist(), (w * (x - m)).sum())
for p in (0.4, 0.1):
    print("14.8: FPR =", round(p / (1 - p) * (1 - 0.75) / 0.75 * 0.9, 4))
print("14.9: düşüş =", 0.1 * (1 + 3 + 2))
print("14.10: sıra =", int(np.ceil(20 * 0.9)))
print("14.11:", 1 - 0.5 * (0.2 + 0.1), abs(0.9 - 0.8) * 0.6 + abs(0.6 - 0.7) * 0.4)
