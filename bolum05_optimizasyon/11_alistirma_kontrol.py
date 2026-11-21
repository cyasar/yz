"""Bölüm 5 alıştırmalarının cevaplarını kontrol eden betik (önce kendiniz çözün!)."""
# %% 5.1 Soğuk kahve fiyatı: q = 600 - 4p, maliyet 50 TL
import math

import numpy as np
from scipy.optimize import minimize_scalar

p = minimize_scalar(lambda p: -(p - 50) * (600 - 4 * p), bounds=(50, 150), method="bounded").x
print(f"5.1: p* = {p:.2f} TL, satış = {600 - 4 * p:.0f}, kâr = {(p - 50) * (600 - 4 * p):.0f} TL")

# %% 5.2 f = 3 w1^2 + 4 w1 w2 + w2^2
H = np.array([[6.0, 4.0], [4.0, 2.0]])
print("5.2: özdeğerler =", np.linalg.eigvalsh(H).round(3), " det =", round(np.linalg.det(H), 3))

# %% 5.3 f = 2 w1^2 + 50 w2^2
l1, l2 = 4.0, 100.0
print(f"5.3: eta sınırı = {2 / l2}, en iyi eta = {2 / (l1 + l2):.5f}, oran = {(l2 / l1 - 1) / (l2 / l1 + 1):.4f}")

# %% 5.4 Örnek 5.5'in ikinci adımı
x = np.array([4.0, 8.0, 10.0, 6.0])
y = np.array([170.0, 330.0, 390.0, 250.0])
w, b = 4.36, 0.57
e = w * x + b - y
dw, db = 2 / 4 * np.sum(e * x), 2 / 4 * np.sum(e)
w2, b2 = w - 0.001 * dw, b - 0.001 * db
print(f"5.4: dJ/dw = {dw:.2f}, dJ/db = {db:.2f}, w = {w2:.4f}, b = {b2:.4f}, "
      f"kayıp = {np.mean((w2 * x + b2 - y) ** 2):.2f}")

# %% 5.6 Adam, f(w) = w^2, w0 = 1, eta = 0.1
w, m, v = 1.0, 0.0, 0.0
for t in (1, 2, 3):
    g = 2 * w
    m = 0.9 * m + 0.1 * g
    v = 0.999 * v + 0.001 * g * g
    w = w - 0.1 * (m / (1 - 0.9**t)) / (math.sqrt(v / (1 - 0.999**t)) + 1e-8)
    print(f"5.6: t={t}: g = {g:.4f}, w = {w:.5f}")


# %% 5.7 Takvim: eta_max = 6e-4, eta_min = 6e-5, ısınma 1000, toplam 50000
def takvim(t, emax=6e-4, emin=6e-5, W=1000, T=50000):
    if t < W:
        return emax * t / W
    return emin + 0.5 * (emax - emin) * (1 + math.cos(math.pi * (t - W) / (T - W)))


for t in (250, 1000, 13250, 25500, 50000):
    print(f"5.7: t = {t}: eta = {takvim(t):.3e}")

# %% 5.8 Fermat ilkesi: a = b = 1 m, d = 2 m, v1 = 1, v2 = 0.75
a, b_, d, v1, v2 = 1.0, 1.0, 2.0, 1.0, 0.75


def sure(x):
    return math.hypot(a, x) / v1 + math.hypot(b_, d - x) / v2


def sure_turev(x):
    return x / (v1 * math.hypot(a, x)) - (d - x) / (v2 * math.hypot(b_, d - x))


x = 1.0
for _ in range(2000):
    x -= 0.1 * sure_turev(x)
s1, s2 = x / math.hypot(a, x), (d - x) / math.hypot(b_, d - x)
print(f"5.8: x* = {x:.4f} m, süre = {sure(x):.4f}, sin1/v1 = {s1 / v1:.4f}, sin2/v2 = {s2 / v2:.4f}")

# %% 5.9 min (w-3)^2, w <= c
for c in (2.0, 5.0):
    w = min(3.0, c)
    mu = max(0.0, 2 * (3 - c))
    print(f"5.9: c = {c}: w* = {w}, mu = {mu}")
