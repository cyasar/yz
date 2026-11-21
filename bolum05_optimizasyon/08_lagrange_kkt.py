"""Örnek Problem 5.12 — Sabit hesaplama bütçesinde model boyutu ve veri miktarı (Lagrange).
Örnek Problem 5.13 — Eşitsizlik kısıtı ve KKT koşulları.

5.12 (basitleştirilmiş ölçekleme yasası):
    L(N, D) = 1.7 + 2/N + 40/D     N: parametre (milyar), D: token (milyar)
    kısıt: N * D = 2000   (C = 6 N D = 1.2e22 FLOP)
"""
# %% 1) Lagrange çözümü
import numpy as np
from scipy.optimize import minimize

A, B, E, K = 2.0, 40.0, 1.7, 2000.0


def kayip(N, D):
    return E + A / N + B / D


# A/N = B/D  ve  N*D = K  =>  N = sqrt(K*A/B), D = sqrt(K*B/A)
N_y, D_y = np.sqrt(K * A / B), np.sqrt(K * B / A)
lam = A / (N_y**2 * D_y)
print(f"Lagrange: N* = {N_y:.2f} milyar parametre, D* = {D_y:.1f} milyar token, "
      f"D/N = {D_y / N_y:.0f}, L* = {kayip(N_y, D_y):.3f}, lambda = {lam:.1e}")
print(f"Hesaplama: C = 6*N*D = {6 * N_y * 1e9 * D_y * 1e9:.2e} FLOP")

# %% 2) Aynı bütçeyle başka seçenekler
for N in (2, 5, 10, 20, 50):
    D = K / N
    print(f"N = {N:3d}, D = {D:6.0f}: L = {kayip(N, D):.3f}")

# %% 3) SciPy ile sayısal doğrulama (kısıtlı optimizasyon)
sonuc = minimize(lambda z: kayip(*z), x0=[1.0, 100.0], method="SLSQP",
                 constraints=[{"type": "eq", "fun": lambda z: z[0] * z[1] - K}],
                 bounds=[(0.01, None), (0.01, None)])
print("SciPy SLSQP:", sonuc.x.round(3), "L =", round(sonuc.fun, 4))

# %% 4) Örnek 5.13: min (w1-2)^2 + (w2-2)^2,  kısıt: w1 + w2 <= s
for s in (2.0, 5.0):
    if s < 4:      # kısıt etkin: w1 = w2 = s/2, mu = 2(2 - s/2)
        w, mu = np.array([s / 2, s / 2]), 2 * (2 - s / 2)
    else:          # kısıt etkin değil: serbest minimum, mu = 0
        w, mu = np.array([2.0, 2.0]), 0.0
    sc = minimize(lambda z: (z[0] - 2) ** 2 + (z[1] - 2) ** 2, x0=[0.0, 0.0], method="SLSQP",
                  constraints=[{"type": "ineq", "fun": lambda z, s=s: s - z[0] - z[1]}])
    print(f"s = {s}: KKT çözümü w = {w}, mu = {mu}; SciPy: {sc.x.round(4)}")


# %% 5) İzdüşümlü gradyan inişi (s = 2)
def izdusum(w, s=2.0):
    """w'yi w1 + w2 <= s yarı düzlemine dik olarak izdüşürür."""
    fazla = w.sum() - s
    return w - max(fazla, 0) / 2 * np.ones(2)


w = np.array([0.0, 0.0])
for _ in range(50):
    w = izdusum(w - 0.1 * 2 * (w - 2))
print("İzdüşümlü GD (s=2):", w.round(6))
