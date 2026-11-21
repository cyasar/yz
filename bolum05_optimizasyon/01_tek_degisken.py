"""Örnek Problem 5.1 — Elektrikli scooter kiralama ücretinin optimizasyonu.

Günlük kiralama sayısı q(p) = 1200 - 40p, sürüş başına maliyet c = 10 TL.
Kâr K(p) = (p - 10)(1200 - 40p). Kârı en büyük yapan ücret p* nedir?
"""
# %% 1) Analitik çözüm: K'(p) = 0
import numpy as np
from scipy.optimize import minimize_scalar


def kar(p):
    return (p - 10) * (1200 - 40 * p)


def kar_turevi(p):
    return 1600 - 80 * p  # K'(p) = (1200 - 40p) - 40(p - 10)


p_yildiz = 1600 / 80
print(f"Analitik: p* = {p_yildiz:.2f} TL, talep = {1200 - 40 * p_yildiz:.0f}, "
      f"kâr = {kar(p_yildiz):.0f} TL, K''(p) = -80 < 0 (maksimum)")

# %% 2) Sayısal kontrol: farklı ücretler için kâr tablosu
for p in (12, 15, 20, 25, 28):
    print(f"p = {p:2d} TL  ->  talep = {1200 - 40 * p:4d}, kâr = {kar(p):5.0f} TL")

# %% 3) SciPy ile: kârı büyütmek = (-kâr)'ı küçültmek
sonuc = minimize_scalar(lambda p: -kar(p), bounds=(10, 30), method="bounded")
print(f"SciPy: p* = {sonuc.x:.4f} TL, kâr = {-sonuc.fun:.2f} TL")

# %% 4) Gradyan yükselişi: p <- p + eta * K'(p)
p, eta = 12.0, 0.005
for adim in range(1, 6):
    p = p + eta * kar_turevi(p)
    print(f"adım {adim}: p = {p:.4f}")
for _ in range(95):
    p = p + eta * kar_turevi(p)
print(f"100 adım sonra: p = {p:.6f}")
