"""Kutu 1.1 — Döngü ile NumPy (vektörleştirme) arasındaki hız farkı.

Süreler bilgisayardan bilgisayara değişir; oran ise genellikle yüzlerce kattır.
"""
import time

import numpy as np

n = 1_000_000
a = np.random.default_rng(0).random(n)
b = np.random.default_rng(1).random(n)

t0 = time.perf_counter()
toplam = 0.0
for i in range(n):
    toplam += a[i] * b[i]
t_dongu = time.perf_counter() - t0

t0 = time.perf_counter()
toplam_np = a @ b
t_np = time.perf_counter() - t0

print(f"Python döngüsü : {t_dongu*1000:8.1f} ms  (sonuç {toplam:.4f})")
print(f"NumPy (a @ b)  : {t_np*1000:8.3f} ms  (sonuç {toplam_np:.4f})")
print(f"NumPy yaklaşık {t_dongu/t_np:.0f} kat daha hızlı")
