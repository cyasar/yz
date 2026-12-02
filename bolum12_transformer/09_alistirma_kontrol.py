"""Bölüm 12 alıştırmalarının cevaplarını kontrol eden betik (önce kendiniz çözün!)."""
# %% Alıştırmalar
from collections import Counter

import numpy as np


def sm(z):
    e = np.exp(z - np.max(z))
    return e / e.sum()


a = sm(np.array([2.0, 0.0]) / np.sqrt(4))
print("12.1:", a.round(4), a @ np.array([[1.0, 0], [0, 4]]))
print("12.2: satır 2:", sm(np.array([0.0, np.log(3)])).round(4))
d = 128
print("12.4: blok:", 4 * (d * d + d) + (d * 4 * d + 4 * d) + (4 * d * d + d) + 4 * d)
print("12.5: önbellek:", 2 * 24 * 16 * 64 * 4096 * 2 / 2**20, "MiB")
c = Counter()
for k, n in {"kitap": 4, "kitaplar": 3, "katlar": 2}.items():
    for x in zip(k, k[1:]):
        c["".join(x)] += n
print("12.6:", c.most_common(8))
for T in (0.5, 1, 2):
    print("12.7: T =", T, sm(np.array([2.0, 1.0, 0.0]) / T).round(4))
print("12.8:", 2 * 1024 * 4, 1024**2, f"%{100 * 2 * 1024 * 4 / 1024**2:.3f}")
print("12.9:", round(1 / (1 + np.exp(-1.5)), 4), round(-np.log(1 / (1 + np.exp(-1.5))), 4))
w = np.array([0.6, 0.4]) * np.exp(np.array([0.0, 1.0]) / 0.5)
p = w / w.sum()
kl = (p * np.log(p / np.array([0.6, 0.4]))).sum()
print("12.10:", p.round(4), "KL =", kl.round(4), "ödül - beta KL =", (p[1] - 0.5 * kl).round(4), "beta ln Z =", (0.5 * np.log(w.sum())).round(4))
print("12.11:", round(0.9**20, 4), round(0.99**20, 4))
