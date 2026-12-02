"""Örnek Problem 12.7 (sıcaklık, top-k, çekirdek örnekleme), 12.8 (ölçüt ve sıçrama) ve Şekil 12.2."""
# %% Örnek 12.7
import numpy as np
import matplotlib.pyplot as plt

from ortak import sekil_kaydet

z = np.array([3.0, 2.0, 1.0, 0.0])


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


for T in (0.5, 1.0, 2.0):
    p = softmax(z / T)
    print(f"T = {T}: p = {p.round(3).tolist()}, entropi = {-(p * np.log2(p)).sum():.3f} bit")
p = softmax(z)
print("top-2:", (p[:2] / p[:2].sum()).round(3).tolist())
k = np.searchsorted(np.cumsum(p), 0.9) + 1
print("çekirdek 0,9:", k, "jeton,", (p[:k] / p[:k].sum()).round(3).tolist())

# %% Örnek 12.8: düzgün artan beceri, sıçrayan ölçüt
for a in (0.5, 0.8, 0.9, 0.95, 0.99):
    print(f"jeton doğruluğu {a}: 10 jetonluk cevabın tam doğru olma olasılığı = {a**10:.3f}")

# %% Şekil 12.2
fig, eks = plt.subplots(1, 2, figsize=(10, 3.6))
for i, (T, c) in enumerate(((0.5, "#1F3A5F"), (1.0, "#2E7D32"), (2.0, "#C0392B"))):
    eks[0].bar(np.arange(4) + 0.27 * (i - 1), softmax(z / T), 0.25, color=c, label=f"T = {T}")
eks[0].set(xlabel="jeton", ylabel="olasılık", title="Sıcaklık", xticks=range(4))
eks[0].legend()
x = np.linspace(0.3, 1, 200)
eks[1].plot(x, x, color="#1F3A5F", label="jeton doğruluğu")
eks[1].plot(x, x**10, color="#C0392B", label="10 jetonun tümü doğru")
eks[1].set(xlabel="jeton doğruluğu", ylabel="ölçülen başarı", title="Aynı beceri, iki ölçüt")
eks[1].legend()
for ax in eks:
    ax.grid(alpha=0.3)
sekil_kaydet(fig, "sekil_12_2_ornekleme.png")
