"""Örnek Problem 8.1 (algılayıcı ile VE kapısı), XOR ve Şekil 8.1."""
# %% Örnek 8.1: elle yapılan turlar
import numpy as np
import matplotlib.pyplot as plt

from ortak import sekil_kaydet

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([-1, -1, -1, 1])


def algilayici(X, y, tur=100, ayrinti=False):
    w, b, guncelleme = np.zeros(X.shape[1]), 0.0, 0
    for t in range(1, tur + 1):
        hata = 0
        for x_i, y_i in zip(X, y):
            if y_i * (w @ x_i + b) <= 0:      # yanlış ya da tam sınırda
                w, b = w + y_i * x_i, b + y_i
                hata += 1
        guncelleme += hata
        if ayrinti:
            print(f"tur {t}: düzeltme = {hata}, w = {w}, b = {b:.0f}")
        if hata == 0:
            break
    return w, b, guncelleme


w, b, g = algilayici(X, y, ayrinti=True)
print("toplam düzeltme:", g, " tahmin:", np.sign(X @ w + b))

# %% XOR: algılayıcı hiç durmaz
y_xor = np.array([-1, 1, 1, -1])
w2, b2, g2 = algilayici(X, y_xor, tur=1000)
print("XOR, 1000 tur: düzeltme =", g2, " w =", w2, " b =", b2)

# %% Şekil 8.1: VE ayrılabilir, XOR ayrılamaz
fig, eks = plt.subplots(1, 2, figsize=(9, 4))
for ax, etiket, ad in ((eks[0], y, "VE: bir doğru yeter"), (eks[1], y_xor, "XOR: hiçbir doğru yetmez")):
    for s, r, m in ((1, "#C0392B", "o"), (-1, "#1F3A5F", "s")):
        ax.scatter(*X[etiket == s].T, s=140, c=r, marker=m, label=f"y = {s:+d}", zorder=3)
    ax.set(xlim=(-0.5, 2.1), ylim=(-0.5, 2.1), xlabel="$x_1$", ylabel="$x_2$", title=ad)
    ax.grid(alpha=0.3)
xx = np.linspace(-0.5, 2.1, 10)
eks[0].plot(xx, -(w[0] * xx + b) / w[1], "k--", label="bulunan sınır")
for ax in eks:
    ax.legend(loc="upper right", fontsize=8)
sekil_kaydet(fig, "sekil_8_1_algilayici.png")
