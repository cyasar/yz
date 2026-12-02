"""Örnek Problem 10.7 (PCA elle), Tablo 10.4 ve Şekil 10.4."""
# %% Örnek 10.7: altı öğrencinin notları (Bölüm 4'teki veri)
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from ortak import sekil_kaydet

X = np.array([[60, 65], [70, 70], [80, 85], [90, 90], [50, 55], [70, 65]], dtype=float)
C = X - X.mean(0)
oz, V = np.linalg.eigh(np.cov(C.T))
u = V[:, -1] * np.sign(V[0, -1])
puan = C @ u
geri = X.mean(0) + np.outer(puan, u)
print("kovaryans:", np.cov(C.T).round(2).tolist(), " özdeğerler:", oz.round(2), " yön:", u.round(3), " oran:", round(oz[-1] / oz.sum(), 4))
print("puanlar:", puan.round(2), " puanların varyansı:", puan.var(ddof=1).round(2))
print("Can'ın geri çatımı:", geri[2].round(2), " toplam kare hata / (n-1):", (((X - geri) ** 2).sum() / 5).round(2))
print("SVD ile:", (np.linalg.svd(C)[1] ** 2 / 5).round(2))

# %% Ölçek tuzağı
r = np.random.default_rng(0)
boy = r.normal(1.70, 0.08, 500)
kilo = 70 + 90 * (boy - 1.70) + r.normal(0, 8, 500)
for ad, A in (("metre ve kg", np.c_[boy, kilo]), ("cm ve kg", np.c_[boy * 100, kilo]), ("standartlaştırılmış", StandardScaler().fit_transform(np.c_[boy, kilo]))):
    p = PCA(1).fit(A)
    print(f"{ad}: yön = {np.abs(p.components_[0]).round(3)}, oran = {p.explained_variance_ratio_[0]:.3f}")

# %% Tablo 10.4: rakamlarda açıklanan varyans
D, y = load_digits(return_X_y=True)
p = PCA().fit(D)
birikim = np.cumsum(p.explained_variance_ratio_)
for k in (1, 2, 5, 10, 21, 41):
    print(f"k = {k}: açıklanan = {birikim[k - 1]:.3f}")
print("0.90 ve 0.99 için bileşen:", [int(np.searchsorted(birikim, t) + 1) for t in (0.90, 0.99)])

# %% Şekil 10.4
fig, eks = plt.subplots(1, 3, figsize=(12.5, 3.8))
eks[0].scatter(*X.T, color="#1F3A5F", zorder=3)
t = np.array([-35, 35])
eks[0].plot(*(X.mean(0)[:, None] + np.outer(u, t)), color="#C0392B")
for a, b in zip(X, geri):
    eks[0].plot([a[0], b[0]], [a[1], b[1]], color="gray", lw=1)
eks[0].set(xlabel="matematik", ylabel="fizik", title="İlk temel bileşen", aspect="equal")
eks[1].plot(np.arange(1, 65), birikim, color="#1F3A5F")
eks[1].axhline(0.9, color="gray", ls=":")
eks[1].set(xlabel="bileşen sayısı", ylabel="birikimli açıklanan varyans", title="Rakamlar")
resim = []
for k in (2, 10, 21, 64):
    q = PCA(k).fit(D)
    resim.append(np.pad(q.inverse_transform(q.transform(D[:4])).reshape(4, 8, 8).clip(0, 16), ((0, 0), (1, 1), (1, 1))))
eks[2].imshow(np.vstack([np.hstack(list(a)) for a in resim]), cmap="gray_r")
eks[2].set_yticks([4.5, 14.5, 24.5, 34.5], ["k = 2", "k = 10", "k = 21", "k = 64"])
eks[2].set_xticks([])
eks[2].set_title("Geri çatılan rakamlar")
for ax in eks[:2]:
    ax.grid(alpha=0.3)
sekil_kaydet(fig, "sekil_10_4_pca.png")
