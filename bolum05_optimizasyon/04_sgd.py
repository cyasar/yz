"""Örnek Problem 5.5 — Akıllı saat verisiyle mini-yığın (mini-batch) gradyanı (elle) ve
Örnek Problem 5.6 — 10 000 kullanıcılık veride GD, SGD ve mini-yığın SGD karşılaştırması.

Model: kalori = w * adım(bin) + b,   kayıp: J = (1/n) * sum (y_hat - y)^2
"""
# %% Örnek 5.5: 4 örneklik bir mini-yığında tek adım
import numpy as np

from ortak import plt, sekil_kaydet

x = np.array([4.0, 8.0, 10.0, 6.0])        # günlük adım sayısı (bin)
y = np.array([170.0, 330.0, 390.0, 250.0])  # spor sırasında yakılan kalori (kcal)
w, b, eta = 0.0, 0.0, 0.001

hata = (w * x + b) - y
dw = 2 / len(x) * np.sum(hata * x)
db = 2 / len(x) * np.sum(hata)
print("toplam x*y =", np.sum(x * y), " toplam y =", np.sum(y))
print(f"dJ/dw = {dw:.1f}, dJ/db = {db:.1f}")
w, b = w - eta * dw, b - eta * db
print(f"bir adım sonra: w = {w:.3f}, b = {b:.3f}, kayıp = {np.mean((w * x + b - y) ** 2):.2f}"
      f" (önce {np.mean(y ** 2):.2f})")

# %% Örnek 5.6: büyük veri
rng = np.random.default_rng(2026)
n = 10_000
adim = rng.uniform(2, 15, n)                       # bin adım
kalori = 300 + 35 * adim + rng.normal(0, 40, n)    # gerçek ilişki + gürültü
z = (adim - adim.mean()) / adim.std()              # standartlaştırma
X = np.column_stack([z, np.ones(n)])
beta_ols = np.linalg.lstsq(X, kalori, rcond=None)[0]
J_min = np.mean((X @ beta_ols - kalori) ** 2)
print("En küçük kareler çözümü (z ölçeğinde):", beta_ols.round(3), " en küçük kayıp:", round(J_min, 2))


def egit(B, eta, epok, tohum=0):
    r = np.random.default_rng(tohum)
    beta = np.zeros(2)
    kayiplar, guncelleme = [np.mean((X @ beta - kalori) ** 2)], 0
    for _ in range(epok):
        sira = r.permutation(n)
        for bas in range(0, n, B):
            i = sira[bas:bas + B]
            g = 2 / len(i) * X[i].T @ (X[i] @ beta - kalori[i])
            beta -= eta * g
            guncelleme += 1
        kayiplar.append(np.mean((X @ beta - kalori) ** 2))
    return beta, np.array(kayiplar), guncelleme


sonuclar = {}
for ad, B, eta in (("Tam yığın GD", n, 0.1), ("SGD (B=1)", 1, 0.002), ("Mini-yığın (B=32)", 32, 0.02)):
    beta, J, u = egit(B, eta, epok=5)
    sonuclar[ad] = J
    print(f"{ad:18s}: 1 epok sonra kayıp = {J[1]:9.2f}, 5 epok sonra = {J[5]:8.2f}, "
          f"güncelleme sayısı = {u}, beta = {beta.round(2)}")

# %% Gradyan gürültüsü 1/sqrt(B) ile azalır
beta0 = np.zeros(2)
tam = 2 / n * X.T @ (X @ beta0 - kalori)
print("tam gradyan:", tam.round(2))
for B in (1, 8, 64, 512):
    ornekler = []
    for _ in range(4000):
        i = rng.choice(n, B, replace=False)
        ornekler.append(2 / B * X[i].T @ (X[i] @ beta0 - kalori[i]))
    ornekler = np.array(ornekler)
    print(f"B = {B:3d}: ortalama = {ornekler.mean(0).round(1)}, std(dJ/dw) = {ornekler[:, 0].std():7.2f}")

# %% Şekil 5.3: epoklara göre kayıp
fig, ax = plt.subplots(figsize=(6, 3.8))
for ad, J in sonuclar.items():
    ax.semilogy(range(len(J)), J - J_min + 1e-3, "o-", label=ad)
ax.set_xlabel("Epok (verinin üzerinden geçiş)")
ax.set_ylabel("Kayıp − en küçük kayıp (log)")
ax.legend()
sekil_kaydet(fig, "sekil_5_3_sgd.png")
