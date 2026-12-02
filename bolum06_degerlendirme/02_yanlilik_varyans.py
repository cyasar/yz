"""Örnek Problem 6.2 (büzülmüş ortalama) ve 6.3 (polinomlarda yanlılık-varyans), Şekil 6.1 ve 6.2."""
# %% Örnek 6.2: c * ortalama kestiricisi, mu = 4, sigma^2 = 36, n = 4
import numpy as np

from ortak import plt, sekil_kaydet

mu, sigma2, n = 4.0, 36.0, 4
rng = np.random.default_rng(1)
ort = rng.normal(mu, np.sqrt(sigma2), (1_000_000, n)).mean(axis=1)
for c in (0.0, 0.25, 0.5, 0.64, 1.0):
    yan2, var = ((c - 1) * mu) ** 2, c**2 * sigma2 / n
    print(f"c = {c:.2f}: yanlılık^2 = {yan2:7.4f}, varyans = {var:6.4f}, toplam = {yan2 + var:7.4f}, "
          f"simülasyon = {np.mean((c * ort - mu) ** 2):7.4f}")

# %% Örnek 6.3: aynı 20 x noktasında 2000 farklı eğitim kümesi
rng = np.random.default_rng(2026)
n, sigma, M = 20, 0.3, 2000
x = np.linspace(0, 1, n)
f = np.sin(2 * np.pi * x)
Y = f + rng.normal(0, sigma, (M, n))
dereceler = list(range(0, 13))
Y2, V2, E2 = [], [], []
for d in dereceler:
    Q = np.linalg.qr(np.vander(2 * x - 1, d + 1))[0]
    tahmin = Y @ Q @ Q.T                         # her satır: bir eğitim kümesinin modeli
    yan2 = np.mean((tahmin.mean(axis=0) - f) ** 2)
    var = np.mean(tahmin.var(axis=0))
    yeni = f + rng.normal(0, sigma, (M, n))      # aynı x'lerde yeni ölçümler
    hata = np.mean((yeni - tahmin) ** 2)
    Y2.append(yan2)
    V2.append(var)
    E2.append(hata)
    if d in (0, 1, 3, 5, 7, 9, 12):
        print(f"d = {d:2d}: yanlılık^2 = {yan2:.4f}, varyans = {var:.4f} (kuram {sigma**2 * (d + 1) / n:.4f}), "
              f"toplam + gürültü = {yan2 + var + sigma**2:.4f}, ölçülen hata = {hata:.4f}")
print("en düşük hata: d =", dereceler[int(np.argmin(E2))])

# %% Şekil 6.1
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
for a, d, ad in ((ax[0], 1, "(a) d = 1: yüksek yanlılık"), (ax[1], 12, "(b) d = 12: yüksek varyans")):
    Q = np.linalg.qr(np.vander(2 * x - 1, d + 1))[0]
    for k in range(25):
        a.plot(x, Q @ Q.T @ Y[k], color="#1f77b4", alpha=0.25, lw=1)
    a.plot(x, (Y @ Q @ Q.T).mean(axis=0), color="#d62728", lw=2, label="Modellerin ortalaması")
    a.plot(x, f, "k--", lw=1.5, label="Gerçek fonksiyon")
    a.set_ylim(-2, 2)
    a.set_title(ad)
    a.set_xlabel("x")
    a.legend(fontsize=8)
    a.grid(alpha=0.3)
ax[2].semilogy(dereceler, Y2, "o-", label="Yanlılık²")
ax[2].semilogy(dereceler, V2, "s-", label="Varyans")
ax[2].semilogy(dereceler, E2, "k^-", label="Beklenen hata")
ax[2].axhline(sigma**2, color="gray", ls=":", label="Gürültü σ²")
ax[2].set_xlabel("Polinom derecesi d")
ax[2].set_title("(c) Ayrışım")
ax[2].set_ylim(1e-4, 1)
ax[2].legend(fontsize=8)
ax[2].grid(alpha=0.3)
fig.tight_layout()
sekil_kaydet(fig, "sekil_6_1_yanlilik_varyans.png")

# %% Öğrenme eğrileri (Şekil 6.2): d = 1 ve d = 9
rng = np.random.default_rng(7)


def egri(d, boyutlar, tekrar=300):
    egt, tst = [], []
    for m in boyutlar:
        e, t = [], []
        for _ in range(tekrar):
            xtr, xte = rng.uniform(0, 1, m), rng.uniform(0, 1, 300)
            ytr = np.sin(2 * np.pi * xtr) + rng.normal(0, sigma, m)
            yte = np.sin(2 * np.pi * xte) + rng.normal(0, sigma, 300)
            Vtr, Vte = np.vander(2 * xtr - 1, d + 1), np.vander(2 * xte - 1, d + 1)
            b = np.linalg.lstsq(Vtr, ytr, rcond=None)[0]
            e.append(np.mean((Vtr @ b - ytr) ** 2))
            t.append(np.mean((Vte @ b - yte) ** 2))
        egt.append(np.median(e))
        tst.append(np.median(t))
    return egt, tst


boyutlar = [12, 15, 20, 30, 50, 80, 120, 200, 400]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
for a, d, ad in ((ax[0], 1, "(a) d = 1 (yanlılık baskın)"), (ax[1], 9, "(b) d = 9 (varyans baskın)")):
    e, t = egri(d, boyutlar)
    for m, ee, tt in zip(boyutlar, e, t):
        if m in (12, 20, 50, 400):
            print(f"d = {d}, n = {m:3d}: eğitim = {ee:.3f}, test = {tt:.3f}")
    a.loglog(boyutlar, e, "o-", label="Eğitim hatası")
    a.loglog(boyutlar, t, "s-", label="Test hatası")
    a.axhline(sigma**2, color="gray", ls=":", label="Gürültü σ²")
    a.set_title(ad)
    a.set_xlabel("Eğitim örneği sayısı n")
    a.grid(alpha=0.3, which="both")
    a.legend(fontsize=8)
ax[0].set_ylabel("MSE (300 tekrarın ortancası)")
fig.tight_layout()
sekil_kaydet(fig, "sekil_6_2_ogrenme_egrileri.png")
