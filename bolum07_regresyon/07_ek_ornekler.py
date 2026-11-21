"""Bölüm 7 ek örnekleri: gradyan inişi adım tablosu, aykırı değer, çoklu doğrusallık."""
import numpy as np
from sklearn.linear_model import QuantileRegressor

from ortak import calisma_saati as x, sinav_notu as y, tasarim_matrisi

np.set_printoptions(precision=3, suppress=True)

# --- (a) Gradyan inişinin ilk adımları (Örnek 7.3) ---
X = tasarim_matrisi(x)
beta = np.zeros(2)
print("Adım | beta0 | beta1 | MSE")
for t in range(6):
    mse = np.mean((X @ beta - y) ** 2)
    print(f"{t:4d} | {beta[0]:7.3f} | {beta[1]:7.3f} | {mse:9.2f}")
    beta = beta - 0.01 * (2 / len(y)) * X.T @ (X @ beta - y)

# --- (b) Aykırı değer: 12 saat çalışıp sınava hasta giren öğrenci (not 40) ---
xa = np.append(x, 12.0)
ya = np.append(y, 40.0)
b1 = np.sum((xa - xa.mean()) * (ya - ya.mean())) / np.sum((xa - xa.mean()) ** 2)
b0 = ya.mean() - b1 * xa.mean()
print(f"\nAykırı değerle EKK : y = {b0:.2f} + {b1:.2f} x")
lad = QuantileRegressor(quantile=0.5, alpha=0, solver="highs").fit(xa.reshape(-1, 1), ya)
print(f"Aykırı değerle LAD : y = {lad.intercept_:.2f} + {lad.coef_[0]:.2f} x  (mutlak hata)")

# --- (c) Çoklu doğrusallık: brüt ve net alan neredeyse aynı bilgiyi taşır ---
brut = np.array([80, 95, 110, 120, 135, 150, 165, 180], dtype=float)
net = np.array([68, 81, 93, 102, 115, 127, 141, 153], dtype=float)
fiyat = np.array([2400, 2850, 3300, 3550, 4100, 4450, 4950, 5400], dtype=float)
print(f"\nkorelasyon(brüt, net) = {np.corrcoef(brut, net)[0,1]:.4f}")
Xh = tasarim_matrisi(brut, net)
print(f"kond(X) = {np.linalg.cond(Xh):.0f}")


def ekk(Xm, ym):
    return np.linalg.lstsq(Xm, ym, rcond=None)[0]


def ridge_std(b, n_, ym, lam):
    """Özellikleri standartlaştırıp Ridge uygular, katsayıları orijinal ölçeğe çevirir."""
    Z = np.column_stack([b, n_])
    m, s = Z.mean(0), Z.std(0)
    Zs = (Z - m) / s
    yc = ym - ym.mean()
    w = np.linalg.solve(Zs.T @ Zs + lam * np.eye(2), Zs.T @ yc)
    w_orj = w / s
    return np.r_[ym.mean() - m @ w_orj, w_orj]


fiyat2 = fiyat.copy()
fiyat2[3] += 100  # tek bir evin fiyatında 100 bin TL'lik değişiklik
print("EKK  (orijinal)  :", ekk(Xh, fiyat))
print("EKK  (1 ev +100) :", ekk(Xh, fiyat2))
print("Ridge(orijinal)  :", ridge_std(brut, net, fiyat, 1.0))
print("Ridge(1 ev +100) :", ridge_std(brut, net, fiyat2, 1.0))
print("Tek değişken (brüt):", ekk(tasarim_matrisi(brut), fiyat))
