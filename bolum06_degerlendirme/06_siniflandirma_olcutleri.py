"""Örnek Problem 6.11 (tarama testi) ve 6.12 (üç sınıflı atık ayrıştırma)."""
# %% Örnek 6.11: 10.000 kişilik kasaba (Bölüm 4.3'teki test)
import math

import numpy as np
from sklearn.metrics import classification_report, matthews_corrcoef

DP, YN, YP, DN = 95, 5, 495, 9405
N = DP + YN + YP + DN
dogruluk = (DP + DN) / N
kesinlik, duyarlilik, ozgulluk = DP / (DP + YP), DP / (DP + YN), DN / (DN + YP)
F1 = 2 * kesinlik * duyarlilik / (kesinlik + duyarlilik)
F2 = 5 * kesinlik * duyarlilik / (4 * kesinlik + duyarlilik)
MCC = (DP * DN - YP * YN) / math.sqrt((DP + YP) * (DP + YN) * (DN + YP) * (DN + YN))
print(f"doğruluk = {dogruluk:.4f}, kesinlik = {kesinlik:.4f}, duyarlılık = {duyarlilik:.4f}, özgüllük = {ozgulluk:.4f}")
print(f"F1 = {F1:.4f}, F2 = {F2:.4f}, dengeli doğruluk = {(duyarlilik + ozgulluk) / 2:.4f}, MCC = {MCC:.4f}")
print("herkese 'sağlıklı' diyen modelin doğruluğu:", 9900 / N)

# %% Örnek 6.12: satırlar gerçek, sütunlar tahmin (kâğıt, plastik, cam)
K = np.array([[45, 4, 1], [6, 32, 2], [2, 3, 5]])
kes, duy = np.diag(K) / K.sum(axis=0), np.diag(K) / K.sum(axis=1)
f1 = 2 * kes * duy / (kes + duy)
print("kesinlik:", kes.round(3), " duyarlılık:", duy.round(3), " F1:", f1.round(3))
print(f"doğruluk = mikro F1 = {np.trace(K) / K.sum():.3f}, makro F1 = {f1.mean():.3f}, "
      f"ağırlıklı F1 = {np.sum(f1 * K.sum(axis=1)) / K.sum():.3f}")

# %% scikit-learn ile doğrulama
y = np.repeat([0, 1, 2], K.sum(axis=1))
t = np.concatenate([np.repeat([0, 1, 2], satir) for satir in K])
print(classification_report(y, t, target_names=["kâğıt", "plastik", "cam"], digits=3))
yb, tb = np.repeat([1, 1, 0, 0], [DP, YN, YP, DN]), np.repeat([1, 0, 1, 0], [DP, YN, YP, DN])
print("MCC (sklearn):", round(matthews_corrcoef(yb, tb), 4))
