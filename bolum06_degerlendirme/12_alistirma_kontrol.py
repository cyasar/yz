"""Bölüm 6 alıştırmalarının cevaplarını kontrol eden betik (önce kendiniz çözün!)."""
# %% 6.1 Görmediğine 1 diyen ezberci ve eşiği 5 olan kuralcı
import math

import numpy as np
from scipy.stats import binomtest

saat = np.arange(1, 11)
p1 = np.where(saat >= 6, 0.9, 0.1)
egitim = {2: 0, 4: 1, 6: 1, 8: 1, 9: 0}
for ad, t in (("ezberci (1)", np.array([egitim.get(s, 1) for s in saat])), ("eşik 5", (saat >= 5).astype(int))):
    print(f"6.1 {ad}: eğitim = {np.mean([t[s - 1] != y for s, y in egitim.items()]):.2f}, "
          f"gerçek = {np.mean(np.where(t == 1, 1 - p1, p1)):.2f}")

# %% 6.2 En iyi büzme katsayısı, n = 16
c = 16 / (16 + 36 / 16)
print(f"6.2: c* = {c:.4f}, hata = {(1 - c) ** 2 * 16 + c**2 * 36 / 16:.4f} (c = 1 için {36 / 16})")

# %% 6.4 ve 6.5 Hoeffding ve birleşim sınırı
print("6.4: n >=", math.ceil(math.log(2 / 0.01) / (2 * 0.03**2)))
print(f"6.5: pay = {math.sqrt((math.log(20) + math.log(2 / 0.05)) / (2 * 500)):.4f}")

# %% 6.7 Ortalama modeli için LOOCV
y = np.array([55, 60, 70, 75, 90], dtype=float)
e = np.array([y[i] - np.delete(y, i).mean() for i in range(5)])
print("6.7: hatalar =", e, f" LOOCV = {np.mean(e**2):.3f}, eğitim = {y.var():.1f}")

# %% 6.8 Sahte video dedektörü
DP, YN, YP, DN = 80, 20, 40, 860
k, d = DP / (DP + YP), DP / (DP + YN)
mcc = (DP * DN - YP * YN) / math.sqrt((DP + YP) * (DP + YN) * (DN + YP) * (DN + YN))
print(f"6.8: doğruluk = {(DP + DN) / 1000}, kesinlik = {k:.3f}, duyarlılık = {d:.3f}, "
      f"özgüllük = {DN / (DN + YP):.3f}, F1 = {2 * k * d / (k + d):.3f}, MCC = {mcc:.3f}")

# %% 6.9 AUC, 6.10 eşik, 6.11 McNemar
poz, neg = np.array([0.9, 0.6, 0.4]), np.array([0.7, 0.5, 0.3, 0.2])
print("6.9: AUC =", np.mean(poz[:, None] > neg[None, :]))
print("6.10: eşik =", 4 / (4 + 1))
print(f"6.11: p = {binomtest(3, 15, 0.5).pvalue:.4f}")
