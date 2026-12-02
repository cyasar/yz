"""Özellik önemi: saflık azalması ile karıştırma önemi (Tablo 9.3, Şekil 9.4)."""
# %% Yapay veri: bir gerçek özellik (2 değerli), bir gürültü (sürekli kimlik numarası)
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from ortak import sekil_kaydet

r = np.random.default_rng(0)
n = 1000
ogrenci = r.integers(0, 2, n)                              # gerçek bilgi taşıyor
kimlik = r.random(n)                                       # hiçbir bilgi taşımıyor
y = (r.random(n) < np.where(ogrenci == 1, 0.7, 0.3)).astype(int)
X = np.c_[ogrenci, kimlik]
Xe, Xt, ye, yt = train_test_split(X, y, test_size=0.5, random_state=0)
o = RandomForestClassifier(300, random_state=0, n_jobs=-1).fit(Xe, ye)
pe = permutation_importance(o, Xe, ye, n_repeats=20, random_state=0)
pt = permutation_importance(o, Xt, yt, n_repeats=20, random_state=0)
print("doğruluk: eğitim =", round(o.score(Xe, ye), 3), " test =", round(o.score(Xt, yt), 3))
for j, ad in enumerate(("öğrenci (gerçek)", "kimlik (gürültü)")):
    print(f"{ad}: saflık önemi = {o.feature_importances_[j]:.3f}, karıştırma (eğitim) = {pe.importances_mean[j]:.3f}, "
          f"karıştırma (test) = {pt.importances_mean[j]:.3f} ± {pt.importances_std[j]:.3f}")

# %% Şekil 9.4
fig, ax = plt.subplots(figsize=(6.5, 3.4))
yer = np.arange(2)
ax.barh(yer + 0.18, o.feature_importances_, 0.34, color="#1F3A5F", label="saflık azalması")
ax.barh(yer - 0.18, pt.importances_mean, 0.34, color="#C0392B", label="karıştırma (test)")
ax.set_yticks(yer, ["öğrenci\n(gerçek)", "kimlik no\n(gürültü)"])
ax.set_xlabel("önem")
ax.legend(loc="center right")
ax.grid(alpha=0.3, axis="x")
sekil_kaydet(fig, "sekil_9_4_onem.png")
