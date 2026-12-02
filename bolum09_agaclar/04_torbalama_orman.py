"""Torbalama ve rastgele orman: sıfırdan torbalama, torba dışı hata (Tablo 9.2, Şekil 9.3)."""
# %% Sıfırdan torbalama ve torba dışı (OOB) oy
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer, make_moons
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from ortak import sekil_kaydet

X, y = make_moons(400, noise=0.3, random_state=0)
Xe, Xt, ye, yt = train_test_split(X, y, test_size=0.5, random_state=0)


def torbala(Xe, ye, Xt, B, rng):
    n = len(ye)
    oy_test, oy_oob, sayi_oob = np.zeros(len(Xt)), np.zeros(n), np.zeros(n)
    for _ in range(B):
        i = rng.integers(0, n, n)                     # yerine koyarak örnekle
        disi = np.setdiff1d(np.arange(n), i)          # torbaya girmeyenler
        m = DecisionTreeClassifier(random_state=0).fit(Xe[i], ye[i])
        oy_test += m.predict(Xt)
        oy_oob[disi] += m.predict(Xe[disi])
        sayi_oob[disi] += 1
    return oy_test / B > 0.5, oy_oob / sayi_oob > 0.5


test, oob = torbala(Xe, ye, Xt, 200, np.random.default_rng(0))
tek = DecisionTreeClassifier(random_state=0).fit(Xe, ye)
print(f"tek ağaç: test hatası = {1 - tek.score(Xt, yt):.3f}")
print(f"200 torba: test hatası = {np.mean(test != yt):.3f}, torba dışı hata = {np.mean(oob != ye):.3f}")

# %% Tablo 9.2: meme kanseri verisinde tek ağaç, torbalama, rastgele orman (20 rastgele ayırma)
Xk, yk = load_breast_cancer(return_X_y=True)
modeller = {"Tek ağaç": lambda s: DecisionTreeClassifier(random_state=s),
            "Torbalama (200)": lambda s: BaggingClassifier(DecisionTreeClassifier(), 200, random_state=s, n_jobs=-1),
            "Rastgele orman (200)": lambda s: RandomForestClassifier(200, random_state=s, n_jobs=-1)}
for ad, kur in modeller.items():
    d = []
    for s in range(20):
        a, b, c, e = train_test_split(Xk, yk, test_size=0.3, stratify=yk, random_state=s)
        d.append(kur(s).fit(a, c).score(b, e))
    print(f"{ad}: doğruluk = {np.mean(d):.4f} ± {np.std(d, ddof=1):.4f}")

# %% Ağaçlar arası ilişki: iki ağacın test olasılıklarının ortalama korelasyonu
a, b, c, e = train_test_split(Xk, yk, test_size=0.3, stratify=yk, random_state=0)
for ad, mf in (("torbalama (30 özellik)", 30), ("orman (5 özellik)", 5), ("orman (1 özellik)", 1)):
    o = RandomForestClassifier(100, max_features=mf, random_state=0, n_jobs=-1).fit(a, c)
    P = np.array([t.predict(b) for t in o.estimators_])
    k = np.corrcoef(P)
    print(f"{ad}: ortalama korelasyon = {k[np.triu_indices(100, 1)].mean():.3f}, "
          f"tek ağaç doğruluğu = {np.mean(P == e):.3f}, topluluk = {o.score(b, e):.3f}")

# %% Şekil 9.3: tek ağaç ve orman sınırı
gx, gy = np.meshgrid(np.linspace(-2, 3, 250), np.linspace(-1.6, 2.1, 250))
fig, eks = plt.subplots(1, 2, figsize=(9.5, 3.9), sharey=True)
orman = RandomForestClassifier(300, random_state=0, n_jobs=-1, oob_score=True).fit(Xe, ye)
for ax, m, ad in ((eks[0], tek, "Tek ağaç"), (eks[1], orman, "Rastgele orman (300 ağaç)")):
    ax.contourf(gx, gy, m.predict_proba(np.c_[gx.ravel(), gy.ravel()])[:, 1].reshape(gx.shape), levels=10, cmap="RdBu_r", alpha=0.6)
    ax.scatter(*Xe.T, c=np.where(ye == 1, "#C0392B", "#1F3A5F"), s=10)
    ax.set_title(f"{ad}: test hatası {1 - m.score(Xt, yt):.3f}".replace(".", ","), fontsize=10)
print(f"orman: test hatası = {1 - orman.score(Xt, yt):.3f}, torba dışı hata = {1 - orman.oob_score_:.3f}")
sekil_kaydet(fig, "sekil_9_3_orman.png")
