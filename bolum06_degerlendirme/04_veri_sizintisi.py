"""Örnek Problem 6.7 (özellik seçimiyle sızıntı) ve 6.8 (hasta bazında sızıntı)."""
# %% Örnek 6.7: 50 kişi, 5000 anlamsız özellik, yazı-tura etiketler
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline

yanlis, dogru = [], []
for tohum in range(20):
    rng = np.random.default_rng(tohum)
    X = rng.normal(size=(50, 5000))
    y = rng.permutation(np.repeat([0, 1], 25))
    cv = StratifiedKFold(5, shuffle=True, random_state=tohum)
    Xsec = SelectKBest(f_classif, k=20).fit_transform(X, y)          # HATA: seçim bütün veriyle
    yanlis.append(cross_val_score(KNeighborsClassifier(1), Xsec, y, cv=cv).mean())
    boru = make_pipeline(SelectKBest(f_classif, k=20), KNeighborsClassifier(1))
    dogru.append(cross_val_score(boru, X, y, cv=cv).mean())          # DOĞRU: seçim her katın içinde
print(f"seçim önce (yanlış): {np.mean(yanlis):.3f}   seçim boru hattında (doğru): {np.mean(dogru):.3f}")

# %% Örnek 6.8: 40 hasta, hasta başına 10 kayıt; etiketin özelliklerle ilgisi yok
rastgele, grup = [], []
for tohum in range(20):
    rng = np.random.default_rng(100 + tohum)
    hasta = np.repeat(np.arange(40), 10)
    merkez = rng.normal(size=(40, 10))
    X = merkez[hasta] + rng.normal(0, 0.3, (400, 10))
    y = rng.permutation(np.repeat([0, 1], 20))[hasta]
    model = KNeighborsClassifier(1)
    rastgele.append(cross_val_score(model, X, y, cv=KFold(5, shuffle=True, random_state=tohum)).mean())
    grup.append(cross_val_score(model, X, y, groups=hasta, cv=GroupKFold(5)).mean())
print(f"rastgele katlar: {np.mean(rastgele):.3f}   hasta bazında katlar: {np.mean(grup):.3f}")
