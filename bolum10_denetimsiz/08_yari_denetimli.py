"""Yarı denetimli öğrenme: rakamlarda az etiket (Tablo 10.6)."""
# %% Öz eğitim, etiket yayma ve yalnız etiketli veri
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.semi_supervised import LabelSpreading, SelfTrainingClassifier

X, y = load_digits(return_X_y=True)
X = X / 16
for adet in (1, 2, 5, 20):
    t = {}
    for s in range(20):
        Xe, Xt, ye, yt = train_test_split(X, y, test_size=0.3, stratify=y, random_state=s)
        r = np.random.default_rng(s)
        et = np.concatenate([r.choice(np.flatnonzero(ye == k), adet, replace=False) for k in range(10)])
        yari = np.full(len(ye), -1)
        yari[et] = ye[et]
        for ad, m, (A, b) in (("yalnız etiketli", LogisticRegression(C=10, max_iter=2000), (Xe[et], ye[et])),
                              ("öz eğitim", SelfTrainingClassifier(LogisticRegression(C=10, max_iter=2000), threshold=0.9), (Xe, yari)),
                              ("etiket yayma", LabelSpreading(kernel="knn", n_neighbors=7), (Xe, yari))):
            t.setdefault(ad, []).append(m.fit(A, b).score(Xt, yt))
    print(f"sınıf başına {adet}:", {ad: f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}" for ad, v in t.items()})
