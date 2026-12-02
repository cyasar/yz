"""Bölüm 8.10 uygulaması: el yazısı rakamların tanınması (Tablo 8.6, Şekil 8.7)."""
# %% 1. Veri ve adaylar
import warnings

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from sklearn.datasets import load_digits
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

from ortak import sekil_kaydet

warnings.filterwarnings("ignore", category=UserWarning)   # LDA: sabit pikseller doğrusal bağımlıdır
X, y = load_digits(return_X_y=True)
Xe, Xt, ye, yt = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
print("eğitim, test:", len(ye), len(yt), " özellik:", X.shape[1])
ic = StratifiedKFold(5, shuffle=True, random_state=1)      # hiperparametre seçimi
dis = StratifiedKFold(5, shuffle=True, random_state=2)     # dürüst ölçüm
ara = lambda m, izgara: GridSearchCV(make_pipeline(MinMaxScaler(), m), izgara, cv=ic)
adaylar = {
    "Tembel": DummyClassifier(),
    "Gauss Naive Bayes": ara(GaussianNB(), {"gaussiannb__var_smoothing": np.logspace(-9, 0, 10)}),
    "Algılayıcı": make_pipeline(MinMaxScaler(), Perceptron(random_state=0)),
    "LDA": make_pipeline(MinMaxScaler(), LinearDiscriminantAnalysis()),
    "Lojistik (softmax)": ara(LogisticRegression(max_iter=5000), {"logisticregression__C": [0.01, 0.1, 1, 10, 100]}),
    "SVM (doğrusal)": ara(SVC(kernel="linear"), {"svc__C": [0.01, 0.1, 1, 10]}),
    "k-NN": ara(KNeighborsClassifier(), {"kneighborsclassifier__n_neighbors": [1, 3, 5, 9, 15]}),
    "SVM (RBF)": ara(SVC(), {"svc__C": [1, 10, 100], "svc__gamma": [0.01, 0.03, 0.1, 0.3, 1]}),
}

# %% 2. İç içe çapraz doğrulama
for ad, m in adaylar.items():
    s = cross_val_score(m, Xe, ye, cv=dis)
    print(f"{ad:20s} doğruluk = {s.mean():.4f} ± {s.std(ddof=1):.4f}")

# %% 3. Seçilen model ve doğrusal taban çizgisi: testte bir kez
svm = adaylar["SVM (RBF)"].fit(Xe, ye)
lojistik = adaylar["Lojistik (softmax)"].fit(Xe, ye)
print("SVM:", svm.best_params_, " lojistik:", lojistik.best_params_)
ts, tl = svm.predict(Xt), lojistik.predict(Xt)
print(f"test: SVM = {np.mean(ts == yt):.4f} ({np.sum(ts != yt)} hata), lojistik = {np.mean(tl == yt):.4f} ({np.sum(tl != yt)} hata)")
b10, b01 = int(np.sum((ts == yt) & (tl != yt))), int(np.sum((ts != yt) & (tl == yt)))
print(f"yalnız SVM doğru = {b10}, yalnız lojistik doğru = {b01}, McNemar p = {binomtest(min(b10, b01), b10 + b01, 0.5).pvalue:.4f}")
print("lojistik karışıklık matrisi:\n", confusion_matrix(yt, tl))
print("SVM hataları (gerçek, tahmin):", [(int(a), int(c)) for a, c in zip(yt, ts) if a != c])
print("destek vektörü:", svm.best_estimator_[-1].n_support_.sum(), "/", len(ye))

# %% 4. Şekil 8.7: softmax ağırlıkları birer şablondur
w = lojistik.best_estimator_[-1].coef_
fig, eks = plt.subplots(2, 5, figsize=(10, 4.4))
for r, ax in enumerate(eks.ravel()):
    ax.imshow(w[r].reshape(8, 8), cmap="RdBu_r", vmin=-np.abs(w).max(), vmax=np.abs(w).max())
    ax.set_title(f"rakam {r}", fontsize=9)
    ax.axis("off")
sekil_kaydet(fig, "sekil_8_7_rakam_agirliklari.png")
