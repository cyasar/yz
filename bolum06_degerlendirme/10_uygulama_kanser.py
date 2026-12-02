"""Uygulama 6.1 — Meme kanseri verisinde uçtan uca model değerlendirme."""
# %% 1. Veri: kötü huylu = 1 (pozitif sınıf)
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_predict, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_breast_cancer(return_X_y=True)
y = 1 - y
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
print("boyut:", X.shape, " kötü huylu oranı:", round(y.mean(), 3), " eğitim/test:", len(y_tr), len(y_te))

# %% 2. İç içe çapraz doğrulama ile aday modeller (yalnızca eğitim verisi)
ic = StratifiedKFold(5, shuffle=True, random_state=1)
dis = StratifiedKFold(5, shuffle=True, random_state=2)
adaylar = {
    "tembel": DummyClassifier(strategy="most_frequent"),
    "lojistik": GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
                             {"logisticregression__C": np.logspace(-3, 2, 11)}, cv=ic, scoring="roc_auc"),
    "SVM": GridSearchCV(make_pipeline(StandardScaler(), SVC()),
                        {"svc__C": [0.1, 1, 10, 100], "svc__gamma": [0.001, 0.01, 0.1]}, cv=ic, scoring="roc_auc"),
    "orman": RandomForestClassifier(300, random_state=0),
}
for ad, model in adaylar.items():
    auc = cross_val_score(model, X_tr, y_tr, cv=dis, scoring="roc_auc")
    dog = cross_val_score(model, X_tr, y_tr, cv=dis, scoring="accuracy")
    print(f"{ad:9s}: AUC = {auc.mean():.4f} ± {auc.std(ddof=1):.4f}, doğruluk = {dog.mean():.4f} ± {dog.std(ddof=1):.4f}")

# %% 3. Seçilen model (lojistik) ve eşik: eğitim verisinin kat dışı olasılıklarıyla
secilen = adaylar["lojistik"].fit(X_tr, y_tr)
print("seçilen C:", round(secilen.best_params_["logisticregression__C"], 4))
p_kd = cross_val_predict(secilen.best_estimator_, X_tr, y_tr, cv=dis, method="predict_proba")[:, 1]
esikler = np.round(np.arange(0.01, 1.0, 0.01), 2)
maliyet = [np.sum((p_kd >= e) & (y_tr == 0)) + 10 * np.sum((p_kd < e) & (y_tr == 1)) for e in esikler]
esik = esikler[int(np.argmin(maliyet))]
print(f"eşik (YN maliyeti = 10 x YP): {esik:.2f}, eğitim maliyeti = {min(maliyet)} "
      f"(0.50 eşiğinde {maliyet[int(np.argmin(abs(esikler - 0.5)))]});  kuramsal 1/11 = {1 / 11:.3f}")

# %% 4. Test kümesinde bir kez
p = secilen.predict_proba(X_te)[:, 1]
print(f"test AUC = {roc_auc_score(y_te, p):.4f}, Brier = {brier_score_loss(y_te, p):.4f}")
for e in (0.5, esik):
    dn, yp, yn, dp = confusion_matrix(y_te, p >= e).ravel()
    print(f"eşik {e:.2f}: DP = {dp}, YN = {yn}, YP = {yp}, DN = {dn}, doğruluk = {(dp + dn) / len(y_te):.3f}, "
          f"duyarlılık = {dp / (dp + yn):.3f}, kesinlik = {dp / (dp + yp):.3f}, maliyet = {yp + 10 * yn}")

# %% 5. Bootstrap ile test AUC ve doğruluk aralıkları
rng = np.random.default_rng(0)
auc, dog = [], []
for _ in range(5000):
    i = rng.integers(0, len(y_te), len(y_te))
    auc.append(roc_auc_score(y_te[i], p[i]))
    dog.append(np.mean((p[i] >= 0.5) == y_te[i]))
print(f"AUC %95 aralık = [{np.quantile(auc, .025):.3f}; {np.quantile(auc, .975):.3f}], "
      f"doğruluk %95 aralık = [{np.quantile(dog, .025):.3f}; {np.quantile(dog, .975):.3f}]")
