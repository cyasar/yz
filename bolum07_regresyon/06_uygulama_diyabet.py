"""Uygulama 7.1 — scikit-learn ile uçtan uca regresyon iş akışı (Diyabet veri seti)."""
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_diabetes(return_X_y=True, as_frame=True)
print("Veri boyutu:", X.shape)

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
cv = KFold(n_splits=5, shuffle=True, random_state=42)
alfalar = np.logspace(-3, 3, 61)

modeller = {
    "OLS": make_pipeline(StandardScaler(), LinearRegression()),
    "Ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=alfalar)),
    "Lasso": make_pipeline(StandardScaler(), LassoCV(alphas=alfalar, cv=cv, max_iter=50000)),
    "ElasticNet": make_pipeline(StandardScaler(),
                                ElasticNetCV(alphas=alfalar, l1_ratio=[.1, .5, .9],
                                             cv=cv, max_iter=50000)),
}

print(f"{'Model':<11}{'CV R2':>8}{'Test R2':>9}{'RMSE':>8}{'MAE':>8}  alfa")
for ad, model in modeller.items():
    cv_r2 = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="r2").mean()
    model.fit(X_tr, y_tr)
    tahmin = model.predict(X_te)
    reg = model[-1]
    alfa = getattr(reg, "alpha_", "-")
    alfa = f"{alfa:.3g}" if alfa != "-" else alfa
    print(f"{ad:<11}{cv_r2:8.3f}{r2_score(y_te, tahmin):9.3f}"
          f"{np.sqrt(mean_squared_error(y_te, tahmin)):8.2f}"
          f"{mean_absolute_error(y_te, tahmin):8.2f}  {alfa}")

lasso = modeller["Lasso"][-1]
print("Lasso'nun sıfırladığı özellikler:",
      [f for f, c in zip(X.columns, lasso.coef_) if abs(c) < 1e-8])
