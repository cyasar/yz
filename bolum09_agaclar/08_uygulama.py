"""Bölüm 9.9 uygulaması: Diyabet verisi ve Friedman fonksiyonunda doğrusal model ile ağaçlar (Tablo 9.5 ve 9.6)."""
# %% 1. Adaylar
import numpy as np
from sklearn.datasets import load_diabetes, make_friedman1
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

ic = KFold(5, shuffle=True, random_state=1)
dis = KFold(5, shuffle=True, random_state=2)


def adaylar():
    return {
        "Ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 61))),
        "Tek ağaç (budanmış)": GridSearchCV(DecisionTreeRegressor(random_state=0),
                                            {"max_depth": [2, 3, 4, 6, None], "min_samples_leaf": [1, 5, 20]}, cv=ic),
        "Rastgele orman": GridSearchCV(RandomForestRegressor(300, random_state=0, n_jobs=-1),
                                       {"max_features": [0.33, 0.6, 1.0], "min_samples_leaf": [1, 5, 10]}, cv=ic),
        "Gradyan artırma": GridSearchCV(GradientBoostingRegressor(random_state=0, subsample=0.8),
                                        {"max_depth": [1, 2, 3], "learning_rate": [0.03, 0.1], "n_estimators": [50, 100, 200, 400]},
                                        cv=ic, n_jobs=-1),
    }


def karsilastir(X, y, baslik):
    Xe, Xt, ye, yt = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"--- {baslik}: {len(ye)} eğitim, {len(yt)} test")
    for ad, m in adaylar().items():
        cv = cross_val_score(m, Xe, ye, cv=dis)
        m.fit(Xe, ye)
        rmse = np.sqrt(np.mean((m.predict(Xt) - yt) ** 2))
        print(f"{ad:20s} iç içe ÇD R2 = {cv.mean():.3f} ± {cv.std(ddof=1):.3f}, test R2 = {m.score(Xt, yt):.3f}, RMSE = {rmse:.2f}",
              getattr(m, "best_params_", ""))


# %% 2. Diyabet (Bölüm 7.10'daki ayırmanın aynısı)
karsilastir(*load_diabetes(return_X_y=True), "Diyabet")

# %% 3. Friedman fonksiyonu: doğrusal olmayan ve etkileşimli
karsilastir(*make_friedman1(1000, noise=1.0, random_state=0), "Friedman 1")
