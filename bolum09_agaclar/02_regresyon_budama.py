"""Örnek Problem 9.3 (regresyon ağacı), 9.4 (maliyet-karmaşıklık budaması) ve budamanın çapraz doğrulaması."""
# %% Örnek 9.3: en iyi bölme
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

x = np.arange(1, 7, dtype=float)
y = np.array([5.0, 6, 5, 12, 13, 14])
sse = lambda v: float(((v - v.mean()) ** 2).sum())
print(f"kök: ortalama = {y.mean():.3f}, SSE = {sse(y):.3f}")
for e in x[:-1] + 0.5:
    s, g = y[x <= e], y[x > e]
    print(f"eşik {e}: sol = {s.mean():.3f}, sağ = {g.mean():.3f}, SSE = {sse(s) + sse(g):.3f}")
m = DecisionTreeRegressor(max_depth=1).fit(x[:, None], y)
print("scikit-learn eşiği:", m.tree_.threshold[0], " tahmin(10) =", m.predict([[10]])[0])

# %% Örnek 9.4: R(T) + alfa * yaprak sayısı
yaprak, hata = np.array([1, 2, 4, 7]), np.array([0.40, 0.20, 0.12, 0.10])
for alfa in (0.0, 0.01, 0.05, 0.25):
    c = hata + alfa * yaprak
    print(f"alfa = {alfa}: maliyetler = {c.round(3)}, seçilen yaprak sayısı = {yaprak[c.argmin()]}")

# %% Gerçek ağaçta budama: alfa çapraz doğrulamayla seçilir
X, yy = make_moons(400, noise=0.3, random_state=0)
Xe, Xt, ye, yt = train_test_split(X, yy, test_size=0.5, random_state=0)
alfalar = DecisionTreeClassifier(random_state=0).cost_complexity_pruning_path(Xe, ye).ccp_alphas[:-1]
puan = [cross_val_score(DecisionTreeClassifier(random_state=0, ccp_alpha=a), Xe, ye, cv=5).mean() for a in alfalar]
en_iyi = alfalar[int(np.argmax(puan))]
for ad, a in (("budanmamış", 0.0), ("budanmış", en_iyi)):
    t = DecisionTreeClassifier(random_state=0, ccp_alpha=a).fit(Xe, ye)
    print(f"{ad}: alfa = {a:.4f}, yaprak = {t.get_n_leaves()}, eğitim hatası = {1 - t.score(Xe, ye):.3f}, test hatası = {1 - t.score(Xt, yt):.3f}")
