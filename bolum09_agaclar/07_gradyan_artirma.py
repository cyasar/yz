"""Örnek Problem 9.9 (gradyan artırma elle), 9.10 (ikinci derece kazanç), öğrenme oranı ve Şekil 9.5."""
# %% Örnek 9.9
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor

from ortak import sekil_kaydet

x = np.array([1.0, 2, 3, 4])
y = np.array([5.0, 7, 12, 16])
F, nu = np.full(4, y.mean()), 0.5
print("F0 =", F, " MSE =", np.mean((y - F) ** 2))
for m in (1, 2):
    artik = y - F
    agac = DecisionTreeRegressor(max_depth=1).fit(x[:, None], artik)
    F = F + nu * agac.predict(x[:, None])
    print(f"tur {m}: artık = {artik.round(3)}, eşik = {agac.tree_.threshold[0]}, F = {F.round(3)}, MSE = {np.mean((y - F) ** 2):.3f}")
g = GradientBoostingRegressor(n_estimators=2, learning_rate=0.5, max_depth=1).fit(x[:, None], y)
print("scikit-learn:", g.predict(x[:, None]).round(3))

# %% Örnek 9.10: kazanç ve yaprak değeri (kare kayıp: g = F - y, h = 1)
gr = np.full(4, y.mean()) - y
for lam in (0, 1, 4):
    puan = lambda i: gr[i].sum() ** 2 / (len(gr[i]) + lam)
    s, d = slice(0, 2), slice(2, 4)
    print(f"lambda = {lam}: kazanç = {0.5 * (puan(s) + puan(d) - puan(slice(0, 4))):.3f}, "
          f"yapraklar = {-gr[s].sum() / (2 + lam):.3f}, {-gr[d].sum() / (2 + lam):.3f}")

# %% Öğrenme oranı ve ağaç sayısı: sinüs verisi
r = np.random.default_rng(1)
xe = np.sort(r.uniform(0, 6, 80))
ye = np.sin(xe) + r.normal(0, 0.3, 80)
xt = np.linspace(0, 6, 500)
yt = np.sin(xt)
egriler = {}
for oran in (1.0, 0.1, 0.02):
    m = GradientBoostingRegressor(n_estimators=1000, learning_rate=oran, max_depth=2, random_state=0).fit(xe[:, None], ye)
    e = np.array([np.mean((p - yt) ** 2) for p in m.staged_predict(xt[:, None])])
    egriler[oran] = e
    print(f"oran = {oran}: en iyi ağaç sayısı = {e.argmin() + 1}, hata = {e.min():.4f}, 1000 ağaçta = {e[-1]:.4f}")

# %% Şekil 9.5
fig, eks = plt.subplots(1, 2, figsize=(10.5, 3.9))
eks[0].scatter(xe, ye, s=12, c="gray")
for B, c in ((1, "#2E7D32"), (10, "#1F3A5F"), (100, "#C0392B")):
    m = GradientBoostingRegressor(n_estimators=B, learning_rate=0.1, max_depth=2, random_state=0).fit(xe[:, None], ye)
    eks[0].plot(xt, m.predict(xt[:, None]), color=c, label=f"{B} ağaç")
eks[0].set(xlabel="x", ylabel="y", title="Tahmin adım adım kurulur (oran 0,1)")
for (oran, e), c in zip(egriler.items(), ("#C0392B", "#1F3A5F", "#2E7D32")):
    eks[1].plot(np.arange(1, 1001), e, color=c, label=f"oran = {oran}".replace(".", ","))
eks[1].set(xscale="log", xlabel="ağaç sayısı", ylabel="gerçek eğriye göre MSE", title="Öğrenme oranı", ylim=(0, 0.25))
for ax in eks:
    ax.legend()
    ax.grid(alpha=0.3)
sekil_kaydet(fig, "sekil_9_5_artirma.png")
