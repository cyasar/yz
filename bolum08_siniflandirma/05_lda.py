"""Örnek Problem 8.7: doğrusal ayırma analizi (LDA) ve Şekil 8.3."""
# %% Örnek 8.7
import numpy as np
import matplotlib.pyplot as plt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from ortak import sekil_kaydet

m0, m1 = np.array([4.0, 3.0]), np.array([6.0, 7.0])
S = np.array([[4.0, 2.0], [2.0, 3.0]])
Si = np.linalg.inv(S)
w = Si @ (m1 - m0)
b = -w @ (m0 + m1) / 2
x = np.array([7.0, 5.0])
print("w =", w, " b =", b)
z = w @ x + b
print(f"z = {z:.2f}, P(1|x) = {1 / (1 + np.exp(-z)):.4f}")
print("Öklid uzaklıkları:", [round(float(np.linalg.norm(x - m)), 3) for m in (m0, m1)])
print("Mahalanobis kareleri:", [round(float((x - m) @ Si @ (x - m)), 3) for m in (m0, m1)])
for pi1 in (0.2, 0.8):
    print(f"önsel P(1) = {pi1}: P(1|x) = {1 / (1 + np.exp(-z - np.log(pi1 / (1 - pi1)))):.4f}")

# %% Veriden öğrenme: aynı dağılımlardan 2000'er örnek
r = np.random.default_rng(0)
X = np.vstack([r.multivariate_normal(m0, S, 2000), r.multivariate_normal(m1, S, 2000)])
y = np.repeat([0, 1], 2000)
lda = LinearDiscriminantAnalysis().fit(X, y)
print("LDA:", lda.coef_[0].round(3), lda.intercept_.round(3), " doğruluk:", round(lda.score(X, y), 4))

# %% Şekil 8.3
fig, ax = plt.subplots(figsize=(6.2, 4.8))
for s, c, m in ((0, "#1F3A5F", m0), (1, "#C0392B", m1)):
    P = X[y == s][:250]
    ax.scatter(P[:, 0], P[:, 1], s=9, c=c, alpha=0.4, label=f"sınıf {s}")
    ax.plot(*m, "X", c=c, ms=13, mec="white")
xx = np.linspace(-2, 12, 5)
ax.plot(xx, -(w[0] * xx + b) / w[1], "k-", label="LDA sınırı")
orta, d = (m0 + m1) / 2, m1 - m0
ax.plot(xx, orta[1] - d[0] / d[1] * (xx - orta[0]), "k:", label="orta dikme (Öklid)")
ax.plot(*x, "*", c="#2E7D32", ms=16, label="yeni nokta (7; 5)")
ax.set(xlim=(-2, 12), ylim=(-2, 12), xlabel="$x_1$", ylabel="$x_2$")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
sekil_kaydet(fig, "sekil_8_3_lda.png")
