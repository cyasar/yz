"""Örnek Problem 13.5 (en iyi ayırt edici), 13.6 (değişken dönüşümü), 13.7 (kuplaj katmanı)."""
# %% Örnek 13.5
import numpy as np

p, q = np.array([0.5, 0.5, 0.0]), np.array([0.25, 0.25, 0.5])
D = p / (p + q)
V = (p[p > 0] * np.log(D[p > 0])).sum() + (q * np.log(1 - D)).sum()
m = (p + q) / 2
kl = lambda a, b: (a[a > 0] * np.log(a[a > 0] / b[a > 0])).sum()
js = 0.5 * kl(p, m) + 0.5 * kl(q, m)
print("D* =", D.round(4).tolist(), " V =", V.round(4), " JS =", js.round(4), " 2 JS - ln 4 =", (2 * js - np.log(4)).round(4))
print("p = q ise V =", -np.log(4).round(4), " ayrık destekte JS = ln 2 =", np.log(2).round(4))

# %% Örnek 13.6: x = 2z + 1, z ~ N(0,1), x = 3
fi = lambda z: np.exp(-z**2 / 2) / np.sqrt(2 * np.pi)
print("p_x(3) =", (fi(1) / 2).round(4))

# %% Örnek 13.7: kuplaj, s(z1) = z1, t(z1) = 2 z1, z = (0.5, 1)
z = np.array([0.5, 1.0])
x = np.array([z[0], z[1] * np.exp(z[0]) + 2 * z[0]])
geri = np.array([x[0], (x[1] - 2 * x[0]) * np.exp(-x[0])])
logp = -np.log(2 * np.pi) - (z**2).sum() / 2 - z[0]
print("x =", x.round(4).tolist(), " geri =", geri.tolist(), " log|det| =", z[0], " ln p(x) =", logp.round(4))
h = 1e-6
f = lambda z: np.array([z[0], z[1] * np.exp(z[0]) + 2 * z[0]])
J = np.array([(f(z + h * np.eye(2)[j]) - f(z - h * np.eye(2)[j])) / (2 * h) for j in range(2)]).T
print("sayısal log|det J| =", np.log(abs(np.linalg.det(J))).round(6))
