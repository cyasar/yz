"""Bölüm 13 alıştırmalarının cevaplarını kontrol eden betik (önce kendiniz çözün!)."""
# %% Alıştırmalar
import numpy as np

s = np.array([0.6, 0.1]) / 0.5
print("13.1:", (np.exp(s) / np.exp(s).sum()).round(4), round(-np.log(np.exp(s)[0] / np.exp(s).sum()), 4))
print("13.2: ln 64 =", round(np.log(64), 4))
kl = lambda m, v: 0.5 * (m**2 + v - 1 - np.log(v))
print("13.3:", round(kl(0.5, 0.5), 4), " iki boyut (0,5;0,5) ve (-1;1):", round(kl(0.5, 0.5) + kl(-1, 1), 4))
e = np.array([-1.0, 0.5])
print("13.4:", (3 + 0.2 * e).tolist())
p, q = np.array([0.8, 0.2]), np.array([0.4, 0.6])
D = p / (p + q)
m = (p + q) / 2
js = 0.5 * (p * np.log(p / m)).sum() + 0.5 * (q * np.log(q / m)).sum()
print("13.5:", D.round(4), " V =", ((p * np.log(D)).sum() + (q * np.log(1 - D)).sum()).round(4), " JS =", js.round(4))
fi = lambda z: np.exp(-z**2 / 2) / np.sqrt(2 * np.pi)
print("13.6: p_x(0) =", round(fi(0.25) / 4, 4))
z = np.array([1.0, 2.0])
x2 = z[1] * np.exp(0.5 * z[0]) - z[0]
print("13.7: x =", (z[0], round(x2, 4)), " log|det| = 0.5")
a = np.array([0.9, 0.8])
print("13.8: ab =", np.prod(a), " ortalama =", round(3 * np.sqrt(np.prod(a)), 4), " varyans =", round(1 - np.prod(a), 4))
xt = 1.5
print("13.9: x0 =", round((xt - np.sqrt(0.36) * 0.5) / np.sqrt(0.64), 4))
print("13.10: kılavuz:", 0.2 + 3 * (0.5 - 0.2))
