"""Ek D: kendi kontrol betiği olmayan Bölüm 1 ve 7 alıştırmalarının sayıları."""
import numpy as np

# %% Bölüm 1
arti = np.zeros((5, 5), int)
arti[:, 2] = arti[2] = 1
L = np.zeros((5, 5), int)
L[:, 0] = L[4] = 1
print("1.3 nokta çarpımı:", (L * arti).sum())
sig = lambda z: 1 / (1 + np.exp(-z))
print("1.4", [round(sig(0.5 * a - u + 0.25), 3) for a, u in ((1, 0), (0, 0), (1, 1), (0, 1))])
m, x = np.array([50, 100, 150, 200, 250]), np.array([2.1, 3.9, 6.1, 8.0, 9.9])
w = (m @ x) / (m @ m)                          # cm / g, sıfırdan geçen doğru
print("1.6 w =", w.round(5), "cm/g, k =", round(9.81 * 1e-3 / (w * 1e-2), 2), "N/m")

# %% Bölüm 7
x, y = np.array([18, 22, 25, 28, 32]), np.array([40, 52, 60, 71, 82])
b = ((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum()
a = y.mean() - b * x.mean()
print("7.2 eğim, sabit:", b.round(3), a.round(2), "30:", (a + 30 * b).round(1), "5:", (a + 5 * b).round(1))
A = np.array([[5, 255, 33], [255, 13925, 1740], [33, 1740, 223]])
print("7.3", np.linalg.solve(A, [39, 2095, 266]).round(4))
l = np.linalg.eigvalsh([[2, 12], [12, 88]])
print("7.5 özdeğerler:", l.round(4), "sınır:", (2 / l[1]).round(5))
print("7.6", [round(170 / (40 + k), 3) for k in (80, 1000)])
t, s = np.arange(6) / 10, np.array([0, 0.06, 0.19, 0.45, 0.77, 1.24])
c = np.linalg.lstsq(np.c_[np.ones(6), t, t**2], s, rcond=None)[0]
print("7.10 katsayılar:", c.round(4), "g =", (2 * c[2]).round(2))
r = np.random.default_rng(0)
X, y = r.normal(size=(20, 100)), r.normal(size=20)
w = np.zeros(100)
for _ in range(5000):
    w -= 0.01 * X.T @ (X @ w - y) / 1
print("7.9 pinv ile fark:", np.abs(w - np.linalg.pinv(X) @ y).max() < 1e-8)
