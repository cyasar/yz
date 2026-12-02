"""Bölüm 11 alıştırmalarının cevaplarını kontrol eden betik (önce kendiniz çözün!)."""
# %% 11.2 Geri yayılım: x = 2, w1 = 1, b1 = -1, ReLU, w2 = 3, b2 = 0, hedef 1
import numpy as np
from scipy.signal import correlate2d

z = 1 * 2 - 1
y = 3 * max(z, 0)
d2 = y - 1
print("11.2: y =", y, " L =", 0.5 * d2**2, " dw2 =", d2 * z, " dw1 =", d2 * 3 * 2, " db1 =", d2 * 3)

# %% 11.3 Parametre sayısı 784-100-50-10
print("11.3:", 784 * 100 + 100 + 100 * 50 + 50 + 50 * 10 + 10)

# %% 11.4 Gradyan çarpanları, 15 katman
print(f"11.4: {0.6**15:.2e}, {0.25**15:.2e}")

# %% 11.5 Evrişim
print("11.5:", correlate2d(np.array([[1, 2, 0], [0, 1, 3], [2, 1, 1]]), np.array([[1, 0], [0, -1]]), "valid").tolist())

# %% 11.6 Boyut ve parametre
b = lambda n, f, p, s: (n + 2 * p - f) // s + 1
print("11.6:", b(32, 5, 2, 1), b(32, 3, 1, 2), b(32, 7, 0, 2), " parametre:", (3 * 3 * 3 + 1) * 32)

# %% 11.7 Alıcı alan: 3x3 (adım 2), 3x3, 3x3
r, a = 1, 1
for f, s in ((3, 2), (3, 1), (3, 1)):
    r, a = r + (f - 1) * a, a * s
print("11.7:", r)

# %% 11.8 RNN: h = tanh(0.8 h + x), x = 1, 0, 0
h = 0.0
for x in (1, 0, 0):
    h = np.tanh(0.8 * h + x)
    print("11.8: h =", round(float(h), 4))

# %% 11.9 GRU: z = 0.2, önceki h = 1, aday = -0.5
print("11.9:", (1 - 0.2) * 1 + 0.2 * -0.5)

# %% 11.10 Hopfield: p = (1, 1, -1)
p = np.array([1, 1, -1])
W = np.outer(p, p) - np.eye(3)
E = lambda s: -0.5 * s @ W @ s
s = np.array([1, -1, -1])
print("11.10: W =", W.tolist(), " E(p) =", E(p), " E(s) =", E(s), " z2 =", W[1] @ s)

# %% 11.11 Dropout: 4 nöron, p = 0.5
print("11.11: beklenen =", 4 * 0.5, " alt ağ =", 2**4)
