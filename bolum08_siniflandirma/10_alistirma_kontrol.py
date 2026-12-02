"""Bölüm 8 alıştırmalarının cevaplarını kontrol eden betik (önce kendiniz çözün!)."""
# %% 8.1 VEYA kapısı için algılayıcı
import math

import numpy as np
from sklearn.svm import SVC

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([-1, 1, 1, 1])
w, b, duzeltme = np.zeros(2), 0.0, 0
for tur in range(1, 50):
    hata = 0
    for x_i, y_i in zip(X, y):
        if y_i * (w @ x_i + b) <= 0:
            w, b, hata = w + y_i * x_i, b + y_i, hata + 1
    duzeltme += hata
    if hata == 0:
        break
print(f"8.1: w = {w}, b = {b}, düzeltme = {duzeltme}, hatasız tur = {tur}")

# %% 8.2 Bahis oranı
sigma = lambda z: 1 / (1 + np.exp(-z))
print(f"8.2: p(6) = {sigma(-3 + 0.5 * 6):.3f}, p(8) = {sigma(-3 + 0.5 * 8):.3f}, "
      f"iki saatlik çarpan = {math.exp(1):.3f}, p = 0.9 için x = {(math.log(9) + 3) / 0.5:.2f}")

# %% 8.4 Bir gradyan ve bir Newton adımı
x, t = np.array([-1.0, 0, 1, 2]), np.array([0.0, 1, 0, 1])
g, h = np.mean((0.5 - t) * x), np.mean(0.25 * x**2)
print(f"8.4: gradyan = {g:.4f}, Hessian = {h:.4f}, gradyan adımı = {-g:.4f}, Newton adımı = {-g / h:.4f}")

# %% 8.5 Softmax
z = np.array([1.0, 1.0, 3.0])
p = np.exp(z) / np.exp(z).sum()
print("8.5: p =", p.round(4), f" kayıp = {-math.log(p[2]):.4f}, gradyan =", (p - [0, 0, 1]).round(4))

# %% 8.7 Naive Bayes: "toplantı kazan"
normal, istenmeyen = 0.6 * (7 / 16) * (2 / 16), 0.4 * (2 / 14) * (6 / 14)
print(f"8.7: {normal:.5f} {istenmeyen:.5f} P(istenmeyen) = {istenmeyen / (normal + istenmeyen):.4f}")

# %% 8.9 k-NN
V = np.array([[3, 2], [2, 4], [1, 4], [4, 4], [0, 3], [5, 4]], dtype=float)
s = np.array(list("BAABAB"))
u = np.linalg.norm(V - [4, 3], axis=1)
sira = np.argsort(u, kind="stable")
print("8.9:", [(s[i], round(float(u[i]), 3)) for i in sira])

# %% 8.10 Tek boyutlu SVM
m = SVC(kernel="linear", C=1e6).fit(np.array([[0.0], [1], [3], [5]]), [-1, -1, 1, 1])
print("8.10: w =", m.coef_.round(4), " b =", m.intercept_.round(4), " alfa*y =", m.dual_coef_.round(4))

# %% 8.11 Yumuşak pay amacı
P, q = np.array([[3, 0], [1.5, 1], [0.5, 0]]), np.array([1, 1, -1])
w, b = np.array([1.0, 0.0]), -1.0
pay = q * (P @ w + b)
print("8.11: paylar =", pay, " menteşe =", np.maximum(0, 1 - pay), " amaç =", 0.5 * w @ w + np.maximum(0, 1 - pay).sum())

# %% 8.12 İkinci derece çekirdeğin özellik sayısı
print("8.12:", [math.comb(d + 2, 2) for d in (2, 100, 784)])
