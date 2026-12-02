"""Örnek Problem 8.5 (üç sınıflı softmax) ve gradyanın sayısal kontrolü."""
# %% Örnek 8.5
import numpy as np


def softmax(z):
    e = np.exp(z - z.max())                  # en büyüğü çıkarmak taşmayı önler
    return e / e.sum()


z = np.array([2.0, 1.0, 0.0])                # kâğıt, plastik, cam
y = np.array([0.0, 1.0, 0.0])                # gerçek sınıf: plastik
p = softmax(z)
print("p =", p.round(4), " kayıp =", round(float(-np.log(p[1])), 4))
print("gradyan p - y =", (p - y).round(4))
print("hepsine 100 eklenirse:", softmax(z + 100).round(4))

# %% Sayısal gradyan kontrolü
h = 1e-6
print("sayısal:", np.array([(np.log(softmax(z - h * e)[1]) - np.log(softmax(z + h * e)[1])) / (2 * h)
                            for e in np.eye(3)]).round(4))

# %% İki sınıfta softmax = sigmoid
print("softmax:", softmax(np.array([1.5, 0.3]))[0].round(6), " sigmoid(1.2):", round(float(1 / (1 + np.exp(-1.2))), 6))

# %% Bir gradyan adımı: x = (1, 2), W = 0, b = 0, eta = 0.5
x = np.array([1.0, 2.0])
W, b = np.zeros((3, 2)), np.zeros(3)
g = softmax(W @ x + b) - y
W, b = W - 0.5 * np.outer(g, x), b - 0.5 * g
print("W =\n", W.round(4), "\nb =", b.round(4), " p =", softmax(W @ x + b).round(4))
