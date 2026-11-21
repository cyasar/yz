"""Bölüm 3 alıştırmalarının sayısal cevaplarını doğrular (Ek D)."""
import math

import numpy as np

from otodiff import Deger

# 3.1
print("3.1 (a) f'(2) =", 3 * 2 ** 2 - 2, " (b) g'(1) =", 2 * 1 / (1 + 1 ** 2))

# 3.2 e^x, x=0, h=0,1
h = 0.1
print(f"3.2 ileri = {(math.exp(h) - 1) / h:.6f}, merkezî = {(math.exp(h) - math.exp(-h)) / (2 * h):.6f}")

# 3.3 d/dx sigmoid(2x+1), x=0
s = 1 / (1 + math.exp(-1))
print(f"3.3 türev = {2 * s * (1 - s):.6f}")

# 3.4 f = x^2 y + y^3, (1, 2)
x, y = 1.0, 2.0
H = np.array([[2 * y, 2 * x], [2 * x, 6 * y]])
print("3.4 gradyan =", (2 * x * y, x ** 2 + 3 * y ** 2), " Hessian =", H.tolist(),
      " özdeğerler =", np.round(np.linalg.eigvalsh(H), 4))

# 3.5 U = k/2 (x^2 + y^2), k = 50, (0,1; 0,2)
k = 50
print("3.5 F = -grad U =", (-k * 0.1, -k * 0.2), " |F| =", round(math.hypot(5, 10), 3))

# 3.6 h(t) = 80 - 5t^2
t_yer = math.sqrt(80 / 5)
print("3.6 yere çarpma t =", t_yer, " hız =", -10 * t_yer, " ivme = -10")

# 3.7 f = x^3 - 3x + y^2
for xc in (1, -1):
    print(f"3.7 ({xc}, 0): Hessian köşegeni = ({6 * xc}, 2), f = {xc ** 3 - 3 * xc}")

# 3.8 cos(0,1)
print(f"3.8 cos 0,1 = {math.cos(0.1):.8f}, 1 - x²/2 = {1 - 0.01 / 2:.8f}")

# 3.9 L = (w x + b - y)^2, w=0,5, b=1, x=4, y=5
w = Deger(0.5); b = Deger(1.0)
L = (w * 4 + b - 5) ** 2
L.geri()
print("3.9 L =", L.veri, " dL/dw =", w.grad, " dL/db =", b.grad)
