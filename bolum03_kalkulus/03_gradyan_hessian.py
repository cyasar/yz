"""Örnek 3.3–3.5, Şekil 3.2 ve 3.3 — zincir kuralı, gradyan, Jacobian, Hessian, Taylor."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEKIL = Path(__file__).resolve().parents[2] / "kitap" / "sekiller"

# Örnek 3.3: zincir kuralı, f(x) = (3x + 1)^2, x = 2
x = 2.0
u = 3 * x + 1
print("u =", u, " f =", u ** 2, " f'(x) = 2u*3 =", 2 * u * 3)
d = 1e-6
print("sayısal:", (((3 * (x + d) + 1) ** 2) - ((3 * (x - d) + 1) ** 2)) / (2 * d))

# Örnek 3.4: f(x, y) = x^2 + 3y^2, (2, 1)
f = lambda x, y: x ** 2 + 3 * y ** 2
g = np.array([2 * 2, 6 * 1])
print("f(2,1) =", f(2, 1), " gradyan =", g, " |grad| =", np.linalg.norm(g))
yon = np.array([1, 0])
print("x yönünde yönlü türev =", g @ yon)
birim = g / np.linalg.norm(g)
print("gradyan yönünde yönlü türev =", g @ birim)
# Gradyan yönünde küçük bir adım: değer ne kadar artar?
adim = 0.01
print("gradyan yönünde 0,01 adım:", f(*(np.array([2, 1]) + adim * birim)) - f(2, 1))
print("x yönünde 0,01 adım:", f(2.01, 1) - f(2, 1))
# Bir gradyan inişi adımı (eta = 0,1)
p = np.array([2.0, 1.0]) - 0.1 * g
print("GD bir adım:", p, " f =", f(*p))

# Jacobian: kutupsal -> kartezyen, det = r
r, th = 2.0, np.pi / 6
J = np.array([[np.cos(th), -r * np.sin(th)], [np.sin(th), r * np.cos(th)]])
print("Jacobian:\n", np.round(J, 4), " det =", round(np.linalg.det(J), 6))

# Örnek 3.5: Hessian
for ad, H in [("x²+3y²", np.diag([2, 6])), ("-x²-y²", np.diag([-2, -2])), ("x²-y²", np.diag([2, -2]))]:
    print(ad, "Hessian özdeğerleri:", np.linalg.eigvalsh(H))

# Taylor: e^x, x = 0,5
xx = 0.5
for n, yaklas in enumerate([1, 1 + xx, 1 + xx + xx**2 / 2, 1 + xx + xx**2 / 2 + xx**3 / 6]):
    print(f"{n}. derece: {yaklas:.6f}  hata {abs(np.exp(xx) - yaklas):.6f}")
print("e^0,5 =", np.exp(xx))
# Taylor: sqrt(4,1) ~ 2 + 0,1/4
print("kök 4,1 =", np.sqrt(4.1), " doğrusal yaklaşım =", 2 + 0.1 / 4)

# Newton adımı (karesel fonksiyonda tek adımda minimum)
H = np.diag([2.0, 6.0])
p = np.array([2.0, 1.0]) - np.linalg.solve(H, g)
print("Newton bir adım:", p)

# Şekil 3.2: kontur ve gradyanlar
X, Y = np.meshgrid(np.linspace(-3, 3, 200), np.linspace(-2, 2, 200))
fig, ax = plt.subplots(figsize=(6.5, 4.3))
cs = ax.contour(X, Y, f(X, Y), levels=[0.5, 1, 2, 4, 7, 10, 14], colors="#4a6fa5", linewidths=1)
ax.clabel(cs, fontsize=7, fmt=lambda v: f"{v:g}".replace(".", ","))
for px, py in [(2, 1), (-1.5, 1), (1, -1.2), (-2, -0.5), (0.5, 1.5)]:
    gx, gy = 2 * px, 6 * py
    s = 0.6 / np.hypot(gx, gy)         # okları aynı uzunlukta çiz (yalnızca yön önemli)
    ax.annotate("", xy=(px + s * gx, py + s * gy), xytext=(px, py),
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.6))
    ax.annotate("", xy=(px - s * gx, py - s * gy), xytext=(px, py),
                arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.6))
    ax.plot(px, py, "ko", ms=3)
ax.plot([], [], color="#d62728", label="gradyan ∇f (en dik çıkış)")
ax.plot([], [], color="#2ca02c", label="−∇f (en dik iniş)")
ax.set_aspect("equal"); ax.set_xlabel("x"); ax.set_ylabel("y")
ax.legend(fontsize=8, loc="lower right"); ax.set_xlim(-3, 3); ax.set_ylim(-2, 2)
fig.tight_layout(); fig.savefig(SEKIL / "sekil_3_2_gradyan.png", dpi=200)

# Şekil 3.3: minimum, maksimum, eyer
fig = plt.figure(figsize=(11, 3.4))
X, Y = np.meshgrid(np.linspace(-2, 2, 50), np.linspace(-2, 2, 50))
for i, (ad, Z) in enumerate([("Minimum: x² + y²", X**2 + Y**2),
                             ("Maksimum: −x² − y²", -X**2 - Y**2),
                             ("Eyer noktası: x² − y²", X**2 - Y**2)]):
    ax = fig.add_subplot(1, 3, i + 1, projection="3d")
    ax.plot_surface(X, Y, Z, cmap="viridis", alpha=0.85, linewidth=0)
    ax.scatter([0], [0], [0], color="red", s=30)
    ax.set_title(ad, fontsize=10); ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
fig.tight_layout(); fig.savefig(SEKIL / "sekil_3_3_kritik_noktalar.png", dpi=200)
