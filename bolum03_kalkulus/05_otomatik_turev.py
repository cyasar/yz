"""Örnek 3.7, 3.8 ve Şekil 3.5 — hesaplama grafı ve otomatik türev."""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from otodiff import Deger

SEKIL = Path(__file__).resolve().parents[2] / "kitap" / "sekiller"

# Örnek 3.7: L = (w x + b - y)^2
w = Deger(1.0, ad="w"); b = Deger(0.5, ad="b")
x, y = 2.0, 7.0
u = w * x;   u.ad = "u = w·x"
z = u + b;   z.ad = "z = u + b"
r = z - y;   r.ad = "r = z − y"
L = r ** 2;  L.ad = "L = r²"
L.geri()
for d in (w, b, u, z, r, L):
    print(d)

# Örnek 3.8: f(x, y) = x*y + sin(x), (2, 3)
X = Deger(2.0, ad="x"); Y = Deger(3.0, ad="y")
a = X * Y; s = X.sin(); f = a + s
f.geri()
print(f"f = {f.veri:.4f}, sin 2 = {math.sin(2):.4f}, df/dx = {X.grad:.4f} "
      f"(y + cos x = {3 + math.cos(2):.4f}), df/dy = {Y.grad:.4f}")


# Gradyan kontrolü (sayısal türev ile karşılaştırma)
def fonk(xv, yv):
    return xv * yv + math.sin(xv)


e = 1e-6
sx = (fonk(2 + e, 3) - fonk(2 - e, 3)) / (2 * e)
sy = (fonk(2, 3 + e) - fonk(2, 3 - e)) / (2 * e)
print(f"sayısal: df/dx = {sx:.6f}, df/dy = {sy:.6f}")
print("göreli fark:", abs(sx - X.grad) / max(abs(sx), abs(X.grad)))

# Şekil 3.5: hesaplama grafı
fig, ax = plt.subplots(figsize=(10, 3.4))
ax.axis("off"); ax.set_xlim(-0.7, 10.6); ax.set_ylim(-0.7, 3.6)
dugum = {"w": (0, 2.6), "x": (0, 0.9), "u": (2.5, 1.75), "b": (2.5, 0.2), "z": (5, 1.0),
         "y": (5, 2.7), "r": (7.4, 1.85), "L": (9.8, 1.85)}
bilgi = {"w": ("w", 1.0, w.grad), "x": ("x", 2.0, None), "u": ("u = w·x", u.veri, u.grad),
         "b": ("b", 0.5, b.grad), "z": ("z = u + b", z.veri, z.grad), "y": ("y", 7.0, None),
         "r": ("r = z − y", r.veri, r.grad), "L": ("L = r²", L.veri, L.grad)}
kenarlar = [("w", "u"), ("x", "u"), ("u", "z"), ("b", "z"), ("z", "r"), ("y", "r"), ("r", "L")]
for a_, b_ in kenarlar:
    (x1, y1), (x2, y2) = dugum[a_], dugum[b_]
    ax.annotate("", xy=(x2 - 0.55, y2), xytext=(x1 + 0.55, y1),
                arrowprops=dict(arrowstyle="->", color="#555555", lw=1.2))


def tr(v):
    return f"{v:g}".replace(".", ",").replace("-", "−")


for k, (px, py) in dugum.items():
    ad, v, g = bilgi[k]
    renk = "#f0f0f0" if g is None else "#eef3f8"
    ax.add_patch(plt.Rectangle((px - 0.55, py - 0.42), 1.1, 0.84, fc=renk, ec="#1f3a5f", lw=1.2))
    ax.text(px, py + 0.55, ad, ha="center", fontsize=9)
    ax.text(px, py + 0.05, tr(v), ha="center", fontsize=10, color="#1f77b4", weight="bold")
    if g is not None:
        ax.text(px, py - 0.3, tr(g), ha="center", fontsize=10, color="#d62728", weight="bold")
ax.text(-0.6, -0.6, "Mavi: ileri geçişte hesaplanan değer     "
        "Kırmızı: geri geçişte hesaplanan ∂L/∂(düğüm)     Gri kutular: sabit veriler", fontsize=9)
fig.tight_layout(); fig.savefig(SEKIL / "sekil_3_5_hesaplama_grafi.png", dpi=200)
