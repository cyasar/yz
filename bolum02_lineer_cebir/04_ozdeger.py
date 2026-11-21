"""Örnek 2.6, 2.7 ve Şekil 2.2 — özdeğerler, kuvvet yöntemi, Markov zinciri."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEKIL = Path(__file__).resolve().parents[2] / "kitap" / "sekiller"

# Örnek 2.6
A = np.array([[2.0, 1.0], [1.0, 2.0]])
lam, V = np.linalg.eigh(A)
print("özdeğerler:", lam, "\nözvektörler (sütunlar):\n", V)
print("A(1,1) =", A @ [1, 1], " A(1,-1) =", A @ [1, -1], " A(1,0) =", A @ [1, 0])
print("iz =", np.trace(A), " det =", np.linalg.det(A))

# Kuvvet yöntemi (sıfırdan)
v = np.array([1.0, 0.0])
for k in range(1, 8):
    v = A @ v
    v = v / np.linalg.norm(v)
    print(f"adım {k}: v = ({v[0]:.4f}, {v[1]:.4f})  Rayleigh = {v @ A @ v:.4f}")

# Şekil 2.2: birim çember -> elips, özvektörler
t = np.linspace(0, 2 * np.pi, 200)
cember = np.vstack([np.cos(t), np.sin(t)])
elips = A @ cember
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.plot(*cember, color="#888888", lw=1.2, label="birim çember")
ax.plot(*elips, color="#1f77b4", lw=2, label="A ile dönüşmüş hâli")
for li, vi, renk in zip(lam, V.T, ["#2ca02c", "#d62728"]):
    ax.annotate("", xy=vi, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=renk, lw=1.5, ls="--"))
    ax.annotate("", xy=li * vi, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=renk, lw=2.5))
    ax.text(*(li * vi * 1.1 + ([-0.9, 0.15] if li < 2 else [0.1, 0.1])), f"λ = {li:.0f}", color=renk, fontsize=11)
w = np.array([1.0, 0.0])
ax.annotate("", xy=A @ w, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="#ff7f0e", lw=2))
ax.text(*(A @ w + [0.1, -0.55]), "A(1, 0) = (2, 1)\nyön değişti", color="#ff7f0e", fontsize=9)
ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend(loc="lower right", fontsize=9)
ax.set_xlim(-3.3, 3.3); ax.set_ylim(-3.3, 3.3)
fig.tight_layout(); fig.savefig(SEKIL / "sekil_2_2_ozvektor.png", dpi=200)

# Örnek 2.7: yemekhane (Y) / kantin (K) Markov zinciri. Sütunlar "bugün", satırlar "yarın".
P = np.array([[0.8, 0.4], [0.2, 0.6]])
x = np.array([1.0, 0.0])
for gun in range(0, 11):
    if gun in (0, 1, 2, 3, 5, 10):
        print(f"gün {gun:2d}: Y = {x[0]:.4f}, K = {x[1]:.4f}")
    x = P @ x
lamP, VP = np.linalg.eig(P)
print("P özdeğerleri:", lamP)
d = VP[:, np.argmax(lamP)]; d = d / d.sum()
print("durağan dağılım:", d)
