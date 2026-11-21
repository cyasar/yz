"""Örnek 2.3 ve Şekil 2.1 — matris-vektör çarpımı, matris çarpımı, doğrusal dönüşümler."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEKIL = Path(__file__).resolve().parents[2] / "kitap" / "sekiller"

# Örnek 2.3: satırlar öğrenciler (Ayşe, Burak, Can), sütunlar ürünler (çay, simit, tost)
A = np.array([[2, 1, 0],
              [1, 2, 1],
              [0, 1, 2]])
p = np.array([10, 15, 40])          # fiyatlar (TL)
print("A p =", A @ p)
print("Sütun yorumu:", 10 * A[:, 0], "+", 15 * A[:, 1], "+", 40 * A[:, 2])

# İki kantinin fiyatları: sütunlar kantin 1 ve kantin 2
P = np.array([[10, 12],
              [15, 12],
              [40, 35]])
print("A P =\n", A @ P)

# Sıfırdan matris çarpımı
def carp(X, Y):
    m, n = len(X), len(Y[0])
    return [[sum(X[i][k] * Y[k][j] for k in range(len(Y))) for j in range(n)] for i in range(m)]
assert np.array_equal(np.array(carp(A.tolist(), P.tolist())), A @ P)

# Çarpım değişmeli değildir
B = np.array([[0, 1], [1, 0]]); C = np.array([[1, 2], [3, 4]])
print("BC =\n", B @ C, "\nCB =\n", C @ B)

# 2x2 determinant ve ters
M = np.array([[2.0, 1.0], [1.0, 3.0]])
print("det M =", round(np.linalg.det(M), 6), "\nM^-1 =\n", np.linalg.inv(M), "\n5*M^-1 =\n", 5 * np.linalg.inv(M))

# Şekil 2.1: dönüşümler
ev = np.array([[0, 0], [1, 0], [1, 1], [0.5, 1.5], [0, 1], [0, 0]]).T  # küçük bir ev
t = np.pi / 4
donusumler = {
    "Döndürme (45°)": np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]),
    "Ölçekleme": np.array([[2, 0], [0, 0.75]]),
    "Kayma": np.array([[1, 1], [0, 1]]),
    "Yansıma": np.array([[-1, 0], [0, 1]]),
    "İzdüşüm": np.array([[1, 0], [0, 0]]),
}
fig, eksenler = plt.subplots(1, 5, figsize=(13, 3))
for ax, (ad, T) in zip(eksenler, donusumler.items()):
    yeni = T @ ev
    ax.fill(ev[0], ev[1], color="#cccccc", alpha=0.6, label="önce")
    ax.plot(yeni[0], yeni[1], color="#1f77b4", lw=2, label="sonra")
    ax.fill(yeni[0], yeni[1], color="#1f77b4", alpha=0.25)
    ax.set_title(f"{ad}\ndet = {np.linalg.det(T):.2f}".replace(".", ","), fontsize=10)
    ax.set_xlim(-2, 3); ax.set_ylim(-1, 2.2); ax.set_aspect("equal"); ax.grid(alpha=0.3)
    ax.axhline(0, color="k", lw=0.5); ax.axvline(0, color="k", lw=0.5)
    print(f"{ad}: det = {np.linalg.det(T):.3f}")
eksenler[0].legend(fontsize=8, loc="lower left")
fig.tight_layout()
SEKIL.mkdir(parents=True, exist_ok=True)
fig.savefig(SEKIL / "sekil_2_1_donusumler.png", dpi=200)
