"""Örnek 4.6 ve Şekil 4.2 — kovaryans, korelasyon ve çok değişkenli normal dağılım."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

SEKIL = Path(__file__).resolve().parents[2] / "kitap" / "sekiller"
np.set_printoptions(precision=3, suppress=True)

# Örnek 4.6: altı öğrencinin Matematik ve Fizik notları
mat = np.array([60, 70, 80, 90, 50, 70], dtype=float)
fiz = np.array([65, 70, 85, 90, 55, 65], dtype=float)
print("ortalamalar:", mat.mean(), fiz.mean())
dm, df = mat - mat.mean(), fiz - fiz.mean()
print("sapmalar mat:", dm, "\nsapmalar fiz:", df, "\nçarpımlar:", dm * df, " toplam:", (dm * df).sum())
n = len(mat)
print("Var(mat) =", (dm ** 2).sum() / (n - 1), " Var(fiz) =", (df ** 2).sum() / (n - 1),
      " Cov =", (dm * df).sum() / (n - 1))
S = np.cov(mat, fiz)
print("kovaryans matrisi (n-1):\n", S)
print("korelasyon:", np.corrcoef(mat, fiz)[0, 1])
lam, V = np.linalg.eigh(S)
print("özdeğerler:", lam, "\nözvektörler:\n", V, "\nbirinci yönün payı:", lam[-1] / lam.sum())

# Şekil 4.2: üç farklı kovaryans
fig, eksen = plt.subplots(1, 3, figsize=(11, 3.6))
X, Y = np.meshgrid(np.linspace(-3, 3, 200), np.linspace(-3, 3, 200))
rng = np.random.default_rng(0)
for ax, (baslik, C) in zip(eksen, [("Bağımsız, eşit varyans", [[1, 0], [0, 1]]),
                                   ("Bağımsız, farklı varyans", [[2, 0], [0, 0.4]]),
                                   ("Pozitif korelasyon (ρ = 0,8)", [[1, 0.8], [0.8, 1]])]):
    dag = stats.multivariate_normal([0, 0], C)
    ax.contour(X, Y, dag.pdf(np.dstack([X, Y])), levels=6, colors="#1f3a5f", linewidths=1)
    ornek = dag.rvs(300, random_state=rng)
    ax.scatter(ornek[:, 0], ornek[:, 1], s=4, alpha=0.4, color="#1f77b4")
    ax.set_title(baslik, fontsize=10); ax.set_aspect("equal"); ax.grid(alpha=0.3)
    ax.set_xlim(-3, 3); ax.set_ylim(-3, 3)
fig.tight_layout(); fig.savefig(SEKIL / "sekil_4_2_cok_degiskenli_normal.png", dpi=200)
