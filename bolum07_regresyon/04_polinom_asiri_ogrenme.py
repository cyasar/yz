"""Örnek 7.4 — Polinom regresyon, aşırı öğrenme ve eğitim/test hatası."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ortak import SEKIL_DIZINI

rng = np.random.default_rng(42)


def gercek_f(x):
    return np.sin(2 * np.pi * x)


n_egitim = 15
x_tr = np.sort(rng.uniform(0, 1, n_egitim))
y_tr = gercek_f(x_tr) + rng.normal(0, 0.25, n_egitim)
x_te = rng.uniform(0, 1, 500)
y_te = gercek_f(x_te) + rng.normal(0, 0.25, 500)


def polinom_matrisi(x, d):
    return np.vander(x, d + 1, increasing=True)  # [1, x, x^2, ..., x^d]


derece = range(0, 13)
egitim_hata, test_hata = [], []
for d in derece:
    beta = np.linalg.lstsq(polinom_matrisi(x_tr, d), y_tr, rcond=None)[0]
    egitim_hata.append(np.mean((polinom_matrisi(x_tr, d) @ beta - y_tr) ** 2))
    test_hata.append(np.mean((polinom_matrisi(x_te, d) @ beta - y_te) ** 2))
    print(f"d={d:2d}  eğitim MSE={egitim_hata[-1]:.4f}  test MSE={test_hata[-1]:.4f}")

en_iyi = int(np.argmin(test_hata))
print("En düşük test hatası veren derece:", en_iyi)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
xs = np.linspace(0, 1, 300)
for d, renk in [(1, "#ff7f0e"), (3, "#2ca02c"), (12, "#d62728")]:
    beta = np.linalg.lstsq(polinom_matrisi(x_tr, d), y_tr, rcond=None)[0]
    axes[0].plot(xs, polinom_matrisi(xs, d) @ beta, color=renk, label=f"d = {d}")
axes[0].plot(xs, gercek_f(xs), "k--", lw=1, label=r"Gerçek $f(x)=\sin 2\pi x$")
axes[0].scatter(x_tr, y_tr, color="black", zorder=3, s=20)
axes[0].set_ylim(-2, 2)
axes[0].set_title("(a) Az, uygun ve aşırı uydurma")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3)

axes[1].semilogy(list(derece), egitim_hata, "o-", label="Eğitim MSE")
axes[1].semilogy(list(derece), test_hata, "s-", label="Test MSE")
axes[1].set_xlabel("Polinom derecesi $d$")
axes[1].set_title("(b) Eğitim ve test hatası")
axes[1].legend()
axes[1].grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(SEKIL_DIZINI / "sekil_7_3_polinom.png", dpi=200)
