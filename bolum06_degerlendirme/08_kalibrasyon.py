"""Örnek Problem 6.15 (hava tahmini: Brier, log kayıp, ECE) ve sıcaklık ölçekleme (Şekil 6.5)."""
# %% Örnek 6.15: iki tahminci, aynı 10 gün
import numpy as np
from scipy.optimize import minimize_scalar

from ortak import plt, sekil_kaydet

y = np.array([1, 1, 1, 1, 0, 1, 1, 0, 0, 0])          # yağmur yağdı mı?
A = np.array([0.8] * 5 + [0.3] * 5)
B = np.array([0.95] * 5 + [0.05] * 5)


def brier(p, y):
    return np.mean((p - y) ** 2)


def log_kayip(p, y):
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def ece(p, y, kutular=10):
    kutu = np.minimum((p * kutular).astype(int), kutular - 1)
    return sum(np.mean(kutu == k) * abs(p[kutu == k].mean() - y[kutu == k].mean())
               for k in range(kutular) if np.any(kutu == k))


for ad, p in (("A", A), ("B", B)):
    print(f"{ad}: doğruluk = {np.mean((p >= 0.5) == y):.1f}, Brier = {brier(p, y):.4f}, "
          f"log kayıp = {log_kayip(p, y):.4f}, ECE = {ece(p, y):.3f}")


# %% Sıcaklık ölçekleme: aşırı emin bir model (gerçek logit'in 2.5 katını söylüyor)
def sigma(z):
    return 1 / (1 + np.exp(-z))


rng = np.random.default_rng(4)
z = rng.normal(0, 1.5, 20_000)
e = (rng.random(z.size) < sigma(z)).astype(float)
modelin = 2.5 * z
dog, tst = slice(0, 5000), slice(5000, None)
T = minimize_scalar(lambda T: log_kayip(sigma(modelin[dog] / T), e[dog]), bounds=(0.5, 10), method="bounded").x
print(f"bulunan sıcaklık T = {T:.3f}")
for ad, p in (("önce", sigma(modelin[tst])), ("sonra", sigma(modelin[tst] / T))):
    print(f"{ad}: doğruluk = {np.mean((p >= 0.5) == e[tst]):.4f}, ECE = {ece(p, e[tst]):.4f}, "
          f"Brier = {brier(p, e[tst]):.4f}, log kayıp = {log_kayip(p, e[tst]):.4f}")

# %% Şekil 6.5: güvenilirlik grafiği
fig, ax = plt.subplots(figsize=(5.2, 4.6))
for ad, p, renk in (("Ölçeklemeden önce", sigma(modelin[tst]), "#d62728"),
                    ("Sıcaklık ölçeklemeden sonra", sigma(modelin[tst] / T), "#1f77b4")):
    kutu = np.minimum((p * 10).astype(int), 9)
    ax.plot([p[kutu == k].mean() for k in range(10)], [e[tst][kutu == k].mean() for k in range(10)],
            "o-", color=renk, label=ad)
ax.plot([0, 1], [0, 1], "k:", label="Kusursuz kalibrasyon")
ax.set_xlabel("Modelin söylediği olasılık")
ax.set_ylabel("Gerçekleşen oran")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
sekil_kaydet(fig, "sekil_6_5_kalibrasyon.png")
