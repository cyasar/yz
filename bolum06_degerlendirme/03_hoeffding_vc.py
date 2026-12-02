"""Örnek Problem 6.4 (test kümesi büyüklüğü), 6.5 (en iyi modeli seçme yanılgısı), 6.6 (VC boyutu)."""
# %% Örnek 6.4: 1000 test örneğinde 920 doğru
import itertools
import math

import numpy as np
from scipy.optimize import linprog

n, p, delta = 1000, 0.92, 0.05
eps_h = math.sqrt(math.log(2 / delta) / (2 * n))
eps_n = 1.96 * math.sqrt(p * (1 - p) / n)
z = 1.96
merkez = (p + z**2 / (2 * n)) / (1 + z**2 / n)
yari = z / (1 + z**2 / n) * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
print(f"Hoeffding: 0.92 ± {eps_h:.4f}   normal: 0.92 ± {eps_n:.4f}   Wilson: [{merkez - yari:.4f}; {merkez + yari:.4f}]")
for eps in (0.05, 0.02, 0.01):
    print(f"eps = {eps}: Hoeffding n >= {math.ceil(math.log(2 / delta) / (2 * eps**2))}")

# %% Örnek 6.5: yazı-tura atan modeller arasından "en iyisini" seçmek
rng = np.random.default_rng(6)
n = 100
for M in (1, 10, 100, 1000):
    en_iyi = (rng.binomial(n, 0.5, (2000, M)) / n).max(axis=1)
    print(f"M = {M:4d}: en iyi doğrulama doğruluğu (ort.) = {en_iyi.mean():.3f}, "
          f"birleşim sınırı = 0.5 + {math.sqrt((math.log(M) + math.log(2 / delta)) / (2 * n)):.3f}")


# %% Örnek 6.6: düzlemdeki doğrular kaç noktayı parçalar?
def ayrilabilir(P, y):
    """y_i (w.x_i + b) >= 1 sağlayan (w, b) var mı? (doğrusal programlama)"""
    A = -y[:, None] * np.column_stack([P, np.ones(len(P))])
    return linprog(np.zeros(3), A_ub=A, b_ub=-np.ones(len(P)), bounds=[(None, None)] * 3).status == 0


def say(P):
    P = np.asarray(P, float)
    return sum(ayrilabilir(P, np.array(y, float)) for y in itertools.product([-1, 1], repeat=len(P)))


print("3 nokta (üçgen):", say([(0, 0), (1, 0), (0, 1)]), "/ 8")
print("3 nokta (aynı doğru üzerinde):", say([(0, 0), (1, 0), (2, 0)]), "/ 8")
print("4 nokta (kare):", say([(0, 0), (1, 0), (0, 1), (1, 1)]), "/ 16")
print("4 nokta (biri üçgenin içinde):", say([(0, 0), (4, 0), (0, 4), (1, 1)]), "/ 16")

# %% VC sınırının sayısal büyüklüğü (d = 3, delta = 0.05)
for n in (1000, 10_000, 100_000, 1_000_000):
    ln_buyume = 3 * math.log(2 * n * math.e / 3)
    print(f"n = {n:>9,}: sınır payı = {math.sqrt(8 / n * (ln_buyume + math.log(4 / delta))):.3f}")
