"""Örnek Problem 6.16 — İki sınıflandırıcıyı karşılaştırmak: McNemar testi ve eşli bootstrap."""
# %% 200 test örneği: A 170 doğru, B 178 doğru
import numpy as np
from scipy.stats import binomtest, chi2

b, c = 6, 14                      # b: yalnız A doğru, c: yalnız B doğru
p_tam = binomtest(min(b, c), b + c, 0.5).pvalue
ki2 = (abs(b - c) - 1) ** 2 / (b + c)
print(f"tam McNemar p = {p_tam:.4f};  ki-kare = {ki2:.2f}, p = {chi2.sf(ki2, 1):.4f}")

# %% Eşli bootstrap: doğruluk farkı için %95 aralık
fark = np.repeat([0, -1, 1], [200 - b - c, b, c])     # B doğru - A doğru
rng = np.random.default_rng(0)
orn = rng.choice(fark, size=(20_000, 200)).mean(axis=1)
print(f"fark = {fark.mean():.3f}, %95 aralık = [{np.quantile(orn, 0.025):.3f}; {np.quantile(orn, 0.975):.3f}]")

# %% Aynı oranlar, 5 kat büyük test kümesi
print(f"n = 1000 (b = 30, c = 70): p = {binomtest(30, 100, 0.5).pvalue:.6f}")
