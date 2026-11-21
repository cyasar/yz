"""Bölüm 4 alıştırmalarının sayısal cevaplarını doğrular (Ek D)."""
import numpy as np
from scipy import stats

print(f"4.1 P(çalışmadı | kaldı) = {26/38:.4f}, P(kaldı | çalışmadı) = {26/40:.4f}")
on = 0.001
print(f"4.2 P(hasta | +) = {0.95*on/(0.95*on+0.05*(1-on)):.4f}")
B = stats.binom(20, 0.25)
print(f"4.3 E = {B.mean()}, P(X>=10) = {B.sf(9):.5f}, P(X>=12) = {B.sf(11):.6f}")
N = stats.norm(170, 8)
print(f"4.4 P(boy>186) = {N.sf(186):.4f}, P(162<boy<178) = {N.cdf(178)-N.cdf(162):.4f}, %95 üst sınır = {N.ppf(0.95):.2f}")
P = stats.poisson(2)
print(f"4.5 P(0) = {P.pmf(0):.4f}, P(X>=5) = {P.sf(4):.4f}; 10 s: E = 20, std = {np.sqrt(20):.3f}")
T = np.array([2.01, 1.98, 2.03, 2.00, 1.99])
print(f"4.6 ort = {T.mean():.4f}, s = {T.std(ddof=1):.4f}, std hata = {T.std(ddof=1)/np.sqrt(len(T)):.4f}, "
      f"g = 4π²L/T² (L=1 m) = {4*np.pi**2/T.mean()**2:.3f}")
print("4.7 Poisson MLE =", np.mean([2, 4, 3, 1, 5]))
p = np.array([0.5, 0.25, 0.125, 0.125])
print("4.8 H =", -np.sum(p * np.log2(p)), "bit")
p = np.full(4, 0.25); q = np.array([0.4, 0.3, 0.2, 0.1])
print(f"4.9 KL(p||q) = {np.sum(p*np.log(p/q)):.4f} nat, KL(q||p) = {np.sum(q*np.log(q/p)):.4f} nat")
print(f"Test 6: H(0,5;0,5) = 1; Test 9: -ln 0,8 = {-np.log(0.8):.4f}")
