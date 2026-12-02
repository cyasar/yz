"""Örnek Problem 8.2 (bahis oranı), 8.3 (gradyan inişi ve Newton), 8.4 (ayrılabilir veri) ve Şekil 8.2."""
# %% Örnek 8.2: katsayıyı yorumlamak
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

from ortak import sekil_kaydet

sigma = lambda z: 1 / (1 + np.exp(-z))
for saat in (3, 5, 6, 8):
    p = sigma(-4 + 0.8 * saat)
    print(f"{saat} saat: z = {-4 + 0.8 * saat:.1f}, p = {p:.3f}, bahis = {p / (1 - p):.3f}")
print(f"bir saatin etkisi: bahis x {np.exp(0.8):.3f}")

# %% Örnek 8.3: dört nokta, w = 0'dan başla
x = np.array([-2.0, -1, 1, 2])
y = np.array([0.0, 1, 0, 1])
kayip = lambda w: -np.mean(y * np.log(sigma(w * x)) + (1 - y) * np.log(1 - sigma(w * x)))
gradyan = lambda w: np.mean((sigma(w * x) - y) * x)
hessian = lambda w: np.mean(sigma(w * x) * (1 - sigma(w * x)) * x**2)
print(f"w = 0: kayıp = {kayip(0):.4f}, gradyan = {gradyan(0):.4f}, Hessian = {hessian(0):.4f}")
wg = wn = 0.0
for adim in range(1, 6):
    wg = wg - 1.0 * gradyan(wg)
    wn = wn - gradyan(wn) / hessian(wn)
    print(f"adım {adim}: gradyan inişi w = {wg:.4f}, Newton w = {wn:.6f}, kayıplar = {kayip(wg):.4f} / {kayip(wn):.4f}")
m = LogisticRegression(penalty=None, tol=1e-10).fit(x[:, None], y)
print(f"scikit-learn: w = {m.coef_[0, 0]:.4f}, b = {abs(m.intercept_[0]):.4f}")

# %% Örnek 8.4: ayrılabilir veride ağırlık durmadan büyür
y_ayr = np.array([0.0, 0, 1, 1])
w = 0.0
for adim in range(1, 100001):
    w -= 1.0 * np.mean((sigma(w * x) - y_ayr) * x)
    if adim in (10, 100, 1000, 10000, 100000):
        print(f"adım {adim:6d}: w = {w:6.3f}, kayıp = {np.mean(np.logaddexp(0, -(2 * y_ayr - 1) * w * x)):.6f}")
for C in (0.1, 1, 10, 1000):
    print(f"L2 ile, C = {C:6}: w = {LogisticRegression(C=C).fit(x[:, None], y_ayr).coef_[0, 0]:.3f}")

# %% Şekil 8.2
fig, eks = plt.subplots(1, 2, figsize=(10, 4))
z = np.linspace(-6, 6, 200)
eks[0].plot(z, sigma(z), color="#1F3A5F", lw=2)
eks[0].axhline(0.5, color="gray", ls=":")
eks[0].axvline(0, color="gray", ls=":")
eks[0].set(xlabel="$z = \\mathbf{w}^\\top\\mathbf{x} + b$", ylabel="P(y = 1 | x)", title="Sigmoid")
pay = np.linspace(-3, 3, 300)
for e, r, ad in ((np.where(pay <= 0, 1.0, 0.0), "gray", "0–1"),
                 (np.logaddexp(0, -pay) / np.log(2), "#1F3A5F", "lojistik (÷ ln 2)"),
                 (np.maximum(0, 1 - pay), "#C0392B", "menteşe (SVM)"),
                 (np.maximum(0, -pay), "#2E7D32", "algılayıcı")):
    eks[1].plot(pay, e, color=r, lw=2, label=ad)
eks[1].set(xlabel="pay: $y\\,f(\\mathbf{x})$", ylabel="kayıp", title="Sınıflandırma kayıpları")
eks[1].legend()
for ax in eks:
    ax.grid(alpha=0.3)
sekil_kaydet(fig, "sekil_8_2_sigmoid_kayiplar.png")
