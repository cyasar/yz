"""Örnek Problem 6.9 (birini dışarıda bırak, elle) ve 6.10 (polinom derecesi seçimi, Şekil 6.3)."""
# %% Örnek 6.9: 5 öğrenci, birini dışarıda bırak
import numpy as np

from ortak import plt, sekil_kaydet

x = np.array([2, 4, 6, 8, 10], dtype=float)
y = np.array([55, 60, 70, 75, 90], dtype=float)
hatalar = []
for i in range(5):
    k = np.arange(5) != i
    b1, b0 = np.polyfit(x[k], y[k], 1)
    hatalar.append(y[i] - (b0 + b1 * x[i]))
    print(f"dışarıda x = {x[i]:4.0f}: y = {b0:.3f} + {b1:.3f} x, hata = {hatalar[-1]:.3f}")
print(f"LOOCV MSE = {np.mean(np.square(hatalar)):.2f}, eğitim MSE = {np.mean((y - 44.5 - 4.25 * x) ** 2):.2f}")
h = 1 / 5 + (x - 6) ** 2 / 40                       # kısa yol: e_i / (1 - h_ii)
e = y - (44.5 + 4.25 * x)
print("kısa yol:", (e / (1 - h)).round(3))

# %% Örnek 6.10: 60 gözlem, 10 katlı çapraz doğrulama ile derece seçimi
rng = np.random.default_rng(11)
n, sigma = 60, 0.3
x = rng.uniform(0, 1, n)
y = np.sin(2 * np.pi * x) + rng.normal(0, sigma, n)
kat = rng.permutation(np.arange(n) % 10)
dereceler = np.arange(0, 11)
ort, sh, egt = [], [], []
for d in dereceler:
    V = np.vander(2 * x - 1, d + 1)
    kat_hata = []
    for k in range(10):
        b = np.linalg.lstsq(V[kat != k], y[kat != k], rcond=None)[0]
        kat_hata.append(np.mean((V[kat == k] @ b - y[kat == k]) ** 2))
    ort.append(np.mean(kat_hata))
    sh.append(np.std(kat_hata, ddof=1) / np.sqrt(10))
    egt.append(np.mean((V @ np.linalg.lstsq(V, y, rcond=None)[0] - y) ** 2))
    print(f"d = {d:2d}: eğitim = {egt[-1]:.4f}, ÇD = {ort[-1]:.4f} ± {sh[-1]:.4f}")
ort, sh = np.array(ort), np.array(sh)
en = int(np.argmin(ort))
bir_sh = int(np.flatnonzero(ort <= ort[en] + sh[en])[0])
print(f"en küçük ÇD: d = {en};  bir standart hata sınırı = {ort[en] + sh[en]:.4f} -> d = {bir_sh}")

# %% Şekil 6.3
fig, ax = plt.subplots(figsize=(7, 4))
ax.errorbar(dereceler, ort, yerr=sh, fmt="s-", capsize=3, label="10 katlı ÇD hatası (± 1 standart hata)")
ax.plot(dereceler, egt, "o-", label="Eğitim hatası")
ax.axhline(ort[en] + sh[en], color="gray", ls=":", label="Bir standart hata sınırı")
ax.axvline(bir_sh, color="#2ca02c", ls="--", lw=1, label=f"Seçilen derece: {bir_sh}")
ax.set_yscale("log")
ax.set_xlabel("Polinom derecesi d")
ax.set_ylabel("MSE")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
sekil_kaydet(fig, "sekil_6_3_capraz_dogrulama.png")
