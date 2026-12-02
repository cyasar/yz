"""Bölüm 6.12 — Çifte iniş deneyi: rastgele ReLU özellikleri ve en kısa çözüm (Şekil 6.6)."""
# %% n = 40 eğitim noktası, p = 2 ... 2000 rastgele özellik
import numpy as np

from ortak import plt, sekil_kaydet

n, d, sigma, tekrar = 40, 5, 0.2, 100
boyutlar = [2, 5, 10, 20, 30, 36, 40, 44, 50, 60, 80, 120, 200, 400, 800, 2000]
egt, tst, nrm = [], [], []
for p in boyutlar:
    e, t, w = [], [], []
    for k in range(tekrar):
        rng = np.random.default_rng(1000 + k)
        a = rng.normal(size=d)
        a /= np.linalg.norm(a)
        Xtr, Xte = rng.normal(size=(n, d)), rng.normal(size=(500, d))
        ytr = np.sin(2 * Xtr @ a) + rng.normal(0, sigma, n)
        yte = np.sin(2 * Xte @ a) + rng.normal(0, sigma, 500)
        W, b = rng.normal(size=(d, p)), rng.normal(size=p)
        Ftr = np.maximum(Xtr @ W + b, 0) / np.sqrt(p)
        Fte = np.maximum(Xte @ W + b, 0) / np.sqrt(p)
        beta = np.linalg.pinv(Ftr) @ ytr                  # en küçük kareler / en kısa çözüm
        e.append(np.mean((Ftr @ beta - ytr) ** 2))
        t.append(np.mean((Fte @ beta - yte) ** 2))
        w.append(np.linalg.norm(beta))
    egt.append(np.median(e))
    tst.append(np.median(t))
    nrm.append(np.median(w))
    print(f"p = {p:4d}: eğitim = {egt[-1]:.4f}, test = {tst[-1]:8.3f}, ||beta|| = {nrm[-1]:.2f}")

# %% Şekil 6.6
fig, ax = plt.subplots(figsize=(7, 4))
ax.loglog(boyutlar, tst, "s-", label="Test hatası")
ax.loglog(boyutlar, np.maximum(egt, 1e-4), "o-", label="Eğitim hatası (en az 0,0001 çizildi)")
ax.axvline(n, color="gray", ls="--", lw=1, label="p = n = 40 (ara değerleme eşiği)")
ax.set_xlabel("Özellik (parametre) sayısı p")
ax.set_ylabel("MSE (100 tekrarın ortancası)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")
fig.tight_layout()
sekil_kaydet(fig, "sekil_6_6_cifte_inis.png")
