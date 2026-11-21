"""Bölüm 2.9 uygulaması ve Şekil 2.3, 2.4 — SVD ile görüntü sıkıştırma."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_sample_image

SEKIL = Path(__file__).resolve().parents[2] / "kitap" / "sekiller"

# 1. Görüntüyü yükle ve gri tonlamaya çevir (0-1 arası)
renkli = load_sample_image("china.jpg") / 255.0       # (427, 640, 3) tensör
print("renkli tensör boyutu:", renkli.shape)
G = renkli @ np.array([0.299, 0.587, 0.114])           # gri ton: (427, 640) matris
m, n = G.shape
print("gri matris boyutu:", G.shape, " sayı adedi:", m * n)

# 2. SVD
U, s, Vt = np.linalg.svd(G, full_matrices=False)
print("tekil değer sayısı:", len(s), " ilk beş:", np.round(s[:5], 2))

# 3. Farklı k değerleri için yaklaşım
print(" k | saklanan sayı | oran (%) | göreli hata (%) | enerji (%)")
sonuc = {}
for k in (1, 5, 20, 50, 100):
    Gk = U[:, :k] @ np.diag(s[:k]) @ Vt[:k]
    sayi = k * (m + n + 1)
    hata = np.linalg.norm(G - Gk) / np.linalg.norm(G)
    enerji = np.sum(s[:k] ** 2) / np.sum(s ** 2)
    sonuc[k] = Gk
    print(f"{k:3d} | {sayi:13,d} | {100*sayi/(m*n):8.1f} | {100*hata:15.2f} | {100*enerji:9.2f}")
    # Eckart-Young: hata = kalan tekil değerlerin karelerinin toplamının kökü
    assert np.isclose(np.linalg.norm(G - Gk), np.sqrt(np.sum(s[k:] ** 2)))

fig, eksen = plt.subplots(2, 2, figsize=(9, 6.2))
for ax, (baslik, img) in zip(eksen.ravel(), [("k = 5", sonuc[5]), ("k = 20", sonuc[20]),
                                            ("k = 50", sonuc[50]), (f"Özgün (k = {len(s)})", G)]):
    ax.imshow(np.clip(img, 0, 1), cmap="gray"); ax.set_title(baslik); ax.axis("off")
fig.tight_layout(); fig.savefig(SEKIL / "sekil_2_3_svd_goruntu.png", dpi=150)

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.semilogy(s, color="#1f77b4")
ax.set_xlabel("Sıra (i)"); ax.set_ylabel("Tekil değer σᵢ (log ölçek)"); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(SEKIL / "sekil_2_4_tekil_degerler.png", dpi=200)
