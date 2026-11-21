"""Bölüm 2.10 — tensörler, boyutlar ve yayınlama (broadcasting)."""
import numpy as np

skaler = np.array(36.6)
vektor = np.array([80, 70, 90])
matris = np.array([[80, 70, 90], [60, 90, 70], [75, 95, 60], [85, 65, 88]])
resim = np.zeros((427, 640, 3))
yigin = np.zeros((32, 3, 224, 224))
for ad, t in [("skaler", skaler), ("vektör", vektor), ("matris", matris), ("resim", resim), ("yığın", yigin)]:
    print(f"{ad:7s} ndim={t.ndim}  shape={t.shape}  eleman={t.size:,}")

# Yayınlama: her sütundan (dersten) o dersin ortalamasını çıkar
ort = matris.mean(axis=0)
print("ders ortalamaları:", ort)
print("merkezlenmiş:\n", matris - ort)
std = matris.std(axis=0)
print("std:", np.round(std, 3))
print("standartlaştırılmış:\n", np.round((matris - ort) / std, 3))

# Ağırlıklı ortalama: matris @ vektör
agirlik = np.array([0.5, 0.3, 0.2])
print("ağırlıklı ortalamalar:", matris @ agirlik)

# LoRA parametre hesabı (Bölüm 2.11)
d, r = 4096, 8
print(f"tam matris: {d*d:,}  LoRA (r={r}): {2*d*r:,}  oran: %{100*2*d*r/(d*d):.4f}")
