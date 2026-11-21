"""Örnek 1.1 ve 1.2 — Bir resmin sayılara dönüşmesi ve tek bir yapay nöronun hesabı."""
import numpy as np

# Örnek 1.1: 5x5 piksellik siyah-beyaz bir "artı" işareti (0 = beyaz, 1 = siyah)
resim = np.array([
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
    [1, 1, 1, 1, 1],
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
])
print("Resim matrisi boyutu:", resim.shape)
vektor = resim.flatten()
print("Vektör hâli (25 sayı):", vektor)
print("Siyah piksel sayısı:", vektor.sum())

# Örnek 1.2: Tek bir yapay nöron  z = w·x + b,  çıktı = sigmoid(z)
x = np.array([1.0, 0.0])        # girdi: (ders çalıştı mı?, uykusuz mu?)
w = np.array([0.5, -0.5])       # ağırlıklar
b = 0.25                        # yanlılık
z = w @ x + b
cikti = 1 / (1 + np.exp(-z))
print(f"z = {z}, sigmoid(z) = {cikti:.4f}")
for xx in ([0, 0], [0, 1], [1, 1]):
    zz = w @ np.array(xx, dtype=float) + b
    print(f"x = {xx}: z = {zz:+.2f}, sigmoid = {1/(1+np.exp(-zz)):.4f}")
