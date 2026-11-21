"""Örnek 2.1, 2.2 ve fizik örneği — vektörler, normlar, uzaklık, kosinüs benzerliği."""
import numpy as np

# Örnek 2.1: Ayşe ve Burak'ın (Matematik, Fizik, Kimya) notları
ayse = np.array([80, 70, 90])
burak = np.array([60, 90, 70])
print("Toplam      :", ayse + burak)
print("Ortalama    :", (ayse + burak) / 2)
print("Fark a-b    :", ayse - burak)
fark = ayse - burak
print(f"L2 uzaklık  : {np.linalg.norm(fark):.2f}  (kök {int(fark @ fark)})")
print(f"L1 uzaklık  : {np.linalg.norm(fark, 1):.0f}")
print(f"L-sonsuz     : {np.linalg.norm(fark, np.inf):.0f}")
print(f"||Ayşe||_2  : {np.linalg.norm(ayse):.2f}  (kök {int(ayse @ ayse)})")
print(f"Ayşe·Burak  : {ayse @ burak}")

# Sıfırdan norm fonksiyonu
def norm_p(v, p):
    if p == np.inf:
        return max(abs(x) for x in v)
    return sum(abs(x) ** p for x in v) ** (1 / p)
assert np.isclose(norm_p(fark, 2), np.linalg.norm(fark))

# Örnek 2.2: Belgelerdeki kelime sayıları  [gol, maç, oy, seçim]
D1 = np.array([3, 2, 0, 0])   # kısa spor haberi
D2 = np.array([6, 5, 0, 1])   # uzun spor haberi
D3 = np.array([0, 1, 4, 3])   # siyaset haberi

def kosinus(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))

for ad, (a, b) in {"D1-D2": (D1, D2), "D1-D3": (D1, D3), "D2-D3": (D2, D3)}.items():
    print(f"{ad}: nokta={a @ b:3d}  öklid={np.linalg.norm(a-b):.2f}  kosinüs={kosinus(a, b):.3f}")
print("normlar:", [f"{np.linalg.norm(d):.3f}" for d in (D1, D2, D3)])

# Fizik: iş = F · d
F = np.array([3.0, 4.0]); d = np.array([5.0, 0.0])
W = F @ d
aci = np.degrees(np.arccos(W / (np.linalg.norm(F) * np.linalg.norm(d))))
print(f"İş = {W:.0f} J, |F| = {np.linalg.norm(F):.0f} N, açı = {aci:.2f}°")
