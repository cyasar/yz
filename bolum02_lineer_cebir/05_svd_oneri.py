"""Örnek 2.8 ve 2.9 — SVD: elle küçük örnek ve film öneri matrisi."""
import numpy as np

np.set_printoptions(precision=3, suppress=True)

# Örnek 2.8: elle SVD
A = np.array([[3.0, 0.0], [4.0, 5.0]])
print("A^T A =\n", A.T @ A)
U, s, Vt = np.linalg.svd(A)
print("tekil değerler:", s, " kare:", s ** 2, " kök45, kök5:", np.sqrt(45), np.sqrt(5))
print("U =\n", U, "\nV^T =\n", Vt)
print("(1,3)/kök10 =", np.array([1, 3]) / np.sqrt(10), " (3,-1)/kök10 =", np.array([3, -1]) / np.sqrt(10))
print("Yeniden kurma hatası:", np.abs(U @ np.diag(s) @ Vt - A).max())

# Örnek 2.9: kullanıcılar x filmler (1-5 puan)
filmler = ["Uzay Savaşı", "Hızlı Takip", "Bahar Aşkı", "Son Mektup"]
kisiler = ["Ali", "Banu", "Cem", "Deniz", "Ece"]
R = np.array([[5, 5, 1, 1],
              [4, 5, 1, 2],
              [1, 1, 5, 4],
              [2, 1, 4, 5],
              [5, 4, 2, 1]], dtype=float)
U, s, Vt = np.linalg.svd(R, full_matrices=False)
print("tekil değerler:", s)
enerji = s ** 2 / np.sum(s ** 2)
print("enerji payı:", enerji, " ilk iki toplam:", enerji[:2].sum())
print("V^T ilk iki satır (film profilleri):\n", Vt[:2])
print("U ilk iki sütun (kişi profilleri):\n", U[:, :2])
R2 = U[:, :2] @ np.diag(s[:2]) @ Vt[:2]
print("Rank-2 yaklaşım:\n", R2)
print("en büyük mutlak hata:", np.abs(R2 - R).max(), " RMSE:", np.sqrt(np.mean((R2 - R) ** 2)))

# Yeni kullanıcı Fatma: yalnızca iki filmi izlemiş: Uzay Savaşı = 5, Bahar Aşkı = 1
izlenen = [0, 2]; puan = np.array([5.0, 1.0])
V2 = Vt[:2].T                       # 4x2 film profilleri
z, *_ = np.linalg.lstsq(V2[izlenen] * s[:2], puan, rcond=None)
tahmin = (V2 * s[:2]) @ z
print("Fatma için tahmin:", dict(zip(filmler, np.round(tahmin, 2))))
