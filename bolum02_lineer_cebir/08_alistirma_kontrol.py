"""Bölüm 2 alıştırmalarının sayısal cevaplarını doğrular (Ek D)."""
import numpy as np

# 2.6 Kirchhoff devresi: [I1, I2, I3]
A = np.array([[1, -1, -1], [2, 4, 0], [0, 4, -6]], dtype=float)
print("2.6 akımlar (A):", np.round(np.linalg.solve(A, [0, 10, 0]), 4))

# 2.8 Markov: Y->Y 0.9, K->Y 0.3
P = np.array([[0.9, 0.3], [0.1, 0.7]])
l, V = np.linalg.eig(P); d = V[:, np.argmax(l)]; print("2.8 durağan:", d / d.sum(), " özdeğerler:", l)

# 2.9 Bağlı yaylar: m=1 kg, k=100 N/m, K = k/m [[2,-1],[-1,2]]
K = 100 * np.array([[2, -1], [-1, 2]])
w2, V = np.linalg.eigh(K)
print("2.9 açısal frekanslar (rad/s):", np.round(np.sqrt(w2), 3), "\n   kipler:\n", np.round(V, 4))

# 2.5 SVD [[2,0],[0,-3]]
print("2.5 tekil değerler:", np.linalg.svd(np.array([[2, 0], [0, -3]]), compute_uv=False))

# 2.3 determinant / ters
B = np.array([[4, 7], [2, 6]], dtype=float)
print("2.3 det:", round(np.linalg.det(B), 6), "\n   ters:\n", np.linalg.inv(B))

# 2.1 normlar, nokta çarpımı, açı
x = np.array([1, -2, 2]); y = np.array([2, 1, 2])
print("2.1 normlar:", np.linalg.norm(x, 1), np.linalg.norm(x), np.linalg.norm(x, np.inf),
      " x.y =", x @ y, " açı =", round(np.degrees(np.arccos(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))), 2))

# 2.2 D4 = 10*D1
D1 = np.array([3, 2, 0, 0]); D4 = 10 * D1
print("2.2 kos =", D1 @ D4 / (np.linalg.norm(D1) * np.linalg.norm(D4)), " uzaklık =", round(np.linalg.norm(D1 - D4), 2))

# 2.4 önce döndür (R), sonra ölçekle (S): S @ R
R = np.array([[0, -1], [1, 0]]); S = np.diag([2, 1])
print("2.4 S R =\n", S @ R, "\n   R S =\n", R @ S)

# 2.7 rank ve determinant
C = np.array([[1, 2, 3], [2, 4, 6], [1, 0, 1]])
print("2.7 rank =", np.linalg.matrix_rank(C), " det =", round(np.linalg.det(C), 10))

# Test 9
print("Test 9:", 10 * (500 + 800 + 1))
