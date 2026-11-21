"""Örnek 2.4 ve 2.5 — Gauss eliminasyonu (sıfırdan) ve rank."""
import numpy as np

def gauss_coz(A, b, ayrintili=False):
    """Kısmi pivotlamalı Gauss eliminasyonu ve geri yerine koyma."""
    A = np.array(A, dtype=float); b = np.array(b, dtype=float)
    n = len(b)
    M = np.column_stack([A, b])
    for k in range(n):
        p = k + np.argmax(abs(M[k:, k]))      # en büyük pivotu seç
        if p != k:
            M[[k, p]] = M[[p, k]]
        for i in range(k + 1, n):
            M[i] -= (M[i, k] / M[k, k]) * M[k]
        if ayrintili:
            print(f"Sütun {k+1} sonrası:\n{np.round(M, 4)}")
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (M[i, -1] - M[i, i + 1:n] @ x[i + 1:]) / M[i, i]
    return x

# Örnek 2.4: kantin bilmecesi (pivotlamasız elle çözüm, kitaptaki adımlar)
A = np.array([[2, 1, 0], [1, 2, 1], [0, 1, 2]], dtype=float)
b = np.array([35, 80, 95], dtype=float)
M = np.column_stack([A, b])
M[1] -= 0.5 * M[0]; print("S2 - S1/2:\n", M)
M[2] -= (M[2, 1] / M[1, 1]) * M[1]; print("S3 - (2/3)S2:\n", np.round(M, 4))
print("Gauss (pivotlu):", gauss_coz(A, b))
print("np.linalg.solve:", np.linalg.solve(A, b))
print("det A =", round(np.linalg.det(A), 6), " rank A =", np.linalg.matrix_rank(A))

# Çözümü olmayan ve sonsuz çözümlü sistemler
A2 = np.array([[1, 2], [2, 4]], dtype=float)
print("rank [[1,2],[2,4]] =", np.linalg.matrix_rank(A2))
print("rank genişletilmiş (b=(3,7)) =", np.linalg.matrix_rank(np.column_stack([A2, [3, 7]])))
print("rank genişletilmiş (b=(3,6)) =", np.linalg.matrix_rank(np.column_stack([A2, [3, 6]])))

# Örnek 2.5: aynı bilgiyi taşıyan sütunlar
X = np.array([[1.60, 160, 55],
              [1.70, 170, 68],
              [1.80, 180, 80],
              [1.75, 175, 72]])
print("rank X =", np.linalg.matrix_rank(X))
G = X.T @ X
print("X^T X koşul sayısı = %.3e" % np.linalg.cond(G))
print("tekil değerler:", np.linalg.svd(X, compute_uv=False))
