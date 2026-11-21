"""Örnek 7.2 — Çoklu doğrusal regresyon: normal denklemler, QR ve SVD ile çözüm."""
import numpy as np

from ortak import kalis_gun as y, r_kare, siddet, tasarim_matrisi, yas

np.set_printoptions(precision=4, suppress=True)

X = tasarim_matrisi(yas, siddet)
XtX = X.T @ X
Xty = X.T @ y
print("X^T X =\n", XtX)
print("X^T y =", Xty)
print(f"det(X^T X) = {np.linalg.det(XtX):.4f}")

# 1) Normal denklemler (öğretim amaçlı; pratikte ters matris alınmaz)
beta_ne = np.linalg.solve(XtX, Xty)
print("Normal denklemler:", beta_ne)

# 2) QR ayrışımı: X = QR  ->  R beta = Q^T y
Q, R = np.linalg.qr(X)
beta_qr = np.linalg.solve(R, Q.T @ y)
print("QR               :", beta_qr)

# 3) SVD / sözde ters
beta_svd = np.linalg.pinv(X) @ y
print("SVD (pinv)       :", beta_svd)

y_sapka = X @ beta_ne
print("tahminler:", y_sapka)
print("artıklar :", y - y_sapka)
print(f"R^2 = {r_kare(y, y_sapka):.4f}")
n, p = X.shape[0], X.shape[1] - 1
r2 = r_kare(y, y_sapka)
print(f"Düzeltilmiş R^2 = {1 - (1-r2)*(n-1)/(n-p-1):.4f}")

# Koşul sayıları: ölçeklemenin etkisi
print(f"kond(X) = {np.linalg.cond(X):.2f},  kond(X^T X) = {np.linalg.cond(XtX):.2f}")

# Yeni hasta: 40 yaş, şiddet 7
yeni = np.array([1, 40, 7])
print(f"40 yaş / şiddet 7 için tahmin: {yeni @ beta_ne:.2f} gün")

# Artıkların sütun uzayına dikliği: X^T e = 0
print("X^T e =", X.T @ (y - y_sapka))
