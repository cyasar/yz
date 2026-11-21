"""Örnek 3.6 — tek nöronun türevini elle hesaplama (geri yayılımın en küçük hâli)."""
import numpy as np

sigmoid = lambda z: 1 / (1 + np.exp(-z))
bce = lambda p, y: -(y * np.log(p) + (1 - y) * np.log(1 - p))

w = np.array([0.5, -0.5]); b = 0.25
x = np.array([1.0, 1.0]); y = 1.0       # Elif: çalıştı, uykusuz, sınavı geçti

# İleri geçiş
z = w @ x + b
p = sigmoid(z)
L = bce(p, y)
print(f"z = {z:.4f}, p = {p:.4f}, L = {L:.4f}")

# Geri geçiş (zincir kuralı)
dL_dp = -y / p + (1 - y) / (1 - p)
dp_dz = p * (1 - p)
dL_dz = dL_dp * dp_dz
print(f"dL/dp = {dL_dp:.4f}, dp/dz = {dp_dz:.4f}, dL/dz = {dL_dz:.4f}  (p - y = {p - y:.4f})")
dL_dw = dL_dz * x
dL_db = dL_dz
print("dL/dw =", np.round(dL_dw, 4), " dL/db =", round(dL_db, 4))

# Sayısal kontrol
e = 1e-6
num = [(bce(sigmoid((w + e * np.eye(2)[i]) @ x + b), y) - bce(sigmoid((w - e * np.eye(2)[i]) @ x + b), y)) / (2 * e)
       for i in range(2)]
print("sayısal dL/dw =", np.round(num, 6))

# Bir güncelleme adımı (eta = 1)
eta = 1.0
w2 = w - eta * dL_dw; b2 = b - eta * dL_db
z2 = w2 @ x + b2; p2 = sigmoid(z2)
print("yeni w =", np.round(w2, 4), " yeni b =", round(b2, 4))
print(f"yeni z = {z2:.4f}, yeni p = {p2:.4f}, yeni L = {bce(p2, y):.4f}")
