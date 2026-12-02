"""Örnek Problem 14.4 (REINFORCE), 14.5 (temel çizgi), 14.6 (PPO kırpma)."""
# %% Örnek 14.4: iki eylem, softmax politika
import numpy as np

s = lambda z: 1 / (1 + np.exp(-z))
p = s(0.0)
print("olasılık:", p, " a = 1, ödül 2 için adım yönü (1 - p) * R =", (1 - p) * 2)
teta = 0.0 + 0.5 * (1 - p) * 2
print("eta = 0,5 sonrası teta =", teta, " p =", s(teta).round(4))

# %% Örnek 14.5: ödüller 10 ve 11; gerçek gradyan p (1 - p) (11 - 10) = 0,25
r = np.random.default_rng(0)
a = r.random(200_000) < p
R = np.where(a, 11.0, 10.0)
skor = np.where(a, 1 - p, -p)
for ad, b in (("temel çizgisiz", 0.0), ("temel çizgi 10,5", 10.5)):
    G = skor * (R - b)
    print(f"{ad}: ortalama = {G.mean():.4f}, varyans = {G.var():.4f}")

# %% Örnek 14.6: PPO kırpma, eps = 0,2
for oran, A in ((1.5, 1.0), (1.1, 1.0), (0.5, -1.0), (1.5, -1.0)):
    print(f"oran = {oran}, avantaj = {A}: kırpılmış amaç = {min(oran * A, np.clip(oran, 0.8, 1.2) * A)}")

# %% GAE: ödüller (1, 0, 2), değerler (1, 1, 1), gamma = 0,9
g, o, V = 0.9, [1, 0, 2], [1, 1, 1, 0]
d = [o[t] + g * V[t + 1] - V[t] for t in range(3)]
for lam in (0.0, 0.95, 1.0):
    A, son = [], 0.0
    for t in (2, 1, 0):
        son = d[t] + g * lam * son
        A.append(round(son, 4))
    print(f"lambda = {lam}: delta = {np.round(d, 3).tolist()}, avantajlar = {A[::-1]}")
