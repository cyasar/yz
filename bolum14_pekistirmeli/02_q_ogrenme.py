"""Örnek Problem 14.3 (Q güncellemesi), uçurum yürüyüşünde Q-öğrenme ve keşif (Tablo 14.2, Şekil 14.2), en büyük yanlılığı."""
# %% Örnek 14.3
import numpy as np
import matplotlib.pyplot as plt

from ortak import sekil_kaydet

q, r, maks, a, g = 2.0, 1.0, 5.0, 0.1, 0.9
print("hedef =", r + g * maks, " TD hatası =", r + g * maks - q, " yeni Q =", q + a * (r + g * maks - q))

# %% Uçurum: 4 x 12, başlangıç (3,0), hedef (3,11), aradaki alt sıra uçurum (-100 ve başa dönüş), her adım -1
yon = [(-1, 0), (0, 1), (1, 0), (0, -1)]


def adim(s, a):
    y = (min(max(s[0] + yon[a][0], 0), 3), min(max(s[1] + yon[a][1], 0), 11))
    if y[0] == 3 and 0 < y[1] < 11:
        return (3, 0), -100, False
    return y, -1, y == (3, 11)


def egit(eps, tohum, bolum=500, alfa=0.5, yontem="Q"):
    rr = np.random.default_rng(tohum)
    Q = np.zeros((4, 12, 4))
    sec = lambda s: int(rr.integers(4)) if rr.random() < eps else int(rr.choice(np.flatnonzero(Q[s] == Q[s].max())))
    G = []
    for _ in range(bolum):
        s, toplam, bitti, n = (3, 0), 0, False, 0
        a = sec(s)
        while not bitti and n < 500:
            y, o, bitti = adim(s, a)
            b = sec(y)
            hedef = o + (0 if bitti else (Q[y].max() if yontem == "Q" else Q[y][b]))
            Q[s][a] += alfa * (hedef - Q[s][a])
            s, a, toplam, n = y, b, toplam + o, n + 1
        G.append(toplam)
    s, acgozlu, bitti, n = (3, 0), 0, False, 0
    while not bitti and n < 200:                         # öğrenilen açgözlü politika
        s, o, bitti = adim(s, int(Q[s].argmax()))
        acgozlu, n = acgozlu + o, n + 1
    return np.array(G), acgozlu


egri = {}
for yontem in ("Q", "SARSA"):
    for eps in (0.0, 0.1, 0.5):
        K = [egit(eps, t, yontem=yontem) for t in range(20)]
        G = np.array([k[0] for k in K])
        egri[(yontem, eps)] = G.mean(0)
        print(f"{yontem}, eps = {eps}: son 100 bölümde ortalama getiri = {G[:, -100:].mean():.1f}, "
              f"açgözlü politikanın getirisi (ortanca) = {np.median([k[1] for k in K]):.0f}")

# %% En büyük yanlılığı: gerçek değerlerin hepsi 0, tahminler gürültülü
rr = np.random.default_rng(0)
for m in (2, 10, 50):
    A, B = rr.normal(size=(100000, m)), rr.normal(size=(100000, m))
    print(f"{m} eylem: E[max] = {A.max(1).mean():.3f}, çift tahmin = {B[np.arange(100000), A.argmax(1)].mean():.3f}")

# %% Şekil 14.2
fig, ax = plt.subplots(figsize=(7, 3.8))
yumusat = lambda v: np.convolve(v, np.ones(20) / 20, "valid")
for (k, e), c in ((("Q", 0.1), "#1F3A5F"), (("SARSA", 0.1), "#2E7D32")):
    ax.plot(yumusat(egri[(k, e)]), color=c, label=f"{k}, epsilon = {e}")
ax.set(xlabel="bölüm", ylabel="getiri (20 bölüm ortalaması)", ylim=(-200, 0))
ax.legend()
ax.grid(alpha=0.3)
sekil_kaydet(fig, "sekil_14_2_q.png")
