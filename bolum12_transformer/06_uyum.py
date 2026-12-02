"""Örnek Problem 12.9 (Bradley-Terry), 12.10 (KL cezalı en iyi dağılım), DPO deneyi ve vekil ödül; Şekil 12.4."""
# %% Örnek 12.9 ve 12.10
import numpy as np
import matplotlib.pyplot as plt
import torch

from ortak import sekil_kaydet

s = lambda z: 1 / (1 + np.exp(-z))
for a, b in ((2.0, 1.0), (3.0, 0.0), (1.0, 1.0)):
    print(f"ödüller {a}, {b}: tercih olasılığı = {s(a - b):.4f}, kayıp = {-np.log(s(a - b)):.4f}")
p0, odul = np.array([0.5, 0.3, 0.2]), np.array([0.0, 1.0, 2.0])
for beta in (10.0, 1.0, 0.2):
    w = p0 * np.exp(odul / beta)
    p = w / w.sum()
    kl = (p * np.log(p / p0)).sum()
    print(f"beta = {beta}: pi* = {p.round(4).tolist()}, beklenen ödül = {p @ odul:.4f}, KL = {kl:.4f}, "
          f"amaç = {p @ odul - beta * kl:.4f}, beta ln Z = {beta * np.log(w.sum()):.4f}")
print("DPO kaybı (beta = 1, log oranlar 0,4 ve -0,2):", -np.log(s(0.6)).round(4))

# %% DPO: yalnız ikili tercihlerden, ödülü hiç görmeden
g = np.random.default_rng(0)
n = 20000
A, B = g.integers(0, 3, n), g.integers(0, 3, n)
A, B = A[A != B], B[A != B]
kazan = g.random(len(A)) < s(odul[A] - odul[B])
w, l = torch.tensor(np.where(kazan, A, B)), torch.tensor(np.where(kazan, B, A))
ref = torch.tensor(np.log(p0))
z = ref.clone().requires_grad_()
opt = torch.optim.Adam([z], lr=0.02)
for _ in range(1500):
    opt.zero_grad()
    o = torch.log_softmax(z, 0) - ref
    (-torch.nn.functional.logsigmoid(1.0 * (o[w] - o[l])).mean()).backward()
    opt.step()
print("DPO (beta = 1):", torch.softmax(z, 0).detach().numpy().round(4).tolist(), "tercih sayısı:", len(A))

# %% Vekil ödülü aşırı eniyilemek: n adaydan vekili en yüksek olanı seçmek
r = np.random.default_rng(1)
ns, G, V = [1, 4, 16, 64, 256, 1024], [], []
for k in ns:
    a, b = [], []
    for _ in range(2000):
        gercek = r.normal(size=k)
        hata = r.standard_t(2, size=k)               # ödül modelinin hatası, ağır kuyruklu
        i = np.argmax(gercek + hata)
        a.append(gercek[i])
        b.append(gercek[i] + hata[i])
    G.append(np.mean(a))
    V.append(np.mean(b))
    print(f"n = {k}: vekil ödül = {V[-1]:.2f}, gerçek ödül = {G[-1]:.3f}")

# %% Şekil 12.4
fig, eks = plt.subplots(1, 2, figsize=(10, 3.6))
bl = np.logspace(-1.2, 1.5, 100)
P = np.array([p0 * np.exp(odul / b) / (p0 * np.exp(odul / b)).sum() for b in bl])
for j, c in enumerate(("#C0392B", "#E08E0B", "#1F3A5F")):
    eks[0].semilogx(bl, P[:, j], color=c, label=f"cevap {j + 1} (ödül {odul[j]:.0f})")
eks[0].set(xlabel="beta (KL cezası)", ylabel="olasılık", title="En iyi dağılım")
eks[1].semilogx(ns, V, "o-", color="#E08E0B", label="vekil ödül")
eks[1].semilogx(ns, G, "o-", color="#1F3A5F", label="gerçek ödül")
eks[1].set(xlabel="aday sayısı n", ylabel="ortalama", title="n adaydan en iyisi", yscale="symlog")
for ax in eks:
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
fig.subplots_adjust(wspace=0.25)
sekil_kaydet(fig, "sekil_12_4_uyum.png")
