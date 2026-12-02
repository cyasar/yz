"""Rakamlarda kendi kendine öğrenme: az etiketle doğrusal sonda (Tablo 13.2, Şekil 13.1)."""
# %% 1. Veri: Bölüm 11.8'deki gibi; 12 x 12 tuvalde rastgele en çok 2 piksel kaydırılmış görüntüler
import numpy as np
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F

from ortak import sekil_kaydet

X, y = load_digits(return_X_y=True)
Xe, Xt, ye, yt = train_test_split(X / 16, y, test_size=0.2, stratify=y, random_state=42)


def tuval(A, tohum, kayma=2):
    r = np.random.default_rng(tohum)
    T = np.zeros((len(A), 144), dtype=np.float32)
    for i, a in enumerate(A.reshape(-1, 8, 8)):
        G = np.zeros((12, 12), dtype=np.float32)
        dy, dx = r.integers(-kayma, kayma + 1, 2)
        G[2 + dy:10 + dy, 2 + dx:10 + dx] = a
        T[i] = G.ravel()
    return torch.tensor(T)


E, TT = tuval(Xe, 1), tuval(Xt, 2)                     # sabit, kaydırılmış eğitim ve test görüntüleri
kodlayici = lambda: nn.Sequential(nn.Linear(144, 256), nn.ReLU(), nn.Linear(256, 64))


# %% 2. Etiketsiz ön eğitim
def kontrastif(tohum, tau=0.2, devir=200):
    torch.manual_seed(tohum)
    f, g = kodlayici(), nn.Sequential(nn.ReLU(), nn.Linear(64, 32))
    opt = torch.optim.Adam([*f.parameters(), *g.parameters()], lr=1e-3)
    r = np.random.default_rng(tohum)
    for d in range(devir):
        A, B = tuval(Xe, 10000 + 2 * d + 1000 * tohum), tuval(Xe, 10001 + 2 * d + 1000 * tohum)
        for i in np.array_split(r.permutation(len(A)), 6):
            a, b = (F.normalize(g(f(v[i])), dim=1) for v in (A, B))
            S = a @ b.T / tau                          # (13.1): köşegen pozitif çiftler
            hedef = torch.arange(len(i))
            opt.zero_grad()
            (F.cross_entropy(S, hedef) + F.cross_entropy(S.T, hedef)).backward()
            opt.step()
    return f.eval()


def maskeli(tohum, oran=0.5, devir=200):
    torch.manual_seed(tohum)
    f, g = kodlayici(), nn.Sequential(nn.ReLU(), nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 144))
    opt = torch.optim.Adam([*f.parameters(), *g.parameters()], lr=1e-3)
    r = np.random.default_rng(tohum)
    for d in range(devir):
        A = tuval(Xe, 10000 + d + 1000 * tohum)
        for i in np.array_split(r.permutation(len(A)), 6):
            m = (torch.rand(len(i), 144) > oran).float()
            opt.zero_grad()
            (((g(f(A[i] * m)) - A[i]) ** 2) * (1 - m)).mean().backward()
            opt.step()
    return f.eval()


def rastgele(tohum):
    torch.manual_seed(tohum)
    return kodlayici().eval()


# %% 3. Doğrusal sonda: sınıf başına k etiket
def sonda(f, k, tohum):
    r = np.random.default_rng(tohum)
    i = np.concatenate([r.choice(np.where(ye == c)[0], k, replace=False) for c in range(10)])
    with torch.no_grad():
        A, B = (f(E), f(TT)) if f is not None else (E, TT)
    A, B = A.numpy(), B.numpy()
    mu, sd = A.mean(0), A.std(0) + 1e-6
    return LogisticRegression(max_iter=3000).fit((A[i] - mu) / sd, ye[i]).score((B - mu) / sd, yt)


ks = (1, 5, 20)
S, saklanan = {}, {}
for ad, kur in (("Ham piksel", lambda t: None), ("Rastgele ağ", rastgele), ("Maskeli", maskeli), ("Kontrastif", kontrastif)):
    T = []
    for t in range(5):
        f = kur(t)
        if t == 0:
            saklanan[ad] = f
        T.append([sonda(f, k, t) for k in ks])
    T = np.array(T)
    S[ad] = T.mean(0)
    print(f"{ad}:", ", ".join(f"{k} etiket = {m:.3f} ± {s:.3f}" for k, m, s in zip(ks, T.mean(0), T.std(0, ddof=1))), flush=True)

# %% Şekil 13.1
fig, eks = plt.subplots(1, 2, figsize=(10, 3.8))
for (ad, v), c in zip(S.items(), ("gray", "#E08E0B", "#2E7D32", "#1F3A5F")):
    eks[0].plot(ks, v, "o-", label=ad, color=c)
eks[0].set(xlabel="sınıf başına etiket", ylabel="test doğruluğu", xticks=ks)
eks[0].legend(fontsize=8)
eks[0].grid(alpha=0.3)
with torch.no_grad():
    Z = saklanan["Kontrastif"](TT).numpy()
Z = Z - Z.mean(0)
P = Z @ np.linalg.svd(Z, full_matrices=False)[2][:2].T
eks[1].scatter(P[:, 0], P[:, 1], c=yt, cmap="tab10", s=10)
eks[1].set(title="kontrastif temsil, ilk iki bileşen", xticks=[], yticks=[])
sekil_kaydet(fig, "sekil_13_1_oz_denetim.png")
