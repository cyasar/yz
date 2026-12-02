"""Örnek Problem 14.10 (FGSM), 14.11 (uyumlu tahmin); rakamlarda kalibrasyon, saldırı ve kapsama (Tablo 14.4, Şekil 14.5)."""
# %% Örnek 14.10 ve 14.11
import numpy as np
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F

from ortak import sekil_kaydet

w, x = np.array([1.0, -2.0, 0.5]), np.array([0.5, -0.1, 0.4])
print("puan =", w @ x, " FGSM (eps = 0,3) sonrası =", (w @ (x - 0.3 * np.sign(w))).round(3), " düşüş = eps * |w|_1 =", 0.3 * np.abs(w).sum())
S = np.sort([0.1, 0.4, 0.2, 0.7, 0.3, 0.05, 0.6, 0.25, 0.9])
k = int(np.ceil((9 + 1) * 0.8))
print("n = 9, alfa = 0,2: sıra", k, " eşik =", S[k - 1])

# %% Rakamlar: MLP
X, y = load_digits(return_X_y=True)
Xe, Xt, ye, yt = train_test_split(X / 16, y, test_size=0.4, stratify=y, random_state=42)
Xk, Xt, yk, yt = train_test_split(Xt, yt, test_size=0.5, stratify=yt, random_state=0)
Xe, Xk, Xt = (torch.tensor(a, dtype=torch.float32) for a in (Xe, Xk, Xt))
ye, yk, yt = (torch.tensor(a) for a in (ye, yk, yt))


def egit(tohum, dusman=0.0):
    torch.manual_seed(tohum)
    m = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))
    opt = torch.optim.Adam(m.parameters(), 2e-3)
    for _ in range(400):
        A = fgsm(m, Xe, ye, dusman) if dusman else Xe
        opt.zero_grad()
        F.cross_entropy(m(A), ye).backward()
        opt.step()
    return m


def fgsm(m, A, y, eps):
    A = A.clone().requires_grad_()
    F.cross_entropy(m(A), y).backward()
    m.zero_grad()
    return (A + eps * A.grad.sign()).clamp(0, 1).detach()


def ece(p, y, kutu=10):
    g, d = p.max(1).values, (p.argmax(1) == y).float()
    i = (g * kutu).long().clamp(max=kutu - 1)
    return sum(((i == b).float().mean() * (d[i == b].mean() - g[i == b].mean()).abs()).item() for b in range(kutu) if (i == b).any())


epsler = (0.0, 0.05, 0.1, 0.2)
E = {}
for ad, dus in (("Olağan eğitim", 0.0), ("Düşmanca eğitim (0,1)", 0.1)):
    K = np.array([[(m(fgsm(m, Xt, yt, e) if e else Xt).argmax(1) == yt).float().mean().item() for e in epsler]
                  for m in (egit(t, dus) for t in range(5))])
    E[ad] = K.mean(0)
    print(f"{ad}:", ", ".join(f"eps {e}: {v:.3f}" for e, v in zip(epsler, K.mean(0))))

# %% Kalibrasyon: sıcaklık, kalibrasyon kümesinde seçilir
r = {"ham": [], "sıcaklıklı": [], "T": [], "doğruluk": []}
kap, boy = {0.1: [], 0.05: [], 0.01: []}, {0.1: [], 0.05: [], 0.01: []}
for t in range(5):
    m = egit(t)
    with torch.no_grad():
        zk, zt = m(Xk), m(Xt)
    Ts = np.linspace(0.3, 4, 150)
    T = Ts[np.argmin([F.cross_entropy(zk / T, yk).item() for T in Ts])]
    r["ham"].append(ece(zt.softmax(1), yt))
    r["sıcaklıklı"].append(ece((zt / T).softmax(1), yt))
    r["T"].append(T)
    r["doğruluk"].append((zt.argmax(1) == yt).float().mean().item())
    pk, pt = zk.softmax(1), zt.softmax(1)
    skor = np.sort(1 - pk[torch.arange(len(yk)), yk].numpy())
    for alfa in kap:
        q = skor[min(int(np.ceil((len(yk) + 1) * (1 - alfa))), len(yk)) - 1]
        kume = 1 - pt <= q
        kap[alfa].append(kume[torch.arange(len(yt)), yt].float().mean().item())
        boy[alfa].append(kume.float().sum(1).mean().item())
print({k: round(float(np.mean(v)), 4) for k, v in r.items()})
for alfa in kap:
    print(f"uyumlu tahmin, hedef kapsama {1 - alfa}: gerçekleşen = {np.mean(kap[alfa]):.3f}, ortalama küme boyu = {np.mean(boy[alfa]):.3f}")

# %% Şekil 14.5
fig, eks = plt.subplots(1, 2, figsize=(9.5, 3.5))
for (ad, v), c in zip(E.items(), ("#C0392B", "#1F3A5F")):
    eks[0].plot(epsler, v, "o-", color=c, label=ad)
eks[0].set(xlabel="epsilon", ylabel="test doğruluğu")
eks[0].legend(fontsize=8)
eks[0].grid(alpha=0.3)
m = egit(0)
B = fgsm(m, Xt, yt, 0.2)
i = torch.where((m(Xt).argmax(1) == yt) & (m(B).argmax(1) != yt))[0][:4]
sira = lambda A: np.hstack([np.pad(a.reshape(8, 8).numpy(), 1, constant_values=0.4) for a in A])
eks[1].imshow(np.vstack([sira(Xt[i]), sira(B[i])]), cmap="gray_r")
eks[1].set(xticks=[], yticks=[4.5, 14.5], yticklabels=["özgün", "saldırı"],
           title="tahmin: " + ", ".join(f"{a}→{b}" for a, b in zip(yt[i].tolist(), m(B[i]).argmax(1).tolist())))
sekil_kaydet(fig, "sekil_14_5_guven.png")
