"""Bölüm 13.8 uygulaması: sekiz tepeli halkada VAE, GAN, RealNVP ve difüzyon (Tablo 13.4, Şekil 13.3)."""
# %% 1. Veri ve ölçütler
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F

from ortak import sekil_kaydet

aci = np.arange(8) * np.pi / 4
tepe = torch.tensor(np.c_[2 * np.cos(aci), 2 * np.sin(aci)], dtype=torch.float32)
SD = 0.1


def veri(n, g):
    return tepe[torch.randint(8, (n,), generator=g)] + SD * torch.randn(n, 2, generator=g)


def olc(x, gercek):
    d = torch.cdist(x, tepe)
    yakin, hangi = d.min(1)
    iyi = yakin < 3 * SD                                             # bir tepenin 3 sapma yakınında
    pay = np.bincount(hangi[iyi].numpy(), minlength=8) / len(x)
    enerji = 2 * torch.cdist(x, gercek).mean() - torch.cdist(x, x).mean() - torch.cdist(gercek, gercek).mean()
    return iyi.float().mean().item(), int((pay > 0.02).sum()), enerji.item()


ag = lambda a, b, h=128: nn.Sequential(nn.Linear(a, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, b))
ADIM, N = 3000, 256


# %% 2. Modeller: her biri (örnekleyici, parametre sayısı) döndürür
def vae(g):
    kod, coz = ag(2, 4), ag(2, 2)
    ls = torch.zeros(1, requires_grad=True)                          # çözücünün log sapması
    P = [*kod.parameters(), *coz.parameters(), ls]
    opt = torch.optim.Adam(P, 1e-3)
    for _ in range(ADIM):
        x = veri(N, g)
        m, lv = kod(x).chunk(2, 1)
        z = m + torch.exp(lv / 2) * torch.randn_like(m)
        yk = ((x - coz(z)) ** 2).sum(1) / (2 * torch.exp(2 * ls)) + 2 * ls
        L = (yk + 0.5 * (m**2 + lv.exp() - 1 - lv).sum(1)).mean()
        opt.zero_grad()
        L.backward()
        opt.step()
    return lambda n: coz(torch.randn(n, 2)) + torch.exp(ls) * torch.randn(n, 2), P


def gan(g):
    G, D = ag(2, 2), ag(2, 1)
    og, od = torch.optim.Adam(G.parameters(), 1e-3, (0.5, 0.9)), torch.optim.Adam(D.parameters(), 1e-3, (0.5, 0.9))
    for _ in range(ADIM):
        s = G(torch.randn(N, 2))
        L = (F.softplus(-D(veri(N, g))) + F.softplus(D(s.detach()))).mean()
        od.zero_grad()
        L.backward()
        od.step()
        og.zero_grad()
        F.softplus(-D(G(torch.randn(N, 2)))).mean().backward()       # doymayan kayıp
        og.step()
    return lambda n: G(torch.randn(n, 2)), [*G.parameters(), *D.parameters()]


def akis(g, K=8):
    katman = nn.ModuleList([ag(1, 2, 64) for _ in range(K)])
    opt = torch.optim.Adam(katman.parameters(), 1e-3)

    def geri(x):
        ld = 0
        for i in range(K - 1, -1, -1):
            a, b = x[:, [i % 2]], x[:, [1 - i % 2]]
            s, t = katman[i](a).chunk(2, 1)
            s = 2 * torch.tanh(s)
            b = (b - t) * torch.exp(-s)
            x = torch.cat([a, b] if i % 2 == 0 else [b, a], 1)
            ld = ld - s.squeeze(1)
        return x, ld

    def ileri(z):
        for i in range(K):
            a, b = z[:, [i % 2]], z[:, [1 - i % 2]]
            s, t = katman[i](a).chunk(2, 1)
            b = b * torch.exp(2 * torch.tanh(s)) + t
            z = torch.cat([a, b] if i % 2 == 0 else [b, a], 1)
        return z

    for _ in range(ADIM):
        z, ld = geri(veri(N, g))
        opt.zero_grad()
        ((z**2).sum(1) / 2 - ld).mean().backward()
        nn.utils.clip_grad_norm_(katman.parameters(), 1.0)
        opt.step()
    return lambda n: ileri(torch.randn(n, 2)), list(katman.parameters())


def difuzyon(g, T=100):
    f = ag(2 + 8, 2)
    beta = torch.linspace(1e-4, 0.1, T)
    ab = torch.cumprod(1 - beta, 0)
    zaman = lambda t: torch.cat([fn(t[:, None] / T * np.pi * k) for k in (1, 2, 4, 8) for fn in (torch.sin, torch.cos)], 1)
    opt = torch.optim.Adam(f.parameters(), 1e-3)
    for _ in range(ADIM):
        x, t = veri(N, g), torch.randint(T, (N,))
        e = torch.randn_like(x)
        xt = ab[t].sqrt()[:, None] * x + (1 - ab[t]).sqrt()[:, None] * e
        opt.zero_grad()
        ((f(torch.cat([xt, zaman(t)], 1)) - e) ** 2).mean().backward()     # (13.8)
        opt.step()

    def ornek(n):
        x = torch.randn(n, 2)
        for t in range(T - 1, -1, -1):
            e = f(torch.cat([x, zaman(torch.full((n,), t))], 1))
            x = (x - beta[t] / (1 - ab[t]).sqrt() * e) / (1 - beta[t]).sqrt()
            if t:
                x = x + beta[t].sqrt() * torch.randn_like(x)
        return x

    return ornek, list(f.parameters())


# %% 3. Beş tohum
ornekler = {}
for ad, kur in (("VAE", vae), ("GAN", gan), ("RealNVP", akis), ("Difüzyon", difuzyon)):
    S = []
    for tohum in range(5):
        torch.manual_seed(tohum)
        g = torch.Generator().manual_seed(tohum)
        uret, P = kur(g)
        with torch.no_grad():
            x = uret(2000)
        S.append(olc(x, veri(2000, torch.Generator().manual_seed(99))))
        if tohum == 0:
            ornekler[ad] = x
    S = np.array(S)
    print(f"{ad}: parametre = {sum(p.numel() for p in P)}, tepeye yakın = {S[:, 0].mean():.3f} ± {S[:, 0].std(ddof=1):.3f}, "
          f"bulunan tepe = {S[:, 1].mean():.1f} ({S[:, 1].astype(int).tolist()}), enerji uzaklığı = {S[:, 2].mean():.4f} ± {S[:, 2].std(ddof=1):.4f}", flush=True)
g = torch.Generator().manual_seed(5)
print("gerçek veri:", olc(veri(2000, g), veri(2000, torch.Generator().manual_seed(99))))

# %% Şekil 13.3
fig, eks = plt.subplots(1, 5, figsize=(14, 3))
for ax, (ad, x) in zip(eks, {"Veri": veri(2000, g), **ornekler}.items()):
    ax.scatter(x[:, 0], x[:, 1], s=2, alpha=0.4, color="#1F3A5F")
    ax.set(title=ad, xlim=(-3.2, 3.2), ylim=(-3.2, 3.2), xticks=[], yticks=[], aspect="equal")
sekil_kaydet(fig, "sekil_13_3_uygulama.png")
