"""Bölüm 14.8 uygulaması: yakalama oyunu; DQN (ve parçaları), REINFORCE, PPO (Tablo 14.5, Şekil 14.6)."""
# %% 1. Oyun: 8 x 8 ızgara, top yukarıdan düşer, alttaki raket sola/dur/sağa gider; yakalarsa +1, kaçırırsa -1
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F

from ortak import sekil_kaydet

N = 8


class Oyunlar:
    """m oyunu aynı anda oynatır. Top her adımda %30 olasılıkla yana da kayar."""

    def __init__(self, m, tohum):
        self.m, self.r = m, np.random.default_rng(tohum)
        self.y, self.x, self.p = np.zeros(m, int), self.r.integers(0, N, m), self.r.integers(0, N, m)

    def gozlem(self):
        G = np.zeros((self.m, 2 * N, N), dtype=np.float32)
        i = np.arange(self.m)
        G[i, self.y, self.x] = 1
        G[i, 2 * N - 1, self.p] = 1
        return torch.tensor(G.reshape(self.m, -1))

    def adim(self, a):
        self.p = np.clip(self.p + a - 1, 0, N - 1)
        kay = np.where(self.r.random(self.m) < 0.3, self.r.choice([-1, 1], self.m), 0)
        self.x = np.clip(self.x + kay, 0, N - 1)
        self.y = self.y + 1
        bitti = self.y == N - 1
        odul = np.where(bitti, np.where(self.x == self.p, 1.0, -1.0), 0.0)
        self.y[bitti] = 0
        self.x[bitti] = self.r.integers(0, N, bitti.sum())
        self.p[bitti] = self.r.integers(0, N, bitti.sum())
        return odul.astype(np.float32), bitti.astype(np.float32)


D = 2 * N * N
ag = lambda c: nn.Sequential(nn.Linear(D, 128), nn.ReLU(), nn.Linear(128, c))


def sina(sec, tohum=123, m=1000):
    o = Oyunlar(m, tohum)
    for _ in range(N - 1):
        with torch.no_grad():
            odul, _ = o.adim(sec(o.gozlem()))
    return (odul > 0).mean()


# %% 2. Yöntemler: hepsi aynı sayıda oyun adımı kullanır
TOPLAM, M, GAMMA = 120_000, 16, 0.97


def dqn(tohum, tekrar=True, hedefag=True):
    torch.manual_seed(tohum)
    r = np.random.default_rng(tohum)
    Q, H = ag(3), ag(3)
    H.load_state_dict(Q.state_dict())
    opt = torch.optim.Adam(Q.parameters(), 1e-3)
    K = 20_000
    bel = [torch.zeros(K, D), torch.zeros(K, dtype=torch.long), torch.zeros(K), torch.zeros(K, D), torch.zeros(K)]
    o, n, egri = Oyunlar(M, tohum), 0, []
    s = o.gozlem()
    for k in range(TOPLAM // M):
        eps = max(0.05, 1 - k / (0.4 * TOPLAM / M))
        with torch.no_grad():
            a = Q(s).argmax(1).numpy()
        a = np.where(r.random(M) < eps, r.integers(0, 3, M), a)
        odul, bitti = o.adim(a)
        y = o.gozlem()
        yeni = (s, torch.tensor(a), torch.tensor(odul), y, torch.tensor(bitti))
        j = np.arange(n, n + M) % K
        for b, v in zip(bel, yeni):
            b[j] = v
        n += M
        if n >= 1000:
            i = r.integers(0, min(n, K), 64) if tekrar else j
            S, A, O, Y, B = (b[i] for b in bel)
            with torch.no_grad():
                t = O + GAMMA * (1 - B) * (H if hedefag else Q)(Y).max(1).values          # (14.4)
            opt.zero_grad()
            F.smooth_l1_loss(Q(S)[torch.arange(len(A)), A], t).backward()
            opt.step()
            if hedefag and k % 100 == 0:
                H.load_state_dict(Q.state_dict())
        s = y
        if (k + 1) % 375 == 0:
            egri.append(sina(lambda g: Q(g).argmax(1).numpy()))
    return egri


def politika(tohum, ppo=True):
    torch.manual_seed(tohum)
    P, V = ag(3), ag(1)
    opt = torch.optim.Adam([*P.parameters(), *V.parameters()], 2e-3)
    o, L, egri = Oyunlar(M, tohum), 4 * (N - 1), []
    s, adet = o.gozlem(), 0
    while adet < TOPLAM:
        S, A, LP, O, B = [], [], [], [], []
        for _ in range(L):
            with torch.no_grad():
                d = torch.distributions.Categorical(logits=P(s))
                a = d.sample()
            odul, bitti = o.adim(a.numpy())
            for liste, v in ((S, s), (A, a), (LP, d.log_prob(a)), (O, torch.tensor(odul)), (B, torch.tensor(bitti))):
                liste.append(v)
            s = o.gozlem()
        adet += L * M
        S, A, LP, O, B = (torch.stack(v) for v in (S, A, LP, O, B))
        with torch.no_grad():
            v = torch.cat([V(S).squeeze(-1), V(s).squeeze(-1)[None]])
            lam = 0.95 if ppo else 1.0
            adv, son = torch.zeros(L, M), torch.zeros(M)
            for t in range(L - 1, -1, -1):
                son = O[t] + GAMMA * (1 - B[t]) * v[t + 1] - v[t] + GAMMA * lam * (1 - B[t]) * son
                adv[t] = son
            getiri = adv + v[:-1]
        S, A, LP, adv, getiri = S.reshape(-1, D), A.reshape(-1), LP.reshape(-1), adv.reshape(-1), getiri.reshape(-1)
        an = (adv - adv.mean()) / (adv.std() + 1e-8)
        for _ in range(4 if ppo else 1):
            d = torch.distributions.Categorical(logits=P(S))
            lp = d.log_prob(A)
            oran = (lp - LP).exp()
            amac = torch.min(oran * an, oran.clamp(0.8, 1.2) * an) if ppo else lp * an     # (14.5)
            kayip = -amac.mean() + 0.5 * ((V(S).squeeze(-1) - getiri) ** 2).mean() - 0.01 * d.entropy().mean()
            opt.zero_grad()
            kayip.backward()
            opt.step()
        if adet // 6000 > (adet - L * M) // 6000:
            egri.append(sina(lambda g: P(g).argmax(1).numpy()))
    return egri


# %% 3. Beş tohum
r = np.random.default_rng(0)
print("rastgele raket:", sina(lambda g: r.integers(0, 3, len(g))).round(3))


def izle(g):
    g = g.reshape(-1, 2 * N, N).numpy()
    top, raket = g[:, :2 * N - 1].sum(1).argmax(1), g[:, 2 * N - 1].argmax(1)
    return 1 + np.sign(top - raket)


print("topu izleyen kural:", sina(izle).round(3))
E = {}
for ad, f in (("DQN", dqn), ("DQN, tekrar belleği yok", lambda t: dqn(t, tekrar=False)), ("DQN, hedef ağı yok", lambda t: dqn(t, hedefag=False)),
              ("REINFORCE + temel çizgi", lambda t: politika(t, False)), ("PPO", politika)):
    K = [f(t) for t in range(5)]
    u = min(len(k) for k in K)
    E[ad] = np.array([k[:u] for k in K])
    print(f"{ad}: yarı yolda = {E[ad][:, u // 2].mean():.3f}, son = {E[ad][:, -1].mean():.3f} ± {E[ad][:, -1].std(ddof=1):.3f}", flush=True)

# %% Şekil 14.6
fig, ax = plt.subplots(figsize=(7, 3.9))
for (ad, K), c in zip(E.items(), ("#1F3A5F", "#7D3C98", "#2E7D32", "#E08E0B", "#C0392B")):
    ax.plot(6 * np.arange(1, K.shape[1] + 1), K.mean(0), color=c, label=ad)
ax.set(xlabel="oyun adımı (bin)", ylabel="yakalama oranı")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
sekil_kaydet(fig, "sekil_14_6_yakalama.png")
