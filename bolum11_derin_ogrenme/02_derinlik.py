"""Örnek Problem 11.3 (kaybolan gradyan), 11.4 (başlatma), artık bağlantı ve normalleştirme; Tablo 11.2, Şekil 11.2."""
# %% Örnek 11.3 ve 11.4
import numpy as np
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import make_moons
from torch import nn

from ortak import sekil_kaydet

for L in (5, 10, 20):
    print(f"L = {L}: 0.25^L = {0.25**L:.3e}, 0.9^L = {0.9**L:.4f}, 1.1^L = {1.1**L:.4f}")
r = np.random.default_rng(0)
n = 256
for ad, s in (("0,01", 0.01), ("kök(1/n)", n**-0.5), ("kök(2/n) (He)", (2 / n) ** 0.5), ("0,2", 0.2)):
    a = r.normal(size=(1000, n))
    for _ in range(20):
        a = np.maximum(a @ r.normal(0, s, (n, n)), 0)
    print(f"ağırlık sapması {ad}: 20 katman sonra aktivasyonların karekök ortalaması = {np.sqrt((a**2).mean()):.3e}")


# %% Tablo 11.2: 20 katmanlı ağlarda ilk katmanın gradyanı ve eğitim
class Blok(nn.Module):
    def __init__(self, d, akt, artik, norm):
        super().__init__()
        self.dogrusal, self.akt, self.artik = nn.Linear(d, d), akt, artik
        self.norm = nn.LayerNorm(d) if norm else nn.Identity()

    def forward(self, x):
        y = self.akt(self.dogrusal(self.norm(x)))
        return x + y if self.artik else y


def kur(akt, artik=False, norm=False, d=32, L=20):
    return nn.Sequential(nn.Linear(2, d), *[Blok(d, akt, artik, norm) for _ in range(L)], nn.Linear(d, 1))


X, y = make_moons(400, noise=0.15, random_state=0)
X, y = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
kayip = nn.BCEWithLogitsLoss()
gradlar = {}
secenek = {"sigmoid": dict(akt=nn.Sigmoid()), "tanh": dict(akt=nn.Tanh()), "ReLU": dict(akt=nn.ReLU()),
           "ReLU + artık": dict(akt=nn.ReLU(), artik=True),
           "ReLU + artık + LayerNorm": dict(akt=nn.ReLU(), artik=True, norm=True)}
for ad, k in secenek.items():
    oran, sonuc, dogru = [], [], []
    for tohum in range(5):
        torch.manual_seed(tohum)
        m = kur(**k)
        kayip(m(X).squeeze(1), y).backward()
        g = [b.dogrusal.weight.grad.norm().item() for b in m[1:-1]]
        oran.append(g[0] / g[-1])
        if tohum == 0:
            gradlar[ad] = g
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        for _ in range(300):
            opt.zero_grad()
            L = kayip(m(X).squeeze(1), y)
            L.backward()
            opt.step()
        sonuc.append(L.item())
        dogru.append(((m(X).squeeze(1) > 0) == (y > 0.5)).float().mean().item())
    print(f"{ad}: ilk/son gradyan oranı (ortanca) = {np.median(oran):.2e}, kayıp = {np.mean(sonuc):.4f}, doğruluk = {np.mean(dogru):.3f}")

# %% Şekil 11.2
fig, ax = plt.subplots(figsize=(7, 4))
for (ad, g), c in zip(gradlar.items(), ("#C0392B", "#E08E0B", "#2E7D32", "#1F3A5F", "#7D3C98")):
    ax.semilogy(range(1, 21), g, "o-", ms=3, label=ad, color=c)
ax.set(xlabel="katman", ylabel="gradyan normu (başlangıçta)", xticks=range(2, 21, 2))
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
sekil_kaydet(fig, "sekil_11_2_gradyan.png")
