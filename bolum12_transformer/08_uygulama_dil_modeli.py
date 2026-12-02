"""Bölüm 12.9 uygulaması: karakter düzeyinde küçük bir transformer, Bölüm 4'teki n-gramla aynı veri (Tablo 12.5, 12.6, Şekil 12.6)."""
# %% 1. Veri: test bölmesi Bölüm 4.9'daki gibi; kalan parçaların onda biri doğrulama
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F

from ortak import sekil_kaydet

metin = (Path(__file__).resolve().parent / "veri" / "derlem.txt").read_text(encoding="utf-8")
alfabe = sorted(set(metin))
no = {c: i for i, c in enumerate(alfabe)}
parcalar = [metin[i * len(metin) // 100:(i + 1) * len(metin) // 100] for i in range(100)]
kodla = lambda liste: torch.tensor([no[c] for c in " ".join(liste)])
egt = [p for i, p in enumerate(parcalar) if i % 10 != 5]
test = kodla([p for i, p in enumerate(parcalar) if i % 10 == 5])
dog = kodla(egt[4::10])
egitim = kodla([p for i, p in enumerate(egt) if i % 10 != 4])
V, T = len(alfabe), 64
print("simge:", V, "eğitim:", len(egitim), "doğrulama:", len(dog), "test:", len(test))


# %% 2. Modeller
class Blok(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.n1, self.n2 = h, nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.cikti = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ileri = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(0.2))

    def forward(self, x):
        B, t, d = x.shape
        q, k, v = (a.view(B, t, self.h, -1).transpose(1, 2) for a in self.qkv(self.n1(x)).chunk(3, -1))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)          # (12.1) ve nedensel maske
        x = x + F.dropout(self.cikti(a.transpose(1, 2).reshape(B, t, d)), 0.2, self.training)
        return x + self.ileri(self.n2(x))


class Transformer(nn.Module):
    def __init__(self, d=64, katman=3, h=4, konum=True):
        super().__init__()
        self.g = nn.Embedding(V, d)
        self.p = nn.Embedding(T, d) if konum else None
        self.b = nn.Sequential(*[Blok(d, h) for _ in range(katman)])
        self.n, self.c = nn.LayerNorm(d), nn.Linear(d, V)

    def forward(self, i):
        x = self.g(i)
        if self.p is not None:
            x = x + self.p(torch.arange(i.shape[1]))
        return self.c(self.n(self.b(x)))


class LSTM(nn.Module):
    def __init__(self, d=136):
        super().__init__()
        self.g, self.r, self.c = nn.Embedding(V, d), nn.LSTM(d, d, batch_first=True), nn.Linear(d, V)
        self.dr = nn.Dropout(0.2)

    def forward(self, i):
        return self.c(self.dr(self.r(self.dr(self.g(i)))[0]))


def bit(m, dizi):
    """Çapraz entropi (bit/karakter): dizi T'lik pencerelere bölünür."""
    m.eval()
    with torch.no_grad():
        n = (len(dizi) - 1) // T
        x, y = dizi[:n * T].view(n, T), dizi[1:n * T + 1].view(n, T)
        return F.cross_entropy(m(x).reshape(-1, V), y.reshape(-1)).item() / np.log(2)


def egit(kur, tohum, adim=1500):
    torch.manual_seed(tohum)
    m = kur()
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=0.05)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=adim, pct_start=0.1)
    g = torch.Generator().manual_seed(tohum)
    eniyi, agirlik, egri = 9e9, None, []
    for a in range(adim):
        m.train()
        i = torch.randint(len(egitim) - T - 1, (32,), generator=g)
        x, y = (torch.stack([egitim[j + k:j + k + T] for j in i]) for k in (0, 1))
        opt.zero_grad()
        F.cross_entropy(m(x).reshape(-1, V), y.reshape(-1)).backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        plan.step()
        if (a + 1) % 100 == 0:
            v = bit(m, dog)
            egri.append((a + 1, v))
            if v < eniyi:
                eniyi, agirlik = v, {k: p.clone() for k, p in m.state_dict().items()}
    m.load_state_dict(agirlik)
    return m, egri


# %% 3. Karşılaştırma (3 tohum)
egriler, saklanan = {}, None
for ad, kur in (("LSTM", LSTM), ("Transformer", Transformer), ("Transformer, konumsuz", lambda: Transformer(konum=False))):
    S = []
    for t in range(3):
        m, egri = egit(kur, t)
        S.append(bit(m, test))
        if t == 0:
            egriler[ad] = egri
            saklanan = m if ad == "Transformer" else saklanan
    print(f"{ad}: parametre = {sum(p.numel() for p in m.parameters())}, test = {np.mean(S):.3f} ± {np.std(S, ddof=1):.3f} bit, "
          f"şaşkınlık = {2 ** np.mean(S):.2f}", flush=True)

# %% 4. Boyut (tek tohum)
boyut = []
for d in (16, 32, 64, 128):
    m, _ = egit(lambda: Transformer(d=d), 0)
    boyut.append((sum(p.numel() for p in m.parameters()), bit(m, test)))
    print(f"d = {d}: parametre = {boyut[-1][0]}, test = {boyut[-1][1]:.3f} bit", flush=True)


# %% 5. Üretim
def uret(m, bas, n, sicaklik, tohum=0):
    g = torch.Generator().manual_seed(tohum)
    m.eval()
    s = [no[c] for c in bas]
    with torch.no_grad():
        for _ in range(n):
            z = m(torch.tensor([s[-T:]]))[0, -1]
            s.append(z.argmax().item() if sicaklik == 0 else torch.multinomial(torch.softmax(z / sicaklik, 0), 1, generator=g).item())
    return "".join(alfabe[i] for i in s)


for sic in (0, 0.5, 1.0, 2.0):
    print(f"T = {sic}: {uret(saklanan, 'bir matris', 90, sic)}")

# %% Şekil 12.6
fig, eks = plt.subplots(1, 2, figsize=(10, 3.7))
for (ad, e), c in zip(egriler.items(), ("#E08E0B", "#1F3A5F", "#C0392B")):
    eks[0].plot(*zip(*e), color=c, label=ad)
eks[0].axhline(2.281, ls=":", color="gray", label="4-gram (test, Bölüm 4)")
eks[0].set(xlabel="adım", ylabel="doğrulama (bit/karakter)")
eks[0].legend(fontsize=8)
eks[1].semilogx(*zip(*boyut), "o-", color="#1F3A5F")
eks[1].set(xlabel="parametre sayısı", ylabel="test (bit/karakter)")
for ax in eks:
    ax.grid(alpha=0.3)
fig.subplots_adjust(wspace=0.25)
sekil_kaydet(fig, "sekil_12_6_dil_modeli.png")
