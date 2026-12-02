"""Bölüm 11.8 uygulaması: rakamlarda softmax, MLP ve CNN; kaydırılmış test (Tablo 11.5, Şekil 11.6)."""
# %% 1. Veri: Bölüm 8'deki test ayırması; 8 x 8 görüntü 12 x 12 tuvale yerleştirilir
import numpy as np
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

from ortak import sekil_kaydet

X, y = load_digits(return_X_y=True)
Xe, Xt, ye, yt = train_test_split(X / 16, y, test_size=0.2, stratify=y, random_state=42)
Xe, Xd, ye, yd = train_test_split(Xe, ye, test_size=0.2, stratify=ye, random_state=0)


def tuval(A, kayma=0, tohum=0):
    """Görüntüyü 12 x 12'nin ortasına, her yönde en çok 'kayma' piksel rastgele kaydırarak koyar."""
    r = np.random.default_rng(tohum)
    T = np.zeros((len(A), 1, 12, 12), dtype=np.float32)
    for i, a in enumerate(A.reshape(-1, 8, 8)):
        dy, dx = r.integers(-kayma, kayma + 1, 2) if kayma else (0, 0)
        T[i, 0, 2 + dy:10 + dy, 2 + dx:10 + dx] = a
    return torch.tensor(T)


e, d, t0, t1, t2 = tuval(Xe), tuval(Xd), tuval(Xt), tuval(Xt, 1, 7), tuval(Xt, 2, 7)
dk = tuval(Xd, 2, 5)
ye, yd, yt = (torch.tensor(v) for v in (ye, yd, yt))

# %% 2. Modeller
modeller = {
    "Softmax regresyon": lambda: nn.Sequential(nn.Flatten(), nn.Linear(144, 10)),
    "MLP (128)": lambda: nn.Sequential(nn.Flatten(), nn.Linear(144, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 10)),
    "CNN": lambda: nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                 nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                 nn.Flatten(), nn.Dropout(0.3), nn.Linear(288, 10)),
}
ce = nn.functional.cross_entropy


def egit(kur, tohum, artir=False, devir_sayisi=80):
    torch.manual_seed(tohum)
    m = kur()
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-2)
    r = np.random.default_rng(tohum)
    eniyi, agirlik, egri = 9e9, None, []
    for devir in range(devir_sayisi):
        m.train()
        G = tuval(Xe, 2, 1000 * tohum + devir) if artir else e
        for i in np.array_split(r.permutation(len(G)), len(G) // 64):
            opt.zero_grad()
            ce(m(G[i]), ye[i]).backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            v = ce(m(dk if artir else d), yd).item()
            egri.append((ce(m(e), ye).item(), v))
        if v < eniyi:                                       # erken durdurma: en iyi doğrulama kaybı saklanır
            eniyi, agirlik = v, {k: p.clone() for k, p in m.state_dict().items()}
    m.load_state_dict(agirlik)
    return m.eval(), egri


def dogruluk(m, A):
    with torch.no_grad():
        return (m(A).argmax(1) == yt).float().mean().item()


# %% 3. Beş tohumla karşılaştırma
deney = [(k, f, False) for k, f in modeller.items()]
deney += [("MLP + artırım", modeller["MLP (128)"], True), ("CNN + artırım", modeller["CNN"], True)]
egriler = {}
for ad, kur, artir in deney:
    S = []
    for tohum in range(5):
        m, egri = egit(kur, tohum, artir)
        S.append([dogruluk(m, A) for A in (t0, t1, t2)])
        if tohum == 0:
            egriler[ad] = egri
    S = np.array(S)
    print(f"{ad}: parametre = {sum(p.numel() for p in m.parameters())},",
          ", ".join(f"{k} = {S[:, j].mean():.4f} ± {S[:, j].std(ddof=1):.4f}" for j, k in enumerate(("test", "1 piksel", "2 piksel"))))

# %% Şekil 11.6
fig, eks = plt.subplots(1, 2, figsize=(10, 3.7))
for ad, c in (("MLP (128)", "#1F3A5F"), ("CNN", "#C0392B")):
    E = np.array(egriler[ad])
    eks[0].semilogy(E[:, 0], color=c, label=f"{ad} eğitim")
    eks[0].semilogy(E[:, 1], "--", color=c, label=f"{ad} doğrulama")
eks[0].set(xlabel="devir", ylabel="çapraz entropi")
eks[0].legend(fontsize=8)
eks[0].grid(alpha=0.3)
fig.subplots_adjust(wspace=0.4)
satir = lambda A: np.hstack([np.pad(a[0].numpy(), 1, constant_values=0.4) for a in A[:4]])
eks[1].imshow(np.vstack([satir(t0), satir(t2)]), cmap="gray_r")
eks[1].set_yticks([6.5, 20.5], ["özgün", "kaydırılmış"])
eks[1].set_xticks([])
sekil_kaydet(fig, "sekil_11_6_rakamlar.png")
