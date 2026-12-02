"""Örnek Problem 11.8 (RNN elle), 11.9 (LSTM kapıları), uzun hafıza deneyi (Tablo 11.3) ve Şekil 11.4."""
# %% Örnek 11.8
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn

from ortak import sekil_kaydet

h = 0.0
for t, x in enumerate([1.0, 0.0, 0.0, 0.0], 1):
    h = np.tanh(0.5 * h + 1.0 * x)
    print(f"t = {t}: h = {h:.4f}")
for w in (0.5, 0.9, 1.1):
    print(f"w = {w}: w^10 = {w**10:.5f}, w^50 = {w**50:.4g}")

# %% Örnek 11.9: LSTM hücresi
s = lambda z: 1 / (1 + np.exp(-z))
c = 2.0
f, i, o, aday = s(3.0), s(-2.0), s(1.0), np.tanh(1.5)
c2 = f * c + i * aday
print(f"f = {f:.4f}, i = {i:.4f}, o = {o:.4f}, aday = {aday:.4f}, c = {c2:.4f}, h = {o * np.tanh(c2):.4f}, f^50 = {f**50:.4f}")
for ad, m in (("RNN", nn.RNN(10, 20)), ("GRU", nn.GRU(10, 20)), ("LSTM", nn.LSTM(10, 20))):
    print(ad, "parametre:", sum(p.numel() for p in m.parameters()))


# %% Tablo 11.3: dizinin ilk simgesini T adım sonra hatırlama
class Model(nn.Module):
    def __init__(self, tur, d=32):
        super().__init__()
        self.r = {"RNN": nn.RNN, "GRU": nn.GRU, "LSTM": nn.LSTM, "LSTM, yanlılık 3": nn.LSTM}[tur](4, d, batch_first=True)
        if "yanlılık" in tur:                  # unutma kapısının yanlılığı 3: başlangıçta f = 0,95 dolayında
            self.r.bias_ih_l0.data[d:2 * d] = 3.0
            self.r.bias_hh_l0.data[d:2 * d] = 0.0
        self.c = nn.Linear(d, 2)

    def forward(self, x):
        return self.c(self.r(x)[0][:, -1])


def yigin(n, T, g):
    """İlk adım sınıfı (0/1) bildirir, sonrası rastgele gürültü simgeleri (2/3)."""
    y = torch.randint(0, 2, (n,), generator=g)
    k = torch.randint(2, 4, (n, T), generator=g)
    k[:, 0] = y
    return nn.functional.one_hot(k, 4).float(), y


for T in (10, 30, 60):
    for tur in ("RNN", "GRU", "LSTM", "LSTM, yanlılık 3"):
        sonuc = []
        for tohum in range(3):
            torch.manual_seed(tohum)
            g = torch.Generator().manual_seed(tohum)
            m = Model(tur)
            opt = torch.optim.Adam(m.parameters(), lr=3e-3)
            for _ in range(500):
                x, y = yigin(64, T, g)
                opt.zero_grad()
                nn.functional.cross_entropy(m(x), y).backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            x, y = yigin(1000, T, g)
            sonuc.append((m(x).argmax(1) == y).float().mean().item())
        print(f"T = {T}, {tur}: test doğruluğu = {np.mean(sonuc):.3f}, tohumlar: {np.round(sonuc, 3).tolist()}")

# %% Şekil 11.4: son çıktının ilk girdiye gradyanı (eğitimsiz ağ)
fig, ax = plt.subplots(figsize=(7, 3.9))
uz = range(2, 101, 7)
for tur, c in (("RNN", "#C0392B"), ("GRU", "#2E7D32"), ("LSTM", "#1F3A5F"), ("LSTM, yanlılık 3", "#7D3C98")):
    n = []
    for T in uz:
        torch.manual_seed(0)
        m = Model(tur)
        x = yigin(16, T, torch.Generator().manual_seed(0))[0].requires_grad_()
        m(x)[:, 0].sum().backward()
        n.append(x.grad[:, 0].norm().item())
    print(tur, {T: f"{v:.1e}" for T, v in zip(uz, n) if T in (2, 23, 51, 100)})
    ax.semilogy(uz, n, "o-", ms=3, color=c, label=tur)
ax.set(xlabel="dizi uzunluğu T", ylabel="ilk girdiye gradyan normu")
ax.legend()
ax.grid(alpha=0.3)
sekil_kaydet(fig, "sekil_11_4_rnn.png")
