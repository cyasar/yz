"""LoRA: az örnekle uyarlama deneyi (Tablo 12.3) ve Şekil 12.3."""
# %% Önceden eğitilmiş bir katman, hedefte rankı 2 olan bir değişim
import numpy as np
import matplotlib.pyplot as plt
import torch

from ortak import sekil_kaydet

d, gurultu = 32, 0.1
for r in (1, 2, 4, 8):
    print(f"d = 4096, r = {r}: LoRA {2 * 4096 * r}, tam {4096**2}, oran %{200 * r / 4096:.2f}")


def deney(n, r, tohum, adim=1500):
    """r = None: ince ayar yok, r = 0: tam ince ayar, r > 0: LoRA."""
    g = torch.Generator().manual_seed(tohum)
    W0 = torch.randn(d, d, generator=g) / d**0.5
    D = 2 * torch.randn(d, 2, generator=g) @ torch.randn(2, d, generator=g) / d
    X, Xd, Xt = (torch.randn(k, d, generator=g) for k in (n, 200, 1000))
    Y, Yd, Yt = (A @ (W0 + D).T + gurultu * torch.randn(len(A), d, generator=g) for A in (X, Xd, Xt))
    if r is None:
        return ((Xt @ W0.T - Yt) ** 2).mean().item()
    if r == 0:
        P = [W0.clone().requires_grad_()]
        W = lambda: P[0]
    else:
        P = [torch.zeros(d, r).requires_grad_(), (torch.randn(r, d, generator=g) / d**0.5).requires_grad_()]
        W = lambda: W0 + P[0] @ P[1]
    opt = torch.optim.Adam(P, lr=1e-2)
    eniyi, test = 9e9, None
    for _ in range(adim):
        opt.zero_grad()
        ((X @ W().T - Y) ** 2).mean().backward()
        opt.step()
        with torch.no_grad():                       # erken durdurma: doğrulama hatası en düşük adım
            v = ((Xd @ W().T - Yd) ** 2).mean().item()
            if v < eniyi:
                eniyi, test = v, ((Xt @ W().T - Yt) ** 2).mean().item()
    return test


ns = (16, 32, 64, 256)
S = {}
for ad, r in (("İnce ayar yok", None), ("Tam ince ayar", 0), ("LoRA r=1", 1), ("LoRA r=2", 2), ("LoRA r=8", 8)):
    S[ad] = [np.mean([deney(n, r, t) for t in range(5)]) for n in ns]
    par = {None: 0, 0: d * d}.get(r, 2 * d * r if r else 0)
    print(f"{ad}: eğitilen parametre = {par},", ", ".join(f"n = {n}: {v:.4f}" for n, v in zip(ns, S[ad])))

# %% Şekil 12.3
fig, ax = plt.subplots(figsize=(6.5, 3.8))
for (ad, v), c in zip(S.items(), ("gray", "#C0392B", "#E08E0B", "#1F3A5F", "#2E7D32")):
    ax.loglog(ns, v, "o-", label=ad, color=c)
ax.axhline(gurultu**2, ls=":", color="black")
ax.set(xlabel="uyarlama örneği sayısı", ylabel="test hatası (MSE)")
ax.set_xticks(ns, [str(n) for n in ns])
ax.minorticks_off()
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
sekil_kaydet(fig, "sekil_12_3_lora.png")
