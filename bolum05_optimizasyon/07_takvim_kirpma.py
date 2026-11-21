"""Örnek Problem 5.10 — Bir dil modeli eğitiminde ısınma + kosinüs öğrenme oranı takvimi (ve WSD).
Örnek Problem 5.11 — Gradyan normu kırpma (gradient clipping).
"""
# %% 1) Isınma + kosinüs takvimi
import math

import numpy as np
import torch

from ortak import plt, sekil_kaydet

ETA_MAX, ETA_MIN, ISINMA, TOPLAM = 3e-4, 3e-5, 2_000, 100_000


def kosinus_takvim(t):
    if t < ISINMA:                                   # doğrusal ısınma
        return ETA_MAX * t / ISINMA
    ilerleme = (t - ISINMA) / (TOPLAM - ISINMA)      # 0 -> 1
    return ETA_MIN + 0.5 * (ETA_MAX - ETA_MIN) * (1 + math.cos(math.pi * ilerleme))


def wsd_takvim(t, sonum_payi=0.1):
    """Isınma–Sabit–Sönüm (Warmup–Stable–Decay): son %10'da doğrusal iniş."""
    sonum_bas = TOPLAM * (1 - sonum_payi)
    if t < ISINMA:
        return ETA_MAX * t / ISINMA
    if t < sonum_bas:
        return ETA_MAX
    return ETA_MAX + (ETA_MIN - ETA_MAX) * (t - sonum_bas) / (TOPLAM - sonum_bas)


for t in (500, 2_000, 26_500, 51_000, 75_500, 100_000):
    print(f"t = {t:6d}: kosinüs = {kosinus_takvim(t):.3e},  WSD = {wsd_takvim(t):.3e}")

# %% 2) PyTorch LambdaLR ile aynı takvim
model = torch.nn.Linear(4, 1)
opt = torch.optim.AdamW(model.parameters(), lr=ETA_MAX)
takvim = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: kosinus_takvim(t) / ETA_MAX)
for t in range(51_000):
    opt.step()
    takvim.step()
print("PyTorch, t = 51000:", f"{opt.param_groups[0]['lr']:.3e}")

# %% Şekil 5.5
t = np.arange(0, TOPLAM + 1, 100)
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.plot(t, [kosinus_takvim(s) * 1e4 for s in t], label="Isınma + kosinüs")
ax.plot(t, [wsd_takvim(s) * 1e4 for s in t], "--", label="Isınma–sabit–sönüm (WSD)")
ax.set_xlabel("Eğitim adımı $t$")
ax.set_ylabel(r"$\eta_t$  ($\times 10^{-4}$)")
ax.legend()
sekil_kaydet(fig, "sekil_5_5_takvim.png")

# %% 3) Örnek 5.11: gradyan normu kırpma
g = np.array([6.0, -8.0, 0.0])
esik = 1.0
norm = np.linalg.norm(g)
g_kirp = g * min(1.0, esik / norm)
print(f"norm = {norm}, kırpılmış g = {g_kirp}, yeni norm = {np.linalg.norm(g_kirp)}")

p = torch.nn.Parameter(torch.zeros(3))
p.grad = torch.tensor([6.0, -8.0, 0.0])
eski_norm = torch.nn.utils.clip_grad_norm_([p], max_norm=1.0)
print("PyTorch clip_grad_norm_:", p.grad.numpy().round(4), " (dönen eski norm:", eski_norm.item(), ")")
