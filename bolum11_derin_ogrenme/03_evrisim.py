"""Örnek Problem 11.5 (evrişim elle), 11.6 (boyut ve parametre), 11.7 (alıcı alan); Şekil 11.3."""
# %% Örnek 11.5
import numpy as np
import matplotlib.pyplot as plt
import torch
from scipy.signal import correlate2d
from sklearn.datasets import load_digits

from ortak import sekil_kaydet

G = np.array([[0, 0, 5, 5, 5]] * 4)
F = np.array([[-1, 0, 1]] * 3)
print("evrişim:", correlate2d(G, F, "valid").tolist())
print("torch  :", torch.nn.functional.conv2d(torch.tensor(G)[None, None].float(), torch.tensor(F)[None, None].float())[0, 0].tolist())
G2 = np.array([[0, 0, 0, 5, 5]] * 4)
print("bir sağa kaydırılmış:", correlate2d(G2, F, "valid").tolist())
H = np.array([[1, 3, 2, 0], [4, 6, 1, 1], [0, 2, 8, 5], [1, 1, 3, 7]])
print("2x2 en büyük havuzlama:", H.reshape(2, 2, 2, 2).max(axis=(1, 3)).tolist())

# %% Örnek 11.6
boyut = lambda n, f, p, s: (n + 2 * p - f) // s + 1
print("28, 5x5, p=0, s=1:", boyut(28, 5, 0, 1), "| 28, 3x3, p=1, s=1:", boyut(28, 3, 1, 1), "| 28, 3x3, p=1, s=2:", boyut(28, 3, 1, 2))
m = torch.nn.Conv2d(1, 16, 3, padding=1)
print("evrişim parametresi:", sum(p.numel() for p in m.parameters()), " tam bağlı:", 784 * (16 * 784) + 16 * 784)


# %% Örnek 11.7: alıcı alan
def alici(katmanlar):
    r, adim = 1, 1
    for f, s in katmanlar:
        r, adim = r + (f - 1) * adim, adim * s
    return r


print("alıcı alan: 3 x (3x3) =", alici([(3, 1)] * 3), " 3x3, havuz 2, 3x3 =", alici([(3, 1), (2, 2), (3, 1)]))
print("parametre (64 kanal, yanlılıksız): bir 7x7 =", 64 * 64 * 49, " üç 3x3 =", 3 * 64 * 64 * 9)

# %% Şekil 11.3
g = load_digits().images[3]
fig, eks = plt.subplots(1, 4, figsize=(11, 3))
for ax, R, ad in ((eks[0], g, "girdi"), (eks[1], correlate2d(g, F, "same"), "dikey kenar"),
                  (eks[2], correlate2d(g, F.T, "same"), "yatay kenar"), (eks[3], correlate2d(g, np.ones((3, 3)) / 9, "same"), "bulanıklaştırma")):
    ax.imshow(R, cmap="gray_r" if ad in ("girdi", "bulanıklaştırma") else "RdBu_r")
    ax.set_title(ad, fontsize=10)
    ax.axis("off")
sekil_kaydet(fig, "sekil_11_3_evrisim.png")
