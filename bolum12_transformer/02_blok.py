"""Örnek Problem 12.4 (parametre sayısı) ve 12.5 (anahtar-değer önbelleği)."""
# %% Örnek 12.4: V = 1000, d = 64, 4 baş, 2 katman, bağlam 128, yanlılık var
import torch
from torch import nn

V, d, L, T = 1000, 64, 2, 128
dikkat = 4 * (d * d + d)                # Q, K, V ve çıktı izdüşümü
ileri = (d * 4 * d + 4 * d) + (4 * d * d + d)
norm = 2 * 2 * d
blok = dikkat + ileri + norm
print("dikkat:", dikkat, "ileri besleme:", ileri, "norm:", norm, "blok:", blok)
m = nn.TransformerEncoderLayer(d, 4, 4 * d, batch_first=True)
print("PyTorch bloğu:", sum(p.numel() for p in m.parameters()))
print("gömme:", V * d, "konum:", T * d, "bloklar:", L * blok, "son norm:", 2 * d, "toplam (çıktı gömmeyi paylaşır):", V * d + T * d + L * blok + 2 * d)
for h in (1, 4, 8):
    print(f"{h} baş:", sum(p.numel() for p in nn.MultiheadAttention(d, h).parameters()))

# %% Örnek 12.5: önbellek (bayt) ve işlenen jeton sayısı
kv = lambda L, h, dh, n, b: 2 * L * h * dh * n * b
print("önbellek, 32 katman, 32 baş, baş boyutu 128, 8192 jeton, 2 bayt:", kv(32, 32, 128, 8192, 2) / 2**30, "GiB")
print("8 anahtar-değer başıyla (GQA):", kv(32, 8, 128, 8192, 2) / 2**30, "GiB")
for n in (100, 1000):
    print(f"n = {n}: önbelleksiz {n * (n + 1) // 2} jeton işlenir, önbellekle {n}")
