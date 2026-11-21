"""Bölüm 4.9 uygulaması ve Şekil 4.5 — karakter düzeyinde n-gram dil modeli, entropi ve şaşkınlık."""
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEKIL = Path(__file__).resolve().parents[2] / "kitap" / "sekiller"
metin = (Path(__file__).resolve().parent / "veri" / "derlem.txt").read_text(encoding="utf-8")
alfabe = sorted(set(metin))
V = len(alfabe)
# Metni 100 parçaya böl; her 10. parça test, kalanı eğitim (test metne yayılmış olsun)
parcalar = [metin[i * len(metin) // 100:(i + 1) * len(metin) // 100] for i in range(100)]
egitim = " ".join(p for i, p in enumerate(parcalar) if i % 10 != 5)
test = " ".join(p for i, p in enumerate(parcalar) if i % 10 == 5)
print(f"derlem: {len(metin):,} karakter, alfabe: {V} simge, eğitim {len(egitim):,}, test {len(test):,}")

# 1. Harf sıklıkları ve entropi
say = Counter(egitim)
p = np.array([say[c] for c in alfabe]) / len(egitim)
H1 = -np.sum(p * np.log2(p))
sira = sorted(zip(alfabe, p), key=lambda t: -t[1])
print("en sık 8 simge:", [(c if c != " " else "␣", round(q, 4)) for c, q in sira[:8]])
print(f"düzgün dağılım entropisi log2({V}) = {np.log2(V):.3f} bit, harf entropisi = {H1:.3f} bit")


# 2. n-gram modeli (toplamsal düzeltme ile)
class NGram:
    def __init__(self, n, metin, alfa=0.1):
        self.n, self.alfa = n, alfa
        self.sayac, self.baglam = Counter(), Counter()
        for i in range(n - 1, len(metin)):
            b = metin[i - n + 1:i]
            self.sayac[(b, metin[i])] += 1
            self.baglam[b] += 1

    def olasilik(self, b, c):
        return (self.sayac[(b, c)] + self.alfa) / (self.baglam[b] + self.alfa * V)

    def capraz_entropi(self, metin):
        n = self.n
        toplam = sum(-np.log2(self.olasilik(metin[i - n + 1:i], metin[i])) for i in range(n - 1, len(metin)))
        return toplam / (len(metin) - n + 1)


def uret(modeller, baslangic, uzunluk, rng):
    """Geri çekilmeli üretim: bağlam eğitimde hiç görülmediyse daha kısa bağlama geç."""
    n = max(modeller)
    s = baslangic
    for _ in range(uzunluk):
        for k in range(n, 0, -1):
            m = modeller[k]
            b = s[len(s) - k + 1:] if k > 1 else ""
            if m.baglam[b] > 0:
                q = np.array([m.sayac[(b, c)] for c in alfabe], dtype=float)
                s += rng.choice(alfabe, p=q / q.sum())
                break
    return s


sonuc = []
for n in (1, 2, 3, 4, 5, 6):
    m = NGram(n, egitim)
    he, ht = m.capraz_entropi(egitim), m.capraz_entropi(test)
    sonuc.append((n, he, ht))
    print(f"{n}-gram: eğitim {he:.3f} bit/karakter, test {ht:.3f} bit/karakter, test şaşkınlığı {2**ht:.2f}")

modeller = {n: NGram(n, egitim) for n in range(1, 7)}
rng = np.random.default_rng(7)
for n in (1, 3, 5):
    print(f"\n{n}-gram üretimi:", uret({k: modeller[k] for k in range(1, n + 1)}, "yapay zek", 120, rng))

fig, ax = plt.subplots(figsize=(6, 3.8))
ns = [s[0] for s in sonuc]
ax.plot(ns, [s[1] for s in sonuc], "o-", label="eğitim metni", color="#1f77b4")
ax.plot(ns, [s[2] for s in sonuc], "s-", label="test metni (hiç görülmemiş)", color="#d62728")
ax.axhline(np.log2(V), ls="--", color="gray", label=f"düzgün dağılım: log₂{V}")
ax.set_xlabel("n (bağlam uzunluğu + 1)"); ax.set_ylabel("Çapraz entropi (bit/karakter)")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(SEKIL / "sekil_4_5_dil_modeli.png", dpi=200)
