"""Örnek Problem 6.1 — Ezberci ve kuralcı: deneysel risk ile gerçek risk."""
# %% Örnek 6.1: x = çalışma saati (1..10, eşit olasılıklı), y = 1 (geçti) / 0 (kaldı)
import numpy as np

saat = np.arange(1, 11)
p_gecti = np.where(saat >= 6, 0.9, 0.1)               # gerçek P(y = 1 | x)
egitim = {2: 0, 4: 1, 6: 1, 8: 1, 9: 0}               # 5 gözlem

kuralci = (saat >= 6).astype(int)
ezberci = np.array([egitim.get(s, 0) for s in saat])  # gördüğünü tekrarlar, görmediğine 0 der

for ad, tahmin in (("kuralcı", kuralci), ("ezberci", ezberci)):
    deneysel = np.mean([tahmin[s - 1] != y for s, y in egitim.items()])
    gercek = np.mean(np.where(tahmin == 1, 1 - p_gecti, p_gecti))
    print(f"{ad}: eğitim hatası = {deneysel:.2f}, gerçek hata = {gercek:.2f}")

# %% Simülasyonla doğrulama: hiç görülmemiş 1.000.000 öğrenci
rng = np.random.default_rng(0)
x = rng.integers(1, 11, 1_000_000)
y = rng.random(x.size) < p_gecti[x - 1]
for ad, tahmin in (("kuralcı", kuralci), ("ezberci", ezberci)):
    print(f"simülasyon, {ad}: {np.mean(tahmin[x - 1] != y):.4f}")
