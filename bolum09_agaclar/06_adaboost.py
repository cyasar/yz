"""Örnek Problem 9.8: AdaBoost elle ve sıfırdan."""
# %% Örnek 9.8
import numpy as np

x = np.array([1.0, 2, 3, 4, 5])
y = np.array([1, 1, -1, -1, 1])


def en_iyi_kutuk(x, y, w):
    """Ağırlıklı hatası en küçük karar kütüğü: (hata, eşik, sağ tarafın işareti)."""
    adaylar = []
    for e in np.concatenate([[0.5], x[:-1] + 0.5]):        # 0.5: herkese aynı sınıf
        for sag in (1, -1):
            t = np.where(x > e, sag, -sag)
            adaylar.append((round(float(w[t != y].sum()), 12), e, sag))
    return min(adaylar, key=lambda a: a[0])


w, F, sinir = np.full(5, 0.2), np.zeros(5), 1.0
for tur in range(1, 4):
    hata, esik, sag = en_iyi_kutuk(x, y, w)
    t = np.where(x > esik, sag, -sag)
    alfa = 0.5 * np.log((1 - hata) / hata)
    F += alfa * t
    sinir *= 2 * np.sqrt(hata * (1 - hata))
    w = w * np.exp(-alfa * y * t)
    w /= w.sum()
    print(f"tur {tur}: eşik = {esik}, sağ = {sag:+d}, hata = {hata:.4f}, alfa = {alfa:.4f}")
    print("   yeni ağırlıklar:", w.round(4), " F =", F.round(3), f" eğitim hatası = {np.mean(np.sign(F) != y):.1f}, sınır = {sinir:.3f}")
