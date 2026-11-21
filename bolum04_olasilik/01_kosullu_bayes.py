"""Örnek 4.1 ve 4.2 — koşullu olasılık ve Bayes kuralı (hesap + simülasyon)."""
import numpy as np

# Örnek 4.1: 100 öğrenci, ders çalışma ve sınav sonucu
#                 geçti  kaldı
tablo = np.array([[48, 12],     # çalıştı
                  [14, 26]])    # çalışmadı
n = tablo.sum()
P_gecti = tablo[:, 0].sum() / n
P_calisti = tablo[0].sum() / n
print(f"P(geçti) = {P_gecti:.2f}, P(çalıştı) = {P_calisti:.2f}")
print(f"P(geçti | çalıştı) = {tablo[0, 0] / tablo[0].sum():.3f}")
print(f"P(geçti | çalışmadı) = {tablo[1, 0] / tablo[1].sum():.3f}")
print(f"P(çalıştı | geçti) = {tablo[0, 0] / tablo[:, 0].sum():.3f}")
print(f"P(çalıştı ve geçti) = {tablo[0, 0] / n:.2f}, P(çalıştı)P(geçti) = {P_calisti * P_gecti:.3f}")

# Örnek 4.2: tıbbi test
on, duyarlilik, yanlis_poz = 0.01, 0.95, 0.05
pay = duyarlilik * on
payda = pay + yanlis_poz * (1 - on)
son = pay / payda
print(f"P(+) = {payda:.4f}, P(hasta | +) = {son:.4f}")
# İkinci pozitif test
pay2 = duyarlilik * son
son2 = pay2 / (pay2 + yanlis_poz * (1 - son))
print(f"ikinci testten sonra P(hasta | +,+) = {son2:.4f}")
# Doğal sıklıklar: 10.000 kişi
N = 10_000
hasta = N * on; dp = hasta * duyarlilik; yp = (N - hasta) * yanlis_poz
print(f"10.000 kişi: hasta {hasta:.0f}, doğru pozitif {dp:.0f}, yanlış pozitif {yp:.0f}, oran {dp/(dp+yp):.4f}")

# Simülasyonla kontrol
rng = np.random.default_rng(0)
M = 1_000_000
h = rng.random(M) < on
test = np.where(h, rng.random(M) < duyarlilik, rng.random(M) < yanlis_poz)
print(f"simülasyon P(hasta | +) = {h[test].mean():.4f}")
