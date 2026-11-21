# Yapay Zekânın Matematiği — Uygulama Kodları

Bu depo, *Yapay Zekânın Matematiği* kitabındaki bütün örneklerin, şekillerin ve uygulamaların çalışan Python kodlarını içerir. Kitaptaki her sayısal sonuç bu kodlar çalıştırılarak üretilmiştir.

## Kurulum

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Kullanım

Her bölümün kodları kendi klasöründedir. Betikleri klasörün içinden çalıştırın:

```bash
cd bolum07_regresyon
python 01_basit_regresyon.py
```

## İçerik

| Klasör | Bölüm | Betikler |
|---|---|---|
| `bolum01_giris/` | 1. Yapay Zekâ, Makine Öğrenmesi ve Matematik | Sıcaklık dönüşüm kuralını veriden öğrenme, resmin matrise dönüşmesi, tek nöron, NumPy hız karşılaştırması |
| `bolum02_lineer_cebir/` | 2. Lineer Cebir: Verinin Dili | Normlar ve kosinüs benzerliği, matris dönüşümleri, sıfırdan Gauss eliminasyonu, özdeğerler ve kuvvet yöntemi, Markov zinciri, SVD ile film önerisi ve görüntü sıkıştırma, tensörler |
| `bolum03_kalkulus/` | 3. Kalkülüs ve Otomatik Türev | Sayısal türev, aktivasyon türevleri, gradyan/Jacobian/Hessian, elle nöron türevi, sıfırdan otomatik türev kütüphanesi (`otodiff.py`), XOR uygulaması, PyTorch karşılıkları |
| `bolum04_olasilik/` | 4. Olasılık, İstatistik ve Bilgi Kuramı | Koşullu olasılık ve Bayes (simülasyonla), dağılımlar, kovaryans, merkezî limit ve Monte Carlo, MLE/MAP, entropi/çapraz entropi/KL/karşılıklı bilgi, karakter düzeyinde n-gram dil modeli |
| `bolum05_optimizasyon/` | 5. Optimizasyon | Scooter fiyatı, dışbükeylik testi, dar vadide GD, akıllı saat verisiyle SGD, momentum/Nesterov, sıfırdan Adam ve AdamW (PyTorch doğrulamalı), ısınma+kosinüs/WSD takvimi, gradyan kırpma, Lagrange ile hesaplama bütçesi, KKT, Rosenbrock yarışı, modern eğitim döngüsü, Muon (Newton–Schulz). Colab defteri: `bolum05_optimizasyon.ipynb` |
| `bolum07_regresyon/` | 7. Doğrusal Regresyon ve Düzenlileştirme | Basit ve çoklu regresyon, QR/SVD, gradyan inişi, polinom regresyon ve aşırı öğrenme, Ridge/Lasso (sıfırdan koordinat inişi), Diyabet uygulaması |

Diğer bölümler yazıldıkça eklenecektir.

## Google Colab ile çalıştırma

Kurulum yapmadan tarayıcıda çalıştırmak için bölüm defterini Colab'da açın:

| Bölüm | Defter |
|---|---|
| 1. Yapay Zekâ, Makine Öğrenmesi ve Matematik | [![Colab'da aç](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cyasar/yz/blob/main/bolum01_giris/bolum01_giris.ipynb) |
| 2. Lineer Cebir | [![Colab'da aç](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cyasar/yz/blob/main/bolum02_lineer_cebir/bolum02_lineer_cebir.ipynb) |
| 3. Kalkülüs ve Otomatik Türev | [![Colab'da aç](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cyasar/yz/blob/main/bolum03_kalkulus/bolum03_kalkulus.ipynb) |
| 4. Olasılık, İstatistik ve Bilgi Kuramı | [![Colab'da aç](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cyasar/yz/blob/main/bolum04_olasilik/bolum04_olasilik.ipynb) |
| 5. Optimizasyon | [![Colab'da aç](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cyasar/yz/blob/main/bolum05_optimizasyon/bolum05_optimizasyon.ipynb) |
| 7. Doğrusal Regresyon ve Düzenlileştirme | [![Colab'da aç](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cyasar/yz/blob/main/bolum07_regresyon/bolum07_regresyon.ipynb) |

Defterler betiklerden otomatik üretilir (`# %%` satırları hücre sınırıdır):

```bash
python araclar/defter_uret.py bolum05_optimizasyon
```

## Lisans

- **Kodlar:** MIT lisansı (bkz. `LICENSE`).
- **Kitap metni, şekiller ve tablolar:** [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.tr). Ticari olmayan amaçlarla, atıf yaparak ve aynı lisansla paylaşılabilir.

## Atıf

Kitap DOI numarası alındığında buraya eklenecektir.
