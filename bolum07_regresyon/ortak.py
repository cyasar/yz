"""Bölüm 7 için ortak veri setleri ve yardımcı fonksiyonlar."""
from pathlib import Path

import numpy as np

# Şekillerin kaydedileceği klasör (kitap/sekiller)
SEKIL_DIZINI = Path(__file__).resolve().parents[2] / "kitap" / "sekiller"

# Örnek 7.1: Haftalık çalışma saati -> sınav notu
calisma_saati = np.array([2, 4, 6, 8, 10], dtype=float)
sinav_notu = np.array([55, 60, 70, 75, 90], dtype=float)

# Örnek 7.2: Hastanede kalış süresi (ilk baskıdaki örneğin güncellenmiş hâli)
yas = np.array([30, 45, 50, 60, 70], dtype=float)
siddet = np.array([5, 6, 7, 8, 7], dtype=float)
kalis_gun = np.array([5, 7, 8, 10, 9], dtype=float)


def tasarim_matrisi(*sutunlar):
    """Başına 1'lerden oluşan sabit terim sütunu ekleyerek X matrisini kurar."""
    n = len(sutunlar[0])
    return np.column_stack([np.ones(n), *sutunlar])


def r_kare(y, y_sapka):
    sse = np.sum((y - y_sapka) ** 2)
    sst = np.sum((y - y.mean()) ** 2)
    return 1.0 - sse / sst
