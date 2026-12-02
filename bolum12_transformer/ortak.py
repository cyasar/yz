"""Bölüm 12 için ortak yardımcılar.

Betikler hem bilgisayarınızda (python 01_....py) hem de Google Colab'da çalışır.
Şekiller, kitap klasörü varsa kitap/sekiller/ içine, yoksa çalışılan klasöre kaydedilir.
"""
import sys
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:  # Defter (Jupyter/Colab) dışında ekran açmadan çiz
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    _KITAP = Path(__file__).resolve().parents[2] / "kitap" / "sekiller"
    SEKIL_DIZINI = _KITAP if _KITAP.exists() else Path.cwd()
except (NameError, IndexError):  # Defterde __file__ yok; Colab'da /content kısa bir yol
    SEKIL_DIZINI = Path.cwd()


def sekil_kaydet(fig, ad):
    """Şekli kaydeder; defterde ayrıca ekranda gösterir."""
    yol = SEKIL_DIZINI / ad
    fig.savefig(yol, dpi=200, bbox_inches="tight")
    print("Şekil kaydedildi:", yol)
    if "ipykernel" in sys.modules:
        plt.show()
    plt.close(fig)
