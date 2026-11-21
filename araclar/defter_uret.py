"""Bir bölüm klasöründeki .py betiklerinden tek bir Jupyter defteri (.ipynb) üretir.

Kullanım (kod/ klasöründen):
    python araclar/defter_uret.py bolum05_optimizasyon

Betiklerdeki "# %%" satırları hücre sınırıdır. Klasördeki yardımcı modüller (ortak.py, otodiff.py)
"%%writefile" hücresi olarak, veri/ dosyaları ise GitHub'dan indirme hücresiyle eklenir. Yerel
şekil yolları çalışılan klasöre çevrilir. Böylece defter Google Colab'da tek başına çalışır.
Sonuç: <klasör>/<klasör>.ipynb  (ör. bolum05_optimizasyon/bolum05_optimizasyon.ipynb)
"""
import ast
import re
import json
import sys
from pathlib import Path

DEPO = "cyasar/yz"
DAL = "main"


def deftere_uyarla(kod):
    """Yerel klasör yollarını ve ekransız çizim ayarını defter (Colab) için değiştirir."""
    kod = re.sub(r'Path\(__file__\)\.resolve\(\)\.parents\[2\] / "kitap" / "sekiller"', 'Path(".")', kod)
    kod = kod.replace("Path(__file__).resolve().parent", 'Path(".")')
    kod = kod.replace('matplotlib.use("Agg")', 'pass  # matplotlib.use("Agg") defterde kapalı: şekiller ekranda gösterilir')
    return kod


def hucre(tur, metin):
    satirlar = metin.strip("\n").splitlines(keepends=True)
    h = {"cell_type": tur, "metadata": {}, "source": satirlar}
    if tur == "code":
        h.update({"execution_count": None, "outputs": []})
    return h


def betik_hucreleri(yol):
    kaynak = yol.read_text(encoding="utf-8")
    agac = ast.parse(kaynak)
    belge = ast.get_docstring(agac) or ""
    govde = kaynak
    if belge and isinstance(agac.body[0], ast.Expr):
        govde = "\n".join(kaynak.splitlines()[agac.body[0].end_lineno:])
    govde = deftere_uyarla(govde)
    hucreler =[hucre("markdown", f"## `{yol.name}`\n\n" + belge.replace("\n", "  \n"))]
    parca = []
    for satir in govde.splitlines():
        if satir.startswith("# %%"):
            if "".join(parca).strip():
                hucreler.append(hucre("code", "\n".join(parca)))
            parca = [satir]
        else:
            parca.append(satir)
    if "".join(parca).strip():
        hucreler.append(hucre("code", "\n".join(parca)))
    return hucreler


def main(klasor_adi):
    klasor = Path(__file__).resolve().parents[1] / klasor_adi
    colab = f"https://colab.research.google.com/github/{DEPO}/blob/{DAL}/{klasor_adi}/{klasor_adi}.ipynb"
    hucreler = [hucre("markdown",
                      f"# Yapay Zekânın Matematiği — `{klasor_adi}`\n\n"
                      f"[![Colab'da aç](https://colab.research.google.com/assets/colab-badge.svg)]({colab})\n\n"
                      "Bu defter, bölümdeki bütün örnek problemlerin Python çözümlerini içerir. "
                      "Hücreleri sırayla çalıştırın. Kodlar MIT lisanslıdır.")]
    for yardimci in sorted(klasor.glob("*.py")):          # ortak.py, otodiff.py gibi yardımcı modüller
        if yardimci.name[:2].isdigit() or yardimci.name.endswith("_hazirla.py"):
            continue
        hucreler.append(hucre("code", f"%%writefile {yardimci.name}\n"
                              + deftere_uyarla(yardimci.read_text(encoding="utf-8"))))
    if (klasor / "veri").exists():                         # veri dosyalarını GitHub'dan indir
        for veri in sorted((klasor / "veri").glob("*")):
            ham = f"https://raw.githubusercontent.com/{DEPO}/{DAL}/{klasor_adi}/veri/{veri.name}"
            hucreler.append(hucre("code", "# Veri dosyasını GitHub'dan indir (Colab için)\n"
                                  "import os, urllib.request\n"
                                  "os.makedirs('veri', exist_ok=True)\n"
                                  f"if not os.path.exists('veri/{veri.name}'):\n"
                                  f"    urllib.request.urlretrieve('{ham}', 'veri/{veri.name}')"))
    for yol in sorted(klasor.glob("[0-9][0-9]_*.py")):
        hucreler.extend(betik_hucreleri(yol))
    defter = {"cells": hucreler,
              "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                           "language_info": {"name": "python"}},
              "nbformat": 4, "nbformat_minor": 5}
    hedef = klasor / f"{klasor_adi}.ipynb"
    hedef.write_text(json.dumps(defter, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Defter yazıldı:", hedef, f"({len(hucreler)} hücre)")
    print("Colab bağlantısı:", colab)


if __name__ == "__main__":
    main(sys.argv[1])
