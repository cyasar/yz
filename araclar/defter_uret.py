"""Bir bölüm klasöründeki .py betiklerinden tek bir Jupyter defteri (.ipynb) üretir.

Kullanım (kod/ klasöründen):
    python araclar/defter_uret.py bolum05_optimizasyon

Betiklerdeki "# %%" satırları hücre sınırıdır. Klasörde ortak.py varsa, defterin başına
"%%writefile ortak.py" hücresi olarak eklenir; böylece defter Google Colab'da tek başına çalışır.
Sonuç: <klasör>/<klasör>.ipynb  (ör. bolum05_optimizasyon/bolum05_optimizasyon.ipynb)
"""
import ast
import json
import sys
from pathlib import Path

DEPO = "cyasar/yz"
DAL = "main"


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
    hucreler = [hucre("markdown", f"## `{yol.name}`\n\n" + belge.replace("\n", "  \n"))]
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
    ortak = klasor / "ortak.py"
    if ortak.exists():
        hucreler.append(hucre("code", "%%writefile ortak.py\n" + ortak.read_text(encoding="utf-8")))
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
