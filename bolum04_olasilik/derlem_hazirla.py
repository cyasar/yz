"""Uygulama derlemini hazırlar: kitabın 1-3. bölümlerinin düz metni (bir kez çalıştırılır).

Kitap metni CC BY-NC-SA 4.0 lisanslıdır. Derlem sabit tutulsun diye veri/derlem.txt
dosyasına kaydedilir; kitaptaki sayılar bu dosyadan üretilmiştir.
"""
import re
from pathlib import Path

KOK = Path(__file__).resolve().parents[2]
metin = ""
for ad in ("01_giris.md", "02_lineer_cebir.md", "03_kalkulus.md"):
    m = (KOK / "kitap" / "bolumler" / ad).read_text(encoding="utf-8")
    m = re.sub(r"```.*?```", " ", m, flags=re.S)        # kod blokları
    m = re.sub(r"\$\$.*?\$\$", " ", m, flags=re.S)      # ayrık denklemler
    m = re.sub(r"\$[^$]*\$", " ", m)                    # satır içi denklemler
    m = re.sub(r"!\[.*?\]\(.*?\)", " ", m)              # şekiller
    m = re.sub(r"`[^`]*`", " ", m)
    metin += m + "\n"

metin = metin.replace("I", "ı").replace("İ", "i").lower()
izinli = set("abcçdefgğhıijklmnoöprsştuüvyz ")
metin = "".join(c if c in izinli else " " for c in metin)
metin = re.sub(r" +", " ", metin).strip()
hedef = Path(__file__).resolve().parent / "veri" / "derlem.txt"
hedef.parent.mkdir(exist_ok=True)
hedef.write_text(metin, encoding="utf-8")
print(len(metin), "karakter yazıldı:", hedef)
