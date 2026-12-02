"""Örnek Problem 12.6 (BPE elle) ve derlem üzerinde BPE; Tablo 12.2."""
# %% Örnek 12.6
from collections import Counter
from pathlib import Path


def ciftler(sozluk):
    c = Counter()
    for parca, n in sozluk.items():
        for a, b in zip(parca, parca[1:]):
            c[(a, b)] += n
    return c


def birlestir(sozluk, cift):
    yeni = {}
    for parca, n in sozluk.items():
        p, i = [], 0
        while i < len(parca):
            if parca[i:i + 2] == cift:
                p.append(parca[i] + parca[i + 1])
                i += 2
            else:
                p.append(parca[i])
                i += 1
        yeni[tuple(p)] = yeni.get(tuple(p), 0) + n
    return yeni


def bpe(sozluk, k, yaz=False):
    kurallar = []
    for _ in range(k):
        c = ciftler(sozluk)
        if not c:
            break
        en = max(c, key=lambda t: (c[t], t))             # eşitlikte alfabetik olarak sonraki çift
        kurallar.append(en)
        sozluk = birlestir(sozluk, en)
        if yaz:
            print("birleştir:", en, "sayı:", c[en], "->", [" ".join(p) for p in sozluk])
    return kurallar, sozluk


kucuk = {tuple("evler"): 5, tuple("eller"): 3, tuple("yerler"): 2}
print({"".join(k): n for k, n in ciftler(kucuk).items()})
kurallar, s = bpe(kucuk, 3, True)
parca = {tuple("beyler"): 1}
for k in kurallar:
    parca = birlestir(parca, k)
print("görülmemiş beyler:", list(parca)[0])

# %% Tablo 12.2: kitabın ilk üç bölümünün derleminde
metin = (Path(__file__).resolve().parent / "veri" / "derlem.txt").read_text(encoding="utf-8").split()
sozluk = {tuple(k) + ("_",): n for k, n in Counter(metin).items()}
print("kelime:", len(metin), "farklı:", len(sozluk))
kurallar, _ = bpe(sozluk, 1000)
for k in (0, 100, 300, 1000):
    z = sozluk
    for c in kurallar[:k]:
        z = birlestir(z, c)
    jeton = sum(len(p) * n for p, n in z.items())
    print(f"{k} birleştirme: jeton = {jeton}, kelime başına = {jeton / len(metin):.2f}")
print("ilk 15:", ["".join(k) for k in kurallar[:15]])
