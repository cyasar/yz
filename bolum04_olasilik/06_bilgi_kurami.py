"""Örnek 4.11–4.14 — entropi, çapraz entropi, KL ıraksaması, karşılıklı bilgi, sıcaklık."""
import numpy as np


def entropi(p, taban=2):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return -np.sum(p * np.log(p)) / np.log(taban)


# Örnek 4.11: entropi
for ad, p in [("hilesiz para", [0.5, 0.5]), ("hileli para (0,9)", [0.9, 0.1]),
              ("hileli para (0,99)", [0.99, 0.01]), ("zar", [1 / 6] * 6),
              ("hava (güneşli 0,7, bulutlu 0,2, yağmurlu 0,1)", [0.7, 0.2, 0.1])]:
    print(f"H({ad}) = {entropi(p):.4f} bit")
print("sürpriz: -log2(1/2) =", -np.log2(0.5), " -log2(1/1024) =", -np.log2(1 / 1024),
      " -log2(0,9) =", round(-np.log2(0.9), 4), " -log2(0,1) =", round(-np.log2(0.1), 4))

# Örnek 4.12: çapraz entropi (doğal logaritma), gerçek sınıf: kedi
for ad, q in [("A", [0.7, 0.2, 0.1]), ("B", [0.4, 0.3, 0.3]), ("C", [0.05, 0.9, 0.05])]:
    print(f"model {ad}: kayıp = -ln q(kedi) = {-np.log(q[0]):.4f}")


# Örnek 4.13: KL ıraksaması
def kl(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    return np.sum(p * np.log(p / q))


p, q = [0.5, 0.5], [0.9, 0.1]
print(f"KL(p||q) = {kl(p, q):.4f} nat, KL(q||p) = {kl(q, p):.4f} nat")
Hp = entropi(p, np.e); Hpq = -np.sum(np.array(p) * np.log(q))
print(f"H(p) = {Hp:.4f}, H(p,q) = {Hpq:.4f}, fark = {Hpq - Hp:.4f}")

# Örnek 4.14: karşılıklı bilgi, Örnek 4.1 tablosu
tablo = np.array([[48, 12], [14, 26]]) / 100
px, py = tablo.sum(1), tablo.sum(0)
H_Y = entropi(py); H_X = entropi(px)
H_Y_X = sum(px[i] * entropi(tablo[i] / px[i]) for i in range(2))
I = np.sum(tablo * np.log2(tablo / np.outer(px, py)))
print(f"H(sonuç) = {H_Y:.4f}, H(sonuç | çalışma) = {H_Y_X:.4f}, I = {H_Y - H_Y_X:.4f} = {I:.4f} bit")
print(f"  H(sonuç|çalıştı) = {entropi(tablo[0]/px[0]):.4f}, H(sonuç|çalışmadı) = {entropi(tablo[1]/px[1]):.4f}")

# Şaşkınlık (perplexity)
print("düzgün 50.000 jeton: şaşkınlık =", np.exp(np.log(50000)), " kayıp =", round(np.log(50000), 3))
for L in (2.0, 3.0):
    print(f"kayıp {L} nat -> şaşkınlık {np.exp(L):.2f}")


# Sıcaklık
def softmax(z, T=1.0):
    e = np.exp(np.asarray(z) / T - np.max(np.asarray(z) / T))
    return e / e.sum()


z = [2.0, 1.0, 0.1]
for T in (0.5, 1.0, 2.0):
    s = softmax(z, T)
    print(f"T = {T}: {np.round(s, 3)}, entropi = {entropi(s):.3f} bit")
