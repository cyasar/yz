"""Örnek Problem 14.8 (üç ölçüt), 14.9 (bağdaşmazlık) ve eşik deneyi (Tablo 14.3, Şekil 14.4). Veriler yapaydır."""
# %% Örnek 14.8: iki grup, karışıklık matrisleri (TP, FP, FN, TN)
import numpy as np
import matplotlib.pyplot as plt

from ortak import sekil_kaydet

for ad, (tp, fp, fn, tn) in (("A", (40, 10, 10, 40)), ("B", (16, 4, 4, 76))):
    n = tp + fp + fn + tn
    print(f"grup {ad}: yaygınlık = {(tp + fn) / n:.2f}, seçilme = {(tp + fp) / n:.2f}, TPR = {tp / (tp + fn):.2f}, "
          f"FPR = {fp / (fp + tn):.3f}, PPV = {tp / (tp + fp):.2f}")

# %% Örnek 14.9: FPR = p/(1-p) * (1-PPV)/PPV * TPR
for p in (0.5, 0.2):
    print(f"yaygınlık {p}, PPV = 0,8, TPR = 0,8: FPR = {p / (1 - p) * 0.2 / 0.8 * 0.8:.3f}")

# %% Tablo 14.3: kalibre bir skorla üç eşik kuralı
r = np.random.default_rng(0)
n = 200_000
s = {"A": r.beta(2, 2, n), "B": r.beta(2, 5, n)}          # skor = gerçek olasılık (kalibre)
y = {k: r.random(n) < v for k, v in s.items()}


def olc(k, e):
    d = s[k] > e
    return d.mean(), d[y[k]].mean(), d[~y[k]].mean(), y[k][d].mean(), (d == y[k]).mean()


def esik(k, j, hedef):
    """j. ölçüyü hedefe eşitleyen eşik."""
    g = np.linspace(0, 1, 1001)[1:-1]
    return g[np.argmin([abs(olc(k, e)[j] - hedef) for e in g])]


kural = {"Tek eşik (0,5)": (0.5, 0.5),
         "Eşit seçilme": (0.5, esik("B", 0, olc("A", 0.5)[0])),
         "Eşit TPR": (0.5, esik("B", 1, olc("A", 0.5)[1]))}
for ad, (ea, eb) in kural.items():
    for k, e in (("A", ea), ("B", eb)):
        o = olc(k, e)
        print(f"{ad}, grup {k}: eşik = {e:.3f}, seçilme = {o[0]:.3f}, TPR = {o[1]:.3f}, FPR = {o[2]:.3f}, PPV = {o[3]:.3f}, doğruluk = {o[4]:.3f}")

# %% Şekil 14.4
fig, eks = plt.subplots(1, 2, figsize=(10, 3.5))
for k, c in (("A", "#1F3A5F"), ("B", "#C0392B")):
    eks[0].hist(s[k], 60, density=True, histtype="step", color=c, label=f"grup {k}")
    E = np.linspace(0.02, 0.98, 60)
    O = np.array([olc(k, e) for e in E])
    eks[1].plot(O[:, 2], O[:, 1], color=c, label=f"grup {k}")
    o = olc(k, 0.5)
    eks[1].plot(o[2], o[1], "o", color=c)
eks[0].axvline(0.5, ls=":", color="gray")
eks[0].set(xlabel="skor", title="Kalibre skorların dağılımı")
eks[1].set(xlabel="FPR", ylabel="TPR", title="Nokta: tek eşik 0,5")
for ax in eks:
    ax.legend()
    ax.grid(alpha=0.3)
sekil_kaydet(fig, "sekil_14_4_adalet.png")
