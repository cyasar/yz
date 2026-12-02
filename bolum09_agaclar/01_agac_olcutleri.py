"""Örnek Problem 9.1 (bilgi kazancı), 9.2 (sürekli eşik), XOR ve Şekil 9.1."""
# %% Örnek 9.1: on abone
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from ortak import sekil_kaydet

plan = np.array(list("YYYYAAAAAA"))                       # Y: yıllık, A: aylık
destek = np.array([0, 0, 1, 1, 0, 0, 0, 1, 1, 1])         # destek hattını aradı mı?
yeniledi = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0])


def entropi(y):
    p = np.bincount(y) / len(y)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def gini(y):
    p = np.bincount(y) / len(y)
    return float(1 - (p**2).sum())


def kazanc(x, y, olcut):
    return olcut(y) - sum(np.mean(x == v) * olcut(y[x == v]) for v in np.unique(x))


print(f"kök: entropi = {entropi(yeniledi):.3f}, Gini = {gini(yeniledi):.3f}")
for ad, x in (("plan", plan), ("destek", destek)):
    print(f"{ad}: bilgi kazancı = {kazanc(x, yeniledi, entropi):.3f}, Gini kazancı = {kazanc(x, yeniledi, gini):.3f}")
a = plan == "A"
print(f"aylık içinde: entropi = {entropi(yeniledi[a]):.3f}, destek kazancı = {kazanc(destek[a], yeniledi[a], entropi):.3f}")

# %% Örnek 9.2: sürekli özellikte eşik
yas = np.array([22, 25, 30, 35, 40, 50])
y = np.array([0, 0, 1, 1, 1, 0])
for e in (yas[1:] + yas[:-1]) / 2:
    print(f"eşik {e:4.1f}: ağırlıklı Gini = {gini(y) - kazanc(yas <= e, y, gini):.4f}")

# %% XOR: ilk bölmenin kazancı sıfır
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
yx = np.array([0, 1, 1, 0])
print("XOR kazançları:", kazanc(X[:, 0], yx, entropi), kazanc(X[:, 1], yx, entropi),
      " derinlik 2 doğruluğu:", DecisionTreeClassifier(max_depth=2, random_state=0).fit(X, yx).score(X, yx))

# %% Şekil 9.1: derinliğin etkisi
X, y = make_moons(400, noise=0.3, random_state=0)
Xe, Xt, ye, yt = train_test_split(X, y, test_size=0.5, random_state=0)
gx, gy = np.meshgrid(np.linspace(-2, 3, 300), np.linspace(-1.6, 2.1, 300))
fig, eks = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
for ax, d in zip(eks, (1, 4, None)):
    m = DecisionTreeClassifier(max_depth=d, random_state=0).fit(Xe, ye)
    ax.contourf(gx, gy, m.predict(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape), alpha=0.25,
                levels=[-1, 0.5, 2], colors=["#1F3A5F", "#C0392B"])
    ax.scatter(*Xe.T, c=np.where(ye == 1, "#C0392B", "#1F3A5F"), s=10)
    e, t = 1 - m.score(Xe, ye), 1 - m.score(Xt, yt)
    ax.set_title(f"derinlik {m.get_depth()}, {m.get_n_leaves()} yaprak: eğitim {e:.3f}; test {t:.3f}".replace(".", ","), fontsize=9)
    print(f"derinlik {m.get_depth()}, yaprak {m.get_n_leaves()}: eğitim hatası = {e:.3f}, test hatası = {t:.3f}")
sekil_kaydet(fig, "sekil_9_1_derinlik.png")
