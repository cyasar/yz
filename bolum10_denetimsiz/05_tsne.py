"""Örnek Problem 10.8 (t-SNE olasılıkları), 2 boyutta komşuluk korunması ve Şekil 10.5."""
# %% Örnek 10.8
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness

from ortak import sekil_kaydet

d = np.array([1.0, 2.0, 4.0])
for s in (1.0, 3.0):
    p = np.exp(-d**2 / (2 * s**2))
    p /= p.sum()
    H = -(p * np.log2(p)).sum()
    print(f"sigma = {s}: p = {p.round(4)}, entropi = {H:.4f} bit, şaşkınlık = {2**H:.3f}")
for u in (1.0, 4.0):
    print(f"uzaklık {u}: Gauss = {np.exp(-u**2 / 2):.5f}, Student-t = {1 / (1 + u**2):.5f}")

# %% Rakamlar: 2 boyuta indirme
X, y = load_digits(return_X_y=True)
pca = PCA(2).fit_transform(X)
sonuc = {"PCA": pca}
for pp in (5, 30, 100):
    sonuc[f"t-SNE, {pp}"] = TSNE(2, perplexity=pp, init="pca", random_state=0).fit_transform(X)
for ad, Z in sonuc.items():
    print(f"{ad}: güvenilirlik (10 komşu) = {trustworthiness(X, Z, n_neighbors=10):.3f}")

# %% Yalnızca gürültü: yapı yokken küme görmek
G = np.random.default_rng(0).normal(size=(300, 50))
gur = TSNE(2, perplexity=3, init="random", random_state=0).fit_transform(G)

# %% Şekil 10.5
fig, eks = plt.subplots(1, 3, figsize=(13, 4))
for ax, Z, ad, c in ((eks[0], pca, "Rakamlar: PCA", y), (eks[1], sonuc["t-SNE, 30"], "Rakamlar: t-SNE (şaşkınlık 30)", y),
                     (eks[2], gur, "Saf gürültü: t-SNE (şaşkınlık 3)", "#1F3A5F")):
    ax.scatter(*Z.T, c=c, s=6, cmap="tab10")
    ax.set_title(ad, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
sekil_kaydet(fig, "sekil_10_5_tsne.png")
