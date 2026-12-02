"""Bölüm 10.11 uygulaması: rakamları etiketsiz gruplamak (Tablo 10.7, Şekil 10.7)."""
# %% 1. Yöntemler (etiketler yalnızca en sonda, değerlendirmede kullanılır)
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN, HDBSCAN, AgglomerativeClustering, KMeans
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, confusion_matrix, silhouette_score
from sklearn.mixture import GaussianMixture

from ortak import sekil_kaydet

X, y = load_digits(return_X_y=True)
X = X / 16
P = PCA(20).fit_transform(X)
T = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(X)
yontem = {"K-means (64 piksel)": (KMeans(10, n_init=20, random_state=0), X), "K-means (PCA 20)": (KMeans(10, n_init=20, random_state=0), P),
          "Ward (64 piksel)": (AgglomerativeClustering(10), X),
          "GMM (PCA 20)": (GaussianMixture(10, n_init=5, reg_covar=1e-3, random_state=0), P),
          "HDBSCAN (64 piksel)": (HDBSCAN(min_cluster_size=20, copy=True), X),
          "HDBSCAN (t-SNE 2)": (HDBSCAN(min_cluster_size=20, copy=True), T)}
for ad, (m, A) in yontem.items():
    e = m.fit_predict(A)
    print(f"{ad}: küme = {len(set(e) - {-1})}, gürültü = {np.mean(e == -1):.3f}, ARI = {adjusted_rand_score(y, e):.3f}")

# %% 2. K'yi etiketsiz seçebilir miydik?
for k in (6, 8, 9, 10, 11, 12, 15):
    m = KMeans(k, n_init=20, random_state=0).fit(P)
    print(f"K = {k}: siluet = {silhouette_score(P, m.labels_):.3f}")

# %% 3. Kümeler hangi rakamları karıştırıyor?
m = KMeans(10, n_init=20, random_state=0).fit(X)
C = confusion_matrix(m.labels_, y)
for k in C.argmax(1).argsort():
    ilk = C[k].argsort()[::-1][:2]
    print(f"küme {k} ({C[k].sum()} görüntü): {ilk[0]} → {C[k, ilk[0]]}, {ilk[1]} → {C[k, ilk[1]]}")
print("çoğunluk etiketiyle doğruluk:", round(C.max(1).sum() / len(y), 3))

# %% Şekil 10.7
fig, eks = plt.subplots(2, 5, figsize=(9, 3.9))
for ax, k in zip(eks.ravel(), C.argmax(1).argsort(kind="stable")):
    ax.imshow(m.cluster_centers_[k].reshape(8, 8), cmap="gray_r")
    ax.set_title(f"çoğunluk {C[k].argmax()}: %{100 * C[k].max() / C[k].sum():.0f}", fontsize=8)
    ax.axis("off")
sekil_kaydet(fig, "sekil_10_7_merkezler.png")
