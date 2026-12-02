"""Örnek Problem 10.4 (hiyerarşik), 10.5 (DBSCAN), Tablo 10.3 ve Şekil 10.2."""
# %% Örnek 10.4: tek ve tam bağlantı
import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import DBSCAN, HDBSCAN, AgglomerativeClustering, KMeans
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score

from ortak import sekil_kaydet

x = np.array([[1.0], [2], [4], [7], [11]])
for tur in ("single", "complete", "ward"):
    print(tur, linkage(x, tur)[:, :3].round(3).tolist())

# %% Örnek 10.5: DBSCAN elle
y = np.array([[0.0], [1], [2], [3], [8], [9], [10], [15]])
m = DBSCAN(eps=1.0, min_samples=3).fit(y)
print("etiketler:", m.labels_, " çekirdek noktalar:", y[m.core_sample_indices_].ravel())

# %% Tablo 10.3: iki yarım ay
V, g = make_moons(400, noise=0.07, random_state=0)
yontem = {"K-means (K = 2)": KMeans(2, n_init=10, random_state=0), "Ward (K = 2)": AgglomerativeClustering(2),
          "Tek bağlantı (K = 2)": AgglomerativeClustering(2, linkage="single"),
          "DBSCAN (eps 0,05)": DBSCAN(eps=0.05, min_samples=5), "DBSCAN (eps 0,15)": DBSCAN(eps=0.15, min_samples=5),
          "DBSCAN (eps 0,40)": DBSCAN(eps=0.40, min_samples=5), "HDBSCAN (en az 15)": HDBSCAN(min_cluster_size=15, copy=True)}
for ad, m in yontem.items():
    e = m.fit_predict(V)
    print(f"{ad}: küme = {len(set(e) - {-1})}, gürültü = {np.sum(e == -1)}, ARI = {adjusted_rand_score(g, e):.3f}")

# %% Şekil 10.2
fig, eks = plt.subplots(1, 3, figsize=(12.5, 3.6))
dendrogram(linkage(x, "complete"), labels=x.ravel().astype(int), ax=eks[0], color_threshold=0, above_threshold_color="#1F3A5F")
eks[0].set(title="Dendrogram (tam bağlantı)", ylabel="birleşme uzaklığı")
for ax, ad, b in ((eks[1], "K-means (K = 2)", "K-means"), (eks[2], "DBSCAN (eps 0,15)", "DBSCAN")):
    e = yontem[ad].fit_predict(V)
    ax.scatter(*V.T, c=[{-1: "black", 0: "#1F3A5F", 1: "#C0392B"}[k] for k in e], s=9)
    ax.set_title(b, fontsize=11)
sekil_kaydet(fig, "sekil_10_2_hiyerarsik_dbscan.png")
