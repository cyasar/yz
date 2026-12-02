"""Örnek Problem 6.13 (ROC ve AUC elle), 6.14 (maliyete göre eşik), Şekil 6.4."""
# %% Örnek 6.13: 10 e-postanın spam puanları
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from ortak import plt, sekil_kaydet

puan = np.array([0.95, 0.85, 0.80, 0.70, 0.55, 0.50, 0.40, 0.35, 0.20, 0.10])
y = np.array([1, 1, 0, 1, 1, 0, 1, 0, 0, 0])
for esik in (0.90, 0.75, 0.60, 0.45, 0.30):
    t = puan >= esik
    dp, yp = np.sum(t & (y == 1)), np.sum(t & (y == 0))
    print(f"eşik {esik:.2f}: DP = {dp}, YP = {yp}, duyarlılık = {dp / 5:.1f}, YPO = {yp / 5:.1f}, "
          f"kesinlik = {dp / (dp + yp):.3f}")
poz, neg = puan[y == 1], puan[y == 0]
cift = np.sum(poz[:, None] > neg[None, :])
print(f"doğru sıralanan çift = {cift} / 25, AUC = {cift / 25:.2f}, sklearn = {roc_auc_score(y, puan):.2f}, "
      f"ortalama kesinlik = {average_precision_score(y, puan):.3f}")

# %% Örnek 6.14: maliyete göre eşik (YN, YP'den 9 kat pahalı), kalibre olasılıklar
rng = np.random.default_rng(3)
p = rng.beta(1, 4, 200_000)                  # modelin (kalibre) olasılıkları
gercek = rng.random(p.size) < p
for esik in (0.05, 0.10, 0.20, 0.50):
    t = p >= esik
    maliyet = np.mean(1 * (t & ~gercek) + 9 * (~t & gercek))
    print(f"eşik {esik:.2f}: kişi başına ortalama maliyet = {maliyet:.4f}")

# %% Şekil 6.4: aynı puan dağılımları, farklı pozitif oranı
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
rng = np.random.default_rng(5)
for n_poz, n_neg, renk in ((50_000, 50_000, "#1f77b4"), (1_000, 99_000, "#d62728")):
    s = np.concatenate([rng.normal(2, 1, n_poz), rng.normal(0, 1, n_neg)])
    e = np.concatenate([np.ones(n_poz), np.zeros(n_neg)])
    ypo, dpo, _ = roc_curve(e, s)
    kes, duy, _ = precision_recall_curve(e, s)
    auc, ok = roc_auc_score(e, s), average_precision_score(e, s)
    oran = 100 * n_poz // (n_poz + n_neg)
    print(f"pozitif oranı = %{oran}: AUC = {auc:.3f}, ortalama kesinlik = {ok:.3f}")
    ax[0].plot(ypo, dpo, color=renk, label=f"pozitif oranı %{oran} (AUC = {auc:.3f})".replace("0.", "0,"))
    ax[1].plot(duy, kes, color=renk, label=f"pozitif oranı %{oran} (OK = {ok:.3f})".replace("0.", "0,"))
ax[0].plot([0, 1], [0, 1], "k:", label="Yazı-tura")
ax[0].set_xlabel("Yanlış pozitif oranı")
ax[0].set_ylabel("Duyarlılık")
ax[0].set_title("(a) ROC eğrisi")
ax[1].set_xlabel("Duyarlılık")
ax[1].set_ylabel("Kesinlik")
ax[1].set_title("(b) Kesinlik–duyarlılık eğrisi")
for a in ax:
    a.legend(fontsize=8)
    a.grid(alpha=0.3)
fig.tight_layout()
sekil_kaydet(fig, "sekil_6_4_roc_pr.png")
