"""Şekil 1.1 — Yapay zekâ, makine öğrenmesi, derin öğrenme ve üretici YZ iç içe kümeleri."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

SEKIL = Path(__file__).resolve().parents[2] / "kitap" / "sekiller"

katmanlar = [
    ("Yapay Zekâ", "Kural tabanlı sistemler, arama, planlama,\nuzman sistemler, oyun oynayan programlar", 10.0, 6.4, "#dce6f0"),
    ("Makine Öğrenmesi", "Regresyon, karar ağaçları, SVM,\nkümeleme, PCA", 7.6, 4.8, "#b9cde3"),
    ("Derin Öğrenme", "CNN, RNN, Transformer", 5.2, 3.2, "#8fb0d4"),
    ("Üretici YZ", "Büyük dil modelleri,\ndifüzyon modelleri", 2.9, 1.7, "#5e8fc4"),
]
fig, ax = plt.subplots(figsize=(8, 5.2))
for i, (ad, ornek, gen, yuk, renk) in enumerate(katmanlar):
    merkez_y = -(6.4 - yuk) / 2
    ax.add_patch(Ellipse((0, merkez_y), gen, yuk, facecolor=renk, edgecolor="#1f3a5f", lw=1.2))
    ust = merkez_y + yuk / 2
    if i < 3:
        ax.text(0, ust - 0.35, ad, ha="center", va="top", fontsize=12, weight="bold", color="#1f3a5f")
        ax.text(0, ust - 0.75, ornek, ha="center", va="top", fontsize=8.5, color="#222222")
    else:
        ax.text(0, merkez_y + 0.25, ad, ha="center", va="center", fontsize=11, weight="bold", color="white")
        ax.text(0, merkez_y - 0.3, ornek, ha="center", va="center", fontsize=8, color="white")
ax.set_xlim(-5.2, 5.2)
ax.set_ylim(-3.4, 3.4)
ax.set_aspect("equal")
ax.axis("off")
fig.tight_layout()
SEKIL.mkdir(parents=True, exist_ok=True)
fig.savefig(SEKIL / "sekil_1_1_alanlar.png", dpi=200)
