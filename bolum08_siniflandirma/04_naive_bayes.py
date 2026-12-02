"""Örnek Problem 8.6: Naive Bayes ile istenmeyen e-posta."""
# %% Örnek 8.6: sayımlar
import numpy as np
from sklearn.naive_bayes import MultinomialNB

kelimeler = ["kazan", "ücretsiz", "toplantı", "rapor"]
sayim = np.array([[1, 1, 6, 4],     # normal
                  [5, 4, 1, 0]])    # istenmeyen
onsel = np.array([0.6, 0.4])
mesaj = np.array([1, 1, 0, 1])      # "ücretsiz kazan rapor"

for alfa in (0, 1):
    teta = (sayim + alfa) / (sayim.sum(axis=1, keepdims=True) + alfa * 4)
    puan = onsel * np.prod(teta**mesaj, axis=1)
    print(f"alfa = {alfa}: puanlar = {puan.round(6)}, P(istenmeyen) = {puan[1] / puan.sum():.4f}")

# %% Logaritma alınca doğrusal bir sınıflandırıcı çıkar
w = np.log(teta[1] / teta[0])
b = np.log(onsel[1] / onsel[0])
z = w @ mesaj + b
print("w =", w.round(3), " b =", b.round(3))
print(f"z = {z:.4f}, sigmoid = {1 / (1 + np.exp(-z)):.4f}")

# %% scikit-learn ile doğrulama
m = MultinomialNB(alpha=1, class_prior=onsel).fit(sayim, [0, 1])
print("scikit-learn:", m.predict_proba(mesaj[None]).round(4))

# %% Bağımsızlık bozulursa: aynı bilgiyi tekrar saymak olasılığı uçlara iter
for kopya in (1, 2, 5):
    z = kopya * (w[0] + w[1]) + b
    print(f"'kazan' ve 'ücretsiz' {kopya} kez sayılırsa: P(istenmeyen) = {1 / (1 + np.exp(-z)):.4f}")
