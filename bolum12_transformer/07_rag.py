"""RAG'ın arama adımı: Örnek Problem 12.11, kelime ve karakter n-gramı ile arama (Tablo 12.4), Şekil 12.5."""
# %% Örnek 12.11: elle kosinüs ve marjinalleştirme
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer

from ortak import sekil_kaydet

D, q = np.array([[2.0, 0, 1], [0, 3, 1], [1, 1, 1]]), np.array([1.0, 0, 1])
print("kosinüs:", (D @ q / np.linalg.norm(D, axis=1) / np.linalg.norm(q)).round(3).tolist())
w = np.array([0.8, 0.2])
print("cevabın olasılığı:", round(float(w @ np.array([0.9, 0.1])), 3))

# %% On iki parça ve on iki soru (soruların ekleri parçalardakinden farklı)
parca = ["K-means her örneği en yakın merkeze atar ve merkezi kümenin ortalamasına taşır.",
         "Rastgele orman torbalanmış ağaçların her bölmesinde birkaç özelliğe bakar.",
         "Evrişim katmanı aynı süzgeci görüntünün her yerinde kullanır.",
         "Unutma kapısı LSTM hücresinin eski değerinin ne kadar korunacağını belirler.",
         "Gradyan inişi parametreleri kaybın azaldığı yönde günceller.",
         "Bayes teoremi önsel ile olabilirliği birleştirip sonsal olasılığı verir.",
         "Tekil değer ayrışımı bir matrisi döndürme, ölçekleme ve döndürmeye böler.",
         "Çapraz doğrulama veriyi katlara böler ve her katı bir kez test eder.",
         "Destek vektör makinesi sınıflar arasındaki payı en büyük yapar.",
         "Ridge regresyonu katsayıların karelerine ceza ekler.",
         "Hopfield ağında enerji hiçbir güncellemede artmaz.",
         "Şaşkınlık çapraz entropinin üstelidir ve dil modellerini ölçer."]
soru = ["Kümeleri güncellerken merkezler nereye taşınır?", "Ormandaki ağaçlar kaç özellikle bölünür?",
        "Görüntüdeki süzgeçler evrişimde nasıl paylaşılır?", "Hücreler eski değerleri hangi kapıyla unutur?",
        "Gradyanla parametre nasıl güncellenir?", "Önselden sonsala nasıl geçilir?",
        "Matrisler tekil değerlere nasıl ayrışır?", "Verinin katlarıyla çapraz doğrulanması nasıl yapılır?",
        "Vektörlerle pay nasıl büyütülür?", "Katsayılar nasıl cezalandırılır?",
        "Ağların enerjileri neden artmıyor?", "Modellerin şaşkınlığı entropiyle nasıl bağlı?"]
S = {}
for ad, v in (("kelime", TfidfVectorizer()), ("karakter 3-5", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)))):
    P = v.fit_transform(parca)
    S[ad] = (v.transform(soru) @ P.T).toarray()
    sira = (-S[ad]).argsort(1, kind="stable")
    for k in (1, 3):
        isabet = [i in sira[i, :k] and S[ad][i, i] > 0 for i in range(12)]
        print(f"{ad}: geri getirme@{k} = {np.mean(isabet):.3f}", end="  ")
    print("doğru parçayla benzerliği 0 olan soru:", int((np.diag(S[ad]) == 0).sum()))

# %% Şekil 12.5
fig, eks = plt.subplots(1, 2, figsize=(9, 3.9))
for ax, (ad, M) in zip(eks, S.items()):
    ax.imshow(M, cmap="Blues")
    ax.set(title=ad, xlabel="parça", ylabel="soru", xticks=range(0, 12, 2), yticks=range(0, 12, 2),
           xticklabels=range(1, 13, 2), yticklabels=range(1, 13, 2))
sekil_kaydet(fig, "sekil_12_5_rag.png")
