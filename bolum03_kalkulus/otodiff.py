"""Kitap için yazılmış küçük bir ters mod otomatik türev kütüphanesi (Bölüm 3.8).

Her Deger nesnesi bir sayıyı (veri), kaybın o sayıya göre türevini (grad) ve
kendisini üreten işlemi hatırlar. geri() çağrıldığında zincir kuralı, hesaplama
grafında sondan başa doğru uygulanır.
"""
import math


class Deger:
    def __init__(self, veri, ebeveynler=(), islem="", ad=""):
        self.veri = float(veri)
        self.grad = 0.0
        self._ebeveynler = ebeveynler
        self._geri = lambda: None      # yerel türevleri ebeveynlere aktaran fonksiyon
        self.islem = islem
        self.ad = ad

    def __repr__(self):
        return f"Deger({self.ad or self.islem}: veri={self.veri:.4f}, grad={self.grad:.4f})"

    # --- temel işlemler ---------------------------------------------------
    def __add__(self, diger):
        diger = diger if isinstance(diger, Deger) else Deger(diger)
        sonuc = Deger(self.veri + diger.veri, (self, diger), "+")

        def _geri():                   # toplama: türev olduğu gibi geçer
            self.grad += sonuc.grad
            diger.grad += sonuc.grad
        sonuc._geri = _geri
        return sonuc

    def __mul__(self, diger):
        diger = diger if isinstance(diger, Deger) else Deger(diger)
        sonuc = Deger(self.veri * diger.veri, (self, diger), "×")

        def _geri():                   # çarpma: türev "öteki" çarpanla çarpılır
            self.grad += diger.veri * sonuc.grad
            diger.grad += self.veri * sonuc.grad
        sonuc._geri = _geri
        return sonuc

    def __pow__(self, n):
        sonuc = Deger(self.veri ** n, (self,), "üs")

        def _geri():
            self.grad += n * self.veri ** (n - 1) * sonuc.grad
        sonuc._geri = _geri
        return sonuc

    def tanh(self):
        t = math.tanh(self.veri)
        sonuc = Deger(t, (self,), "tanh")

        def _geri():
            self.grad += (1 - t * t) * sonuc.grad
        sonuc._geri = _geri
        return sonuc

    def sigmoid(self):
        s = 1 / (1 + math.exp(-self.veri))
        sonuc = Deger(s, (self,), "sigmoid")

        def _geri():
            self.grad += s * (1 - s) * sonuc.grad
        sonuc._geri = _geri
        return sonuc

    def log(self):
        sonuc = Deger(math.log(self.veri), (self,), "log")

        def _geri():
            self.grad += (1 / self.veri) * sonuc.grad
        sonuc._geri = _geri
        return sonuc

    def sin(self):
        sonuc = Deger(math.sin(self.veri), (self,), "sin")

        def _geri():
            self.grad += math.cos(self.veri) * sonuc.grad
        sonuc._geri = _geri
        return sonuc

    # --- kolaylık işlemleri ------------------------------------------------
    def __neg__(self):
        return self * -1

    def __sub__(self, diger):
        return self + (-diger if isinstance(diger, Deger) else -diger)

    def __radd__(self, diger):
        return self + diger

    def __rmul__(self, diger):
        return self * diger

    def __rsub__(self, diger):
        return Deger(diger) - self

    # --- geri yayılım ------------------------------------------------------
    def geri(self):
        """Grafı topolojik sıraya diz, sonra sondan başa zincir kuralını uygula."""
        sira, gorulen = [], set()

        def ziyaret(d):
            if id(d) not in gorulen:
                gorulen.add(id(d))
                for e in d._ebeveynler:
                    ziyaret(e)
                sira.append(d)
        ziyaret(self)
        self.grad = 1.0                # dL/dL = 1
        for d in reversed(sira):
            d._geri()
