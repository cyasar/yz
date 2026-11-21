"""Örnek Problem 5.2 — Dışbükeylik testi (Hessian özdeğerleri) ve
Örnek Problem 5.3 — Dışbükey olmayan bir fonksiyonda başlangıç noktasının önemi.
"""
# %% Örnek 5.2: f(w) = w1^2 + w1*w2 + 2*w2^2 dışbükey mi?
import numpy as np

from ortak import plt, sekil_kaydet

H = np.array([[2.0, 1.0],
              [1.0, 4.0]])          # f'nin Hessian'ı (her yerde aynı)
ozdeger = np.linalg.eigvalsh(H)
print("Hessian özdeğerleri:", ozdeger, " (3 ± √2 =", 3 - np.sqrt(2), 3 + np.sqrt(2), ")")
print("Hepsi pozitif mi?", np.all(ozdeger > 0), "-> kesin dışbükey, tek minimum w = (0, 0)")
print("Sylvester ölçütü: H11 =", H[0, 0], ", det(H) =", np.linalg.det(H))


# %% Örnek 5.3: g(w) = w^4 - 4w^2 + w  (dışbükey değil)
def g(w):
    return w**4 - 4 * w**2 + w


def g_turev(w):
    return 4 * w**3 - 8 * w + 1


def g_ikinci(w):
    return 12 * w**2 - 8


kritik = np.sort(np.roots([4, 0, -8, 1]).real)   # g'(w) = 0
for w in kritik:
    tur = "yerel minimum" if g_ikinci(w) > 0 else "yerel maksimum"
    print(f"w = {w:+.4f}: g = {g(w):+.4f}, g'' = {g_ikinci(w):+.3f} -> {tur}")
print("g'' < 0 olan aralık: |w| <", np.sqrt(8 / 12))


def gradyan_inisi_1b(w0, eta=0.02, adim=200):
    yol = [w0]
    for _ in range(adim):
        yol.append(yol[-1] - eta * g_turev(yol[-1]))
    return np.array(yol)


for w0 in (-2.0, -0.5, 0.5, 2.0):
    yol = gradyan_inisi_1b(w0)
    print(f"başlangıç w0 = {w0:+.1f} -> varış w = {yol[-1]:+.4f}, g = {g(yol[-1]):+.4f}")

# %% Şekil 5.1: dışbükey ve dışbükey olmayan fonksiyon
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
w = np.linspace(-2.3, 2.3, 400)
ax[0].plot(w, 0.5 * w**2 + 0.5, color="C0")
x1, x2, t = -1.8, 1.5, 0.35
xm = t * x1 + (1 - t) * x2
ax[0].plot([x1, x2], [0.5 * x1**2 + 0.5, 0.5 * x2**2 + 0.5], "k--", lw=1)
ax[0].plot(xm, 0.5 * xm**2 + 0.5, "o", color="C3")
ax[0].set_title("Dışbükey: kiriş her zaman eğrinin üstünde")
ax[0].set_xlabel("$w$")
ax[1].plot(w, g(w), color="C0")
for w0, renk in ((-0.5, "C2"), (0.5, "C3")):
    yol = gradyan_inisi_1b(w0, adim=60)
    ax[1].plot(yol, g(yol), "o-", ms=3, color=renk, label=f"başlangıç $w_0={w0:+.1f}$".replace(".", "{,}"))
ax[1].set_title("Dışbükey değil: başlangıç varışı belirler")
ax[1].set_xlabel("$w$")
ax[1].legend()
sekil_kaydet(fig, "sekil_5_1_disbukeylik.png")
