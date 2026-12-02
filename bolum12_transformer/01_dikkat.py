"""Örnek Problem 12.1 (dikkat elle), 12.2 (kök d), 12.3 (maske), konum kodlaması ve RoPE; Şekil 12.1."""
# %% Örnek 12.1 ve 12.3
import numpy as np
import matplotlib.pyplot as plt

from ortak import sekil_kaydet


def softmax(S):
    S = np.exp(S - S.max(-1, keepdims=True))
    return S / S.sum(-1, keepdims=True)


def dikkat(Q, K, V, maske=False):
    S = Q @ K.T / np.sqrt(K.shape[1])
    if maske:
        S = np.where(np.tril(np.ones_like(S)) > 0, S, -np.inf)
    A = softmax(S)
    return A, A @ V


X = np.array([[1.0, 0], [0, 1], [1, 1]])
V = np.array([[10.0, 0], [0, 10], [5, 5]])
for m in (False, True):
    A, Y = dikkat(X, X, V, m)
    print("maske:", m, "\nA =", A.round(3).tolist(), "\nY =", Y.round(2).tolist())

# %% Teorem 12.1: yer değiştirme
P = np.eye(3)[[2, 0, 1]]
print("eşdeğişirlik:", np.allclose(dikkat(P @ X, P @ X, P @ V)[1], P @ dikkat(X, X, V)[1]))

# %% Örnek 12.2: kök d ile bölme
r = np.random.default_rng(0)
for d in (4, 64, 1024):
    q, k = r.normal(size=(2000, d)), r.normal(size=(2000, 8, d))
    S = np.einsum("nd,nkd->nk", q, k)
    A, B = softmax(S), softmax(S / np.sqrt(d))
    print(f"d = {d}: nokta çarpımının sapması = {S.std():.2f}, en büyük ağırlık: bölmeden {A.max(1).mean():.3f}, bölünce {B.max(1).mean():.3f}, "
          f"toplam p(1-p): bölmeden {(A * (1 - A)).sum(1).mean():.4f}, bölünce {(B * (1 - B)).sum(1).mean():.4f}")


# %% Konum: sinüslü kodlama ve RoPE
def konum(n, d):
    t, i = np.arange(n)[:, None], np.arange(0, d, 2)
    a = t / 10000 ** (i / d)
    P = np.zeros((n, d))
    P[:, 0::2], P[:, 1::2] = np.sin(a), np.cos(a)
    return P


print("d = 4, t = 0, 1, 2:", konum(3, 4).round(4).tolist())
R = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
q, k = np.array([1.0, 0.5]), np.array([0.3, 1.0])
for m, n in ((2, 5), (12, 15), (2, 9)):
    print(f"RoPE, konumlar ({m}, {n}): {R(0.5 * m) @ q @ (R(0.5 * n) @ k):.4f}")

# %% Şekil 12.1
fig, eks = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, m, ad in ((eks[0], False, "maskesiz dikkat"), (eks[1], True, "nedensel maske")):
    A = dikkat(X, X, V, m)[0]
    ax.imshow(A, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", color="white" if A[i, j] > 0.6 else "black")
    ax.set(title=ad, xlabel="bakılan jeton", ylabel="bakan jeton", xticks=range(3), yticks=range(3),
           xticklabels=[1, 2, 3], yticklabels=[1, 2, 3])
eks[2].imshow(konum(50, 64), aspect="auto", cmap="RdBu_r")
eks[2].set(title="sinüslü konum kodlaması", xlabel="boyut", ylabel="konum")
fig.subplots_adjust(wspace=0.3)
sekil_kaydet(fig, "sekil_12_1_dikkat.png")
