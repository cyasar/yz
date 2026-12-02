"""Örnek Problem 13.3 (KL), 13.4 (ELBO eşitliği) ve yeniden parametreleme ile skor kestiricisinin varyansı."""
# %% Örnek 13.3
import numpy as np

kl = lambda mu, s2: 0.5 * (mu**2 + s2 - 1 - np.log(s2))
for mu, s2 in ((0.0, 1.0), (1.0, 1.0), (1.0, 0.25), (0.0, 0.01)):
    print(f"mu = {mu}, sigma^2 = {s2}: KL = {kl(mu, s2):.4f}")
r = np.random.default_rng(0)
z = 1 + 0.5 * r.normal(size=1_000_000)
print("Monte Carlo denetimi (1; 0,25):", ((-0.5 * ((z - 1) / 0.5) ** 2 - np.log(0.5)) + 0.5 * z**2).mean().round(4))

# %% Örnek 13.4: z ~ N(0,1), x|z ~ N(z,1), x = 2; sonsal N(1; 0,5)
x = 2.0
lnp = -0.5 * np.log(2 * np.pi * 2) - x**2 / 4
for m, s2 in ((1.0, 0.5), (0.0, 1.0), (1.0, 1.0)):
    yeniden = -0.5 * np.log(2 * np.pi) - 0.5 * ((x - m) ** 2 + s2)      # E_q[ln p(x|z)]
    elbo = yeniden - kl(m, s2)
    boslukKL = 0.5 * (s2 / 0.5 + (1 - m) ** 2 / 0.5 - 1 - np.log(s2 / 0.5))
    print(f"q = N({m}; {s2}): yeniden kurma = {yeniden:.4f}, KL = {kl(m, s2):.4f}, ELBO = {elbo:.4f}, "
          f"ln p(x) - ELBO = {lnp - elbo:.4f}, KL(q||sonsal) = {boslukKL:.4f}")
print("ln p(x) =", lnp.round(4))

# %% Yeniden parametreleme: d/dmu E[z^2], z ~ N(mu, 1), mu = 2 -> doğru cevap 4
e = r.normal(size=(100_000, 1))
z = 2 + e
yol, skor = 2 * z, z**2 * e
print(f"yeniden parametreleme: ortalama = {yol.mean():.3f}, varyans = {yol.var():.2f}")
print(f"skor kestiricisi     : ortalama = {skor.mean():.3f}, varyans = {skor.var():.2f}")
