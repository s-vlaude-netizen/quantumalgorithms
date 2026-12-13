"""Riemann zeros (Riemann-Siegel, numpy only) versus the smooth Berry-Keating xp spectrum.

The semiclassical xp model reproduces only the smooth counting function
    N(E) = theta(E)/pi + 1,   theta(E) ~ E/2 log(E/2pi) - E/2 - pi/8 + 1/(48E)
Its levels E_n solve N(E_n) = n - 1/2. The true zeros differ by the oscillating
term S(T) = (1/pi) arg zeta(1/2+iT), which by the explicit formula is a sum over prime powers.
"""
import numpy as np
from scipy.optimize import brentq

def theta(t):
    return t/2*np.log(t/(2*np.pi)) - t/2 - np.pi/8 + 1/(48*t) + 7/(5760*t**3)

def Z(t):
    # Riemann-Siegel with first correction term (fine for 10 < t < 300)
    a = np.sqrt(t/(2*np.pi)); N = int(a); p = a - N
    n = np.arange(1, N+1)
    main = 2*np.sum(np.cos(theta(t) - t*np.log(n))/np.sqrt(n))
    C0 = np.cos(2*np.pi*(p*p - p - 1/16))/np.cos(2*np.pi*p)
    return main + (-1)**(N-1)*a**-0.5*C0

def zeros(tmax=250.0, step=0.02):
    ts = np.arange(10.0, tmax, step)
    zs = np.array([Z(t) for t in ts])
    out = []
    for i in np.where(zs[:-1]*zs[1:] < 0)[0]:
        out.append(brentq(Z, ts[i], ts[i+1], xtol=1e-9))
    return np.array(out)

if __name__ == "__main__":
    g = zeros()
    print("zeros found:", len(g), " first five:", np.round(g[:5], 6))
    n = np.arange(1, len(g)+1)
    E = np.array([brentq(lambda e: theta(e)/np.pi + 1 - (k - 0.5), 5, 400) for k in n])
    d = g - E
    print("xp smooth levels: mean |gamma-E| = %.3f, max = %.3f (mean zero spacing at T~100: %.3f)"
          % (np.mean(np.abs(d)), np.max(np.abs(d)), 2*np.pi/np.log(100/(2*np.pi))))
    # unfolded spacings s_n = N(g_{n+1}) - N(g_n); xp smooth model gives s = 1 exactly
    Ng = theta(g)/np.pi + 1
    s = np.diff(Ng)
    print("unfolded spacing: mean %.3f variance %.3f  (picket fence 0, GUE 0.178, Poisson 1)"
          % (s.mean(), s.var()))
    # explicit-formula check: S(T) from primes versus actual counting residual at midpoints
    primes = [p for p in range(2, 20000) if all(p % q for q in range(2, int(p**.5)+1))]
    def S_primes(T, K=20000):
        tot = 0.0
        for p in primes:
            k = 1
            while p**k <= K and k < 6:
                tot += np.sin(T*k*np.log(p))/(k*p**(k/2)); k += 1
        return -tot/np.pi
    mids = (g[:-1] + g[1:])/2
    sel = mids > 30
    actual = (np.arange(1, len(g))[sel]) - (theta(mids[sel])/np.pi + 1)   # N(T) - Nbar(T) = S(T)
    pred = np.array([S_primes(T) for T in mids[sel]])
    print("S(T) at zero midpoints: corr(prime-orbit sum, actual) = %.3f" % np.corrcoef(actual, pred)[0, 1])
    import json, os
    os.makedirs("results", exist_ok=True)
    json.dump({"n_zeros": int(len(g)), "mean_abs_gamma_minus_E": float(np.mean(np.abs(d))),
               "spacing_variance": float(s.var()),
               "corr_prime_orbit_sum_vs_S": float(np.corrcoef(actual, pred)[0, 1])},
              open("results/exp044_riemann_zeros_vs_xp.json", "w"), indent=1)
