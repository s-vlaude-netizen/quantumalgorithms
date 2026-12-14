"""Discretized, regularized xp operator versus the first 108 Riemann zeros (numpy/scipy only).

H = (xp + px)/2 on a grid x in [a,b]; two regularizations:
  A  finite-difference p (lattice momentum cutoff), Dirichlet box  -> only an upper p cutoff
  B  Fourier p with a lower momentum cutoff |k|>=k0 (Berry-Keating box x>=a, p>=k0),
     so that the phase-space area {xp<E} grows like E log E (Sierra-Townsend/BK counting).
Spectrum is symmetric (A) or inspected for positive levels (B). Zeros come from exp044.
Per variant the single scale c in E -> cE is least-squares fitted to the zeros (and the fit
is repeated with an additional shift); the unfolded spacing variance uses the operator's own
smoothed staircase. Reference: picket fence 0, GUE 0.178 (zeros: ~0.125 at 108 levels).
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from exp044_riemann_zeros_vs_xp import zeros, theta

def sym(X, P):
    H = 0.5 * (X @ P + P @ X)
    return 0.5 * (H + H.conj().T)

def variant_A(N, a, b):
    x = np.linspace(a, b, N); h = x[1] - x[0]
    D = (np.diag(np.ones(N - 1), 1) - np.diag(np.ones(N - 1), -1)) / (2 * h)
    return x, sym(np.diag(x), -1j * D)

def variant_B(N, a, b, k0):
    x = a + (b - a) * np.arange(N) / N; L = b - a
    k = 2 * np.pi * np.fft.fftfreq(N, d=L / N)
    F = np.fft.fft(np.eye(N), axis=0) / np.sqrt(N)
    kc = np.where(np.abs(k) >= k0, k, 0.0)
    P = F.conj().T @ np.diag(kc) @ F
    return x, sym(np.diag(x), P)

def unfolded_var(E, deg=5):
    n = np.arange(1, len(E) + 1) - 0.5
    c = np.polyfit(E, n, deg); s = np.diff(np.polyval(c, E))
    return float(s.var() / s.mean() ** 2)

def evaluate(E, g, name, extra):
    E = np.sort(E[E > 1e-6])[:len(g)]
    m = len(E)
    if m < 20: return dict(name=name, note="too few positive levels", **extra)
    gg = g[:m]
    c = float(E @ gg / (E @ E)); r1 = gg - c * E
    A = np.c_[E, np.ones(m)]; sol = np.linalg.lstsq(A, gg, rcond=None)[0]; r2 = gg - A @ sol
    sp = float(np.mean(np.diff(gg)))
    return dict(name=name, n_levels=m, scale_c=c, mean_abs_dev_scale=float(np.mean(np.abs(r1))),
                mean_abs_dev_scale_shift=float(np.mean(np.abs(r2))), mean_zero_spacing=sp,
                dev_over_spacing=float(np.mean(np.abs(r2)) / sp), spacing_var_unfolded=unfolded_var(E),
                spacing_var_zeros=unfolded_var(gg), **extra)

if __name__ == "__main__":
    g = zeros(); g = g[:108]
    res = []
    for N, b in [(800, 40.0), (1600, 40.0)]:
        x, H = variant_A(N, 1.0, b)
        res.append(evaluate(np.linalg.eigvalsh(H), g, "A_finite_diff", dict(N=N, a=1.0, b=b)))
    for N, b, k0 in [(800, 40.0, 0.5), (1200, 40.0, 0.5), (1200, 40.0, 1.0), (1200, 200.0, 0.5)]:
        x, H = variant_B(N, 1.0, b, k0)
        res.append(evaluate(np.linalg.eigvalsh(H), g, "B_fourier_pcut", dict(N=N, a=1.0, b=b, k0=k0)))
    for r in res: print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}))
    os.makedirs("results", exist_ok=True)
    json.dump({"n_zeros": len(g), "results": res}, open("results/exp050_discretized_xp_operator.json", "w"), indent=1)
