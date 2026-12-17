"""Vectorised phi, psi of Hales-Song Section 5 for K_5 (n = 4), batch evaluation.

Shared by the f4 >= 0 investigations (exp051 onward).  Weights beta have shape (..., 10), edges in
itertools.combinations(range(5), 2) order, as in exp044.phi_psi_general.
"""
from __future__ import annotations
import itertools
import numpy as np

PAIRS = list(itertools.combinations(range(5), 2))
EIDX = {p: k for k, p in enumerate(PAIRS)}


def _frame():
    centred = np.eye(5) - 1.0 / 5
    basis = np.linalg.qr(np.vstack([np.ones(5), np.eye(5)[:-1]]).T)[0][:, 1:]
    fr = centred @ basis
    return fr / abs(np.linalg.det(fr[:4])) ** (1 / 4)


FRAME = _frame()
CUTS = []     # (shore, rest) with the smaller / lexicographically first shore
for size in (1, 2):
    for shore in itertools.combinations(range(5), size):
        CUTS.append((shore, tuple(v for v in range(5) if v not in shore)))
NORMALS = np.array([FRAME[list(s)].sum(axis=0) for s, _ in CUTS])          # (15, 4)
LENGTHS = np.linalg.norm(NORMALS, axis=1)
OUTER_A = np.einsum("b,bi,bj->bij", 1 / LENGTHS, NORMALS, NORMALS)         # n n^T/|n|
OUTER_B = np.einsum("b,bi,bj->bij", 1 / LENGTHS ** 3, NORMALS, NORMALS)    # n n^T/|n|^3


def _w(beta, i, j):
    return beta[..., EIDX[(min(i, j), max(i, j))]]


def tau(beta, nodes):
    """Spanning-tree polynomial of the complete graph on ``nodes`` (Kirchhoff)."""
    k = len(nodes)
    if k == 1:
        return np.ones(beta.shape[:-1])
    lap = np.zeros(beta.shape[:-1] + (k, k))
    for a, i in enumerate(nodes):
        for c, j in enumerate(nodes):
            if i != j:
                lap[..., a, c] = -_w(beta, i, j)
                lap[..., a, a] += _w(beta, i, j)
    return np.linalg.det(lap[..., 1:, 1:])


def gamma_r(beta):
    g = np.stack([tau(beta, s) * tau(beta, r) for s, r in CUTS], axis=-1)           # (..., 15)
    rr = np.stack([sum(_w(beta, i, j) for i in s for j in r) for s, r in CUTS], axis=-1)
    return g, rr


def phi_psi_d(beta):
    beta = np.asarray(beta, float)
    g, rr = gamma_r(beta)
    a = np.einsum("...b,bij->...ij", g, OUTER_A)
    b = np.einsum("...b,bij->...ij", g * rr, OUTER_B)
    d = tau(beta, tuple(range(5)))
    return np.linalg.det(a), d ** 5 * np.linalg.det(b), d


_PHI1, _PSI1, _ = phi_psi_d(np.ones(10))
KAPPA2 = float(_PHI1 ** 3 / _PSI1)        # f4 = phi^3 - KAPPA2 psi vanishes at equal weights


def ratio(beta):
    """phi^3 / (KAPPA2 psi): >= 1 is the inequality, = 1 at equal weights."""
    phi, psi, _ = phi_psi_d(beta)
    return phi ** 3 / (KAPPA2 * psi)
