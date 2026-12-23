"""Experiment 053 -- a crystal-symmetric search for equal-volume foams (the Kelvin problem).

Random starts (Result 102) stop finding crystals from about 10 cells.  Crystal structure prediction
solves this by searching *with symmetry*: pick a space group, put a few atoms on random Wyckoff
orbits, and optimise only the free parameters.  Here an "atom" is a foam cell and the energy is the
interface area per cell at equal cell volume.

Evaluation (flat faces, so an upper bound on the curved foam of the same topology):

* the cells are Laguerre (power-diagram) cells.  Cells in one orbit are congruent, so one weight per
  orbit is enough, and the weights are solved (damped Newton, analytic Jacobian) so that every orbit
  has exactly the mean volume;
* only one representative cell per orbit is built (half-space intersection against its nearest
  periodic neighbours), so an evaluation costs a few milliseconds whatever the cell count;
* cost = mean cell surface / (mean cell volume)^(2/3), the normalisation of Results 97-102.

Usage:
  python experiments/exp053_symmetric_foam_search.py --trials 4 --workers 2     # search, 230 space groups
  python experiments/exp053_symmetric_foam_search.py --groups 223 229 --trials 20
"""
from __future__ import annotations
import argparse, itertools, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import spglib
from scipy.optimize import minimize
from scipy.spatial import HalfspaceIntersection
from qres.bench import RESULTS_DIR

RAW = RESULTS_DIR / "raw" / "exp053"
FIRST_HALL: dict[int, int] = {}
for _h in range(1, 531):
    FIRST_HALL.setdefault(spglib.get_spacegroup_type(_h).number, _h)

# ----------------------------------------------------------------------------------------------
# space groups and lattices
# ----------------------------------------------------------------------------------------------


def system_of(sg: int) -> str:
    for top, name in ((2, "triclinic"), (15, "monoclinic"), (74, "orthorhombic"), (142, "tetragonal"),
                      (194, "hexagonal"), (230, "cubic")):
        if sg <= top:
            return name
    raise ValueError(sg)


N_LATTICE = {"triclinic": 5, "monoclinic": 3, "orthorhombic": 2, "tetragonal": 1, "hexagonal": 1, "cubic": 0}


CLIP_LIMIT = 1.1   # log of the largest axis ratio the lattice parameters can reach: 1.1 is a ratio of 3 (the first census)


ANGLE_RANGE = 35.0   # degrees: monoclinic and triclinic angles lie in 90 +- ANGLE_RANGE (v1: 55 to 125 degrees)


def use_clip(limit: float, angle: float | None = None) -> None:
    """Set the axis-ratio range of every lattice parameter to exp(+-limit).  The first census (Results 105 and
    the cubic extension) used 1.1, so no structure with an axis ratio beyond 3 : 1 (hexagonal C36 has 3.3,
    mu 5.4) could be reached; census v2 uses 3.0 (ratios 1 : 20)."""
    global CLIP_LIMIT, ANGLE_RANGE
    CLIP_LIMIT = float(limit)
    ANGLE_RANGE = 35.0 if angle is None else float(angle)


def _clip(x):
    return CLIP_LIMIT * np.tanh(np.asarray(x, float) / CLIP_LIMIT)


def build_box(system: str, th, volume: float):
    """Rows are the lattice vectors; the cell is scaled to the given volume. None if degenerate."""
    th = np.asarray(th, float)
    if system == "cubic":
        b = np.eye(3)
    elif system == "tetragonal":
        b = np.diag([1.0, 1.0, np.exp(_clip(th[0]))])
    elif system == "hexagonal":
        b = np.array([[1.0, 0, 0], [-0.5, np.sqrt(3) / 2, 0], [0, 0, np.exp(_clip(th[0]))]])
    elif system == "orthorhombic":
        b = np.diag([1.0, np.exp(_clip(th[0])), np.exp(_clip(th[1]))])
    elif system == "monoclinic":
        bb, cc, beta = np.exp(_clip(th[0])), np.exp(_clip(th[1])), np.deg2rad(90 + ANGLE_RANGE * np.tanh(th[2]))
        b = np.array([[1.0, 0, 0], [0, bb, 0], [cc * np.cos(beta), 0, cc * np.sin(beta)]])
    else:  # triclinic
        bb, cc = np.exp(_clip(th[0])), np.exp(_clip(th[1]))
        al, be, ga = (np.deg2rad(90 + ANGLE_RANGE * np.tanh(t)) for t in th[2:5])
        cy = (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
        sq = 1 - np.cos(be) ** 2 - cy ** 2
        if sq <= 1e-6:
            return None
        b = np.array([[1.0, 0, 0], [bb * np.cos(ga), bb * np.sin(ga), 0],
                      [cc * np.cos(be), cc * cy, cc * np.sqrt(sq)]])
    vol = abs(np.linalg.det(b))
    if vol < 1e-9:
        return None
    return b * (volume / vol) ** (1 / 3)


# ----------------------------------------------------------------------------------------------
# orbits
# ----------------------------------------------------------------------------------------------


def _hall_pyxtal() -> dict[int, int]:
    """Hall number per space group in the setting of pyxtal's Wyckoff tables (origin choice 2 where
    there are two origin choices, otherwise the first setting)."""
    best: dict[int, tuple[int, str]] = {}
    for h in range(1, 531):
        t = spglib.get_spacegroup_type(h)
        cur = best.get(t.number)
        if cur is None or (t.choice == "2" and cur[1] != "2"):
            best[t.number] = (h, t.choice)
    return {sg: v[0] for sg, v in best.items()}


HALL_PYXTAL = _hall_pyxtal()


def group_ops(sg: int, hall: int | None = None):
    d = spglib.get_symmetry_from_database(hall or FIRST_HALL[sg])
    return np.array(d["rotations"], float), np.array(d["translations"], float)


def _wrap_diff(d):
    return d - np.round(d)


def orbit_data(x0, R, T):
    """Indices of the ops giving the distinct points of the orbit of x0, and the free directions N."""
    pts = np.einsum("nij,j->ni", R, x0) + T
    keep = []
    for i, p in enumerate(pts):
        if all(np.abs(_wrap_diff(p - pts[j])).max() > 1e-6 for j in keep):
            keep.append(i)
    stab = [i for i in range(len(R)) if np.abs(_wrap_diff(pts[i] - x0)).max() < 1e-6]
    if len(stab) > 1:
        Mx = np.vstack([R[i] - np.eye(3) for i in stab])
        _, s, vt = np.linalg.svd(Mx)
        rank = int((s > 1e-8).sum())
        N = vt[rank:].T
    else:
        N = np.eye(3)
    return np.array(keep), N


def random_orbit(R, T, rng, p_special=0.55):
    """A random position, general or on a symmetry element. Returns x0, op_idx, N."""
    x0 = rng.random(3)
    if rng.random() < p_special:
        for _ in range(30):
            i = int(rng.integers(len(R)))
            if np.allclose(R[i], np.eye(3)):
                continue
            A = R[i] - np.eye(3)
            k = rng.integers(-1, 2, size=3)
            xp, *_ = np.linalg.lstsq(A, k - T[i], rcond=None)
            if np.abs(A @ xp - (k - T[i])).max() > 1e-8:
                continue
            _, s, vt = np.linalg.svd(A)
            null = vt[int((s > 1e-8).sum()):].T
            x0 = xp + (null @ rng.random(null.shape[1]) if null.shape[1] else 0)
            break
    x0 = x0 % 1.0
    keep, N = orbit_data(x0, R, T)
    return x0, keep, N


class Spec:
    def __init__(self, sg, orbits, hall=None):
        self.sg = sg
        self.hall = hall
        self.system = system_of(sg)
        self.R, self.T = group_ops(sg, hall)
        self.orbits = orbits            # list of dicts x0, ops, N
        self.mult = np.array([len(o["ops"]) for o in orbits])
        self.M = int(self.mult.sum())
        self.k = len(orbits)
        self.nlat = N_LATTICE[self.system]
        self.nfree = [o["N"].shape[1] for o in orbits]
        self.dim = self.nlat + sum(self.nfree)
        self.centring = int(sum(np.allclose(r, np.eye(3)) for r in self.R))


def random_spec(sg, rng, nprim_max=30, M_max=120, tries=200, kmax=6):
    R, T = group_ops(sg)
    centring = int(sum(np.allclose(r, np.eye(3)) for r in R))
    weights = np.array([0.10, 0.25, 0.25, 0.20, 0.12, 0.08])[:kmax]
    for _ in range(tries):
        k = int(rng.choice(np.arange(1, kmax + 1), p=weights / weights.sum()))
        orbits, M = [], 0
        for _ in range(k):
            x0, ops, N = random_orbit(R, T, rng)
            orbits.append({"x0": x0, "ops": ops, "N": N})
            M += len(ops)
        if M <= M_max and M / centring <= nprim_max and (M > 1 or k == 1):
            return Spec(sg, orbits)
    return None


def random_theta(spec, rng):
    th = list(rng.normal(0, 0.35, spec.nlat))
    for f in spec.nfree:
        th += list(rng.normal(0, 0.15, f))
    return np.array(th)


# ----------------------------------------------------------------------------------------------
# Laguerre cells
# ----------------------------------------------------------------------------------------------


def _facet_areas_loop(hi, hs_normals):
    """Area of every facet of a half-space intersection (reference implementation, one facet at a time)."""
    verts = hi.intersections
    K = len(hs_normals)
    area = np.zeros(K)
    members: dict[int, list[int]] = {}
    for vi, planes in enumerate(hi.dual_facets):      # ragged when a vertex has more than 3 planes
        for h in planes:
            members.setdefault(int(h), []).append(vi)
    for h, idx in members.items():
        if len(idx) < 3:
            continue
        idx = np.array(idx)
        pts = verts[idx]
        c = pts.mean(0)
        n = hs_normals[h]
        e1 = np.cross(n, [1.0, 0, 0])
        if np.linalg.norm(e1) < 1e-3:
            e1 = np.cross(n, [0, 1.0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        q = pts - c
        x, y = q @ e1, q @ e2
        o = np.argsort(np.arctan2(y, x))
        x, y = x[o], y[o]
        area[h] = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return area


def _facet_areas(hi, hs_normals):
    """Area of every facet of a half-space intersection, all facets at once (same result as the loop above).

    The corners of each facet are gathered in a padded array, ordered by angle about the facet centre in the
    plane of the facet, and the shoelace formula is applied row by row."""
    verts = hi.intersections
    K = len(hs_normals)
    df = hi.dual_facets                                # ragged when a vertex has more than 3 planes
    lens = np.fromiter((len(f) for f in df), dtype=np.int64, count=len(df))
    vi = np.repeat(np.arange(len(df)), lens)
    h = np.fromiter((int(x) for f in df for x in f), dtype=np.int64, count=int(lens.sum()))
    count = np.bincount(h, minlength=K)
    order = np.argsort(h, kind="stable")
    hs, vs = h[order], vi[order]
    pos = np.arange(len(hs)) - (np.cumsum(count) - count)[hs]
    width = int(count.max())
    P = np.zeros((K, width, 3))
    live = np.zeros((K, width), dtype=bool)
    P[hs, pos] = verts[vs]
    live[hs, pos] = True
    cnt = np.maximum(count, 1)
    c = P.sum(axis=1) / cnt[:, None]
    n = hs_normals
    nx_, ny_, nz_ = n[:, 0], n[:, 1], n[:, 2]
    small = np.hypot(ny_, nz_) < 1e-3                  # normal almost along x: use y as the helper axis
    e1 = np.empty_like(n)
    e1[:, 0] = np.where(small, -nz_, 0.0)
    e1[:, 1] = np.where(small, 0.0, nz_)
    e1[:, 2] = np.where(small, nx_, -ny_)
    e1 /= np.linalg.norm(e1, axis=1)[:, None]
    e2 = np.stack([ny_ * e1[:, 2] - nz_ * e1[:, 1], nz_ * e1[:, 0] - nx_ * e1[:, 2], nx_ * e1[:, 1] - ny_ * e1[:, 0]], axis=1)
    q = P - c[:, None, :]
    x = np.einsum("kwi,ki->kw", q, e1)
    y = np.einsum("kwi,ki->kw", q, e2)
    ang = np.where(live, np.arctan2(y, x), np.inf)
    o = np.argsort(ang, axis=1)
    rows = np.arange(K)[:, None]
    x, y, lv = x[rows, o], y[rows, o], live[rows, o]
    nxt = np.arange(width)[None, :] + 1
    nxt = np.where(nxt >= count[:, None], 0, nxt)
    xn, yn = x[rows, nxt], y[rows, nxt]
    cross = np.where(lv, x * yn - y * xn, 0.0).sum(axis=1)
    area = 0.5 * np.abs(cross)
    area[count < 3] = 0.0
    return area


def laguerre_cell(d, dist, dw):
    """Cell of the origin against neighbours at relative positions d (K,3) with weight excess dw (K,).

    Returns volume, surface, facet areas, plane distances, max vertex radius, or None if the origin is
    not inside its own cell.
    """
    b = dist ** 2 - dw
    if (b <= 1e-9).any():
        return None
    hs = np.hstack([2 * d, -b[:, None]])
    try:
        hi = HalfspaceIntersection(hs, np.zeros(3))
    except Exception:
        return None
    nrm = d / dist[:, None]
    area = _facet_areas(hi, nrm)
    h = b / (2 * dist)                                  # distance from the site to each plane
    V = float((area * h).sum() / 3)
    return {"V": V, "S": float(area.sum()), "area": area, "h": h,
            "rmax": float(np.linalg.norm(hi.intersections, axis=1).max())}


class Evaluator:
    """Equal-volume Laguerre cost of a Spec for given parameters theta."""

    def __init__(self, spec: Spec):
        self.spec = spec
        self.w = np.zeros(spec.k)
        self.fixed_box = None       # set to evaluate a given box (volume M) instead of a lattice family

    def positions(self, theta):
        sp = self.spec
        xs = []
        o = sp.nlat
        for orb, f in zip(sp.orbits, sp.nfree):
            u = theta[o:o + f]
            o += f
            x = orb["x0"] + orb["N"] @ u
            xs.append((np.einsum("nij,j->ni", sp.R[orb["ops"]], x) + sp.T[orb["ops"]]) % 1.0)
        return xs

    def neighbours(self, box, xs, K):
        sp = self.spec
        frac = np.vstack(xs)
        orb = np.concatenate([[i] * len(x) for i, x in enumerate(xs)])
        heights = abs(np.linalg.det(box)) / np.linalg.norm(np.cross(np.roll(box, -1, 0), np.roll(box, -2, 0)), axis=1)
        ell = (abs(np.linalg.det(box)) / sp.M) ** (1 / 3)
        m = np.clip(np.ceil(3.2 * ell / heights).astype(int), 1, 5)
        g = [np.arange(-mi, mi + 1) for mi in m]
        shifts = np.array(np.meshgrid(*g, indexing="ij")).reshape(3, -1).T
        cart = ((frac[None, :, :] + shifts[:, None, :]).reshape(-1, 3)) @ box
        orbs = np.tile(orb, len(shifts))
        reps = []
        start = 0
        for i, x in enumerate(xs):
            reps.append(x[0] @ box)
        out = []
        for i, p in enumerate(reps):
            dvec = cart - p
            dist = np.linalg.norm(dvec, axis=1)
            sel = np.argpartition(dist, min(K, len(dist) - 1))[:K + 1]
            sel = sel[dist[sel] > 1e-9][:K]
            out.append((dvec[sel], dist[sel], orbs[sel]))
        return out

    def cells(self, box, nb, W, K_extra=0):
        res = []
        for i, (d, dist, orb) in enumerate(nb):
            c = laguerre_cell(d, dist, W[orb] - W[i])
            if c is None:
                return None
            # completeness: no excluded neighbour can reach inside radius rmax
            if dist.max() < 2.0 * c["rmax"] + 2 * np.abs(W).max():
                c["incomplete"] = True
            res.append(c)
        return res

    def _solve_weights(self, box, nb, W0):
        """Damped Newton on the orbit weights; returns (W, cells, error, complete)."""
        sp = self.spec
        W = W0.copy()
        W -= W[0]
        cells = self.cells(box, nb, W)
        if cells is None:
            W = np.zeros(sp.k)
            cells = self.cells(box, nb, W)
            if cells is None:
                return None
        for it in range(30):
            F = np.array([c["V"] for c in cells]) - 1.0          # mean cell volume is 1
            err = np.abs(F).max()
            if sp.k == 1 or err < 1e-10:
                break
            J = np.zeros((sp.k, sp.k))
            for o, (c, (d, dist, orb)) in enumerate(zip(cells, nb)):
                g = c["area"] / (2 * dist)
                for r in range(sp.k):
                    if r == o:
                        J[o, o] = g[orb != o].sum()
                    else:
                        J[o, r] = -g[orb == r].sum()
            try:
                step = np.linalg.solve(J[1:, 1:], -F[1:])
            except np.linalg.LinAlgError:
                break
            t = 1.0
            for _ in range(10):
                Wn = W.copy()
                Wn[1:] += t * step
                cn = self.cells(box, nb, Wn)
                if cn is not None and not any(c.get("incomplete") for c in cn):
                    Fn = np.array([c["V"] for c in cn]) - 1.0
                    if np.abs(Fn).max() < err:
                        W, cells = Wn, cn
                        break
                t *= 0.5
            else:
                break
        err = float(np.abs(np.array([c["V"] for c in cells]) - 1.0).max())
        return W, cells, err, not any(c.get("incomplete") for c in cells)

    def cost(self, theta, detail=False):
        sp = self.spec
        fail = (np.inf, None) if detail else np.inf
        th_lat = theta[:sp.nlat]
        box = self.fixed_box if self.fixed_box is not None else build_box(sp.system, th_lat, float(sp.M))
        if box is None:
            return fail
        xs = self.positions(theta)
        for K in (90, 180, 360):
            nb = self.neighbours(box, xs, K)
            if min(n[1].min() for n in nb) < 0.25:
                return fail
            sol = self._solve_weights(box, nb, self.w)
            if sol is None:
                return fail
            W, cells, err, complete = sol
            if complete:
                break
        else:
            return fail
        self.w = W
        S = float(np.dot(sp.mult, [c["S"] for c in cells]) / sp.M)
        value = S + (1e3 * err if err > 1e-7 else 0.0)
        if not detail:
            return value
        faces = [int((c["area"] > 1e-7).sum()) for c in cells]
        return value, {"flat_cost": S, "volume_error": err, "faces": faces, "weights": W.tolist(),
                       "box": box.tolist(), "positions": [x.tolist() for x in xs]}


def optimise(spec: Spec, theta0, maxfev=700, prescreen=None, polish_above=None):
    """Nelder-Mead restarts. With ``prescreen`` = (maxfev, cost), a short first run that abandons
    structures still above the cost (they are not close to anything worth refining)."""
    ev = Evaluator(spec)
    f = lambda th: ev.cost(th)
    best_th, best = np.asarray(theta0, float), f(theta0)
    if not np.isfinite(best):
        return None
    if spec.dim == 0:
        return best_th, best, ev
    if prescreen is not None:
        r = minimize(f, best_th, method="Nelder-Mead",
                     options={"maxfev": prescreen[0], "xatol": 1e-5, "fatol": 1e-9, "adaptive": True})
        if r.fun < best:
            best_th, best = r.x, r.fun
        if best > prescreen[1]:
            return best_th, best, ev
    for restart in range(3):
        r = minimize(f, best_th, method="Nelder-Mead",
                     options={"maxfev": maxfev, "xatol": 1e-5, "fatol": 1e-9, "adaptive": True,
                              "initial_simplex": None})
        if r.fun < best - 1e-10:
            best_th, best = r.x, r.fun
        else:
            break
        if polish_above is not None and best > polish_above:
            break                                   # too far above anything of interest to polish
    return best_th, best, ev



# ----------------------------------------------------------------------------------------------
# stage 2: curved relaxation of a screened structure
# ----------------------------------------------------------------------------------------------

RAW2 = RESULTS_DIR / "raw" / "exp053r"


def primitive_reduce(box, frac, weights, centring):
    """Reduce a conventional cell with centring translations to a primitive cell."""
    ts = [np.asarray(t) % 1.0 for t in centring]
    if len(ts) <= 1:
        return np.asarray(box), np.asarray(frac) % 1.0, np.asarray(weights)
    cand = [t + np.array(n) for t in ts for n in itertools.product((-1, 0, 1), repeat=3)]
    cand = np.array([c for c in cand if np.linalg.norm(c) > 1e-9])
    norms = np.linalg.norm(cand @ box, axis=1)
    cand = cand[np.argsort(norms)[:50]]
    best = None
    for i, j, k in itertools.combinations(range(len(cand)), 3):
        B = cand[[i, j, k]]
        if abs(abs(np.linalg.det(B)) - 1.0 / len(ts)) < 1e-6:
            score = np.linalg.norm(B @ box, axis=1).max()
            if best is None or score < best[0]:
                best = (score, B)
    B = best[1]
    fp = (np.asarray(frac) @ np.linalg.inv(B)) % 1.0
    keep = []
    for i in range(len(fp)):
        if all(np.abs(_wrap_diff(fp[i] - fp[j])).max() > 1e-5 for j in keep):
            keep.append(i)
    return B @ box, fp[keep], np.asarray(weights)[keep]


def reduce_basis(box):
    """The rows of ``box`` replaced by shorter vectors of the same lattice, until no row can be shortened
    by adding multiples (-2 to 2) of the other two (a Minkowski-style reduction that keeps the order and
    the orientation of the rows).  Returns ``box`` itself if it was already reduced."""
    b = np.array(box, float)
    changed = False
    for _ in range(200):
        better = False
        for j in range(3):
            o = [i for i in range(3) if i != j]
            best, found = b[j].copy(), False
            for c0, c1 in itertools.product((-2, -1, 0, 1, 2), repeat=2):
                if c0 == 0 and c1 == 0:
                    continue
                cand = b[j] + c0 * b[o[0]] + c1 * b[o[1]]
                if cand @ cand < best @ best - 1e-9:
                    best, found = cand, True
            if found:
                b[j] = best
                better = changed = True
        if not better:
            break
    return b if changed else box


def structure_foam(rec, noise=0.0, seed=0):
    """The primitive-cell power-diagram foam of a screened record (unit mean cell volume). With ``noise`` the
    sites are shaken by that fraction of the cell size, which splits degenerate vertices (more than four cells).

    The periodic diagram looks at the images within ``reach`` lattice steps of the cell only.  One step is
    enough for compact cells in a reduced basis; a needle-like or skewed lattice (monoclinic and triclinic
    groups with an axis ratio of 10:1 or angles of 30 degrees) needs two or three, and with too few the
    diagram lacks faces (vertices of two or three cells) and a relaxation gives costs below the sphere's.
    The reach is therefore raised until the foam of the record, sites shaken by 1e-4 so that no vertex is
    degenerate, has only vertices of four cells and a flat cost equal to the cost the record was screened with
    to 1e-3; if it never does, this raises.  (The cost alone is not enough: the missing faces of a thin lattice
    can be so small that the flat cost is right to 1e-5 while the diagram still has vertices of two or three
    cells, and a relaxation of that mesh gives costs below the sphere's; Result 111.)"""
    from experiments.exp042_kelvin_problem import periodic_voronoi, flat_cost
    R, T = group_ops(rec["sg"], rec.get("hall"))
    centring = [T[i] for i in range(len(R)) if np.allclose(R[i], np.eye(3))]
    box = np.array(rec["box"])
    xs = [np.array(x) for x in rec["positions"]]
    orb = np.concatenate([[i] * len(x) for i, x in enumerate(xs)])
    box_p, fp, w = primitive_reduce(box, np.vstack(xs), np.array(rec["weights"])[orb], centring)
    scale = (abs(np.linalg.det(box_p)) / len(fp)) ** (-1 / 3)   # unit mean cell volume
    box_p = box_p * scale
    pts = (fp @ box_p)
    reduced = reduce_basis(box_p)
    if reduced is not box_p:
        box_p = reduced
        pts = ((pts @ np.linalg.inv(box_p)) % 1.0) @ box_p
    ww = w * scale ** 2
    target = rec.get("cost")
    got, valences = None, None
    for reach in (1, 2, 3):
        probe = pts + 1e-4 * np.random.default_rng(12345).standard_normal(pts.shape)
        got, measures = flat_cost(periodic_voronoi(probe, box_p, weights=ww, reach=reach))
        got, valences = float(got), sorted(int(k) for k in measures["vertex_cells"])
        if valences != [4] or (target is not None and not abs(got - target) < 1e-3):
            continue
        shaken = pts + noise * np.random.default_rng(seed).standard_normal(pts.shape) if noise > 0 else pts
        return periodic_voronoi(shaken, box_p, weights=ww, reach=reach)
    raise ValueError(f"the foam rebuilt from the record has flat cost {got:.5f}, not {target}, and vertices of "
                     f"{valences} cells, with images up to three lattice steps away")


def _relax_levels(foam, levels):
    from experiments.exp042_kelvin_problem import relax, triangulate
    rel = []
    for lv in levels:
        mesh = triangulate(foam, lv)
        res = relax(mesh, free_box=True)
        mean_v = abs(np.linalg.det(res["box"])) / mesh["cells"]
        rel.append({"level": lv, "cost": float(2 * res["area"] / mesh["cells"] / mean_v ** (2 / 3)),
                    "volume_error": float(res["volume_error"])})
    c = [o["cost"] for o in rel]
    return rel, float((4 * c[-1] - c[-2]) / 3 if len(c) > 1 else c[-1])


def refine(rec, levels=(1, 2), shake=2e-3, shakes=4):
    """Relax a screened structure with curved faces and the lattice free; Richardson-extrapolate.
    A foam with vertices of more than four cells is degenerate (the relaxation cannot start there): it is
    shaken ``shakes`` times and the lowest result is kept, the others are listed under "variants".
    A structure whose sites are exactly cospherical makes the power diagram itself singular; it is treated
    the same way (until Result 111 it was recorded as a failure of the relaxer).  A shake that cannot be built
    or relaxed is skipped; the record is an error only if none can."""
    from experiments.exp042_kelvin_problem import flat_cost
    try:
        foam = structure_foam(rec)
        flat, measures = flat_cost(foam)
        vc = {str(k): v for k, v in measures["vertex_cells"].items()}
        cells = len(foam["points"])
    except np.linalg.LinAlgError:
        foam, flat, vc, cells = None, float("nan"), {"singular": 1}, int(round(rec["nprim"]))
    out = {"sg": rec["sg"], "seed": rec["seed"], "screen_cost": rec["cost"], "cells": cells,
           "flat_cost_check": float(flat), "vertex_cells": vc, "relaxed": []}
    if foam is not None and set(vc) <= {"4"}:
        out["relaxed"], out["extrapolated"] = _relax_levels(foam, levels)
        return out
    out["variants"], errors = [], []
    for sd in range(shakes):
        try:
            fo = structure_foam(rec, noise=shake, seed=sd)
            vv = {str(k): v for k, v in flat_cost(fo)[1]["vertex_cells"].items()}
            if set(vv) != {"4"}:                     # a shaken foam is generic: any other vertex lacks images
                raise ValueError(f"vertices of {sorted(vv)} cells (images missing)")
            rel, ext = _relax_levels(fo, levels)
        except Exception as e:                       # singular diagram or relaxation of this shake
            errors.append(f"shake {sd}: {e!r}")
            continue
        out["variants"].append({"seed": sd, "vertex_cells": vv, "extrapolated": ext, "relaxed": rel})
    if not out["variants"]:
        raise RuntimeError("no shake could be relaxed: " + "; ".join(errors))
    if errors:
        out["shake_errors"] = errors
    best = min(out["variants"], key=lambda v: v["extrapolated"])
    out["relaxed"], out["extrapolated"] = best["relaxed"], best["extrapolated"]
    return out


def refine_job(rec):
    RAW2.mkdir(parents=True, exist_ok=True)
    f = RAW2 / f"sg{rec['sg']:03d}_{'c' if rec.get('census') else 's'}{rec['seed']}.json"
    if f.exists():
        old = json.loads(f.read_text())
        # the name holds the group and the seed only, and census passes with other tags reuse the seeds
        # (the index of the orbit combination): a stored result is used only if it was made for a
        # structure with this screen cost; otherwise it is kept under another name
        if "screen_cost" in old and abs(old["screen_cost"] - rec["cost"]) < 1e-9:
            return old
        f.rename(f.with_name(f"{f.stem}_screen{old.get('screen_cost', 0.0):.5f}.json"))
    t0 = time.time()
    try:
        out = refine(rec)
    except Exception as e:
        out = {"sg": rec["sg"], "seed": rec["seed"], "screen_cost": rec["cost"], "error": repr(e)}
    out["seconds"] = round(time.time() - t0, 1)
    f.write_text(json.dumps(out))
    return out


def distinct(records, tol=2e-5):
    """One record per structure: same screen cost to tol and same face counts / multiplicities."""
    seen, out = set(), []
    for r in sorted(records, key=lambda r: r["cost"]):
        key = (round(r["cost"] / tol), tuple(sorted(r["faces"])), round(r["nprim"]))
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def load_trials(directory=None):
    rs = []
    for f in sorted((directory or RAW).glob("sg*.json")):
        r = json.loads(f.read_text())
        if "cost" in r and "volume_error" in r and np.isfinite(r["cost"]):
            if directory is not None and Path(directory) != RAW:       # census caches (first pass and replicates)
                r["census"], r["hall"] = True, HALL_PYXTAL[r["sg"]]
            rs.append(r)
    return rs


def baseline(names=None):
    """Equal-volume Laguerre cost of the Frank-Kasper structures of Result 101 (every cell its own orbit)."""
    from experiments.exp043_kelvin_search import build, point_set
    out = {}
    for name in names or ["A15", "sigma", "Z", "mu", "P", "delta", "C14", "C15", "C36", "chi", "bcc"]:
        box, pts = point_set("bcc") if name == "bcc" else build(name)
        n = len(pts)
        scale = (n / abs(np.linalg.det(box))) ** (1 / 3)   # unit volume per cell (a no-op for build())
        box, pts = np.asarray(box, float) * scale, np.asarray(pts, float) * scale
        frac = pts @ np.linalg.inv(box)
        orbits = [{"x0": f % 1.0, "ops": np.array([0]), "N": np.eye(3)} for f in frac]
        sp = Spec(1, orbits)
        ev = Evaluator(sp)
        ev.fixed_box = box
        value, det = ev.cost(np.zeros(sp.dim), detail=True)
        faces = {}
        for f in det["faces"] if det else []:
            faces[str(f)] = faces.get(str(f), 0) + 1
        out[name] = {"cells": n, "flat_cost": value, "volume_error": det["volume_error"] if det else None, "faces": faces}
    return out


KNOWN = {   # face-count histograms per cell (fractions) of the structures of Result 101, and Kelvin
    "Kelvin (bcc)": {14: 1.0},
    "A15 (Weaire-Phelan)": {12: 2 / 8, 14: 6 / 8},
    "sigma": {12: 10 / 30, 14: 16 / 30, 15: 4 / 30},
    "Z": {12: 3 / 7, 14: 2 / 7, 15: 2 / 7},
    "mu": {12: 7 / 13, 14: 2 / 13, 15: 2 / 13, 16: 2 / 13},
    "P or delta": {12: 24 / 56, 14: 20 / 56, 15: 8 / 56, 16: 4 / 56},
    "Laves C14/C15/C36": {12: 2 / 3, 16: 1 / 3},
    "chi": {12: 12 / 29, 14: 12 / 29, 16: 5 / 29},
}


def histogram(rec):
    """Normalised faces-per-cell histogram of a trial record (every cell of an orbit has the same count)."""
    h: dict[int, float] = {}
    for m, f in zip(rec["mult"], rec["faces"]):
        h[f] = h.get(f, 0.0) + m / rec["M"]
    return h


KNOWN_FLAT = {   # equal-volume Laguerre cost of the structures this search reaches with at most three orbits
    "Kelvin (bcc)": 5.3147397, "A15 (Weaire-Phelan)": 5.2969504, "Z": 5.3122930, "Laves C14/C15/C36": 5.3279039,
}


def match_known(rec, tol=1e-6, cost_tol=3e-4):
    """Name of the known structure with the same face histogram (and, where its census cost is known, the same
    cost to ``cost_tol``: other structures with an equal histogram are different)."""
    h = histogram(rec)
    for name, ref in KNOWN.items():
        if set(h) == set(ref) and all(abs(h[k] - ref[k]) < tol for k in ref):
            if name in KNOWN_FLAT and abs(rec["cost"] - KNOWN_FLAT[name]) > cost_tol:
                continue
            return name
    return None


def report(trials, top=25):
    """Summary of a sweep: coverage, rediscovery of the known structures, the best distinct structures."""
    rs = [r for r in trials if r["volume_error"] < 1e-7]
    out = {"trials": len(trials), "valid": len(rs), "groups": len({r["sg"] for r in trials}),
           "by_system": {}, "known": {}, "best": []}
    for r in trials:
        out["by_system"][r["system"]] = out["by_system"].get(r["system"], 0) + 1
    for name in KNOWN:
        hits = [r for r in rs if match_known(r) == name]
        if hits:
            c = sorted(r["cost"] for r in hits)
            out["known"][name] = {"trials": len(hits), "groups": len({r["sg"] for r in hits}),
                                  "lowest_flat_cost": c[0], "median_flat_cost": c[len(c) // 2]}
    seen = set()
    for r in sorted(rs, key=lambda r: r["cost"]):
        key = (round(r["cost"] / 2e-5), tuple(sorted(histogram(r).items())))
        if key in seen:
            continue
        seen.add(key)
        out["best"].append({"sg": r["sg"], "seed": r["seed"], "cost": r["cost"], "nprim": r["nprim"], "mult": r["mult"],
                            "faces": r["faces"], "known": match_known(r)})
        if len(out["best"]) >= top:
            break
    return out


# ----------------------------------------------------------------------------------------------
# census: every combination of Wyckoff orbits (exact tables from pyxtal)
# ----------------------------------------------------------------------------------------------

RAWE = RESULTS_DIR / "raw" / "exp053e"
_LETTERS: dict[int, list] = {}


def wyckoff_letters(sg: int):
    """Wyckoff positions of a space group: letter, multiplicity (conventional cell), free dimension,
    and the affine subspace tau + span(N) of the position."""
    if sg not in _LETTERS:
        from pyxtal.symmetry import Group
        out = []
        for w in Group(sg).Wyckoff_positions:
            op = w.ops[0]
            rot = np.array(op.rotation_matrix, float)
            tau = np.array(op.translation_vector, float)
            u, sv, _ = np.linalg.svd(rot)
            f = int((sv > 1e-8).sum())
            out.append({"letter": w.letter, "mult": int(w.multiplicity), "f": f, "tau": tau, "N": u[:, :f]})
        _LETTERS[sg] = out
    return _LETTERS[sg]


def orbit_combos(sg: int, kmax: int, nprim_max: int):
    """All multisets of at most kmax Wyckoff positions with at most nprim_max cells per primitive cell.
    A position with no free parameter can be used once (a second copy would coincide with the first)."""
    from collections import Counter
    L = wyckoff_letters(sg)
    R, T = group_ops(sg, HALL_PYXTAL[sg])
    centring = int(sum(np.allclose(r, np.eye(3)) for r in R))
    out = []
    for k in range(1, kmax + 1):
        for combo in itertools.combinations_with_replacement(range(len(L)), k):
            cnt = Counter(combo)
            if any(L[i]["f"] == 0 and n > 1 for i, n in cnt.items()):
                continue
            if sum(L[i]["mult"] * n for i, n in cnt.items()) / centring > nprim_max:
                continue
            out.append(combo)
    return out


def spec_from_letters(sg, combo, rng):
    hall = HALL_PYXTAL[sg]
    R, T = group_ops(sg, hall)
    L = wyckoff_letters(sg)
    orbits = []
    for i in combo:
        l = L[i]
        x0 = ((l["tau"] + l["N"] @ rng.random(l["f"])) if l["f"] else l["tau"]) % 1.0
        ops, N = orbit_data(x0, R, T)
        if len(ops) != l["mult"] or N.shape[1] != l["f"]:
            return None
        orbits.append({"x0": x0, "ops": ops, "N": N})
    return Spec(sg, orbits, hall)


def census_job(job):
    sg, ci, combo, restarts, prescreen, maxfev = job[:6]
    adaptive = job[6] if len(job) > 6 else True
    rep = job[7] if len(job) > 7 else None        # replication: {"tag": "e2", "seed": 1, "tries": 200}
    directory = RAWE if rep is None else RESULTS_DIR / "raw" / f"exp053{rep['tag']}"
    tries = 40 if rep is None else rep.get("tries", 40)
    directory.mkdir(parents=True, exist_ok=True)
    f = directory / f"sg{sg:03d}_c{ci}.json"
    if f.exists():
        return json.loads(f.read_text())
    t0 = time.time()
    clip = rep.get("clip", 1.1) if rep else 1.1
    angle = rep.get("angle", 35.0) if rep else 35.0
    use_clip(clip, angle)
    prescreen_evals = rep.get("prescreen_evals", 250) if rep else 250
    polish_above = rep.get("polish_above", 5.45) if rep else 5.45
    redraw = bool(rep.get("redraw", False)) if rep else False     # draw the orbit positions anew at every start attempt
    best_of = int(rep.get("best_of", 1)) if rep else 1            # start from the cheapest of this many random starts
    L = wyckoff_letters(sg)
    rng = np.random.default_rng(1_000_000 * sg + ci if rep is None else [rep["seed"], sg, ci])
    out = {"sg": sg, "seed": ci, "letters": [f"{L[i]['mult']}{L[i]['letter']}" for i in combo],
           "restart_costs": [], "clip": clip,
           "settings": {"clip": clip, "angle": angle, "prescreen_evals": prescreen_evals, "prescreen": prescreen, "polish_above": polish_above,
                        "redraw": redraw, "best_of": best_of, "tries": tries, "maxfev": maxfev, "restarts": restarts}}
    best = None
    try:
        for r in range(restarts):
            if best_of > 1:
                cands = []
                for attempt in range(max(tries, 3 * best_of)):
                    sp = spec_from_letters(sg, combo, rng)
                    if sp is None:
                        continue
                    th = random_theta(sp, rng)
                    c0 = Evaluator(sp).cost(th)
                    if c0 < 20:
                        cands.append((c0, attempt, sp, th))
                        if len(cands) >= best_of:
                            break
                if not cands:
                    out["restart_costs"].append(None)
                    continue
                _, _, spec, theta = min(cands, key=lambda t: t[:2])
            else:
                spec = spec_from_letters(sg, combo, rng)
                if spec is None:
                    continue
                theta = None
                for attempt in range(tries):
                    if redraw and attempt:
                        spec = spec_from_letters(sg, combo, rng) or spec
                    th = random_theta(spec, rng)
                    if Evaluator(spec).cost(th) < 20:
                        theta = th
                        break
                if theta is None:
                    out["restart_costs"].append(None)
                    continue
            res = optimise(spec, theta, maxfev, prescreen=(prescreen_evals, prescreen) if prescreen_evals else None,
                           polish_above=polish_above)
            if res is None:
                continue
            th, val, ev = res
            val, det = ev.cost(th, detail=True)
            out["restart_costs"].append(float(val))
            if det and (best is None or val < best["cost"]):
                best = dict(det, cost=float(val), M=spec.M, k=spec.k, mult=spec.mult.tolist(),
                            centring=spec.centring, nprim=spec.M / spec.centring, theta=th.tolist(),
                            system=spec.system)
            got = sorted(c for c in out["restart_costs"] if c is not None)
            if adaptive and len(got) >= 2 and got[1] - got[0] < 1e-3:
                break                                # the best minimum was found twice
            if adaptive and len(got) >= 3 and got[0] > prescreen:
                break                                # three starts all abandoned above the prescreen cost
        if best is not None:
            out.update(best)
    except Exception as e:
        out["error"] = repr(e)
    out["seconds"] = round(time.time() - t0, 1)
    f.write_text(json.dumps(out))
    return out



def at_old_clip(rec, limit=1.1):
    """True if a record's best lattice has an axis ratio at the edge of the range census v1 allowed (ratio 3 : 1 at
    ``limit`` = 1.1): the structure may continue to improve beyond it."""
    if rec is None or "theta" not in rec or "system" not in rec:
        return False
    nl = N_LATTICE[rec["system"]]
    if nl == 0:
        return False
    th = np.asarray(rec["theta"][:nl], float)
    ratios = th[:2] if rec["system"] in ("monoclinic", "triclinic") else th
    return bool((np.abs(limit * np.tanh(ratios / limit)) > 0.9 * limit).any())


def census_summary(kmax=3, nprim_max=16, tag=None, groups=None, beyond=None):
    """Coverage of a cached census (the first pass, or raw/exp053<tag>): combinations expected, done,
    infeasible; cost bands; hit rates of the known structures in their home groups.  ``groups`` and
    ``beyond`` = (K, NPRIM) restrict the expectation to the region the pass was asked to cover."""
    import collections
    groups = list(groups) if groups else list(range(1, 231))
    directory = RAWE if tag is None else RESULTS_DIR / "raw" / f"exp053{tag}"
    expected = {}
    for sg in groups:
        skip = set(orbit_combos(sg, *beyond)) if beyond else set()
        expected[sg] = sum(1 for c in orbit_combos(sg, kmax, nprim_max) if c not in skip)
    recs = [json.loads(f.read_text()) for f in sorted(directory.glob("sg*.json"))]
    out = {"combinations_expected": sum(expected.values()), "combinations_done": len(recs),
           "groups_expected": len(groups), "groups_with_results": len({r["sg"] for r in recs})}
    ok = [r for r in recs if "cost" in r and r.get("volume_error", 1) < 1e-7]
    out["with_a_valid_structure"] = len(ok)
    out["no_valid_start_or_solution"] = sum(1 for r in recs if "cost" not in r and "error" not in r)
    out["errors"] = sum(1 for r in recs if "error" in r)
    out["by_orbits"] = {}
    for k in range(1, kmax + 1):
        rk = [r for r in recs if len(r["letters"]) == k]
        if not rk:
            continue
        ck = np.array([r["cost"] for r in rk if "cost" in r])
        out["by_orbits"][str(k)] = {"combinations": len(rk), "valid": len(ck), "below_5.32": int((ck < 5.32).sum()),
                                    "below_5.40": int((ck < 5.40).sum()), "below_5.60": int((ck < 5.60).sum())}
    out["restarts_used"] = dict(sorted(collections.Counter(len(r["restart_costs"]) for r in recs).items()))
    out["cpu_hours"] = round(sum(r.get("seconds", 0.0) for r in recs) / 3600, 1)
    # hit rates of the known structures (share of restarts reaching the best cost of the combination)
    hits = []
    for r in ok:
        name = match_known({**r, "faces": r["faces"], "mult": r["mult"], "M": r["M"]})
        if name:
            rc = [c for c in r["restart_costs"] if c is not None]
            hits.append((name, r["sg"], r["letters"], sum(1 for c in rc if c < r["cost"] + 1e-3), len(rc)))
    out["known_structure_combinations"] = collections.Counter(h[0] for h in hits)
    out["known_structure_restart_hit_rate"] = {
        name: round(sum(h[3] for h in hits if h[0] == name) / max(1, sum(h[4] for h in hits if h[0] == name)), 3)
        for name in {h[0] for h in hits}}
    return out

def replicate_report(tag, tol=1e-3, first_tag=None):
    """Compare a replicated census (other random seed, more start attempts) with the first pass (or with the
    pass raw/exp053<first_tag>), combination by combination: where the two agree, where one found a lower
    minimum, where only one found a structure."""
    import collections
    first_dir = RAWE if first_tag is None else RESULTS_DIR / "raw" / f"exp053{first_tag}"
    second = {}
    for p in (RESULTS_DIR / "raw" / f"exp053{tag}").glob("sg*.json"):
        r = json.loads(p.read_text())
        second[(r["sg"], r["seed"])] = r

    def cost_of(r):
        return r["cost"] if "cost" in r and r.get("volume_error", 1) < 1e-7 else None
    counts = collections.Counter()
    rows = []
    pairs = []
    for (sg, ci), r2 in sorted(second.items()):
        f1 = first_dir / f"sg{sg:03d}_c{ci}.json"
        if not f1.exists():
            continue                                  # the other pass has not reached this combination
        r1 = json.loads(f1.read_text())
        c1, c2 = cost_of(r1), cost_of(r2)
        pairs.append((c1, c2))
        if c1 is None and c2 is None:
            kind = "neither pass found a structure"
        elif c1 is None:
            kind = "only the replicate found a structure"
        elif c2 is None:
            kind = "only the first pass found a structure"
        elif c2 < c1 - tol:
            kind = "replicate lower"
        elif c1 < c2 - tol:
            kind = "first pass lower"
        else:
            kind = "agree"
        counts[kind] += 1
        if kind in ("replicate lower", "only the replicate found a structure"):
            rows.append({"sg": sg, "ci": ci, "letters": r2["letters"], "first": c1, "replicate": c2,
                         "restarts_first": len(r1["restart_costs"]), "restarts_replicate": len(r2["restart_costs"])})
    rows.sort(key=lambda r: r["replicate"])
    # capture-recapture: of the combinations whose minimum lies below a threshold, how many did each pass find?
    # Lincoln-Petersen N = n1 n2 / m estimates the number of such combinations, assuming the passes are independent.
    bands = {}
    for thr in (5.30, 5.32, 5.35, 5.40, 5.50, 5.60):
        n1 = sum(c1 is not None and c1 < thr for c1, _ in pairs)
        n2 = sum(c2 is not None and c2 < thr for _, c2 in pairs)
        m = sum(c1 is not None and c2 is not None and c1 < thr and c2 < thr for c1, c2 in pairs)
        if m:
            est = n1 * n2 / m
            bands[f"below {thr}"] = {"first_pass": n1, "replicate": n2, "both": m, "union": n1 + n2 - m,
                                     "hit_rate_first": round(m / n2, 3), "hit_rate_replicate": round(m / n1, 3),
                                     "lincoln_petersen": round(est, 1), "undiscovered": round(est - (n1 + n2 - m), 1)}
    # distinct costs below 5.32 reached by the replicate (rounded to 1e-4) and how often the first pass missed them
    low = collections.Counter(round(c2, 4) for _, c2 in pairs if c2 is not None and c2 < 5.32)
    newly = collections.Counter(round(c2, 4) for c1, c2 in pairs
                                if c2 is not None and c2 < 5.32 and (c1 is None or c1 >= 5.32))
    return {"tag": tag, "compared_with": first_tag or "first pass", "combinations": len(pairs), "tolerance": tol,
            "outcomes": dict(counts),
            "capture_recapture": bands, "replicate_costs_below_5.32": dict(sorted(low.items())),
            "reached_below_5.32_only_by_replicate": dict(sorted(newly.items())),
            "replicate_better": rows[:60]}


def union_report(tags, bands=(5.30, 5.32, 5.35, 5.40, 5.60)):
    """Best cost of every combination over several passes ("first" is the first census pass, other names
    are raw/exp053<tag>), and how often each pass alone reached the union's cost band.  Combinations are keyed by
    space group and letters, so passes with different enumerations (the extension tiers) mix correctly."""
    import collections
    dirs = {t: (RAWE if t == "first" else RESULTS_DIR / "raw" / f"exp053{t}") for t in tags}
    best: dict = {}
    per_pass: dict = {t: {} for t in tags}
    for t, d in dirs.items():
        for pth in d.glob("sg*.json"):
            r = json.loads(pth.read_text())
            key = (r["sg"], tuple(sorted(r["letters"])))
            c = r["cost"] if "cost" in r and r.get("volume_error", 1) < 1e-7 else None
            if c is not None and (key not in per_pass[t] or per_pass[t][key] is None or c < per_pass[t][key]):
                per_pass[t][key] = c
            else:
                per_pass[t].setdefault(key, c)
            if c is not None and (key not in best or c < best[key][0] - 1e-9):
                best[key] = (c, t)
    keys = set(best) | {k for t in tags for k in per_pass[t]}
    out = {"passes": {t: {"combinations": len(per_pass[t]), "with_structure": sum(c is not None for c in per_pass[t].values())}
                      for t in tags},
           "combinations": len(keys), "with_structure": len(best),
           "best_found_by": dict(collections.Counter(v[1] for v in best.values())), "bands": {}}
    for thr in bands:
        union = [k for k, v in best.items() if v[0] < thr]
        row = {"union": len(union)}
        for t in tags:
            covered = [k for k in union if k in per_pass[t]]
            hit = sum(1 for k in covered if per_pass[t][k] is not None and per_pass[t][k] < thr)
            row[t] = {"combinations_run": len(covered), "reached_band": hit,
                      "share": round(hit / max(len(covered), 1), 3)}
        out["bands"][f"below {thr}"] = row
    return out


# ----------------------------------------------------------------------------------------------
# driver
# ----------------------------------------------------------------------------------------------


def make_figure(refined="exp053_census_refined.json"):
    """Flat (Laguerre) cost against the curved cost after relaxation, for every relaxed census structure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = json.loads((RESULTS_DIR / refined).read_text())["relaxed"]
    ok = [r for r in data if r["extrapolated"] > 5.0]            # three invalid meshes (cost 0.85 to 4.4) are left out
    def family(r):
        c, x = r["screen_cost"], r["extrapolated"]
        if c < 5.2975: return "Weaire-Phelan (A15)"
        if abs(c - 5.31505) < 1e-4 and x < 5.3055: return "14-cell family of space group 159"
        if abs(c - 5.31229) < 1e-4: return "Z"
        if abs(c - 5.3279) < 1e-3 and x > 5.32: return "Laves C14/C15"
        if x < 5.30635: return "relaxes to Kelvin"
        return "other"
    style = {"Weaire-Phelan (A15)": ("tab:green", "o"), "14-cell family of space group 159": ("tab:red", "D"),
             "Z": ("tab:purple", "s"), "Laves C14/C15": ("tab:gray", "^"), "relaxes to Kelvin": ("tab:blue", "o"),
             "other": ("tab:orange", "v")}
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    for name, (col, mk) in style.items():
        pts = [(r["screen_cost"], r["extrapolated"]) for r in ok if family(r) == name]
        if pts:
            ax.scatter(*zip(*pts), c=col, marker=mk, s=34, alpha=.8, label=f"{name} ({len(pts)})", edgecolor="k", linewidth=.3)
    for y, lab in ((5.28834, "Weaire-Phelan 5.28834"), (5.29420, "sigma 5.29420"), (5.30626, "Kelvin 5.30626")):
        ax.axhline(y, color="k", lw=.6, ls=":")
        ax.text(5.2685, y + .0004, lab, fontsize=7, va="bottom")
    ax.set_xlabel("flat cost (equal-volume Laguerre cells)")
    ax.set_ylabel("curved cost after relaxation (extrapolated)")
    ax.set_xlim(5.267, 5.331)
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("Result 105: 60 distinct census structures below flat 5.33, relaxed with curved faces", fontsize=9)
    fig.tight_layout()
    out = RESULTS_DIR / "figures" / "exp053_census_flat_vs_curved.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=160)
    print("wrote", out)


def trial(job):
    sg, seed, maxfev, kmax, nprim_max, prescreen = job
    RAW.mkdir(parents=True, exist_ok=True)
    tag = "" if kmax == 6 and nprim_max == 30 else f"_k{kmax}n{nprim_max}"
    f = RAW / f"sg{sg:03d}{tag}_s{seed}.json"
    if f.exists():
        return json.loads(f.read_text())
    t0 = time.time()
    rng = np.random.default_rng(10_000 * sg + seed)
    out = {"sg": sg, "seed": seed, "kmax": kmax, "nprim_max": nprim_max}
    try:
        spec = random_spec(sg, rng, nprim_max=nprim_max, M_max=4 * nprim_max, kmax=kmax)
        if spec is None:
            out["error"] = "no spec"
        else:
            theta = None
            for _ in range(60):
                th = random_theta(spec, rng)
                if Evaluator(spec).cost(th) < 20:        # finite and the equal-volume weights converged
                    theta = th
                    break
            if theta is None:
                out["error"] = "no valid start"
            else:
                res = optimise(spec, theta, maxfev, prescreen=(250, prescreen) if prescreen else None)
                if res is None:
                    out["error"] = "optimise failed"
                else:
                    th, val, ev = res
                    val, det = ev.cost(th, detail=True)
                    out.update(det or {})
                    out.update(cost=val, M=spec.M, k=spec.k, mult=spec.mult.tolist(), centring=spec.centring,
                               nprim=spec.M / spec.centring, theta=th.tolist(), system=spec.system)
    except Exception as e:  # keep the sweep going
        out["error"] = repr(e)
    out["seconds"] = round(time.time() - t0, 1)
    f.write_text(json.dumps(out))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", type=int, nargs="*", default=list(range(1, 231)))
    ap.add_argument("--trials", type=int, default=4)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--maxfev", type=int, default=700)
    ap.add_argument("--kmax", type=int, default=6, help="largest number of Wyckoff orbits")
    ap.add_argument("--nprim-max", type=int, default=30, help="largest number of cells per primitive cell")
    ap.add_argument("--prescreen", type=float, default=0.0, help="abandon a structure above this cost after a short run")
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--out", default="exp053_symmetric_foam_search.json")
    ap.add_argument("--report", action="store_true", help="summarise the cached sweep")
    ap.add_argument("--census", action="store_true", help="enumerate every Wyckoff-orbit combination (kmax, nprim-max)")
    ap.add_argument("--census-report", action="store_true", help="summarise the cached census")
    ap.add_argument("--restarts", type=int, default=2, help="random restarts per combination (census)")
    ap.add_argument("--no-adaptive", action="store_true", help="always run all restarts (census)")
    ap.add_argument("--replicate", default=None, help="census again into raw/exp053<TAG> with another seed (see --only)")
    ap.add_argument("--rep-seed", type=int, default=1)
    ap.add_argument("--clip", type=float, default=1.1,
                    help="log of the largest axis ratio of the lattice (replicate): 1.1 = ratio 3, as in Result 105; 3.0 = census v2")
    ap.add_argument("--angle", type=float, default=35.0,
                    help="monoclinic and triclinic angles lie in 90 +- ANGLE degrees (replicate; v1 35, census v2c 60)")
    ap.add_argument("--prescreen-evals", type=int, default=250,
                    help="evaluations of the short first run that abandons a start above --prescreen (0: none) (replicate)")
    ap.add_argument("--best-of", type=int, default=1,
                    help="each restart starts from the cheapest of this many random starts (replicate; census v2 uses 40)")
    ap.add_argument("--redraw", action="store_true",
                    help="draw the orbit positions anew at every start attempt, not once per restart (replicate; census v2)")
    ap.add_argument("--polish-above", type=float, default=5.45,
                    help="a start still above this cost after its first full run is not polished further (replicate)")
    ap.add_argument("--tries", type=int, default=40, help="start attempts per restart (replicate)")
    ap.add_argument("--only", choices=["all", "infeasible", "k2", "k3sample", "trapped"], default="all",
                    help="which combinations a replicate covers (trapped: the best lattice of the first pass or of a --compare-with pass "
                         "had an axis ratio at the edge of the v1 range)")
    ap.add_argument("--sample", type=int, default=3000, help="size of the random sample of combinations (--only k3sample, --only infeasible)")
    ap.add_argument("--census-compare", default=None, help="compare the replicate TAG with the first census pass")
    ap.add_argument("--union", default=None, metavar="TAGS",
                    help="best cost per combination over these passes (comma separated; first = the first census pass)")
    ap.add_argument("--compare-with", default=None,
                    help="the pass raw/exp053<TAG> instead of the first pass: for --census-compare, and for --replicate --only infeasible")
    ap.add_argument("--beyond", type=int, nargs=2, default=None, metavar=("K", "NPRIM"),
                    help="census only the combinations outside the finished region (at most K orbits, at most NPRIM cells)")
    ap.add_argument("--source-tag", default=None, help="--refine reads the census cache raw/exp053<TAG> as well")
    ap.add_argument("--figure", default=None, metavar="REFINED_JSON",
                    help="plot flat against curved cost of the relaxed structures in results/<REFINED_JSON>")
    ap.add_argument("--baseline", action="store_true", help="flat costs of the Frank-Kasper structures of Result 101")
    ap.add_argument("--refine", action="store_true", help="stage 2: curved relaxation of the distinct low-cost structures")
    ap.add_argument("--threshold", type=float, default=5.315, help="flat cost below which a structure is relaxed")
    ap.add_argument("--skip-refined", default=None, metavar="JSONS",
                    help="--refine leaves out structures whose screen cost appears in these refined result files (comma separated, in results/)")
    ap.add_argument("--list-only", action="store_true", help="--refine only lists the structures it would relax")
    ap.add_argument("--max-cells", type=int, default=30)
    ap.add_argument("--source", choices=["random", "census", "both", "tag"], default="random",
                    help="which cached sweep --refine reads (tag: only raw/exp053<--source-tag>, plus the tag in every other choice)")
    a = ap.parse_args()
    if a.figure:
        make_figure(a.figure)
        return
    if a.union:
        rep = union_report(a.union.split(","))
        (RESULTS_DIR / a.out).write_text(json.dumps(rep, indent=1, default=float))
        print(json.dumps(rep, indent=1, default=float))
        return
    if a.census_compare:
        rep = replicate_report(a.census_compare, first_tag=a.compare_with)
        (RESULTS_DIR / f"exp053_replicate_{a.census_compare}.json").write_text(json.dumps(rep, indent=1, default=float))
        print(json.dumps({k: v for k, v in rep.items() if k != "replicate_better"}, indent=1))
        for r in rep["replicate_better"][:25]:
            print(r)
        return
    if a.census:
        first = {}
        extra = []                                      # --only trapped: further passes whose records count too
        if a.replicate:
            src = RAWE
            if a.compare_with and a.only != "trapped":
                src = RESULTS_DIR / "raw" / f"exp053{a.compare_with}"
            elif a.compare_with:
                extra = [RESULTS_DIR / "raw" / f"exp053{t}" for t in a.compare_with.split(",")]
            for pth in src.glob("sg*.json"):
                r0 = json.loads(pth.read_text())
                first[(r0["sg"], r0["seed"])] = r0
            trapped = {key for key, r0 in first.items() if at_old_clip(r0)}
            for d in extra:
                for pth in d.glob("sg*.json"):
                    r0 = json.loads(pth.read_text())
                    if at_old_clip(r0):
                        trapped.add((r0["sg"], r0["seed"]))
        rep = ({"tag": a.replicate, "seed": a.rep_seed, "tries": a.tries, "clip": a.clip, "angle": a.angle,
                "prescreen_evals": a.prescreen_evals, "polish_above": a.polish_above,
                "redraw": a.redraw, "best_of": a.best_of} if a.replicate else None)
        jobs = []
        for sg in a.groups:
            skip = set(orbit_combos(sg, *a.beyond)) if a.beyond else set()
            for ci, combo in enumerate(orbit_combos(sg, a.kmax, a.nprim_max)):
                if combo in skip:
                    continue
                if rep:
                    r0 = first.get((sg, ci))
                    if a.only == "infeasible" and not (r0 is not None and "cost" not in r0 and "error" not in r0):
                        continue
                    if a.only == "trapped" and (sg, ci) not in trapped:
                        continue
                    if a.only == "k2" and len(combo) > 2:
                        continue
                    if a.only == "k3sample" and not (len(combo) == 3 and r0 is not None and "cost" in r0):
                        continue
                jobs.append((sg, ci, combo, a.restarts, a.prescreen or 5.6, a.maxfev, not a.no_adaptive) + ((rep,) if rep else ()))
        np.random.default_rng(0).shuffle(jobs)        # partial runs then cover every group alike
        if a.replicate and a.only in ("k3sample", "infeasible"):
            jobs = jobs[:a.sample]                    # the jobs were shuffled: a random sample
        print(len(jobs), "orbit combinations", flush=True)
        if a.workers > 1:
            from multiprocessing import Pool
            with Pool(a.workers) as pool:
                res = list(pool.imap_unordered(census_job, jobs, chunksize=4))
        else:
            res = [census_job(j) for j in jobs]
        print("done", len(res))
        return
    if a.census_report:
        rep = report(load_trials(RAWE if not a.source_tag else RESULTS_DIR / "raw" / f"exp053{a.source_tag}"), top=40)
        rep["coverage"] = census_summary(a.kmax, a.nprim_max, a.source_tag, a.groups, a.beyond)
        name = "exp053_census_report.json" if not a.source_tag else f"exp053_census_report_{a.source_tag}.json"
        (RESULTS_DIR / name).write_text(json.dumps(rep, indent=1, default=int))
        print(json.dumps({k: v for k, v in rep.items() if k != "best"}, indent=1, default=int))
        for r in rep["best"]:
            print(f"sg {r['sg']:3d} c{r['seed']:<5d} cost {r['cost']:.5f} nprim {r['nprim']:.0f} mult {r['mult']} faces {r['faces']} {r['known'] or ''}")
        return
    if a.report:
        rep = report(load_trials())
        (RESULTS_DIR / "exp053_report.json").write_text(json.dumps(rep, indent=1))
        print(json.dumps({k: v for k, v in rep.items() if k != "best"}, indent=1))
        for r in rep["best"]:
            print(f"sg {r['sg']:3d} s{r['seed']} cost {r['cost']:.5f} nprim {r['nprim']:.0f} mult {r['mult']} faces {r['faces']} {r['known'] or ''}")
        return
    if a.baseline:
        b = baseline()
        (RESULTS_DIR / "exp053_baseline.json").write_text(json.dumps(b, indent=1))
        for k, v in b.items():
            print(f"{k:6s} cells {v['cells']:3d} flat {v['flat_cost']:.5f} faces {v['faces']}")
        return
    if a.refine:
        recs = (load_trials() if a.source in ("random", "both") else []) + (load_trials(RAWE) if a.source in ("census", "both") else [])
        for t in (a.source_tag.split(",") if a.source_tag else []):
            recs += load_trials(RESULTS_DIR / "raw" / f"exp053{t}")
        cands = [r for r in distinct(recs) if r["cost"] < a.threshold and r["nprim"] <= a.max_cells]
        print(len(cands), "distinct structures below", a.threshold)
        if a.skip_refined:                       # leave out structures an earlier refinement already relaxed (same screen cost)
            done = [x["screen_cost"] for f in a.skip_refined.split(",")
                    for x in json.loads((RESULTS_DIR / f).read_text())["relaxed"]]
            cands = [r for r in cands if not any(abs(r["cost"] - c) < 3e-5 for c in done)]
            print(len(cands), "of them with a screen cost not in", a.skip_refined)
        if a.list_only:
            for r in cands:
                print(f"sg {r['sg']:3d} seed {r['seed']:5d} cost {r['cost']:.5f} nprim {r['nprim']:.0f} faces {r['faces']}")
            return
        if a.workers > 1:
            from multiprocessing import Pool
            with Pool(a.workers) as pool:
                res = list(pool.imap_unordered(refine_job, cands))
        else:
            res = [refine_job(r) for r in cands]
        ok = sorted([r for r in res if "extrapolated" in r], key=lambda r: r["extrapolated"])
        (RESULTS_DIR / a.out).write_text(json.dumps({"relaxed": ok, "failed": [r for r in res if "error" in r]}, indent=1))
        for r in ok[:20]:
            print(f"sg {r['sg']:3d} seed {r['seed']:2d} screen {r['screen_cost']:.5f} extrapolated {r['extrapolated']:.5f} cells {r['cells']} vertices {r['vertex_cells']}")
        return
    jobs = [(sg, s, a.maxfev, a.kmax, a.nprim_max, a.prescreen or None)
            for s in range(a.first_seed, a.first_seed + a.trials) for sg in a.groups]
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            res = list(pool.imap_unordered(trial, jobs))
    else:
        res = [trial(j) for j in jobs]
    ok = sorted([r for r in res if "cost" in r], key=lambda r: r["cost"])
    (RESULTS_DIR / a.out).write_text(json.dumps({"runs": len(res), "ok": len(ok), "best": ok[:60]}, indent=1))
    for r in ok[:15]:
        print(f"sg {r['sg']:3d} cost {r['cost']:.5f} M {r['M']:3d} nprim {r['nprim']:.0f} mult {r['mult']} faces {r['faces']}")


if __name__ == "__main__":
    main()
