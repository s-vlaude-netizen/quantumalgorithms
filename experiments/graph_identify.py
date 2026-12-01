"""Identify the cubic Haar graphs of exp057 without networkx: girth, number of automorphisms, isomorphism with generalized Petersen graphs.
Prints: H(Z_7,{0,1,3}) = Heawood (|Aut| 336), H(Z_8,{0,1,3}) = Moebius-Kantor = GP(8,3) (96); H(Z_9,{0,1,3}) and H(Z_10,{0,1,3}) are NOT Pappus / Desargues
(|Aut| 18 and 20); H(Z_3 x Z_3, {(0,0),(1,0),(0,1)}) is the Pappus graph (216).   usage: python3 -I experiments/graph_identify.py
"""
"""Pure-python identification of small cubic graphs: girth, number of automorphisms, isomorphism to generalized Petersen graphs."""
import itertools, sys
from collections import deque

def haar(m, D):
    adj = {i: set() for i in range(2 * m)}
    for a in range(m):
        for d in D:
            b = m + (a + d) % m
            adj[a].add(b); adj[b].add(a)
    return adj

def gp(m, k):
    adj = {i: set() for i in range(2 * m)}
    def add(u, v): adj[u].add(v); adj[v].add(u)
    for i in range(m):
        add(i, (i + 1) % m); add(i, m + i); add(m + i, m + (i + k) % m)
    return adj

def girth(adj):
    best = 10**9
    for s in adj:
        dist = {s: 0}; par = {s: None}; q = deque([s])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1; par[v] = u; q.append(v)
                elif par[u] != v:
                    best = min(best, dist[u] + dist[v] + 1)
    return best

def count_isos(A, B, limit=None):
    """number of isomorphisms A -> B (backtracking, vertices of A ordered by BFS)"""
    if len(A) != len(B): return 0
    order = []
    seen = set()
    for s in A:
        if s in seen: continue
        q = deque([s]); seen.add(s)
        while q:
            u = q.popleft(); order.append(u)
            for v in sorted(A[u]):
                if v not in seen: seen.add(v); q.append(v)
    count = 0
    mapping = {}; used = set()
    def rec(i):
        nonlocal count
        if limit and count >= limit: return
        if i == len(order):
            count += 1; return
        u = order[i]
        for w in B:
            if w in used or len(B[w]) != len(A[u]): continue
            ok = True
            for v in A[u]:
                if v in mapping and mapping[v] not in B[w]: ok = False; break
            if ok:
                # also non-adjacent mapped vertices must map to non-adjacent
                for v, x in mapping.items():
                    if (v in A[u]) != (x in B[w]): ok = False; break
            if not ok: continue
            mapping[u] = w; used.add(w)
            rec(i + 1)
            del mapping[u]; used.discard(w)
    rec(0)
    return count

# Haar graph over Z_3 x Z_3 with D = {(0,0),(1,0),(0,1)}
def haar_group(group, D):
    import itertools
    els = list(itertools.product(*[range(g) for g in group]))
    idx = {t: i for i, t in enumerate(els)}
    m = len(els)
    adj = {i: set() for i in range(2 * m)}
    for a in els:
        for d in D:
            b = tuple((x + y) % g for x, y, g in zip(a, d, group))
            u, v = idx[a], m + idx[b]
            adj[u].add(v); adj[v].add(u)
    return adj

if __name__ == "__main__":
    for m, name, ref in ((7, 'Heawood (336 automorphisms)', None), (8, 'Moebius-Kantor = GP(8,3) (96)', gp(8, 3)),
                         (9, 'Pappus (216)', None), (10, 'Desargues = GP(10,3) (240)', gp(10, 3))):
        G = haar(m, (0, 1, 3))
        na = count_isos(G, G)
        line = f"H(Z_{m},{{0,1,3}}): {len(G)} vertices, girth {girth(G)}, |Aut| = {na}   [expected for {name}]"
        if ref is not None:
            line += f"; isomorphic to GP({m},3): {count_isos(G, ref, limit=1) > 0}"
        print(line, flush=True)

    G = haar_group((3, 3), [(0, 0), (1, 0), (0, 1)])
    print('H(Z_3 x Z_3, {(0,0),(1,0),(0,1)}):', len(G), 'vertices, girth', girth(G), ', |Aut| =', count_isos(G, G), '[Pappus graph has 216]')

