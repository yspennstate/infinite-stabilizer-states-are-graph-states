"""Finite checks of the construction of a graph form for a maximal commuting set of Pauli strings.

A string is a dict {site: (x, z)} with entries modulo a prime p.  A maximal commuting set S on a countable set of
sites is given by a function basis(N) that returns a basis of the strings of S supported in the N-th finite box,
together with the list of sites of that box.  All arithmetic is exact.
"""
import random
import sys


def om(a, b, p):
    return (a[0] * b[1] - a[1] * b[0]) % p


def form(s, t, p):
    return sum(om(s[f], t[f], p) for f in s if f in t) % p


def add(s, t, c, p):
    r = dict(s)
    for f, (x, z) in t.items():
        a, b = r.get(f, (0, 0))
        v = ((a + c * x) % p, (b + c * z) % p)
        if v == (0, 0):
            r.pop(f, None)
        else:
            r[f] = v
    return r


def solve(rows, rhs, n, p):
    """One solution of rows * c = rhs and a basis of the kernel, or (None, kernel)."""
    m = [list(r) + [b] for r, b in zip(rows, rhs)]
    piv, k = [], 0
    for col in range(n):
        i = next((i for i in range(k, len(m)) if m[i][col] % p), None)
        if i is None:
            continue
        m[k], m[i] = m[i], m[k]
        inv = pow(m[k][col], -1, p)
        m[k] = [v * inv % p for v in m[k]]
        for j in range(len(m)):
            if j != k and m[j][col]:
                c = m[j][col]
                m[j] = [(u - c * v) % p for u, v in zip(m[j], m[k])]
        piv.append(col)
        k += 1
    sol = None
    if not any(r[n] for r in m[k:]):
        sol = [0] * n
        for r, col in zip(m, piv):
            sol[col] = r[n]
    ker = []
    for free in (c for c in range(n) if c not in piv):
        v = [0] * n
        v[free] = 1
        for r, col in zip(m, piv):
            v[col] = -r[free] % p
        ker.append(v)
    return sol, ker


def combine(basis, c, p):
    r = {}
    for b, k in zip(basis, c):
        if k:
            r = add(r, b, k, p)
    return r


def in_lines(basis_fn, line, p):
    """A nonzero element of S with every entry on the chosen lines, or None."""
    n = 1
    while not set(line) <= set(basis_fn(n)[1]):
        n += 1
    basis, sites = basis_fn(n)
    rows = []
    for f in sites:
        if f in line:
            rows.append([om(line[f], b.get(f, (0, 0)), p) for b in basis])
        else:
            rows.append([b.get(f, (0, 0))[0] for b in basis])
            rows.append([b.get(f, (0, 0))[1] for b in basis])
    _, ker = solve(rows, [0] * len(rows), len(basis), p)
    for v in ker:
        z = combine(basis, v, p)
        if z:
            return z
    return None


def graph_form(basis_fn, order, p, directions, maxbox):
    line, gen, bad_seen = {}, {}, 0
    for e in order:
        if e not in line:
            good = []
            for d in directions:
                if in_lines(basis_fn, {**line, e: d}, p) is None:
                    good.append(d)
            assert len(good) >= len(directions) - 1, "two bad directions at one site"
            bad_seen += len(good) < len(directions)
            line[e] = random.choice(good)
        A = dict(line)
        for n in range(1, maxbox + 1):
            basis, sites = basis_fn(n)
            if not set(A) <= set(sites):
                continue
            keys = list(A)
            rows = [[om(A[f], b.get(f, (0, 0)), p) for b in basis] for f in keys]
            c, _ = solve(rows, [int(f == e) for f in keys], len(basis), p)
            if c is not None:
                break
        else:
            raise AssertionError("no generator found in the largest box")
        s = combine(basis, c, p)
        if directions == [(1, 0), (0, 1)]:          # keep the part of one type
            i = 1 if A[e] == (1, 0) else 0
            s = {f: ((v[0], 0) if i == 0 else (0, v[1])) for f, v in s.items() if v[i]}
        while True:
            new = {f: v for f, v in s.items() if f not in A}
            z = in_lines(basis_fn, {**A, **new}, p)
            if z is None:
                break
            f = next(f for f in z if f in new)
            i = 0 if new[f][0] else 1
            t = add(s, z, -new[f][i] * pow(z[f][i], -1, p), p)
            assert len([g for g in t if g not in A]) < len(new), "support did not shrink"
            s = t
        line.update({f: v for f, v in s.items() if f not in A})
        gen[e] = s
    # final checks
    for e in order:
        for f in line:
            assert om(line[f], gen[e].get(f, (0, 0)), p) == int(e == f)
        assert set(gen[e]) <= set(line)
    weight = {}
    for e in order:
        for f in order:
            if e == f:
                continue
            assert form(gen[e], gen[f], p) == 0
            v = gen[e].get(f, (0, 0))
            i = 0 if line[f][0] else 1
            weight[e, f] = v[i] * pow(line[f][i], -1, p) % p
    assert all(weight[e, f] == weight[f, e] for e, f in weight), "graph not symmetric"
    return line, gen, bad_seen


def random_lagrangian(n, p, steps):
    S = [{i: (0, 1)} for i in range(n)]
    for _ in range(steps):
        i, j, k = random.randrange(n), random.randrange(n), random.randrange(3)
        c = random.randrange(1, p)
        T = []
        for s in S:
            s = {f: list(s.get(f, (0, 0))) for f in range(n)}
            if k == 0:
                s[i][1] = (s[i][1] + c * s[i][0]) % p
            elif k == 1:
                s[i] = [-s[i][1] % p, s[i][0]]
            elif i != j:
                xi, xj = s[i][0], s[j][0]
                s[i][1] = (s[i][1] + c * xj) % p
                s[j][1] = (s[j][1] + c * xi) % p
            T.append({f: tuple(v) for f, v in s.items() if v != [0, 0]})
        S = T
    return S


def toric(N):
    pts = range(-N, N + 1)
    H = [((x, y), (x + 1, y)) for x in range(-N, N) for y in pts]
    V = [((x, y), (x, y + 1)) for x in pts for y in range(-N, N)]
    B = []
    for x in range(-N, N):
        for y in range(-N, N):
            B.append({((x, y), (x + 1, y)): (0, 1), ((x, y + 1), (x + 1, y + 1)): (0, 1),
                      ((x, y), (x, y + 1)): (0, 1), ((x + 1, y), (x + 1, y + 1)): (0, 1)})
    for x in range(-N + 1, N):
        for y in range(-N + 1, N):
            B.append({((x, y), (x + 1, y)): (1, 0), ((x - 1, y), (x, y)): (1, 0),
                      ((x, y), (x, y + 1)): (1, 0), ((x, y - 1), (x, y)): (1, 0)})
    return B, H + V


def sliding(N):
    """X_k Y_{k+1} Z_{k+2} times Z on the sites 0,...,k-2, for k = 0, 1, 2, ..."""
    n = 4 * N + 3
    B = []
    for k in range(n - 2):
        s = {k: (1, 0), k + 1: (1, 1), k + 2: (0, 1)}
        s.update({j: (0, 1) for j in range(k - 1)})
        B.append(s)
    return B, list(range(n))


def main():
    random.seed(20261222)
    for p in (2, 3, 5):
        dirs = [(1, 0)] + [(a, 1) for a in range(p)]
        bad = 0
        for _ in range(60):
            n = random.randrange(1, 9)
            S = random_lagrangian(n, p, 12 * n)
            order = random.sample(range(n), n)
            bad += graph_form(lambda N: (S, list(range(n))), order, p, dirs, 1)[2]
        print(f"p={p}: 60 random maximal commuting sets on at most 8 sites, all brought to graph form; "
              f"{bad} sites had one excluded line")
    cache = {}
    slid = lambda N: cache.setdefault(N, sliding(N))
    _, gen, bad = graph_form(slid, list(range(16)), 2, [(1, 0), (0, 1), (1, 1)], 12)
    print(f"sliding XYZ generators: graph form on sites 0..15; largest generator has {max(map(len, gen.values()))} sites; "
          f"{bad} excluded lines")
    cache2 = {}
    tor = lambda N: cache2.setdefault(N, toric(N))
    order = tor(1)[1]
    line, gen, bad = graph_form(tor, order, 2, [(1, 0), (0, 1)], 6)
    T = [e for e in line if line[e] == (0, 1)]
    parent = {}

    def root(v):
        while parent.setdefault(v, v) != v:
            v = parent[v]
        return v
    for a, b in T:
        assert root(a) != root(b), "cycle in T"
        parent[root(a)] = root(b)
    for e in order:
        kinds = {v for v in gen[e].values()}
        assert kinds == ({(1, 0)} if line[e] == (0, 1) else {(0, 1)})
    print(f"toric code: the 12 edges of a 2 x 2 block treated, {len(line)} edges assigned, {len(T)} of them to T, "
          f"T has no cycle; {bad} excluded choices")
    print("all checks passed")


if __name__ == "__main__":
    sys.exit(main())
