"""Exact linear algebra over the field with two elements, Pauli strings and Clifford actions.

A vector is an int. A Pauli string on n sites is (x, z) or the single int x | z << n. A Clifford action is the list
of the 2n images of sx_0, ..., sx_{n-1}, sz_0, ..., sz_{n-1}. The graph form below is the algorithm in the proof
of the lemma on maximal commuting sets, for finitely many qubits.
"""
import random


def bits(v):
    while v:
        low = v & -v
        yield low.bit_length() - 1
        v ^= low


def parity(v):
    return bin(v).count("1") & 1


def echelon(rows):
    """Pivot -> row, the pivot being the highest bit of its row."""
    piv = {}
    for r in rows:
        while r:
            h = r.bit_length() - 1
            if h not in piv:
                piv[h] = r
                break
            r ^= piv[h]
    return piv


def rank(rows):
    return len(echelon(rows))


def kernel(rows, n):
    """A basis of the vectors c of length n with even overlap with every row."""
    piv = echelon(rows)
    order = sorted(piv)
    out = []
    for free in range(n):
        if free in piv:
            continue
        c = 1 << free
        for p in order:
            if parity(piv[p] & c):
                c |= 1 << p
        out.append(c)
    return out


def solve(rows, rhs, n):
    """One c with parity(rows[i] & c) == rhs[i] for all i, or None."""
    piv = echelon([(r << 1) | b for r, b in zip(rows, rhs)])
    if 0 in piv:
        return None
    c = 0
    for p in sorted(piv):
        r = piv[p]
        if (r & 1) ^ parity((r >> 1) & c):
            c |= 1 << (p - 1)
    return c


def anti(p, q, n):
    mask = (1 << n) - 1
    return parity((p & mask & (q >> n)) ^ ((p >> n) & q & mask))


def graph_form(gens, n, rng, dist, order=None):
    """gens: n independent commuting strings (ints), dist(e, f) the distance of two sites. Returns lam (1 = X,
    2 = Z, 3 = Y per site), the strings S_e, the neighbourhoods Gamma(e) as bitmasks and the number of sites at
    which one of the three values failed. The string S_e is taken supported within the smallest possible distance
    of e (and on the sites already treated), and its set of new sites is reduced until the sites already treated
    and the new ones together form a good set."""
    X = [0] * n
    Z = [0] * n
    for j, g in enumerate(gens):
        for f in bits(g & ((1 << n) - 1)):
            X[f] |= 1 << j
        for f in bits(g >> n):
            Z[f] |= 1 << j

    def flat_row(f, l):
        return (Z[f] if l & 1 else 0) ^ (X[f] if l & 2 else 0)

    def element(c):
        s = 0
        for j in bits(c):
            s ^= gens[j]
        return s

    def entry(s, f):
        return (s >> f & 1) | (s >> (n + f) & 1) << 1

    lam, gen, excluded = {}, {}, 0
    for e in (order if order is not None else range(n)):
        if e not in lam:
            base = [flat_row(f, l) for f, l in lam.items()]
            for f in range(n):
                if f not in lam and f != e:
                    base += [X[f], Z[f]]
            good = [l for l in (1, 2, 3) if rank(base + [flat_row(e, l)]) == n]
            assert len(good) >= 2, "two failing values at one site"
            excluded += len(good) < 3
            lam[e] = rng.choice(good)
        A = list(lam)
        rowsA, rhsA = [flat_row(f, lam[f]) for f in A], [int(f == e) for f in A]
        far = sorted((dist(e, f), f) for f in range(n) if f not in lam)

        def within(r):
            out = [v for d, f in far if d > r for v in (X[f], Z[f])]
            return solve(rowsA + out, rhsA + [0] * len(out), n)

        lo, hi = 0, (far[-1][0] if far else 0)
        c = within(hi)
        assert c is not None
        while lo < hi:
            mid = (lo + hi) // 2
            found = within(mid)
            if found is None:
                lo = mid + 1
            else:
                hi, c = mid, found
        P = element(c)
        B = [f for f in range(n) if f not in lam and entry(P, f)]
        inB = set(B)
        rows = [flat_row(f, lam[f]) for f in A] + [flat_row(f, entry(P, f)) for f in B]
        for f in range(n):
            if f not in lam and f not in inB:
                rows += [X[f], Z[f]]
        # reduce P by the strings of S that are flat on A and B and supported there
        piv = {}
        for v in kernel(rows, n):
            s = element(v)
            m = 0
            for i, f in enumerate(B):
                if entry(s, f):
                    m |= 1 << i
            while m:
                h = m.bit_length() - 1
                if h not in piv:
                    piv[h] = (m, s)
                    break
                m, s = m ^ piv[h][0], s ^ piv[h][1]
            else:
                raise AssertionError("A is not good")
        for h in sorted(piv, reverse=True):
            if entry(P, B[h]):
                P ^= piv[h][1]
        for f in B:
            if entry(P, f):
                lam[f] = entry(P, f)
        gen[e] = P
    nbr = []
    for e in range(n):
        m = 0
        for f in range(n):
            v = entry(gen[e], f)
            if f == e:
                assert v and v != lam[e]
            else:
                assert v in (0, lam[f])
                if v:
                    m |= 1 << f
        nbr.append(m)
    return lam, [gen[e] for e in range(n)], nbr, excluded


def check_graph_form(gens, n, lam, gen, nbr):
    """S_e lies in S, the S_e generate S, and the graph is symmetric."""
    assert all(anti(s, g, n) == 0 for s in gen for g in gens)
    assert rank(gen) == n
    assert all((nbr[e] >> f & 1) == (nbr[f] >> e & 1) for e in range(n) for f in range(n))


def symplectic_group_two_qubits():
    """All 4 x 4 symplectic matrices over the field with two elements, as 4 images (x1, x2, z1, z2)."""
    n = 2
    want = [[anti(1 << i, 1 << j, n) for j in range(4)] for i in range(4)]
    out = []
    for a in range(1, 16):
        for b in range(1, 16):
            if anti(a, b, n) != want[0][1]:
                continue
            for c in range(1, 16):
                if anti(a, c, n) != want[0][2] or anti(b, c, n) != want[1][2]:
                    continue
                for d in range(1, 16):
                    if anti(a, d, n) == want[0][3] and anti(b, d, n) == want[1][3] and anti(c, d, n) == want[2][3]:
                        out.append((a, b, c, d))
    assert len(out) == 720
    return out


GATES = None


def apply_gate(s, gate, i, j, n):
    local = (s >> i & 1) | (s >> j & 1) << 1 | (s >> (n + i) & 1) << 2 | (s >> (n + j) & 1) << 3
    if not local:
        return s
    img = 0
    for k in bits(local):
        img ^= gate[k]
    mask = 1 << i | 1 << j | 1 << (n + i) | 1 << (n + j)
    new = (img & 1) << i | (img >> 1 & 1) << j | (img >> 2 & 1) << (n + i) | (img >> 3 & 1) << (n + j)
    return (s & ~mask) | new


def brickwork(n, pairs_by_layer, depth, rng):
    """The action of a circuit of uniformly random two-qubit Clifford gates."""
    global GATES
    GATES = GATES or symplectic_group_two_qubits()
    U = [1 << i for i in range(2 * n)]
    for t in range(depth):
        for i, j in pairs_by_layer[t % len(pairs_by_layer)]:
            gate = rng.choice(GATES)
            U = [apply_gate(s, gate, i, j, n) for s in U]
    return U


def chain_layers(n):
    return [[(i, i + 1) for i in range(o, n - 1, 2)] for o in (0, 1)]


def grid_layers(w):
    at = lambda x, y: y * w + x
    out = []
    for o in (0, 1):
        out.append([(at(x, y), at(x + 1, y)) for y in range(w) for x in range(o, w - 1, 2)])
        out.append([(at(x, y), at(x, y + 1)) for x in range(w) for y in range(o, w - 1, 2)])
    return out
