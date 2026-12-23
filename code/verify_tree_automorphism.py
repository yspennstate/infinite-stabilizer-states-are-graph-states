"""Finite checks for the spanning-tree automorphism of the toric code diagonal.

Exact integer arithmetic modulo d, standard library only.  A string X^a Z^b is a
pair of dicts edge -> nonzero residue mod d, and
    (X^a Z^b)(X^a' Z^b') = zeta^form (X^a' Z^b')(X^a Z^b),  form = b.a' - b'.a.
An edge is (vertex, axis); it is oriented from vertex to vertex + unit(axis).
"""
import itertools
import random
import time

random.seed(20261222)


def step(v, i, s=1):
    return v[:i] + (v[i] + s,) + v[i + 1:]


def ends(e):
    return e[0], step(*e)


def star_edges(v):
    """(edge, sign): +1 if the edge points to v, -1 if it leaves v."""
    for i in range(len(v)):
        yield (step(v, i, -1), i), 1
        yield (v, i), -1


def edge_between(u, v):
    for i in range(len(u)):
        if step(u, i) == v:
            return (u, i), 1
        if step(v, i) == u:
            return (v, i), -1
    raise ValueError


def add(p, q, c, d):
    """p + c q in place, for dicts of residues mod d."""
    for k, x in q.items():
        y = (p.get(k, 0) + c * x) % d
        if y:
            p[k] = y
        else:
            p.pop(k, None)
    return p


def dot(p, q):
    if len(p) > len(q):
        p, q = q, p
    return sum(x * q[k] for k, x in p.items() if k in q)


def form(s, t, d):
    return (dot(s[1], t[0]) - dot(t[1], s[0])) % d


# ---------------------------------------------------------------- trees
def spiral_tree(m):
    """Parent map of the ray v_0, v_1, ... on the first m*m vertices of Z^2."""
    v, path = (0, 0), [(0, 0)]
    dirs, k, run = [(0, 1), (1, 1), (0, -1), (1, -1)], 0, 1
    while len(path) < m * m + 1:
        for _ in range(2):
            for _ in range(run):
                v = step(v, *dirs[k % 4])
                path.append(v)
            k += 1
        run += 1
    path = path[:m * m + 1]
    return {path[i]: path[i + 1] for i in range(m * m)}


def layer_tree(n, R):
    """Random one-ended tree on the box [-R,R]^n, built shell by shell."""
    parent = {}
    shells = [[v for v in itertools.product(range(-r, r + 1), repeat=n)
               if max(map(abs, v)) == r] for r in range(R + 2)]
    for r in range(R + 1):
        inside = set(shells[r])
        out = [(v, step(v, i, s)) for v in shells[r] for i in range(n)
               for s in (1, -1) if max(map(abs, step(v, i, s))) == r + 1]
        root, up = random.choice(out)
        parent[root] = up
        frontier, seen = [root], {root}
        while frontier:                       # random spanning tree of the shell
            v = frontier.pop(random.randrange(len(frontier)))
            for i in range(n):
                for s in (1, -1):
                    w = step(v, i, s)
                    if w in inside and w not in seen:
                        seen.add(w)
                        parent[w] = v
                        frontier.append(w)
        assert seen == inside
    return parent


class Data:
    """The images of the generators for all edges with both ends in the window."""

    def __init__(self, parent, d, signed=True):
        self.d, self.parent = d, parent
        verts = set(parent)
        self.verts = verts
        self.star = {v: {e: s % d for e, s in star_edges(v)} for v in verts}
        below = {v: [v] for v in verts}
        for v in verts:
            w = parent[v]
            while w in verts:
                below[w].append(v)
                w = parent[w]
        self.below = below
        # tree edge of v: joins v to its parent; U = below[v]
        self.tree = {edge_between(v, parent[v])[0]: v for v in verts}
        self.nontree = [(v, i) for v in verts for i in range(len(v))
                        if step(v, i) in verts and (v, i) not in self.tree]
        self.cut, self.cyc, self.img = {}, {}, {}
        for e, v in self.tree.items():
            s = {}
            for u in below[v]:
                add(s, self.star[u], 1, d)
            self.cut[e] = s
            eps = edge_between(parent[v], v)[1] if signed else 1  # +1 if e points into U
            self.img[e] = (({g: x * eps % d for g, x in s.items()}, {}),
                           ({}, {e: -1 % d if signed else 1}))
        for e in self.nontree:
            c = {e: 1}
            self.climb(c, ends(e)[1], 1)      # from the head up ...
            self.climb(c, ends(e)[0], -1)     # ... and back to the tail
            self.cyc[e] = c
            self.img[e] = (({}, dict(c)), ({e: 1}, {}))
        assert all(len(self.cyc[e]) > 3 for e in self.nontree)

    def climb(self, c, v, sign):
        while v in self.verts:
            w = self.parent[v]
            e, s = edge_between(v, w)
            add(c, {e: 1}, sign * s, self.d)
            v = w

    def wrong_pairings(self, img=None):
        """Number of pairs of generators whose images have the wrong commutator."""
        img, d, bad = img or self.img, self.d, 0
        gens = [(e, t) for e in img for t in (0, 1)]
        touch = {}
        for g in gens:                        # only strings that meet can pair
            for part in img[g[0]][g[1]]:
                for k in part:
                    touch.setdefault(k, set()).add(g)
        for g in gens:
            near = {(g[0], 1 - g[1])}
            for part in img[g[0]][g[1]]:
                for k in part:
                    near |= touch[k]
            for h in near:
                want = 0 if g[0] != h[0] or g[1] == h[1] else (1 if g[1] == 0 else -1)
                bad += form(img[g[0]][g[1]], img[h[0]][h[1]], d) != want % d
        return bad // 2

    def star_formula(self):
        """A_v = s_e(v) times the inverses of s_e over the other tree edges at v."""
        for v in self.verts:
            s = dict(self.cut[edge_between(v, self.parent[v])[0]])
            for w in self.verts:
                if self.parent[w] == v:
                    add(s, self.cut[edge_between(w, v)[0]], -1, self.d)
            if s != self.star[v]:
                return False
        return True

    def face_formula(self):
        """An oriented face is the sum of c(e) C_e over its non-tree edges."""
        n = len(next(iter(self.verts)))
        count = 0
        for v in self.verts:
            for i, j in itertools.combinations(range(n), 2):
                if step(step(v, i), j) in self.verts and step(v, i) in self.verts \
                        and step(v, j) in self.verts:
                    f = {(v, i): 1, (step(v, i), j): 1,
                         (step(v, j), i): -1 % self.d, (v, j): -1 % self.d}
                    s = {}
                    for e, c in f.items():
                        if e in self.cyc:
                            add(s, self.cyc[e], c, self.d)
                    if s != f:
                        return -1
                    count += 1
        return count


# ---------------------------------------------------------- circuit form, d = 2
def circuit_check(D):
    """alpha = h_N o c_Gamma o h_E on every generator of the window."""
    nb = {e: {g for g in D.cut[e] if g != e} for e in D.tree}
    for e in D.nontree:
        nb[e] = {g for g in D.cyc[e] if g != e}
    sym = all((g in nb[e]) == (e in nb[g]) for e in D.tree for g in D.nontree)
    N = lambda g: g not in D.tree             # every edge outside T, window or not

    def h(s, inside):
        a, b = s
        return ({g for g in a if not inside(g)} | {g for g in b if inside(g)},
                {g for g in b if not inside(g)} | {g for g in a if inside(g)})

    def cz(s):
        b = set(s[1])
        for g in s[0]:
            b ^= nb[g]
        return set(s[0]), b

    ok = sym
    for e in D.img:
        for t, s in ((0, (set(), {e})), (1, ({e}, set()))):
            out = h(cz(h(s, lambda g: True)), N)
            ok &= out == (set(D.img[e][t][0]), set(D.img[e][t][1]))
    return ok


def rank2(rows):
    piv, r = {}, 0
    for x in rows:
        while x:
            h = x.bit_length()
            if h not in piv:
                piv[h] = x
                r += 1
                break
            x ^= piv[h]
    return r


def face_rank(n, m):
    """Rank over F_2 of the unit squares in {0..m-1}^n, and |E| - |V| + 1."""
    V = set(itertools.product(range(m), repeat=n))
    idx = {}
    for v in V:
        for i in range(n):
            if step(v, i) in V:
                idx[(v, i)] = len(idx)
    rows = []
    for v in V:
        for i, j in itertools.combinations(range(n), 2):
            if step(step(v, i), j) in V:
                rows.append(sum(1 << idx[g] for g in
                                [(v, i), (step(v, i), j), (step(v, j), i), (v, j)]))
    return rank2(rows), len(idx) - len(V) + 1


def main():
    t0 = time.process_time()
    good = True
    cases = [("spiral, 10 x 10 vertices", spiral_tree(10), (2, 3, 4, 6)),
             ("random tree on [-4,4]^2", layer_tree(2, 4), (2, 3, 4, 6)),
             ("random tree on [-2,2]^3", layer_tree(3, 2), (2, 3, 4, 6))]
    for name, parent, ds in cases:
        for d in ds:
            D = Data(parent, d)
            bad, st, fc = D.wrong_pairings(), D.star_formula(), D.face_formula()
            line = f"{name}, d={d}: {len(D.tree)} tree + {len(D.nontree)} other edges, " \
                   f"wrong pairings {bad}, stars {st}, faces checked {fc}"
            ok = bad == 0 and st and fc > 0
            if d == 2:
                c = circuit_check(D)
                line += f", circuit form {c}"
                ok &= c
            print(line)
            good &= ok
    for n, m in ((2, 8), (3, 4), (4, 3)):
        r, c = face_rank(n, m)
        print(f"unit squares in a box of {m}^{n} vertices: rank {r}, cycle rank {c}")
        good &= r == c

    # Wrong maps.  They must fail.
    D = Data(cases[0][1], 2)
    single = dict(D.img)
    for e, v in D.tree.items():
        single[e] = ((dict(D.star[v]), {}), D.img[e][1])
    b1 = D.wrong_pairings(single)
    print(f"wrong map 1 (one star in place of the product over U_e), d=2: wrong pairings {b1}")
    b2 = Data(cases[0][1], 2, signed=False).wrong_pairings()
    b3 = Data(cases[0][1], 3, signed=False).wrong_pairings()
    print(f"wrong map 2 (signs omitted): wrong pairings {b2} for d=2, {b3} for d=3")
    good &= b1 > 0 and b2 == 0 and b3 > 0
    print("ALL CHECKS PASSED" if good else "FAILURE")
    print(f"cpu time {time.process_time() - t0:.1f} s")
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
