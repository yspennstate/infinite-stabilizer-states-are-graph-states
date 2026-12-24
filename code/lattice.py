"""One-ended spanning trees of the square lattice and the automorphisms they define.

A vertex is a pair (x, y). An edge is a triple (x, y, a): it joins (x, y) to (x+1, y) if a = 0 and to (x, y+1)
if a = 1. A tree is stored as a dict parent[v] = next vertex on the path from v to infinity, given for all
vertices of the square [-h, h]^2. Every tree built here has the property that all vertices above a vertex of the
square (its descendants) lie in the square, so the sets U_e of the square are computed exactly.
"""
import random

STEPS = ((1, 0), (0, 1), (-1, 0), (0, -1))


def edge(u, w):
    if u[0] == w[0]:
        assert abs(u[1] - w[1]) == 1
        return (u[0], min(u[1], w[1]), 1)
    assert u[1] == w[1] and abs(u[0] - w[0]) == 1
    return (min(u[0], w[0]), u[1], 0)


def ends(e):
    x, y, a = e
    return (x, y), (x + 1 - a, y + a)


def star(v):
    x, y = v
    return ((x, y, 0), (x - 1, y, 0), (x, y, 1), (x, y - 1, 1))


def midpoint(e):
    x, y, a = e
    return (x + 0.5 * (1 - a), y + 0.5 * a)


def box_edges(h):
    """Edges with both ends in [-h, h]^2."""
    out = []
    for x in range(-h, h + 1):
        for y in range(-h, h + 1):
            if x < h:
                out.append((x, y, 0))
            if y < h:
                out.append((x, y, 1))
    return out


def spiral(h):
    """The square spiral from the origin through [-h, h]^2 (and one more vertex)."""
    n = (2 * h + 1) ** 2
    path, v, d, run = [(0, 0)], (0, 0), 0, 0
    while len(path) <= n:
        length = run // 2 + 1
        for _ in range(length):
            v = (v[0] + STEPS[d][0], v[1] + STEPS[d][1])
            path.append(v)
            if len(path) > n:
                break
        d, run = (d + 1) % 4, run + 1
    return {path[k]: path[k + 1] for k in range(n)}


def rings(h, seed):
    """The tree built from the squares K_m = {max(|x|, |y|) < m}: a random spanning tree of every boundary ring
    and a random edge from each ring to the next one."""
    rng = random.Random(seed)
    parent = {}

    def ring(r):
        if r == 0:
            return [(0, 0)]
        c = [(x, -r) for x in range(-r, r)] + [(r, y) for y in range(-r, r)]
        c += [(x, r) for x in range(r, -r, -1)] + [(-r, y) for y in range(r, -r, -1)]
        return c

    for r in range(h + 1):
        c = ring(r)
        out = [(v, (v[0] + a, v[1] + b)) for v in c for a, b in STEPS
               if max(abs(v[0] + a), abs(v[1] + b)) == r + 1]
        u, w = rng.choice(out)
        parent[u] = w
        if r == 0:
            continue
        n = len(c)
        cut = rng.randrange(n)                      # the ring edge c[cut] c[cut+1] is left out
        order = [c[(cut + 1 + i) % n] for i in range(n)]
        k = order.index(u)
        for i in range(k):
            parent[order[i]] = order[i + 1]
        for i in range(k + 1, n):
            parent[order[i]] = order[i - 1]
    return parent


def nested(levels):
    """A self-similar tree on the squares of side 3^k centred at the origin. A square of side 3^k is cut into nine
    squares of side 3^(k-1); each of them gets the same tree, turned so that its exit points to the next one. The
    middle square receives no exit, so the trees are nested and their union has one end."""
    pattern = {(1, 0): 0, (0, 0): 0, (1, 1): 3, (0, 1): 0, (-1, 1): 0, (-1, 0): 1,
               (1, -1): 1, (0, -1): 0, (-1, -1): 0}

    def turn(p, d):
        for _ in range(d):
            p = (-p[1], p[0])
        return p

    parent = {}

    def build(k, cx, cy, d):
        side = 3 ** k
        exit_vertex = (cx + STEPS[d][0] * (side // 2), cy + STEPS[d][1] * (side // 2))
        if k:
            s = side // 3
            for off, dd in pattern.items():
                o = turn(off, d)
                nd = (dd + d) % 4
                ex = build(k - 1, cx + s * o[0], cy + s * o[1], nd)
                if off != (1, 0):
                    parent[ex] = (ex[0] + STEPS[nd][0], ex[1] + STEPS[nd][1])
                else:
                    assert ex == exit_vertex
        return exit_vertex

    root = build(levels, 0, 0, 0)
    parent[root] = (root[0] + 1, root[1])
    return parent


class Tree:
    """The data of a tree on [-h, h]^2 needed for the automorphism alpha_T."""

    def __init__(self, parent):
        self.parent = parent
        children = {v: [] for v in parent}
        roots = []
        for v, w in parent.items():
            if w in parent:
                children[w].append(v)
            else:
                roots.append(v)
        assert len(roots) == 1, "the square should have one exit"
        self.root = roots[0]
        order, self.depth = [self.root], {self.root: 0}
        for v in order:
            for c in children[v]:
                self.depth[c] = self.depth[v] + 1
                order.append(c)
        assert len(order) == len(parent), "not a tree"
        self.order, self.children = order, children
        self.in_tree = {edge(v, w): v for v, w in parent.items()}
        self.size = {v: 1 for v in parent}
        for v in reversed(order):
            w = parent[v]
            if w in parent:
                self.size[w] += self.size[v]

    def descendants(self, v):
        out = [v]
        for u in out:
            out.extend(self.children[u])
        return out

    def cut(self, v):
        """delta U_e for the tree edge e from v to its parent."""
        s = set()
        for u in self.descendants(v):
            s.symmetric_difference_update(star(u))
        return s

    def cycle(self, e):
        """C_e for an edge e outside the tree."""
        u, w = ends(e)
        out = [e]
        while u != w:
            if self.depth[u] >= self.depth[w]:
                out.append(edge(u, self.parent[u]))
                u = self.parent[u]
            else:
                out.append(edge(w, self.parent[w]))
                w = self.parent[w]
        return set(out)

    def cuts(self, wanted):
        """Yield (e, delta U_e) for the tree edges e in `wanted`, merging the sets from the leaves up."""
        store = {}
        for v in reversed(self.order):
            s = set(star(v))
            for c in self.children[v]:
                t = store.pop(c)
                if len(t) > len(s):
                    s, t = t, s
                s.symmetric_difference_update(t)
            store[v] = s
            e = edge(v, self.parent[v])
            if e in wanted:
                yield e, s

    def image(self, e):
        """alpha_T(sz_e) as (type, support): type 'X' for a product of sx, type 'Z' for a product of sz."""
        if e in self.in_tree:
            return "X", self.cut(self.in_tree[e])
        return "Z", self.cycle(e)

    def supports(self, wanted):
        """Yield (e, type, support of alpha_T(sz_e)) for all e in `wanted`."""
        wanted = set(wanted)
        for e, s in self.cuts(wanted):
            yield e, "X", s
        for e in wanted:
            if e not in self.in_tree:
                yield e, "Z", self.cycle(e)


def radius(e, support):
    """The least r with support inside B(e, r), the edges with an end within distance r of an end of e."""
    x, y, a = e
    x2, y2 = x + 1 - a, y + a
    best = 0
    for fx, fy, b in support:
        gx = fx - x2 if fx > x2 else (x - (fx + 1 - b) if x > fx + 1 - b else 0)
        gy = fy - y2 if fy > y2 else (y - (fy + b) if y > fy + b else 0)
        if gx + gy > best:
            best = gx + gy
    return best
