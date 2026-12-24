"""Exact computations for the automorphisms alpha_T of the square lattice. Writes data/trees.json.

Every check is exact over the field with two elements. The check of the commutation relations is run a second time
on a deliberately wrong map, which it has to reject.
"""
import json
import os
import time

from lattice import (STEPS, Tree, box_edges, edge, ends, midpoint, nested, radius, rings, spiral, star)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")


def three_trees(h_sp, h_ri, levels, seed=1):
    return {"spiral": Tree(spiral(h_sp)), "rings": Tree(rings(h_ri, seed)), "nested": Tree(nested(levels))}


def images(T, edges, wrong=False):
    """(alpha(sz_e), alpha(sx_e)) as pairs (X support, Z support). With wrong=True the product over U_e is
    replaced by the single star at the end of e above the edge."""
    out = {}
    for e in edges:
        if e in T.in_tree:
            v = T.in_tree[e]
            x = frozenset(star(v)) if wrong else frozenset(T.cut(v))
            out[e] = ((x, frozenset()), (frozenset(), frozenset([e])))
        else:
            out[e] = ((frozenset(), frozenset(T.cycle(e))), (frozenset([e]), frozenset()))
    return out


def anti(p, q):
    return (len(p[0] & q[1]) + len(p[1] & q[0])) % 2


def pairing_errors(img, edges):
    """Number of ordered pairs of generators whose commutation differs from that of the Pauli matrices."""
    bad = 0
    gens = [(e, k) for k in (0, 1) for e in edges]
    for i, (e, k) in enumerate(gens):
        for f, l in gens[i:]:
            want = int(e == f and k != l)
            if anti(img[e][k], img[f][l]) != want:
                bad += 1 if (e, k) == (f, l) else 2
    return bad


def circuit_errors(T, edges):
    """Compare alpha_T with h_N c_Gamma h_E on the generators, Gamma the graph of the proposition."""
    nbr = {}
    for e in edges:
        nbr[e] = (T.cut(T.in_tree[e]) if e in T.in_tree else T.cycle(e)) - {e}
    bad = 0
    for e in edges:
        intree = e in T.in_tree
        # h_E sends sz_e to sx_e; c_Gamma sends sx_e to sx_e Z_Gamma(e); h_N swaps sx and sz outside T
        x, z = {e}, set(nbr[e])
        x2 = {f for f in x if f in T.in_tree} | {f for f in z if f not in T.in_tree}
        z2 = {f for f in z if f in T.in_tree} | {f for f in x if f not in T.in_tree}
        want = images(T, [e])[e]
        bad += (frozenset(x2), frozenset(z2)) != want[0]
        # h_E sends sx_e to sz_e, c_Gamma fixes sz_e
        want_x = (frozenset(), frozenset([e])) if intree else (frozenset([e]), frozenset())
        bad += want_x != want[1]
    return bad


def star_face_errors(T, h):
    """A_v = product of alpha(sz) over the tree edges at v (the sets U cancel); B_f = product of alpha(sz_e) over
    the edges e of f outside T."""
    bad_star = bad_face = faces = stars = 0
    for x in range(-h + 1, h):
        for y in range(-h + 1, h):
            v = (x, y)
            s = set()
            for e in star(v):
                if e in T.in_tree:
                    s ^= T.cut(T.in_tree[e])
            stars += 1
            bad_star += s != set(star(v))
    for x in range(-h, h):
        for y in range(-h, h):
            sq = {(x, y, 0), (x, y + 1, 0), (x, y, 1), (x + 1, y, 1)}
            s = set()
            for e in sq:
                if e not in T.in_tree:
                    s ^= T.cycle(e)
            faces += 1
            bad_face += s != sq
    return stars, bad_star, faces, bad_face


def run():
    t0 = time.time()
    out = {}

    # ---- exact checks and controls on windows ----
    checks = {}
    for name, T in three_trees(14, 14, 3).items():
        edges = box_edges(6)
        img = images(T, edges)
        wimg = images(T, edges, wrong=True)
        stars, bs, faces, bf = star_face_errors(T, 10)
        checks[name] = {"edges": len(edges), "pairs": (2 * len(edges)) ** 2,
                        "pairing_errors": pairing_errors(img, edges),
                        "pairing_errors_control": pairing_errors(wimg, edges),
                        "circuit_errors": circuit_errors(T, edges),
                        "stars": stars, "star_errors": bs, "faces": faces, "face_errors": bf}
        assert checks[name]["pairing_errors"] == 0 and checks[name]["circuit_errors"] == 0 and bs == 0 and bf == 0
        assert checks[name]["pairing_errors_control"] > 0
    out["checks"] = checks

    # ---- the two ways of computing supports and ranges agree ----
    import random
    rng = random.Random(7)
    compared = 0
    for name, T in three_trees(40, 40, 4).items():
        sample = rng.sample(box_edges(40), 1500)
        fast = {e: (k, set(s)) for e, k, s in T.supports(sample)}
        for e in sample:
            k, s = T.image(e)
            assert fast[e] == (k, s)
            a, b = ends(e)
            dist = lambda f: min(abs(p[0] - q[0]) + abs(p[1] - q[1]) for p in (a, b) for q in ends(f))
            assert radius(e, s) == max(map(dist, s))
            compared += 1
    out["independent_edges"] = compared
    print("supports and ranges computed twice for", compared, "edges")

    # ---- the matrices of figure 'checks' (spiral through 5 x 5) ----
    T = Tree(spiral(2))
    tree_edges = [edge(v, T.parent[v]) for v in T.order[::-1] if T.parent[v] in T.parent]
    other = sorted((e for e in box_edges(2) if e not in T.in_tree), key=lambda e: max(T.depth[u] * -1 for u in ends(e)))
    edges = tree_edges + other
    index = {e: i for i, e in enumerate(box_edges(3))}
    mats = {}
    for key, wrong in (("right", False), ("wrong", True)):
        img = images(T, edges, wrong=wrong)
        gens = [img[e][0] for e in edges] + [img[e][1] for e in edges]
        mats[key] = [[anti(p, q) for q in gens] for p in gens]
    img = images(T, edges)
    # supports of the images, columns: the edges themselves, then the other edges that occur
    used = sorted(set().union(*[img[e][0][0] | img[e][0][1] for e in edges]) - set(edges))
    cols = edges + used
    mats["support"] = [[int(f in img[e][0][0] | img[e][0][1]) for f in cols] for e in edges]
    mats["n_tree"], mats["n_other"], mats["n_outside"] = len(tree_edges), len(other), len(used)
    out["matrices"] = mats

    # ---- pictures of the three trees ----
    pics = {}
    for name, T in three_trees(13, 13, 3).items():
        segs = []
        for e, v in T.in_tree.items():
            a, b = ends(e)
            if max(abs(c) for c in a + b) <= 13:
                segs.append([a[0], a[1], b[0], b[1], T.size[v]])
        pics[name] = segs
    out["pictures"] = pics

    # ---- the graph Gamma_T on a small window ----
    gam = {}
    for name, T in three_trees(13, 13, 3).items():
        if name == "rings":
            continue
        edges = box_edges(3)
        inside = set(edges)
        links, outside = set(), 0
        for e in edges:
            s = T.cut(T.in_tree[e]) if e in T.in_tree else T.cycle(e)
            for f in s - {e}:
                if f in inside:
                    links.add(tuple(sorted((e, f))))
                else:
                    outside += 1
        gam[name] = {"tree": [list(e) for e in edges if e in T.in_tree],
                     "other": [list(e) for e in edges if e not in T.in_tree],
                     "links": [[list(midpoint(a)), list(midpoint(b)), list(a), list(b)] for a, b in sorted(links)],
                     "outside": outside}
    out["gamma"] = gam

    # ---- ranges r(e) and degrees of Gamma_T ----
    big = 121
    ms = [1, 2, 3, 4, 6, 8, 10, 13, 16, 20, 25, 30, 35, 40, 50, 60, 70, 80, 95, 110, 121]
    trees = {"spiral": [Tree(spiral(big + 1))],
             "rings": [Tree(rings(big + 1, s)) for s in (1, 2, 3, 4, 5)],
             "nested": [Tree(nested(5))]}
    stats, heat, sp_points = {}, {}, []
    wanted = box_edges(big)
    for name, lst in trees.items():
        acc = []
        for k, T in enumerate(lst):
            r, deg, lvl = {}, {}, {}
            for e, _, s in T.supports(wanted):
                r[e] = radius(e, s)
                deg[e] = len(s) - 1
                lvl[e] = max(abs(c) for u in ends(e) for c in u)
            rows = []
            for m in ms:
                sel = [e for e in wanted if lvl[e] <= m]
                rr = sorted(r[e] for e in sel)
                dd = sorted(deg[e] for e in sel)
                rows.append({"m": m, "edges": len(sel), "mean_r": sum(rr) / len(rr), "median_r": rr[len(rr) // 2],
                             "max_r": rr[-1], "mean_deg": sum(dd) / len(dd), "max_deg": dd[-1]})
            acc.append(rows)
            if k == 0:
                dd = sorted(deg.values())
                vals = sorted(set(dd))
                import bisect
                ccdf = [[v, (len(dd) - bisect.bisect_left(dd, v)) / len(dd)] for v in vals]
                stats.setdefault("ccdf", {})[name] = ccdf[:: max(1, len(ccdf) // 300)] + [ccdf[-1]]
                heat[name] = [[*midpoint(e), r[e]] for e in wanted if lvl[e] <= 40]
                if name == "spiral":
                    # edges in [-60, 60]^2 with their lower bound and the upper bound 2m of the paper
                    step = {v: i for i, v in enumerate(path_of(T))}
                    viol_up = viol_low = 0
                    for e in wanted:
                        if lvl[e] > 120:
                            continue
                        a, b = ends(e)
                        k_ = step[a] if e in T.in_tree and T.in_tree[e] == a else (
                            step[b] if e in T.in_tree else max(step[a], step[b]))
                        mm = int(k_ ** 0.5) + 1
                        while (mm - 1) ** 2 > k_:
                            mm -= 1
                        assert (mm - 1) ** 2 <= k_ < mm ** 2
                        c = lvl[e]
                        viol_up += r[e] > 2 * mm
                        viol_low += r[e] < c - 2
                        if lvl[e] <= 40:
                            sp_points.append([c, r[e], 2 * mm, int(e in T.in_tree)])
                    stats["spiral_bounds"] = {"edges": sum(1 for e in wanted if lvl[e] <= 120),
                                              "above_2m": viol_up, "below_c_minus_2": viol_low}
        stats[name] = acc
        print(name, "done", round(time.time() - t0, 1), flush=True)
    out["range"] = stats
    out["heat"] = heat
    out["spiral_points"] = sp_points

    # ---- translations: how often alpha(T_h sz_e) differs from T_h alpha(sz_e) ----
    win, shift_max = 27, 18
    trans = {}
    for name, T in three_trees(60, 60, 5).items():
        base = box_edges(win + shift_max)
        sup = {e: (k, frozenset(s)) for e, k, s in T.supports(base)}
        sel = box_edges(win)
        grid = [[moved(sup, sel, hx, hy) / len(sel) for hy in range(-shift_max, shift_max + 1)]
                for hx in range(-shift_max, shift_max + 1)]
        nonzero = [grid[i][j] for i in range(2 * shift_max + 1) for j in range(2 * shift_max + 1)
                   if (i, j) != (shift_max, shift_max)]
        trans[name] = {"grid": grid, "edges": len(sel), "min_nonzero_shift": min(nonzero)}
        print("translations", name, min(nonzero), round(time.time() - t0, 1), flush=True)
    # control: a controlled-Z layer on a graph that is invariant under translations commutes with all of them
    sel = box_edges(win)
    layer = {(x, y, a): ("XZ", frozenset([(x, y, a), (x, y, 1 - a)])) for x, y, a in box_edges(win + shift_max)}
    trans["invariant_layer_control"] = sum(moved(layer, sel, hx, hy) for hx in range(-3, 4) for hy in range(-3, 4))
    assert trans["invariant_layer_control"] == 0
    trans["window"], trans["shift_max"] = win, shift_max
    out["translations"] = trans

    os.makedirs(DATA, exist_ok=True)
    with open(os.path.join(DATA, "trees.json"), "w") as f:
        json.dump(out, f, separators=(",", ":"))
    for name in checks:
        print(name, checks[name])
    print("spiral bounds", stats["spiral_bounds"])
    for name in ("spiral", "rings", "nested"):
        print(name, "mean r by m", [(row["m"], round(row["mean_r"], 2)) for row in stats[name][0]])
    print("all checks passed", round(time.time() - t0, 1), "s")


def moved(sup, edges, hx, hy):
    """Number of edges e for which the image at e + (hx, hy) is not the translate of the image at e."""
    differ = 0
    for e in edges:
        k, s = sup[e]
        k2, s2 = sup[(e[0] + hx, e[1] + hy, e[2])]
        if k != k2 or len(s) != len(s2) or any((f[0] + hx, f[1] + hy, f[2]) not in s2 for f in s):
            differ += 1
    return differ


def path_of(T):
    """The vertices of a spiral tree in the order of the path."""
    start = (0, 0)
    out = [start]
    while T.parent.get(out[-1]) in T.parent:
        out.append(T.parent[out[-1]])
    return out


if __name__ == "__main__":
    run()
