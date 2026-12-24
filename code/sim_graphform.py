"""Graph forms of random stabilizer states on square windows. Writes data/graphform.json.

A state on w x w qubits is obtained from the product state with stabilizers sz_e by a circuit of uniformly random
two-qubit Clifford gates on neighbouring qubits. The algorithm of the lemma on maximal commuting sets then gives
the local basis and the graph. Exact checks: the generators of the graph form commute with the stabilizer set,
generate it, and the graph is symmetric. Control: after one edge of the graph is changed the check must fail.
"""
import json
import os
import random
import time

from gf2 import anti, bits, brickwork, check_graph_form, graph_form, grid_layers

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")


def one(w, depth, seed):
    rng = random.Random(1000 * w + 10 * depth + seed)
    n = w * w
    U = brickwork(n, grid_layers(w), depth, rng)
    gens = U[n:]
    lam, gen, nbr, excluded = graph_form(gens, n, rng, lambda a, b: abs(a % w - b % w) + abs(a // w - b // w))
    check_graph_form(gens, n, lam, gen, nbr)
    # control: toggle one edge of the graph in the generators
    e, f = rng.sample(range(n), 2)
    l = lam[f]
    wrong = gen[e] ^ ((l & 1) << f) ^ ((l >> 1) << (n + f))
    caught = any(anti(wrong, g, n) for g in gens)
    assert caught
    deg = [bin(m).count("1") for m in nbr]
    links = [(a, b) for a in range(n) for b in bits(nbr[a]) if a < b]
    length = [abs(a % w - b % w) + abs(a // w - b // w) for a, b in links]
    return {"w": w, "depth": depth, "seed": seed, "edges": len(links), "mean_deg": sum(deg) / n,
            "max_deg": max(deg), "mean_len": sum(length) / max(1, len(length)), "max_len": max(length, default=0),
            "excluded": excluded, "degrees": deg}, (lam, links, gens)


def main():
    t0 = time.time()
    out = {"samples": [], "runs": []}
    for depth in (2, 3, 4, 5):
        stats, (lam, links, _) = one(12, depth, 0)
        out["samples"].append({"w": 12, "depth": depth, "lam": [lam[e] for e in range(144)], "links": links,
                               "excluded": stats["excluded"]})
    for w in (6, 8, 12, 16, 20, 24):
        for depth in (2, 4, 8, 16):
            for seed in range(5 if w <= 16 else 3):
                stats, _ = one(w, depth, seed)
                out["runs"].append(stats)
            last = out["runs"][-1]
            print(w, depth, "mean degree", round(last["mean_deg"], 2), "max", last["max_deg"], "mean length",
                  round(last["mean_len"], 2), "excluded", last["excluded"], round(time.time() - t0, 1), flush=True)
            with open(os.path.join(DATA, "graphform.json"), "w") as f:
                json.dump(out, f, separators=(",", ":"))
    print("all checks passed", len(out["runs"]), "states", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True)
    main()
