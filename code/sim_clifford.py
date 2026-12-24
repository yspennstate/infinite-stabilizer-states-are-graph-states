"""The factorization of a Clifford automorphism into layers, on chains of qubits. Writes data/clifford.json.

gamma is the action of a brickwork circuit of uniformly random two-qubit Clifford gates. The steps of the proof give
gamma = kappa c_Gamma h_E delta, the factorization W = W1 W2 of the matrix of delta into block diagonal matrices,
the four symmetric matrices and the nine layers. The product of the ten graph layers and eleven qubit-local layers
is then formed from the layers themselves and compared with gamma, entry by entry. Control: without the matrix H
in the last layer the product must differ from gamma.
"""
import json
import os
import random
import time

from gf2 import bits, brickwork, chain_layers, check_graph_form, graph_form, parity, rank, solve

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")


# ---- matrices as lists of columns ----
def apply(A, v):
    out = 0
    for i in bits(v):
        out ^= A[i]
    return out


def mul(A, B):
    return [apply(A, c) for c in B]


def eye(n):
    return [1 << i for i in range(n)]


def transpose(A, n):
    out = [0] * n
    for j, c in enumerate(A):
        for i in bits(c):
            out[i] |= 1 << j
    return out


def add(A, B):
    return [a ^ b for a, b in zip(A, B)]


def inverse(A):
    n = len(A)
    rows = transpose(A, n)
    aug = [(rows[i] | (1 << (n + i))) for i in range(n)]
    for col in range(n):
        p = next((i for i in range(col, n) if aug[i] >> col & 1), None)
        if p is None:
            return None
        aug[col], aug[p] = aug[p], aug[col]
        for i in range(n):
            if i != col and aug[i] >> col & 1:
                aug[i] ^= aug[col]
    inv_rows = [a >> n for a in aug]
    out = transpose(inv_rows, n)
    assert mul(A, out) == eye(n)
    return out


def two_factors(W):
    """The cuts n_k and the factor W1 of the window argument."""
    n, M = len(W), inverse(W)
    Wt, Mt = transpose(W, n), transpose(M, n)
    cuts = [0, 1]
    while cuts[-1] < n:
        k = cuts[-1]
        reach = max(c.bit_length() for A in (W, M, Wt, Mt) for c in A[:k])
        cuts.append(min(n, max(k + 1, reach)))
    while len(cuts) % 2 == 0:
        cuts.append(n)
    W1 = []
    for k in range(1, len(cuts) - 1, 2):
        lo, mid, hi = cuts[k - 1], cuts[k], cuts[k + 1]
        low, high = (1 << lo) - 1, (1 << hi) - 1
        assert all(c >> hi == 0 for c in W[:mid]) and all(c & low == 0 for c in W[mid:])
        X = basis([c & ~low for c in W[:mid]])
        Y = basis([c & high for c in W[mid:]])
        assert len(X) == mid - lo and len(Y) == hi - mid and rank(X + Y) == hi - lo
        W1 += X + Y
    return cuts, W1


def basis(vectors):
    piv = {}
    for v in vectors:
        while v:
            h = v.bit_length() - 1
            if h not in piv:
                piv[h] = v
                break
            v ^= piv[h]
    return list(piv.values())


def blocks(A, edges):
    """The diagonal blocks of A for the intervals with these end points; A must be block diagonal."""
    out = []
    for lo, hi in zip(edges, edges[1:]):
        mask = ((1 << hi) - 1) ^ ((1 << lo) - 1)
        assert all(c & ~mask == 0 for c in A[lo:hi]), "not block diagonal"
        out.append([c >> lo for c in A[lo:hi]])
    return out


def block_diagonal(bl):
    out, s = [], 0
    for b in bl:
        out += [c << s for c in b]
        s += len(b)
    return out


def symmetric_pair(N, rng):
    """N = Q1 Q2^{-1} with Q1, Q2 symmetric and invertible: Q2 solves N Q2 = (N Q2)^T."""
    m = len(N)
    index, k = {}, 0
    for i in range(m):
        for j in range(i, m):
            index[i, j] = index[j, i] = k
            k += 1
    Nrows = transpose(N, m)
    rows = []
    for r in range(m):
        for s in range(r + 1, m):
            row = 0
            for t in bits(Nrows[r]):
                row ^= 1 << index[t, s]
            for t in bits(Nrows[s]):
                row ^= 1 << index[t, r]
            rows.append(row)
    piv = {}
    for row in rows:
        while row:
            h = row.bit_length() - 1
            if h not in piv:
                piv[h] = row
                break
            row ^= piv[h]
    free = [t for t in range(k) if t not in piv]
    order = sorted(piv)
    for _ in range(10000):
        x = 0
        for t in free:
            x |= rng.getrandbits(1) << t
        for p in order:
            if parity(piv[p] & x):
                x |= 1 << p
        Q = [0] * m
        for i in range(m):
            for j in range(m):
                if x >> index[i, j] & 1:
                    Q[j] |= 1 << i
        inv = inverse(Q)
        if inv:
            Q1 = mul(N, Q)
            assert Q1 == transpose(Q1, m) and Q == transpose(Q, m) and mul(Q1, inv) == N
            return Q1, Q
    raise AssertionError("no invertible symmetric solution found")


# ---- Clifford actions on n qubits: lists of 2n images ----
def h_layer(n):
    return [1 << (n + i) for i in range(n)] + [1 << i for i in range(n)]


def graph_layer(nbr, n):
    return [(1 << i) | (nbr[i] << n) for i in range(n)] + [1 << (n + i) for i in range(n)]


def phase_layer(diag, n):
    return [(1 << i) | ((diag >> i & 1) << (n + i)) for i in range(n)] + [1 << (n + i) for i in range(n)]


def local_layer(images, n):
    """images[i] = (image of sx_i, image of sz_i), each 1 = X, 2 = Z, 3 = Y."""
    put = lambda v, i: ((v & 1) << i) | ((v >> 1) << (n + i))
    return [put(images[i][0], i) for i in range(n)] + [put(images[i][1], i) for i in range(n)]


def pipeline(n, depth, seed, keep=False):
    rng = random.Random(7919 * n + 13 * depth + seed)
    gamma = brickwork(n, chain_layers(n), depth, rng)
    gens = gamma[n:]
    lam, S, nbr, excluded = graph_form(gens, n, rng, lambda a, b: abs(a - b))
    check_graph_form(gens, n, lam, S, nbr)
    entry = lambda s, f: (s >> f & 1) | (s >> (n + f) & 1) << 1
    kappa = local_layer([(entry(S[i], i), lam[i]) for i in range(n)], n)
    H_E, C = h_layer(n), graph_layer(nbr, n)
    alpha = mul(kappa, mul(C, H_E))
    delta = mul(inverse(alpha), gamma)
    low = (1 << n) - 1
    assert all(v & low == 0 for v in delta[n:])                     # delta preserves the strings Z_L
    W = [delta[i] & low for i in range(n)]
    R = [delta[i] >> n for i in range(n)]
    M = [delta[n + i] >> n for i in range(n)]
    assert mul(transpose(W, n), M) == eye(n)
    H = mul(transpose(W, n), R)
    assert H == transpose(H, n)
    cuts, W1 = two_factors(W)
    W2 = mul(inverse(W1), W)
    edges1 = sorted(set(cuts[0::2]))
    edges2 = sorted(set([0] + cuts[1::2] + [n]))
    pairs1 = [symmetric_pair(b, rng) for b in blocks(W1, edges1)]
    pairs2 = [symmetric_pair(b, rng) for b in blocks(W2, edges2)]
    Q = [block_diagonal([p[k] for p in pr]) for pr in (pairs1, pairs2) for k in (0, 1)]
    inv = [inverse(q) for q in Q]

    def product(H_last):
        # the factors from left to right, as in the formula with nine layers; "u" acts by L -> L + RK
        word = [("u", inv[0]), ("l", Q[0]), ("u", add(inv[0], inv[1])), ("l", Q[1]), ("u", add(inv[1], inv[2])),
                ("l", Q[2]), ("u", add(inv[2], inv[3])), ("l", Q[3]), ("u", add(inv[3], H_last))]
        layers = [kappa, C, H_E]
        for kind, Rm in word:
            assert Rm == transpose(Rm, n)
            diag = sum((Rm[i] >> i & 1) << i for i in range(n))
            graph = [Rm[i] & ~(1 << i) for i in range(n)]
            step = [graph_layer(graph, n), phase_layer(diag, n)]
            layers += step if kind == "u" else [H_E] + step + [H_E]
        total = eye(2 * n)
        for layer in layers:
            total = mul(total, layer)
        return total, [nbr] + [[Rm[i] & ~(1 << i) for i in range(n)] for _, Rm in word]

    total, graphs = product(H)
    assert total == gamma, "the layers do not give gamma"
    control = product([0] * n)[0]
    differ = sum(a != b for a, b in zip(control, gamma))
    assert (differ > 0) == any(H)
    links = [sum(bin(m).count("1") for m in g) // 2 for g in graphs]
    res = {"n": n, "depth": depth, "seed": seed, "graph_edges": links, "control_images_wrong": differ,
           "blocks": [b - a for a, b in zip(edges1, edges1[1:])] + [b - a for a, b in zip(edges2, edges2[1:])],
           "cuts": cuts, "excluded": excluded}
    if keep:
        dense = lambda A: [[A[j] >> i & 1 for j in range(n)] for i in range(n)]
        res["matrices"] = {"W": dense(W), "W1": dense(W1), "W2": dense(W2), "H": dense(H),
                           "edges1": edges1, "edges2": edges2}
        res["graphs"] = [dense(g) for g in graphs]
    return res


def main():
    t0 = time.time()
    out = {"sample": pipeline(48, 4, 1, keep=True), "runs": []}
    print("sample", out["sample"]["graph_edges"], out["sample"]["blocks"], flush=True)
    for n in (16, 32, 64, 96, 128):
        for depth in (1, 2, 4, 8):
            for seed in range(5):
                out["runs"].append(pipeline(n, depth, seed))
            r = out["runs"][-1]
            print(n, depth, r["graph_edges"], "largest block", max(r["blocks"]), round(time.time() - t0, 1), flush=True)
            with open(os.path.join(DATA, "clifford.json"), "w") as f:
                json.dump(out, f, separators=(",", ":"))
    print("all checks passed", len(out["runs"]) + 1, "circuits", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True)
    main()
