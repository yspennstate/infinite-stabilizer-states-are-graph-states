"""Finite checks of the factorization of a Clifford automorphism into layers, over the field with two elements.

Matrices are lists of columns; a column is an integer whose bit i is the entry in row i.
"""
import random


def mul(A, B):
    out = []
    for c in B:
        v, i = 0, 0
        while c:
            if c & 1:
                v ^= A[i]
            c >>= 1
            i += 1
        out.append(v)
    return out


def eye(n):
    return [1 << i for i in range(n)]


def transpose(A, n):
    return [sum(((A[j] >> i) & 1) << j for j in range(n)) for i in range(n)]


def inverse(A):
    n = len(A)
    A, B = A[:], eye(n)
    for r in range(n):
        p = next((j for j in range(r, n) if A[j] >> r & 1), None)
        if p is None:
            return None
        A[r], A[p], B[r], B[p] = A[p], A[r], B[p], B[r]
        for j in range(n):
            if j != r and A[j] >> r & 1:
                A[j] ^= A[r]
                B[j] ^= B[r]
    return B


def add(A, B):
    return [a ^ b for a, b in zip(A, B)]


def random_invertible(n):
    while True:
        A = [random.getrandbits(n) for _ in range(n)]
        if inverse(A):
            return A


def block_diagonal(blocks):
    out, s = [], 0
    for b in blocks:
        out += [c << s for c in b]
        s += len(b)
    return out


def random_blocks(n):
    out, left = [], n
    while left:
        k = min(left, random.randrange(1, 5))
        out.append(random_invertible(k))
        left -= k
    return block_diagonal(out)


def basis_of(vectors):
    piv = {}
    for v in vectors:
        while v:
            h = v.bit_length()
            if h not in piv:
                piv[h] = v
                break
            v ^= piv[h]
    return list(piv.values())


def extend_check(vs, dim):
    return len(basis_of(vs)) == dim


def two_factors(N):
    """The cuts n_k and the factor N1 of the window argument."""
    n, M = len(N), inverse(N)
    Nt, Mt = transpose(N, n), transpose(M, n)
    cuts = [0, 1]
    while cuts[-1] < n:
        k = cuts[-1]
        reach = max(c.bit_length() for A in (N, M, Nt, Mt) for c in A[:k])
        cuts.append(min(n, max(k + 1, reach)))
    while len(cuts) % 2 == 0:
        cuts.append(n)
    N1 = []
    for k in range(1, len(cuts) - 1, 2):
        lo, mid, hi = cuts[k - 1], cuts[k], cuts[k + 1]
        low, high = (1 << lo) - 1, (1 << hi) - 1
        assert all(c >> hi == 0 for c in N[:mid]) and all(c & low == 0 for c in N[mid:])
        A = basis_of([c & ~low for c in N[:mid]])       # N V_k modulo V_{k-1}
        B = basis_of([c & high for c in N[mid:]])       # N V^k modulo V^{k+1}
        assert len(A) == mid - lo and len(B) == hi - mid and extend_check(A + B, hi - lo)
        N1 += A + B
    return cuts, N1


def split(A, edges):
    """Check that A is block diagonal for the intervals with these end points and return the blocks."""
    out = []
    for lo, hi in zip(edges, edges[1:]):
        mask = ((1 << hi) - 1) & ~((1 << lo) - 1)
        assert all(c & ~mask == 0 for c in A[lo:hi]), "not block diagonal"
        out.append([c >> lo for c in A[lo:hi]])
    return out


def symmetric_pair(N):
    """N = Q1 * Q2^{-1} with Q1, Q2 symmetric and invertible: Q2 solves N Q2 = (N Q2)^T."""
    n = len(N)
    index = [(i, j) for i in range(n) for j in range(i, n)]
    Nt = transpose(N, n)
    rows = []
    for r in range(n):
        for s in range(r + 1, n):
            row = 0
            for t, (i, j) in enumerate(index):
                # entry (r, s) of N Q + Q N^T for Q = E_ij + E_ji (or E_ii)
                v = 0
                for a, b in {(i, j), (j, i)}:
                    v ^= (Nt[r] >> a & 1) & (b == s)
                    v ^= (a == r) & (Nt[s] >> b & 1)
                row |= v << t
            rows.append(row)
    piv = {}
    for row in rows:
        for p, q in piv.items():
            if row >> p & 1:
                row ^= q
        if row:
            p = row.bit_length() - 1
            for k in piv:
                if piv[k] >> p & 1:
                    piv[k] ^= row
            piv[p] = row
    free = [t for t in range(len(index)) if t not in piv]
    while True:
        x = sum(random.getrandbits(1) << t for t in free)
        for p, q in piv.items():
            if bin(q & x & ~(1 << p)).count("1") % 2:
                x |= 1 << p
        Q = [0] * n
        for t, (i, j) in enumerate(index):
            if x >> t & 1:
                Q[j] |= 1 << i
                Q[i] |= 1 << j
        inv = inverse(Q)
        if inv:
            Q1 = mul(N, Q)
            assert Q1 == transpose(Q1, n) and Q == transpose(Q, n) and mul(Q1, inv) == N
            return Q1, Q


def main():
    random.seed(20261223)
    n, blocks = 48, 0
    for trial in range(25):
        N = eye(n)
        for _ in range(random.randrange(2, 5)):
            N = mul(N, random_blocks(n))
        cuts, N1 = two_factors(N)
        N2 = mul(inverse(N1), N)
        assert mul(N1, N2) == N
        qs = []
        odd = [0] + cuts[1::2] + ([n] if cuts[1::2][-1] != n else [])
        for F, edges in ((N1, sorted(set(cuts[0::2]))), (N2, sorted(set(odd)))):
            pairs = [symmetric_pair(b) for b in split(F, edges)]
            blocks += len(pairs)
            qs += [block_diagonal([p[0] for p in pairs]), block_diagonal([p[1] for p in pairs])]
        S = [random.getrandbits(n) for _ in range(n)]
        Q = add(S, transpose(S, n))
        Q = [c ^ (random.getrandbits(1) << i) for i, c in enumerate(Q)]
        inv = [inverse(q) for q in qs]
        # u_R: L -> L + R K;  l_R: K -> K + R L;  the merged word u l u l u l u l u, first layer first
        word = [("u", add(Q, inv[3])), ("l", qs[3]), ("u", add(inv[3], inv[2])), ("l", qs[2]),
                ("u", add(inv[2], inv[1])), ("l", qs[1]), ("u", add(inv[1], inv[0])), ("l", qs[0]), ("u", inv[0])]
        M = transpose(inverse(N), n)
        K, L = eye(n) + [0] * n, [0] * n + eye(n)
        K0, L0 = K[:], L[:]
        for kind, R in word:
            assert R == transpose(R, n)
            if kind == "u":
                L = add(L, mul(R, K))
            else:
                K = add(K, mul(R, L))
        assert K == mul(N, K0)
        assert L == mul(M, add(L0, mul(Q, K0)))
    print(f"25 random invertible matrices of size {n}: each a product of two block diagonal matrices, "
          f"{blocks} blocks each a product of two symmetric matrices, nine layers give the symplectic map")
    print("all checks passed")


if __name__ == "__main__":
    main()
