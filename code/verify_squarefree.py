"""Finite checks of the graph form for qudits of squarefree dimension d.

A maximal commuting set is reduced modulo every prime divisor q of d, each reduction is brought to graph form with
verify_graph_form.py, and the results are combined by the Chinese remainder theorem.  All arithmetic is exact.
"""
import random

from verify_graph_form import form, graph_form, om, random_lagrangian


def primes(d):
    return [q for q in range(2, d + 1) if d % q == 0 and all(q % r for r in range(2, q))]


def crt(values, d):
    """The number modulo d with the residue values[q] modulo every prime divisor q of d."""
    return sum(v * (d // q) * pow(d // q, -1, q) for q, v in values.items()) % d


def check(d, n):
    sites = list(range(n))
    S = random_lagrangian(n, d, 12 * n)
    assert all(form(s, t, d) == 0 for s in S for t in S)
    lam, gen = {}, {}
    for q in primes(d):
        Sq = [{f: (x % q, z % q) for f, (x, z) in s.items() if (x % q, z % q) != (0, 0)} for s in S]
        dirs = [(1, 0)] + [(a, 1) for a in range(q)]
        lam[q], gen[q], _ = graph_form(lambda N: (Sq, sites), sites, q, dirs, 1)
    L = {e: tuple(crt({q: lam[q][e][i] for q in lam}, d) for i in (0, 1)) for e in sites}
    G = {e: {f: tuple(crt({q: gen[q][e].get(f, (0, 0))[i] for q in gen}, d) for i in (0, 1)) for f in sites}
         for e in sites}
    R = {}
    for e in sites:
        assert all(form(G[e], s, d) == 0 for s in S)          # G[e] belongs to the maximal commuting set
        assert om(L[e], G[e][e], d) == 1
        for f in sites:
            if f != e:
                c = [r for r in range(d) if all((r * L[f][i] - G[e][f][i]) % d == 0 for i in (0, 1))]
                assert len(c) == 1                             # the entry is a multiple of the vector at f
                R[e, f] = c[0]
    assert all(R[e, f] == R[f, e] for e, f in R)
    # The pairing of G[e] at the site f with L[f] is the identity matrix, so the G[e] generate d**n strings,
    # which is the number of elements of a maximal commuting set on n sites.


if __name__ == "__main__":
    random.seed(20261222)
    for d in (6, 10, 15, 30):
        for _ in range(25):
            check(d, random.randrange(1, 7))
        print(f"d={d}: 25 random maximal commuting sets on at most 6 sites, all brought to graph form")
    print("all checks passed")
