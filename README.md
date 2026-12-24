# Infinite Stabilizer States, Clifford Automorphisms and the C\*-Diagonal of the Toric Code

Yitzchak Shmalo

We prove that every stabilizer state on countably many qubits is the graph state of a locally finite graph, up to a
Clifford operation on each qubit, and that every Clifford automorphism of the CAR algebra is a composition of at most ten
layers of commuting controlled-Z gates, of possibly unbounded range, and eleven layers of one-qubit Clifford
operations. This answers the first two open questions in Cleve's lecture notes on infinite stabilizer states. The toric
code on the plane is an explicit example. Polo Ojito and Prodan proved that its star and face operators generate a
C\*-diagonal equivalent to the canonical one, and wrote that finding the explicit equivalence remains an open problem. We
write one down for every spanning tree of the square lattice in which the removal of any edge leaves a finite component.
The construction works on every infinite, connected, locally finite graph with one end, and only on those. On the lattice
no automorphism that implements the equivalence has bounded range, even approximately, or commutes with the
translations.

## Files

- `main-v2.pdf`, `main-v2.tex`: the current edition (37 pages), with a section of computations and figures and a linked
  table of notation; `main-v2.notation.json` is that table in machine-readable form.
- `data/`, `figs/`: the saved outputs and figures of the computations; `code/README.md` says which program writes which.
- `main.pdf`, `main.tex`: the first edition (30 pages).
- `glyphtounicode.tex`: used by the LaTeX sources.
- `main.notation.json`: the notation table in machine-readable form.
- `code/`: five scripts that check the constructions on finite examples in exact arithmetic, with their saved outputs.
  They use only the Python standard library, for example `python code/verify_graph_form.py`.

## Archived copy

Zenodo (current edition): https://doi.org/10.5281/zenodo.25595402
