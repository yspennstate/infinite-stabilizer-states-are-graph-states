# Programs

All commands are run from this folder with Python 3.

## Checks of the constructions

Standard library only; each program prints its result. Saved outputs are in the files `*_output.txt`.

- `verify_tree_automorphism.py`
- `verify_graph_form.py`
- `verify_squarefree.py`
- `verify_layers.py`
- `verify_spiral_faces.py`

## Computations and figures

Standard library only, except `figures.py`, which needs NumPy and Matplotlib. All arithmetic is over the field with
two elements. The tests of the commutation relations of the automorphisms, of the graph forms and of the product of
layers are also applied to altered objects, which they have to reject. The random choices use fixed seeds.

- `lattice.py`: the square lattice, the spiral, the ring trees and the nested tree.
- `gf2.py`: Pauli strings and Clifford maps as bit vectors.
- `sim_trees.py`: the automorphisms of the three trees, the degrees, the range and the translations.
  Writes `../data/trees.json`.
- `sim_graphform.py`: graph forms of states prepared by random circuits. Writes `../data/graphform.json`.
- `sim_clifford.py`: the decomposition of random circuits into controlled-Z and qubit-local layers.
  Writes `../data/clifford.json`.
- `figures.py`: reads the three data files and writes the figures to `../figs`.

The printed output of the three computations is in `../data/*.out`.
