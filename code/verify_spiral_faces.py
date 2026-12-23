"""Exact check of the chain of faces along the square spiral."""

path = [(0, 0)]
dx, dy, n = 1, 0, 1
while len(path) < 4000:
    for _ in range(2):
        for _ in range(n):
            x, y = path[-1]
            path.append((x + dx, y + dy))
        dx, dy = -dy, dx
    n += 1
position = {v: k for k, v in enumerate(path)}


def off_tree(face):
    """The edges of the unit square with lower left corner `face` that are not on the spiral, by their later ends."""
    x, y = face
    q = [(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)]
    pairs = [sorted((position[q[i]], position[q[(i + 1) % 4]])) for i in range(4)]
    return sorted((j, i) for i, j in pairs if j != i + 1)


R = 20
box = [(x, y) for x in range(-R, R) for y in range(-R, R)]
faces = {f: off_tree(f) for f in box}

# the edges g_1, g_2, ... outside the spiral, ordered by their later ends
edges = sorted({g for gs in faces.values() for g in gs})
assert len({j for j, _ in edges}) == len(edges), "two edges with the same later end"
index = {g: k for k, g in enumerate(edges, 1)}

first = [f for f in box if len(faces[f]) == 1]
assert len(first) == 1 and index[faces[first[0]][0]] == 1

# only the faces inside a completed square are compared with the enumeration
inside = [f for f in box if max(j for j, _ in faces[f]) < (2 * R - 1) ** 2]
labels = set()
for f in inside:
    gs = [index[g] for g in faces[f]]
    if len(gs) == 1:
        labels.add(1)
    else:
        assert len(gs) == 2 and gs[1] == gs[0] + 1, (f, gs)
        labels.add(gs[1])
assert labels == set(range(1, len(inside) + 1))
print(f"{len(inside)} faces: the first has only g_1 outside the spiral, the j-th has exactly g_(j-1) and g_j")
print("all checks passed")
