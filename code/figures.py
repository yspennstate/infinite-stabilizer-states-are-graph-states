"""Draws the figures of the section on computations from the files in data/. Writes figs/*.pdf (and a png copy of
each for viewing). Needs numpy and matplotlib."""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch

from lattice import Tree, box_edges, edge, ends, midpoint, nested, rings, spiral, star

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
FIGS = os.path.join(HERE, "..", "figs")

BLUE, ORANGE, AQUA, VIOLET, RED = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647"
INK, MUTED, FAINT = "#191919", "#666666", "#d8d8d8"
SEQ = LinearSegmentedColormap.from_list("blues", ["#eef4fd", "#9cc3f0", "#257de0", "#0b3a75"])
NAMES = {"spiral": "spiral tree", "rings": "ring tree", "nested": "nested tree"}
COLOR = {"spiral": BLUE, "rings": ORANGE, "nested": VIOLET}
MARK = {"spiral": "o", "rings": "s", "nested": "^"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 9, "axes.titlesize": 9,
    "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "text.color": "black",
    "axes.labelcolor": "black", "axes.titlecolor": "black", "axes.edgecolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "xtick.labelcolor": "black", "ytick.labelcolor": "black",
    "axes.linewidth": 0.6, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "legend.frameon": False,
})


def load(name):
    with open(os.path.join(DATA, name)) as f:
        return json.load(f)


def save(fig, name):
    fig.savefig(os.path.join(FIGS, name + ".pdf"), dpi=400, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(os.path.join(FIGS, name + ".png"), dpi=170)
    plt.close(fig)
    print("wrote", name, flush=True)


def bare(ax, h=None):
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if h is not None:
        ax.set_xlim(-h - 0.35, h + 0.35)
        ax.set_ylim(-h - 0.35, h + 0.35)


def segments(ax, edges, **kw):
    ax.add_collection(LineCollection([list(ends(e)) for e in edges], capstyle="round", **kw))


# ---------------------------------------------------------------- 1. the three trees
def fig_trees():
    h = 7
    trees = {"spiral": Tree(spiral(13)), "rings": Tree(rings(13, 1)), "nested": Tree(nested(3))}
    inside = lambda e: max(abs(c) for u in ends(e) for c in u) <= h
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 4.55))
    for j, (name, T) in enumerate(trees.items()):
        tree_edges = [e for e in T.in_tree if inside(e)]
        # a tree edge whose set U_e has a moderate size and lies well inside the window
        cand = [(e, v) for e, v in T.in_tree.items() if 6 <= T.size[v] <= 30
                and all(max(abs(c) for c in u) <= h - 1 for u in T.descendants(v))]
        e, v = max(cand, key=lambda p: (T.size[p[1]] <= 20, T.size[p[1]], -abs(p[1][0]) - abs(p[1][1])))
        ax = axes[0, j]
        segments(ax, box_edges(h), colors=FAINT, linewidths=0.5)
        segments(ax, tree_edges, colors=MUTED, linewidths=1.0)
        segments(ax, [f for f in T.cut(v) if f != e], colors=ORANGE, linewidths=1.6)
        segments(ax, [e], colors=RED, linewidths=2.6)
        U = T.descendants(v)
        ax.plot([u[0] for u in U], [u[1] for u in U], "o", ms=2.6, color=ORANGE, zorder=3)
        ax.set_title(NAMES[name])
        bare(ax, h)
        # an edge outside the tree with a long cycle inside the window
        cand = []
        for f in box_edges(h):
            if f not in T.in_tree:
                C = T.cycle(f)
                if all(inside(g) for g in C) and len(C) <= 40:
                    cand.append((len(C), f, C))
        _, f, C = max(cand, key=lambda t: (t[0], -abs(t[1][0]) - abs(t[1][1])))
        ax = axes[1, j]
        segments(ax, box_edges(h), colors=FAINT, linewidths=0.5)
        segments(ax, tree_edges, colors=MUTED, linewidths=1.0)
        segments(ax, [g for g in C if g != f], colors=VIOLET, linewidths=2.0)
        segments(ax, [f], colors=RED, linewidths=2.6)
        bare(ax, h)
    handles = [Line2D([], [], color=MUTED, lw=1.0, label=r"edges of $T$"),
               Line2D([], [], color=RED, lw=2.6, label=r"the edge $e$"),
               Line2D([], [], color=ORANGE, lw=1.6, marker="o", ms=3, label=r"$U_e$ and $\delta U_e$"),
               Line2D([], [], color=VIOLET, lw=2.0, label=r"$C_e$")]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.035))
    fig.subplots_adjust(wspace=0.04, hspace=0.04)
    save(fig, "trees")


# ---------------------------------------------------------------- 2. the commutation matrices
def fig_checks(d):
    m = d["matrices"]
    n = m["n_tree"] + m["n_other"]
    R, W = np.array(m["right"]), np.array(m["wrong"])
    want = np.zeros((2 * n, 2 * n), int)
    want[:n, n:] = np.eye(n, dtype=int)
    want[n:, :n] = np.eye(n, dtype=int)
    assert (R == want).all()
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.45), gridspec_kw={"width_ratios": [1, 1, 1.0]})
    S = np.array(m["support"])
    axes[0].imshow(S, cmap=ListedColormap(["white", BLUE]), vmin=0, vmax=1, interpolation="none", aspect="auto")
    axes[0].set_title(r"supports of $\alpha_T(\sigma^z_e)$")
    axes[0].set_xlabel("edge in the support")
    axes[0].set_ylabel(r"edge $e$")
    for x in (m["n_tree"], n):
        axes[0].axvline(x - 0.5, color=MUTED, lw=0.6)
    axes[0].axhline(m["n_tree"] - 0.5, color=MUTED, lw=0.6)
    axes[1].imshow(R, cmap=ListedColormap(["white", BLUE]), vmin=0, vmax=1, interpolation="none")
    axes[1].set_title("commutation of the images")
    code = W + 0
    code[(W != want)] = 2
    axes[2].imshow(code, cmap=ListedColormap(["white", BLUE, RED]), vmin=0, vmax=2, interpolation="none")
    axes[2].set_title("altered map")
    for ax in axes[1:]:
        ax.axvline(n - 0.5, color=MUTED, lw=0.6)
        ax.axhline(n - 0.5, color=MUTED, lw=0.6)
        ax.set_xticks([n // 2, n + n // 2], [r"$\sigma^z_f$", r"$\sigma^x_f$"])
        ax.set_yticks([n // 2, n + n // 2], [r"$\sigma^z_e$", r"$\sigma^x_e$"])
        ax.tick_params(length=0)
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    fig.subplots_adjust(wspace=0.28)
    save(fig, "checks")


# ---------------------------------------------------------------- 3. the graph of the circuit
def fig_gamma(d):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.35))
    for ax, name in zip(axes, ("spiral", "nested")):
        g = d["gamma"][name]
        segments(ax, box_edges(3), colors=FAINT, linewidths=0.6)
        # the neighbours of one qubit on an edge of T and of one on an edge of N
        marked = {}
        for key, col in (("tree", BLUE), ("other", ORANGE)):
            aim = (1.5, -1.0) if key == "tree" else (-1.5, 1.0)
            e = min((tuple(e) for e in g[key]),
                    key=lambda e: (abs(midpoint(e)[0] - aim[0]) + abs(midpoint(e)[1] - aim[1]), e))
            marked[midpoint(e)] = col
        for ma, mb, a, b in g["links"]:
            col = marked.get(tuple(ma)) or marked.get(tuple(mb))
            ax.add_patch(FancyArrowPatch(ma, mb, arrowstyle="-", connectionstyle="arc3,rad=0.18",
                                         color=col or INK, lw=1.0 if col else 0.4, alpha=0.95 if col else 0.16,
                                         shrinkA=0, shrinkB=0, zorder=3 if col else 2))
        for q, col in marked.items():
            ax.plot([q[0]], [q[1]], "o", ms=10, mfc="none", mec=col, mew=1.3, zorder=5)
        for key, col, mk, ms in (("tree", BLUE, "o", 4.2), ("other", ORANGE, "s", 4.2)):
            p = [midpoint(tuple(e)) for e in g[key]]
            ax.plot([q[0] for q in p], [q[1] for q in p], mk, ms=ms, color=col, mec="white", mew=0.5, ls="none",
                    zorder=4)
        ax.set_title(NAMES[name])
        bare(ax)
        ax.set_xlim(-3.6, 3.6)
        ax.set_ylim(-3.6, 3.6)
    handles = [Line2D([], [], color=BLUE, marker="o", ls="none", label=r"qubit on an edge of $T$"),
               Line2D([], [], color=ORANGE, marker="s", ls="none", label=r"qubit on an edge of $N=E\setminus T$"),
               Line2D([], [], color=INK, lw=0.6, alpha=0.6, label=r"edge of $\Gamma_T$")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03))
    fig.subplots_adjust(wspace=0.05)
    save(fig, "gamma")


# ---------------------------------------------------------------- 4. degrees of the graph
def fig_degrees(d):
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    for name in ("spiral", "rings", "nested"):
        c = d["range"]["ccdf"][name]
        x = [max(v, 1) for v, _ in c]
        y = [p for _, p in c]
        ax.step(x, y, where="pre", color=COLOR[name], lw=1.6, label=NAMES[name])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$k$")
    ax.set_ylabel(r"fraction of qubits of degree $\geq k$")
    ax.grid(color=FAINT, lw=0.5)
    ax.legend()
    save(fig, "degrees")


# ---------------------------------------------------------------- 5. the range on the spiral
def fig_spiral_range(d):
    pts = np.array(d["spiral_points"])
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    seen = {}
    for c, r, up, t in pts:
        seen[(c, r)] = seen.get((c, r), 0) + 1
    xy = np.array(list(seen))
    ax.plot(xy[:, 0], xy[:, 1], "o", ms=2.2, color=BLUE, mew=0, label=r"$r(e)$")
    cs = np.arange(1, 41)
    hi = [max(up for c, r, up, t in pts if c == k) for k in cs]
    ax.step(cs, hi, where="mid", color=ORANGE, lw=1.6, label=r"largest $2m$ at this $c$")
    ax.plot(cs, np.maximum(cs - 2, 0), color=VIOLET, lw=1.6, ls="--", label=r"$c-2$")
    ax.set_xlabel(r"$c$, largest absolute coordinate of an end of $e$")
    ax.set_ylabel("range")
    ax.set_xlim(0, 41)
    ax.set_ylim(0, None)
    ax.grid(color=FAINT, lw=0.5)
    ax.legend(loc="upper left")
    save(fig, "spiral_range")


# ---------------------------------------------------------------- 6. maps of the range
def fig_heat(d):
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.35))
    top = max(max(r for _, _, r in d["heat"][n]) for n in d["heat"])
    norm = matplotlib.colors.SymLogNorm(linthresh=1, vmin=0, vmax=top, base=2)
    for ax, name in zip(axes, ("spiral", "rings", "nested")):
        a = np.array(d["heat"][name])
        img = np.full((161, 161), np.nan)
        for x, y, r in a:
            img[int(round(2 * y)) + 80, int(round(2 * x)) + 80] = r
        # an edge midpoint colours the four half-integer cells around it
        full = img.copy()
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            shifted = np.roll(np.roll(img, dy, 0), dx, 1)
            full = np.where(np.isnan(full), shifted, full)
        for dy, dx in ((1, 1), (-1, -1), (1, -1), (-1, 1)):
            shifted = np.roll(np.roll(full, dy, 0), dx, 1)
            full = np.where(np.isnan(full), shifted, full)
        im = ax.imshow(full, origin="lower", cmap=SEQ, norm=norm, extent=(-40.25, 40.25, -40.25, 40.25),
                       interpolation="none")
        ax.set_title(NAMES[name])
        ax.set_xticks([-40, 0, 40])
        ax.set_yticks([-40, 0, 40] if ax is axes[0] else [])
        ax.tick_params(length=2)
    ticks = [0] + [2 ** k for k in range(12) if 2 ** k <= top]
    cb = fig.colorbar(im, ax=axes, shrink=0.82, pad=0.02, ticks=ticks)
    cb.ax.set_yticklabels([str(t) for t in ticks])
    cb.set_label(r"$r(e)$")
    cb.ax.minorticks_off()
    save(fig, "range_maps")


# ---------------------------------------------------------------- 7. averages of the range
def fig_mean_range(d):
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    for name in ("spiral", "rings", "nested"):
        runs = d["range"][name]
        for k, rows in enumerate(runs):
            ax.plot([r["m"] for r in rows], [r["mean_r"] for r in rows], color=COLOR[name],
                    marker=MARK[name], ms=3, lw=1.4 if k == 0 else 0.6, alpha=1 if k == 0 else 0.6,
                    label=NAMES[name] if k == 0 else None)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$s$")
    ax.set_ylabel(r"average of $r(e)$ over the edges in $[-s,s]^2$")
    ax.grid(color=FAINT, lw=0.5)
    ax.legend()
    save(fig, "mean_range")


# ---------------------------------------------------------------- 8. translations
def fig_translations(d):
    t = d["translations"]
    s = t["shift_max"]
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.35))
    for ax, name in zip(axes, ("spiral", "rings", "nested")):
        g = np.array(t[name]["grid"]).T
        im = ax.imshow(g, origin="lower", cmap=SEQ, vmin=0, vmax=1, extent=(-s - 0.5, s + 0.5, -s - 0.5, s + 0.5),
                       interpolation="none")
        ax.set_title(NAMES[name])
        ax.set_xticks([-18, -9, 0, 9, 18])
        ax.set_yticks([-18, -9, 0, 9, 18] if ax is axes[0] else [])
        ax.set_xlabel(r"$h_1$")
        ax.tick_params(length=2)
    axes[0].set_ylabel(r"$h_2$")
    cb = fig.colorbar(im, ax=axes, shrink=0.82, pad=0.02)
    cb.set_label("fraction of edges")
    save(fig, "translations")


# ---------------------------------------------------------------- 9. graph forms of random states
def fig_states(g):
    fig, axes = plt.subplots(2, 2, figsize=(5.6, 5.85))
    for ax, s in zip(axes.flat, g["samples"]):
        w = s["w"]
        pos = [(i % w, i // w) for i in range(w * w)]
        segs = []
        for a, b in s["links"]:
            p, q = pos[a], pos[b]
            dx, dy = q[0] - p[0], q[1] - p[1]
            if math.gcd(abs(dx), abs(dy)) > 1:   # the segment passes through a third qubit: bow it
                c = ((p[0] + q[0]) / 2 - 0.22 * dy, (p[1] + q[1]) / 2 + 0.22 * dx)
                segs.append([tuple((1 - t) ** 2 * p[k] + 2 * t * (1 - t) * c[k] + t * t * q[k] for k in (0, 1))
                             for t in np.linspace(0, 1, 24)])
            else:
                segs.append([p, q])
        alpha = min(0.8, max(0.08, 120 / max(1, len(segs))))
        ax.add_collection(LineCollection(segs, colors=INK, linewidths=0.45, alpha=alpha))
        for val, col, mk in ((1, BLUE, "o"), (2, ORANGE, "s"), (3, VIOLET, "D")):
            p = [pos[i] for i in range(w * w) if s["lam"][i] == val]
            ax.plot([q[0] for q in p], [q[1] for q in p], mk, color=col, ms=3.6 if val < 3 else 3.2, ls="none",
                    mec="white", mew=0.4, zorder=3)
        ax.set_title("circuit depth %d: %d edges" % (s["depth"], len(s["links"])))
        bare(ax)
        ax.set_xlim(-0.6, w - 0.4)
        ax.set_ylim(-0.6, w - 0.4)
    handles = [Line2D([], [], color=c, marker=m, ls="none", label=l) for c, m, l in
               ((BLUE, "o", r"$\lambda(e)=\sigma^x_e$"), (ORANGE, "s", r"$\lambda(e)=\sigma^z_e$"),
                (VIOLET, "D", r"$\lambda(e)=\sigma^x_e\sigma^z_e$"))]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(wspace=0.04, hspace=0.12, bottom=0.07)
    save(fig, "states")


# ---------------------------------------------------------------- 10. statistics of the graph forms
def fig_state_stats(g):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.7))
    for depth, col, mk in ((2, BLUE, "o"), (4, ORANGE, "s"), (8, AQUA, "^"), (16, VIOLET, "D")):
        ws = sorted({r["w"] for r in g["runs"]})
        for ax, key in zip(axes, ("mean_deg", "mean_len")):
            y = [np.mean([r[key] for r in g["runs"] if r["w"] == w and r["depth"] == depth]) for w in ws]
            ax.plot(ws, y, marker=mk, color=col, ms=4, lw=1.4, label="depth %d" % depth)
    axes[0].set_ylabel(r"mean degree of $\Gamma$")
    axes[1].set_ylabel(r"mean length of an edge of $\Gamma$")
    for ax in axes:
        ax.set_xlabel("side of the window")
        ax.grid(color=FAINT, lw=0.5)
        ax.set_xticks(sorted({r["w"] for r in g["runs"]}))
    axes[0].set_yscale("log")
    axes[1].set_ylim(0, None)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.17))
    fig.subplots_adjust(wspace=0.3)
    save(fig, "state_stats")


# ---------------------------------------------------------------- 11. the matrix of delta and its two factors
def boxes(ax, cuts, col):
    for lo, hi in zip(cuts, cuts[1:]):
        ax.add_patch(plt.Rectangle((lo - 0.5, lo - 0.5), hi - lo, hi - lo, fill=False, ec=col, lw=0.7))


def fig_blocks(c):
    m = c["sample"]["matrices"]
    fig, axes = plt.subplots(1, 4, figsize=(6.5, 1.85))
    titles = (r"$W$", r"$W_1$", r"$W_2$", r"$H$")
    for ax, key, title in zip(axes, ("W", "W1", "W2", "H"), titles):
        ax.imshow(np.array(m[key]), cmap=ListedColormap(["white", BLUE]), vmin=0, vmax=1, interpolation="none")
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    boxes(axes[1], m["edges1"], RED)
    boxes(axes[2], m["edges2"], RED)
    fig.subplots_adjust(wspace=0.08)
    save(fig, "blocks")


# ---------------------------------------------------------------- 12. the ten graph layers
def fig_layers(c):
    graphs = c["sample"]["graphs"]
    labels = [r"$\Gamma$", r"$Q_1^{-1}$", r"$Q_1$", r"$Q_1^{-1}+Q_2^{-1}$", r"$Q_2$", r"$Q_2^{-1}+Q_3^{-1}$",
              r"$Q_3$", r"$Q_3^{-1}+Q_4^{-1}$", r"$Q_4$", r"$Q_4^{-1}+H$"]
    fig, axes = plt.subplots(2, 5, figsize=(6.5, 2.95))
    for ax, A, lab in zip(axes.flat, graphs, labels):
        ax.imshow(np.array(A), cmap=ListedColormap(["white", INK]), vmin=0, vmax=1, interpolation="none")
        ax.set_title(lab)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.subplots_adjust(wspace=0.08, hspace=0.25)
    save(fig, "layers")


# ---------------------------------------------------------------- 13. size of the layers
def fig_layer_counts(c):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6))
    ns = sorted({r["n"] for r in c["runs"]})
    for depth, col, mk in ((1, BLUE, "o"), (2, ORANGE, "s"), (4, AQUA, "^"), (8, VIOLET, "D")):
        sel = [[r for r in c["runs"] if r["n"] == n and r["depth"] == depth] for n in ns]
        axes[0].plot(ns, [np.mean([sum(r["graph_edges"]) / r["n"] for r in s]) for s in sel], marker=mk, color=col,
                     ms=4, lw=1.4, label="depth %d" % depth)
        axes[1].plot(ns, [np.mean([max(r["blocks"]) for r in s]) for s in sel], marker=mk, color=col, ms=4,
                     lw=1.4, label="depth %d" % depth)
    axes[0].set_ylabel("edges of the ten graphs per qubit")
    axes[1].set_ylabel("size of the largest block")
    for ax in axes:
        ax.set_xlabel(r"number of qubits $n$")
        ax.set_xticks(ns)
        ax.grid(color=FAINT, lw=0.5)
        ax.set_ylim(0, None)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.17))
    fig.subplots_adjust(wspace=0.3)
    save(fig, "layer_counts")


if __name__ == "__main__":
    os.makedirs(FIGS, exist_ok=True)
    d = load("trees.json")
    fig_trees()
    fig_checks(d)
    fig_gamma(d)
    fig_degrees(d)
    fig_spiral_range(d)
    fig_heat(d)
    fig_mean_range(d)
    fig_translations(d)
    g = load("graphform.json")
    fig_states(g)
    fig_state_stats(g)
    c = load("clifford.json")
    fig_blocks(c)
    fig_layers(c)
    fig_layer_counts(c)
