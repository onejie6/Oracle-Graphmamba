"""Turn an oracle bone image into its stroke graph and draw it.

    python examples/build_graph.py path/to/oracle.png --out graph.png

Each traced stroke is a node, colored and numbered by its rank in the Fiedler
order; dashed lines join nodes linked by geometric or traversal edges.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.graph_builder import OracleStrokeGraphBuilder  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image")
    parser.add_argument("--out", default="graph.png")
    args = parser.parse_args()

    res = OracleStrokeGraphBuilder().build_from_image(args.image)
    feat, adj, order_pos = res.feat, res.adj > 0, res.order_pos
    n = feat.shape[0]
    print(f"{n} stroke nodes, {int((adj.sum() - n) // 2)} edges")

    img = np.asarray(Image.open(args.image).convert("L"))
    h, w = res.image_shape
    sx, sy = img.shape[1] / w, img.shape[0] / h           # extractor frame -> image pixels
    center = feat[:, 4:6] * [img.shape[1], img.shape[0]]
    rank = np.argsort(np.argsort(order_pos))              # 0 = first node in the Fiedler order
    colors = plt.cm.viridis(rank / max(n - 1, 1))

    fig, axes = plt.subplots(1, 2, figsize=(8, 4.2))
    axes[0].imshow(img, cmap="gray")
    axes[0].set_title("Oracle input")
    ax = axes[1]
    ax.imshow(img, cmap="gray", alpha=0.18)
    for i in range(n):
        for j in range(i + 1, n):
            if adj[i, j]:
                ax.plot(*zip(center[i], center[j]), color="#6c7584", lw=0.8, ls="--", zorder=1)
    for i, stroke in enumerate(res.stroke_points):
        pts = stroke[:, 0, :].astype(float) * [sx, sy]
        ax.plot(pts[:, 0], pts[:, 1], color=colors[i], lw=2.5, zorder=2)
    for i in range(n):
        ax.scatter(*center[i], color=colors[i], s=90, edgecolor="white", linewidth=1.2, zorder=3)
        ax.annotate(str(rank[i]), center[i], ha="center", va="center", fontsize=6.5, color="white", zorder=4)
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, max(n - 1, 1)))
    fig.colorbar(sm, ax=ax, fraction=0.046, label="Fiedler rank")
    ax.set_title("Stroke graph (dashed: edges)")
    for a in axes:
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
