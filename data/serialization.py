from typing import List

import numpy as np


def _connected_components(adj: np.ndarray) -> List[np.ndarray]:
    n = int(adj.shape[0])
    seen = np.zeros(n, dtype=bool)
    components: List[np.ndarray] = []
    binary = np.asarray(adj > 0, dtype=bool)
    np.fill_diagonal(binary, False)

    for start in range(n):
        if seen[start]:
            continue
        stack = [start]
        seen[start] = True
        members = []
        while stack:
            node = stack.pop()
            members.append(node)
            neighbors = np.flatnonzero(binary[node])
            for nxt in neighbors[::-1]:
                nxt = int(nxt)
                if not seen[nxt]:
                    seen[nxt] = True
                    stack.append(nxt)
        components.append(np.asarray(sorted(members), dtype=np.int64))
    return components


def _component_fiedler_order(adj: np.ndarray, coords: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    if nodes.size <= 1:
        return nodes.copy()

    sub = np.asarray(adj[np.ix_(nodes, nodes)] > 0, dtype=np.float64)
    np.fill_diagonal(sub, 0.0)
    degree = sub.sum(axis=1)

    # A degenerate component is resolved geometrically and deterministically.
    if np.count_nonzero(degree) == 0:
        local = np.lexsort((nodes, coords[nodes, 1], coords[nodes, 0]))
        return nodes[local]

    inv_sqrt = np.zeros_like(degree)
    valid = degree > 0
    inv_sqrt[valid] = 1.0 / np.sqrt(degree[valid])
    lap = np.eye(nodes.size, dtype=np.float64) - (
        inv_sqrt[:, None] * sub * inv_sqrt[None, :]
    )
    _, eigvecs = np.linalg.eigh(lap)
    fiedler = eigvecs[:, 1] if nodes.size > 1 else eigvecs[:, 0]

    # Eigenvectors are sign-ambiguous. Canonicalize with the lexicographically
    # first geometric anchor whose entry is nonzero (a zero entry cannot fix the
    # sign), then use geometry and node id as stable tie breaks.
    geometric = np.lexsort((nodes, coords[nodes, 1], coords[nodes, 0]))
    nonzero = geometric[np.abs(fiedler[geometric]) > 1e-12]
    anchor = nonzero[0] if nonzero.size else geometric[0]
    if fiedler[anchor] > 0:
        fiedler = -fiedler
    rounded = np.round(fiedler, decimals=12)
    local = np.lexsort((nodes, coords[nodes, 1], coords[nodes, 0], rounded))
    return nodes[local]


def fiedler_serialization(adj: np.ndarray, coords: np.ndarray) -> np.ndarray:
    """Return a deterministic normalized-Laplacian serialization.

    Disconnected components are ordered by centroid, then serialized by their
    Fiedler vectors. Geometry and original node ids resolve repeated eigenvalues.
    """
    adj = np.asarray(adj, dtype=np.float64)
    coords = np.asarray(coords, dtype=np.float64)
    if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
        raise ValueError("adj must be a square matrix")
    if coords.shape != (adj.shape[0], 2):
        raise ValueError("coords must have shape [num_nodes, 2]")
    if adj.shape[0] == 0:
        return np.zeros((0,), dtype=np.int64)

    components = _connected_components(adj)
    components.sort(
        key=lambda nodes: (
            float(coords[nodes, 0].mean()),
            float(coords[nodes, 1].mean()),
            int(nodes.min()),
        )
    )
    ordered = [_component_fiedler_order(adj, coords, nodes) for nodes in components]
    return np.concatenate(ordered).astype(np.int64, copy=False)
