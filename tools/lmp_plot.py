"""Plot the LMP graph of a lyapclass_point CSV (angles in radians)."""
import argparse

import numpy as np
from scipy.spatial import cKDTree


def neighbours(table, radius):
    names = table.dtype.names
    coords = [key for key in names if key.startswith("x_")]
    vectors = [key for key in names if key.startswith("ess_")]
    if not coords or not vectors or len(vectors) % len(coords):
        raise ValueError("expected x_i and ess_j_i columns")
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("radius must be finite and positive")
    x = np.column_stack([table[key] for key in coords])
    v = np.column_stack([table[key] for key in vectors])
    v = v.reshape(len(x), -1, len(coords)).transpose(0, 2, 1)
    if not np.isfinite(v).all() or np.any(np.linalg.matrix_rank(v) < v.shape[2]):
        raise ValueError("invalid or rank-deficient stable field")
    basis = np.linalg.qr(v)[0]
    tree = cKDTree(x)
    for i, point in enumerate(x):
        j = np.asarray(tree.query_ball_point(point, radius))
        j = j[j > i]
        if not len(j):
            continue
        overlap = basis[i].T @ basis[j]
        # Largest principal angle. For lines this is acos(abs(dot)).
        cosine = np.linalg.svd(overlap, compute_uv=False)[:, -1]
        yield np.linalg.norm(x[j]-point, axis=1), np.arccos(np.clip(cosine, 0, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    parser.add_argument("-r", "--radius", required=True, type=float)
    parser.add_argument("-o", "--output", default="lmp.png")
    args = parser.parse_args()
    import matplotlib.pyplot as plt

    data = np.genfromtxt(args.csv, delimiter=",", names=True, ndmin=1)
    fig, ax = plt.subplots(figsize=(8, 5))
    pairs = []
    count = 0
    for distance, angle in neighbours(data, args.radius):
        pairs.append(np.column_stack((distance, angle)))
        count += len(angle)
        if count >= 50000:
            ax.scatter(*np.concatenate(pairs).T, s=1, alpha=.25, color="#126782")
            pairs.clear()
            count = 0
    if pairs:
        ax.scatter(*np.concatenate(pairs).T, s=1, alpha=.25, color="#126782")
    if not ax.collections:
        parser.error("no neighbours within radius")
    ax.set(xlabel="State distance", ylabel="Stable subspace angle (rad)",
           xlim=(0, args.radius), ylim=(0, np.pi/2), title="LMP graph")
    fig.tight_layout()
    fig.savefig(args.output, dpi=180)


if __name__ == "__main__":
    main()
