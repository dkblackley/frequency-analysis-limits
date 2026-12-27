"""Writes ../figures/3d_recon/points_dump.json for spatial_reconstructions.plot_3d_reconstruction.

From a LAMa reconstruction JSON (a list of databases, used as saved: no orientation from the truth), per
record the convex hull of
its positions across all databases gives a hull centroid, a diameter midpoint and the centre of the
smallest enclosing ball (data_loader.min_enclosing_ball, the "Ball" line of plot_convex_mse). What is
written as "centroid_points" (the name plot_3d_reconstruction reads) depends on --points:
    best        hull centroid, diameter midpoint or ball centre, whichever has the lowest MSE (default)
    centroid    hull centroid
    diameter    diameter midpoint
    ball        centre of the smallest enclosing ball
    lowest-cost database 0 of the reconstruction JSON = lowest total error (attacker-side cost)

    python dump_3d_points.py                                   # nh gaussian 30%
    python dump_3d_points.py --points diameter
    python dump_3d_points.py --points ball
    python dump_3d_points.py --points lowest-cost
    python dump_3d_points.py --recon ../databases/16x16x14/nh/limits/nh_beta_p0.3_reconstruction.json
"""
import argparse
import json
import os

import numpy as np
from scipy.spatial import ConvexHull, distance_matrix

from data_loader import min_enclosing_ball


def hull_points(cloud):
    """Hull centroid, diameter midpoint and smallest-enclosing-ball centre of one record's positions over
    all databases (the ball is computed on the hull vertices: same ball as the whole cloud)."""
    u = np.unique(cloud, axis=0)
    verts = u
    if len(u) > cloud.shape[1]:
        try:
            verts = u[ConvexHull(u).vertices]
        except Exception:  # coplanar / collinear positions: use every position
            pass
    centroid = verts.mean(0)
    if len(verts) > 1:
        i, j = np.unravel_index(np.argmax(distance_matrix(verts, verts)), (len(verts),) * 2)
        mid = (verts[i] + verts[j]) / 2.0
    else:
        mid = verts[0]
    ball, _ = min_enclosing_ball(verts)
    return centroid, mid, ball


def dump_3d_points(recon="../databases/16x16x14/nh/limits/nh_gaussian_p0.3_reconstruction.json",
                   out="../figures/3d_recon/points_dump.json", points="best"):
    """Write the JSON plot_3d_reconstruction reads; returns its path."""
    args = argparse.Namespace(recon=recon, out=out, points=points)
    return _dump(args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recon", default="../databases/16x16x14/nh/limits/nh_gaussian_p0.3_reconstruction.json")
    ap.add_argument("--out", default="../figures/3d_recon/points_dump.json")
    ap.add_argument("--points", choices=["best", "centroid", "diameter", "ball", "lowest-cost"], default="best")
    _dump(ap.parse_args())


def _dump(args):
    with open(args.recon) as f:
        data = json.load(f)
    true = np.array([r["true"] for r in data[0]], dtype=float)
    dbs = np.array([[r["reconstructed"] for r in db] for db in data], dtype=float)

    cents, mids, balls = map(np.array, zip(*(hull_points(dbs[:, i]) for i in range(len(true)))))
    d = true.shape[1]
    candidates = {"centroid": cents, "diameter": mids, "ball": balls, "lowest-cost": dbs[0]}
    mse = {k: float(((v - true) ** 2).sum(1).mean() / d) for k, v in candidates.items()}
    choice = args.points if args.points != "best" else min(("centroid", "diameter", "ball"), key=mse.get)
    pts = candidates[choice]
    print(f"{len(dbs)} databases, {len(true)} records; MSE (/dims): centroid {mse['centroid']:.3f}, "
          f"diameter midpoint {mse['diameter']:.3f}, ball centre {mse['ball']:.3f}, lowest-cost DB {mse['lowest-cost']:.3f} -> using {choice}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"true_points": true.tolist(), "centroid_points": pts.tolist(),
                   "method": choice, "mse": mse, "source": args.recon,
                   "num_databases": len(dbs)}, f)
    print("wrote", args.out)
    return args.out


if __name__ == "__main__":
    main()
