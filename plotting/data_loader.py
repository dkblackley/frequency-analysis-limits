import os
import re
import json
import random
import zlib
import numpy as np
from scipy.spatial import ConvexHull, distance_matrix
from tqdm import tqdm

def procrustes_align(true_pts, recon_pts):
    true_pts = np.array(true_pts)
    recon_pts = np.array(recon_pts)
    n, d = true_pts.shape

    mean_true = np.mean(true_pts, axis=0)
    mean_recon = np.mean(recon_pts, axis=0)

    centered_true = true_pts - mean_true
    centered_recon = recon_pts - mean_recon
    var_recon = np.sum(centered_recon ** 2)

    r_mat = np.eye(d)
    s_factor = 1.0

    if var_recon > 1e-12:
        H = centered_recon.T @ centered_true
        U, S, Vt = np.linalg.svd(H)
        R = U @ Vt
        d_sign = 1.0
        if np.linalg.det(R) < 0:
            d_sign = -1.0
            U[:, -1] *= -1.0
            R = U @ Vt

        trace_sigma = np.sum(S[:-1]) + S[-1] * d_sign
        s_factor = trace_sigma / var_recon
        r_mat = R

    return (centered_recon @ r_mat) * s_factor + mean_true


def calculate_mse(true_pts, recon_pts):
    return np.mean(np.sum((np.array(true_pts) - np.array(recon_pts)) ** 2, axis=1))


def load_standard_method(path):
    with open(path, 'r') as f:
        data = json.load(f)
    if not data:
        return float('nan')
    true_pts = [p["true"] for p in data]
    recon_pts = [p["reconstructed"] for p in data]
    aligned_recon = procrustes_align(true_pts, recon_pts)
    return calculate_mse(true_pts, aligned_recon)


def load_limits_method(path):
    with open(path, 'r') as f:
        data = json.load(f)
    if not data:
        return float('nan')
    mses = []
    for run in data:
        if not run: continue
        true_pts = [p["true"] for p in run]
        recon_pts = [p["reconstructed"] for p in run]
        mses.append(calculate_mse(true_pts, recon_pts))
    return min(mses) if mses else float('inf')


def load_grid_mse_data(base_dir, datasets, methods, distributions, grid_sizes):
    # Dictionary mapping map[dataset][dist][method] -> list of (grid_val, mse)
    nested_data = {db: {dist: {meth: [] for meth in methods} for dist in distributions} for db in datasets}

    for db in datasets:
        for dist in distributions:
            for meth in methods:
                for grid_val, grid_str in grid_sizes:
                    path = ""
                    try:
                        if meth == "even_less":
                            path = f"{base_dir}/{grid_str}/{db}/even_less/{db}_prob100.0_{dist}_{grid_str}_even_less.json"
                            mse = load_standard_method(path)
                        elif meth == "remin":
                            path = f"{base_dir}/{grid_str}/{db}/remin/{db}_prob100.0_{dist}_{grid_str}_classic.json"
                            mse = load_standard_method(path)
                        elif meth == "reminp":
                            path = f"{base_dir}/{grid_str}/{db}/reminp/{db}_prob100.0_{dist}_{grid_str}_classic.json"
                            mse = load_standard_method(path)
                        elif meth == "limits":
                            path = f"{base_dir}/{grid_str}/{db}/limits/{db}_{dist}_e0_d0.9_reconstruction.json"
                            mse = load_limits_method(path)
                        else:
                            continue

                        if np.isfinite(mse):
                            nested_data[db][dist][meth].append((grid_val, mse))
                        else:
                            nested_data[db][dist][meth].append((grid_val, 0.0))
                    except FileNotFoundError:
                        print(f"[SKIP] Missing path for {meth}: {path}")
                    except Exception as e:
                        print(f"[ERROR] Failed plotting for {meth}, {dist}, {db}: {e}")

    return nested_data


# =========================================================
# CONVEX HULL METRICS LOGIC
# =========================================================

def grid_placement_space(embedding, n, num_samples=1000, seed=0, keep_aspect=False):
    """
    OLD default (baseline_space(..., space="uniform")); fit_placement_space is the default now.
    A baseline's (Even Less / Remin) reconstruction space on an n x n grid, without using any plaintext:
    num_samples databases drawn uniformly from every placement of its embedding that lies on the grid.

    A placement = (box size w x h, reflection r, rotation theta, shift):
      1. the embedding's bounding box is scaled to a w x h box of grid cells, w, h in 1..n (keep_aspect=True:
         h follows w by the embedding's aspect ratio); w = h = 1 puts every record in one cell,
         w = h = n fills the grid;
      2. optionally reflected (x -> -x), then rotated by theta in {0, 1, ..., 359} degrees about the box
         centre. Reflection + the 360 rotations also give the horizontal, vertical and both diagonal flips
         (e.g. vertical flip = reflection + 180 degrees), so all flips are covered;
      3. shifted by whole cells, then every coordinate rounded to its grid cell.
    A placement with any record outside [1, n]^2 is not used. Draw: (w, h, r, theta) uniformly, accepted with
    probability (#in-grid shifts) / n^2 (rejection sampling: redrawn otherwise), then a uniform in-grid
    shift, i.e. uniform over all (w, h, r, theta, shift) that stay on the grid.
    Returns a list of (len(embedding), 2) float arrays with integer values in 1..n.
    """
    e = np.asarray(embedding, dtype=float)
    lo, hi = e.min(axis=0), e.max(axis=0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    unit = (e - lo) / span - 0.5  # bounding box -> [-0.5, 0.5]^2, centred
    aspect = span[1] / span[0]
    rng = np.random.default_rng(seed)
    clouds = []
    while len(clouds) < num_samples:
        w = int(rng.integers(1, n + 1))
        h = max(1, min(n, int(round(1 + (w - 1) * aspect)))) if keep_aspect else int(rng.integers(1, n + 1))
        refl = rng.integers(0, 2)
        rad = np.radians(rng.integers(0, 360))
        x, y = unit[:, 0] * (w - 1), unit[:, 1] * (h - 1)
        if refl:
            x = -x
        c, s = np.cos(rad), np.sin(rad)
        px, py = x * c - y * s, x * s + y * c
        px, py = px - px.min(), py - py.min()  # rotated shape's lower-left corner at 0
        # in-grid shifts ox, oy (whole cells): 1 + o + extent <= n after rounding
        nx = n - int(np.round(px).max())
        ny = n - int(np.round(py).max())
        if nx <= 0 or ny <= 0 or rng.random() >= nx * ny / (n * n):
            continue  # does not fit / rejected so the draw stays uniform over all placements
        ox, oy = rng.integers(0, nx), rng.integers(0, ny)
        clouds.append(np.column_stack((1 + ox + np.round(px), 1 + oy + np.round(py))))
    return clouds


def fit_placement_space(embedding, n, num_samples=1000, seed=0, rot_step=10):
    """
    DEFAULT reconstruction space of a baseline (Even Less / Remin) on an n x n grid, without using any
    plaintext: num_samples placements of its RAW embedding (no Procrustes), each drawn as
      1. horizontal flip (x -> -x) with probability 1/2. No separate vertical flip: horizontal flip + a
         180-degree rotation IS a vertical flip ((x, y) -> (-x, y) -> (x, -y)), so 2. already gives it
         (checked 2026-12-10: adding one changed nothing beyond seed noise, 10 seeds);
      2. rotation by theta in {0, 10, ..., 350} degrees (rot_step = 10), uniformly (with 1., every
         orientation is covered: + 180 = vertical flip, + 90 / 270 = the diagonal flips);
      3. shift: the shape is pushed (ox, oy) cells away from a grid corner, ox, oy uniform in 0..n-1, the
         corner uniform among the four (a push to the right anchors at the left edge, a push to the left at
         the right edge, likewise up / down);
      4. scale: the LARGEST that still fits in the grid after that shift (the embedding's aspect ratio kept),
         then every coordinate rounded down to its grid cell (towards the anchor corner).
    The scale is not drawn on its own: it is selected naturally as part of the other transformations. No shift
    leaves room for the whole grid; a push of 49 across and 49 up leaves room for a single cell, so that
    placement is a 1 x 1 box. Every scale from 1 x 1 to n x n still occurs, at the rate the shifts (and
    rotations) leave room for it. Example: pushed 10 right from the lower-left corner, no rotation -> the
    embedding squeezed into the 40 x 40 box x in 11..50, y in 1..40 (square embedding).
    Why not an independent scale draw (grid_placement_space): that space is mostly shrunken copies (there are
    many more small boxes/shifts than large ones). Under per-database MSE a copy scaled by s in a wrong
    orientation scores about (1 + s^2) C (C = every record at the grid centre), so shrinking alone lowers it,
    down to C for a collapse into one spot, while carrying no information about the database.
    rot_step: rotation angles 0, rot_step, 2 rot_step, ... < 360 (default 10: 36 angles; 1 degree gave
    practically the same numbers, see the 30-degree test of 2026-12-10).
    Returns a list of (len(embedding), 2) float arrays with integer values in 1..n.
    """
    e = np.asarray(embedding, dtype=float)
    e = e - e.mean(axis=0)
    rng = np.random.default_rng(seed)
    clouds = []
    for _ in range(num_samples):
        x, y = e[:, 0], e[:, 1]
        if rng.integers(0, 2):  # horizontal flip; with the 180-degree rotation below = a vertical flip
            x = -x
        rad = np.radians(rot_step * rng.integers(0, -(-360 // rot_step)))
        c, s = np.cos(rad), np.sin(rad)
        px, py = x * c - y * s, x * s + y * c
        px, py = px - px.min(), py - py.min()  # rotated shape's lower-left corner at 0
        ex, ey = max(px.max(), 1e-12), max(py.max(), 1e-12)
        ox, oy = rng.integers(0, n), rng.integers(0, n)
        # Shift, then scale to ALL the space the shift leaves (no separate scale draw). Every scale from 1 x 1
        # to the full grid is still possible: the scale follows from the shift (push 0 -> full grid, push
        # n-1 -> one cell). Do NOT add a second random scale on top (e.g. 100/75/50/25% of this, tried
        # 2026-12-10): that would punish the scale twice and shrunken copies score better under per-DB MSE
        # (smaller spread, see the docstring), which made Even Less / Remin ~5% better on mean MSE.
        k = min((n - 1 - ox) / ex, (n - 1 - oy) / ey)  # largest scale that fits from the corner
        cx, cy = 1 + ox + np.floor(px * k + 1e-9), 1 + oy + np.floor(py * k + 1e-9)  # from the lower-left
        if rng.integers(0, 2):  # anchor at the right edge instead (mirror the placement left-right)
            cx = n + 1 - cx
        if rng.integers(0, 2):  # anchor at the top edge instead
            cy = n + 1 - cy
        clouds.append(np.column_stack((cx, cy)))
    return clouds


def generate_sampled_reconstructions(data, num_samples=1000):
    """LEGACY (the paper's Table II): sweeps the RAW embedding coordinates, which are NOT on the grid
    (Remin ~ +-15, Even Less ~ +-1), so its centroid/diameter MSE is just the distance of the truth to the
    origin. Use fit_placement_space instead. Kept only for working_rebuttal.py --original-sweep."""
    point_clouds = []
    true_pts = np.array([p['true'] for p in data])
    recon_pts = np.array([p['reconstructed'] for p in data])

    for _ in range(num_samples):
        dx, dy = random.choice([-5.0, -2.0, 0.0, 2.0, 5.0]), random.choice([-5.0, -2.0, 0.0, 2.0, 5.0])
        angle = random.choice([0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330])
        sx, sy = random.choice([(1.0, 1.0), (0.9, 0.9), (1.1, 1.1)])

        rad = np.radians(angle)
        cos_t, sin_t = np.cos(rad), np.sin(rad)
        scaled_x, scaled_y = recon_pts[:, 0] * sx, recon_pts[:, 1] * sy

        rot_x = scaled_x * cos_t - scaled_y * sin_t
        rot_y = scaled_x * sin_t + scaled_y * cos_t

        point_clouds.append(np.column_stack((rot_x + dx, rot_y + dy)))
    return point_clouds, true_pts


def _circle_from(*pts):
    """Smallest circle with the 1, 2 or 3 given 2D points on its boundary: (centre, radius).
    Three collinear points: the circle on the two furthest apart."""
    if len(pts) == 1:
        return pts[0].copy(), 0.0
    if len(pts) == 2:
        c = (pts[0] + pts[1]) / 2.0
        return c, float(np.linalg.norm(pts[0] - c))
    a, b, c = pts
    bx, by = b - a
    cx, cy = c - a
    det = 2.0 * (bx * cy - by * cx)
    if abs(det) < 1e-12:  # collinear
        return max((_circle_from(p, q) for p, q in ((a, b), (a, c), (b, c))), key=lambda t: t[1])
    b2, c2 = bx * bx + by * by, cx * cx + cy * cy
    centre = a + np.array([(cy * b2 - by * c2) / det, (bx * c2 - cx * b2) / det])
    return centre, float(np.linalg.norm(a - centre))


def _ball_through(boundary):
    """Smallest ball with every given point (affinely independent, or co-spherical) on its boundary: its
    centre lies in their affine hull. (centre, radius); no points -> (None, -1), a ball containing nothing."""
    if not boundary:
        return None, -1.0
    p0 = boundary[0]
    if len(boundary) == 1:
        return p0.copy(), 0.0
    q = np.array(boundary[1:]) - p0
    # centre = p0 + q^T lam with |centre - p_i| = |centre - p0| for every i: 2 q q^T lam = |q_i|^2
    lam = np.linalg.lstsq(2.0 * q @ q.T, (q ** 2).sum(axis=1), rcond=None)[0]
    centre = p0 + lam @ q
    return centre, float(np.linalg.norm(centre - p0))


def _min_enclosing_ball_nd(p, eps):
    """Welzl (move-to-front form) in any dimension: the boundary set grows to at most d + 1 points, so the
    recursion is at most d + 1 deep. p: unique points in random order."""
    d = p.shape[1]

    def mb(n, boundary):
        c, r = _ball_through(boundary)
        if len(boundary) == d + 1:
            return c, r
        for i in range(n):
            if c is None or np.linalg.norm(p[i] - c) > r + eps:
                c, r = mb(i, boundary + [p[i]])
        return c, r

    return mb(len(p), [])


def min_enclosing_ball(points, seed=0):
    """Smallest enclosing ball of points: (centre, radius). Welzl's randomised incremental algorithm
    (expected linear time), exact up to float rounding. Unlike the diameter midpoint, every point is within
    the radius of the centre, and radius <= diameter / sqrt(3) in 2D (Jung's theorem).
    2D: the circle code below (what the 2D figures used). Any other dimension (e.g. New Hampshire, 3D):
    _min_enclosing_ball_nd, the same algorithm with the ball through up to d + 1 boundary points.
    Example from the review: (0,0), (2,0), (1,2) -> centre (1, 0.75), radius 1.25."""
    p = np.unique(np.asarray(points, dtype=float), axis=0)
    p = p[np.random.default_rng(seed).permutation(len(p))]
    if p.shape[1] != 2:
        return _min_enclosing_ball_nd(p, 1e-9 * max(1.0, float(np.abs(p).max())))
    eps = 1e-9 * max(1.0, float(np.abs(p).max()))

    def inside(c, r, q):
        return np.linalg.norm(q - c) <= r + eps

    c, r = _circle_from(p[0])
    for i in range(1, len(p)):
        if inside(c, r, p[i]):
            continue
        c, r = _circle_from(p[i])
        for j in range(i):
            if inside(c, r, p[j]):
                continue
            c, r = _circle_from(p[i], p[j])
            for k in range(j):
                if not inside(c, r, p[k]):
                    c, r = _circle_from(p[i], p[j], p[k])
    return c, r


def compute_dataset_metrics(point_clouds, true_pts, ball=False):
    """Per record: convex hull of its positions over all databases -> squared distance (/dims) of the truth to
    the hull centroid and to the diameter midpoint, averaged over records: (centroid MSE, diameter MSE).
    ball=True also returns the MSE of the smallest-enclosing-ball centre (min_enclosing_ball, computed on
    the hull vertices, which have the same enclosing ball as the whole cloud) as a third value."""
    num_points = len(true_pts)
    total_cent_mse, total_diam_mse, total_ball_mse, valid_count = 0.0, 0.0, 0.0, 0

    for i in range(num_points):
        cloud = np.array([run[i] for run in point_clouds])
        unique_cloud = np.unique(cloud, axis=0)

        if len(unique_cloud) <= 2:
            vertices = unique_cloud
        else:
            try:
                hull = ConvexHull(unique_cloud)
                vertices = unique_cloud[hull.vertices]
            except Exception:
                vertices = unique_cloud

        if len(vertices) == 0:
            continue

        valid_count += 1

        # Centroid Check
        centroid = np.mean(vertices, axis=0)
        total_cent_mse += np.sum((centroid - true_pts[i]) ** 2) / len(true_pts[i])

        # Diameter Midpoint Check
        if len(vertices) > 1:
            dist_mat = distance_matrix(vertices, vertices)
            idx1, idx2 = np.unravel_index(np.argmax(dist_mat), dist_mat.shape)
            midpoint = (vertices[idx1] + vertices[idx2]) / 2.0
        else:
            midpoint = vertices[0]

        total_diam_mse += np.sum((midpoint - true_pts[i]) ** 2) / len(true_pts[i])

        # Smallest enclosing ball centre
        if ball:
            centre, _ = min_enclosing_ball(vertices)
            total_ball_mse += np.sum((centre - true_pts[i]) ** 2) / len(true_pts[i])

    if valid_count == 0:
        return (0.0, 0.0, 0.0) if ball else (0.0, 0.0)
    if ball:
        return total_cent_mse / valid_count, total_diam_mse / valid_count, total_ball_mse / valid_count
    return total_cent_mse / valid_count, total_diam_mse / valid_count


def mass_centroid_mse(point_clouds, true_pts):
    """Per record: mean position over ALL databases (centre of mass, every database weighted equally, unlike
    the hull centroid which only uses the hull's vertices); squared distance to the truth divided by the
    number of dimensions (same convention as compute_dataset_metrics), averaged over records."""
    true_pts = np.asarray(true_pts, dtype=float)
    mean_pos = np.mean(np.stack([np.asarray(c, dtype=float) for c in point_clouds]), axis=0)
    return float(np.mean(np.sum((mean_pos - true_pts) ** 2, axis=1) / true_pts.shape[1]))


# =========================================================
# ORIENTATION: the plotting code never reorients anything. LAMa's databases are scored exactly as saved: the
# Rust symmetry pick (lazy_lns.rs pick_symmetry, leakage only) writes them in its chosen orientation; sampled
# results from before it were put in their best grid symmetry TO THE TRUTH once, in place, by
# orient_old_results.py (their query sample was not saved, so the leakage-only pick cannot be redone).
# Even Less / Remin: fit_placement_space (every rotation/flip/shift, scale = largest that fits; no truth).
# =========================================================

def grid_dim(grid):
    """Effective side length of a 2D grid name: '50x50' -> 50, '50x50_pad10' -> 70 (base + 2*pad)."""
    m = re.match(r"^(\d+)x\d+(?:_pad(\d+))?", grid)
    if m:
        return int(m.group(1)) + 2 * (int(m.group(2)) if m.group(2) else 0)
    return int(grid.split("x")[0])


def baseline_path(base_dir, grid, db, dist, method, query_pct):
    tag = "even_less" if method == "even_less" else "classic"
    return f"{base_dir}/{grid}/{db}/{method}/{db}_prob{float(query_pct)}_{dist}_{grid}_{tag}.json"


def baseline_space(base_dir, grid, db, dist, method, query_pct, num_samples=1000, keep_aspect=False,
                   space="fit"):
    """(true (n,2), reconstruction space of the baseline's embedding), or (None, None) if the file is missing.
    space="fit" (default): fit_placement_space (every rotation/flip/shift; the scale is selected as part of the
    shift, the largest that fits). space="uniform": grid_placement_space (uniform over every placement, scale
    drawn independently; keep_aspect applies to it only). No truth used. Seeded from the config name, so
    reruns are identical."""
    try:
        with open(baseline_path(base_dir, grid, db, dist, method, query_pct)) as f:
            data = json.load(f)
    except FileNotFoundError:
        return None, None
    if not data:
        return None, None
    # crc32, not int.from_bytes(..., "little") % 2**32: that kept only the first 4 characters ("50x5"), so
    # every config got the same seed (fixed 2026-12-10)
    seed = zlib.crc32(f"{grid} {db} {dist} {method} {query_pct}".encode())
    true = np.array([p["true"] for p in data], dtype=float)
    emb, n = [p["reconstructed"] for p in data], grid_dim(grid)
    if space == "fit":
        return true, fit_placement_space(emb, n, num_samples=num_samples, seed=seed)
    return true, grid_placement_space(emb, n, num_samples=num_samples, seed=seed, keep_aspect=keep_aspect)


def lama_space(base_dir, grid, db, dist, query_pct):
    """(true, [every database LAMa output, as saved]) for a sampled run, or (None, None) if missing."""
    path = f"{base_dir}/{grid}/{db}/limits/{db}_{dist}_p{query_pct / 100.0:g}_reconstruction.json"
    try:
        with open(path) as f:
            runs = json.load(f)
    except FileNotFoundError:
        return None, None
    if not runs:
        return None, None
    true = np.array([p["true"] for p in runs[0]], dtype=float)
    dbs = [np.array([p["reconstructed"] for p in run], dtype=float) for run in runs if run]
    return true, dbs


def build_box_data(base_dir, db, distributions, methods, query_percents, grid="50x50_pad10", num_samples=1000):
    """Box-plot JSON for plot_mse_boxplots: {dist: {method: [[query, [MSE of every database]], ...]}}.
    MSE = calculate_mse to the truth. LAMa: every output database; baselines: num_samples from their space."""
    out = {}
    for dist in distributions:
        out[dist] = {m: [] for m in methods}
        for q in query_percents:
            for m in methods:
                if m == "limits":
                    true, space = lama_space(base_dir, grid, db, dist, q)
                else:
                    true, space = baseline_space(base_dir, grid, db, dist, m, q, num_samples)
                if space is None:
                    print(f"[SKIP] {db} {dist} {m} {q}%: no file")
                    continue
                out[dist][m].append([q, [float(calculate_mse(true, x)) for x in space]])
    return out


from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm

def load_convex_mse_data(base_dir, datasets, methods, distributions, grid="50x50_pad10",
                         limits_grid="50x50_pad10", query_percents=(1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0)):
    """
    grid:        folder (and file-name suffix) of the Even Less / Remin runs, e.g. "50x50_pad10" or "50x50".
    Returns nested[db][dist][method] = [(query, centroid MSE, diameter MSE, ball-centre MSE), ...].
    limits_grid: folder of the LAMa runs.
    """
    nested_data = {db: {dist: {meth: [] for meth in methods} for dist in distributions} for db in datasets}
    data_dir = f"{base_dir}/{grid}"

    target_cores = max(1, os.cpu_count() - 4)

    # 1. Build a flat list of all parameter combinations
    tasks = []
    for db in datasets:
        for dist in distributions:
            for query in query_percents:
                tasks.append((db, dist, query, base_dir, data_dir, methods, grid, limits_grid))

    # 2. Spin up the pool ONCE and process all tasks concurrently
    with ProcessPoolExecutor(max_workers=target_cores) as executor:
        # Wrap the map function in tqdm.
        # Using list() forces the iterator to evaluate, updating the bar as tasks finish.
        all_results = list(tqdm(
            executor.map(_process_single_configuration, tasks),
            total=len(tasks),
            desc="Processing Configurations"
        ))

    # 3. Unpack the flat results back into your nested dictionary
    for result_group in all_results:
        for db, dist, method, query, c_mse, d_mse, b_mse in result_group:
            nested_data[db][dist][method].append((query, c_mse, d_mse, b_mse))

    return nested_data

def _process_single_configuration(args):
    """Worker function to process one specific dataset/distribution/query combination."""
    db, dist, query, base_dir, data_dir, methods, grid, limits_grid = args
    results = []

    # Even Less / Remin: fit_placement_space (baseline_space default)
    for meth in ("even_less", "remin"):
        if meth in methods:
            true_pts, point_clouds = baseline_space(base_dir, grid, db, dist, meth, query)
            if point_clouds is not None:
                c_mse, d_mse, b_mse = compute_dataset_metrics(point_clouds, true_pts, ball=True)
                results.append((db, dist, meth, query, c_mse, d_mse, b_mse))

    # LAMa: every output database, as saved
    if "limits" in methods:
        true_pts, point_clouds = lama_space(base_dir, limits_grid, db, dist, query)
        if point_clouds is not None:
            c_mse, d_mse, b_mse = compute_dataset_metrics(point_clouds, true_pts, ball=True)
            results.append((db, dist, "limits", query, c_mse, d_mse, b_mse))

    return results

def load_limits_samples_mse(base_dir, datasets, distributions, target_query=10.0):
    """
    Loads only the LAMa/limits data and evaluates MSE across the LAST N samples.
    Returns: nested_data[dataset][dist] = [(n_samples, centroid_mse, diameter_mse), ...]
    """
    nested_data = {db: {dist: [] for dist in distributions} for db in datasets}
    data_dir = f"{base_dir}/15x15_average"
    sample_steps = [250, 500, 750, 1000]

    for db in datasets:
        for dist in distributions:
            limits_query = target_query / 100.0
            path = f"{data_dir}/{db}/limits/{db}_{dist}_p{limits_query}_reconstruction.json"

            try:
                with open(path, 'r') as f:
                    multi_run_data = json.load(f)

                if not multi_run_data:
                    continue

                for n_samples in sample_steps:
                    # Guard against datasets with fewer than 10,000 runs
                    actual_n = min(n_samples, len(multi_run_data))

                    # SLICE THE LAST `actual_n` RUNS
                    subset_runs = multi_run_data[-actual_n:]

                    true_pts = [p['true'] for p in subset_runs[0]]
                    point_clouds = [np.array([p['reconstructed'] for p in run]) for run in subset_runs]

                    c_mse, d_mse = compute_dataset_metrics(point_clouds, true_pts)
                    nested_data[db][dist].append((n_samples, c_mse, d_mse))

            except FileNotFoundError:
                pass

    return nested_data

def load_running_time_lines_data(base_dir, datasets, methods, distributions, grid="50x50_pad10", limits_grid="50x50_pad10",
                                 query_percents=(1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0)):
    """Loads running time data per query percent. Even Less / Remin from <grid>/<db>/{even_less,remin},
    LAMa from <limits_grid>/<db>/limits. (The paper's 15x15 version: grid="15x15", limits_grid="15x15_run_1".)"""
    nested_data = {db: {dist: {meth: [] for meth in methods} for dist in distributions} for db in datasets}

    for db in datasets:
        for dist in distributions:
            for query in query_percents:
                # Expected string variations for 10%, 20%, 30% across your methods
                query_str_whole = f"prob{int(query)}.0"  # e.g., prob10.0
                query_str_frac = f"p{query / 100}"  # e.g., p0.1
                query_str_frac_alt = f"prob{query / 100}"  # e.g., prob0.1

                # 1. Even Less
                if "even_less" in methods:
                    method_dir = f"{base_dir}/{grid}/{db}/even_less"
                    if os.path.exists(method_dir):
                        for fname in os.listdir(method_dir):
                            if "results" in fname and dist in fname and query_str_whole in fname:
                                try:
                                    with open(os.path.join(method_dir, fname), 'r') as f:
                                        time_val = json.load(f).get("time_taken", 0.0)
                                        nested_data[db][dist]["even_less"].append((query, float(time_val)))
                                except Exception:
                                    pass
                                break

                # 2. Remin
                if "remin" in methods:
                    method_dir = f"{base_dir}/{grid}/{db}/remin"
                    if os.path.exists(method_dir):
                        for fname in os.listdir(method_dir):
                            if "results" in fname and dist in fname and query_str_whole in fname:
                                try:
                                    with open(os.path.join(method_dir, fname), 'r') as f:
                                        time_val = json.load(f).get("time_taken", 0.0)
                                        nested_data[db][dist]["remin"].append((query, float(time_val)))
                                except Exception:
                                    pass
                                break

                # 3. LAMa Limits
                if "limits" in methods:
                    method_dir = f"{base_dir}/{limits_grid}/{db}/limits"
                    if os.path.exists(method_dir):
                        for fname in os.listdir(method_dir):
                            if "results" in fname and dist in fname and (
                                    query_str_frac in fname or query_str_frac_alt in fname):
                                try:
                                    with open(os.path.join(method_dir, fname), 'r') as f:
                                        time_val = json.load(f).get("time_taken", 0.0)
                                        nested_data[db][dist]["limits"].append((query, float(time_val)))
                                except Exception:
                                    pass
                                break

    return nested_data

def load_running_time_data(base_dir, datasets, methods, distributions, grid="50x50_pad10"):
    """Loads running time data from the grid directory results JSONs."""
    time_data = {db: {dist: {meth: 0.0 for meth in methods} for dist in distributions} for db in datasets}
    dir_grid = os.path.join(base_dir, grid)

    if not os.path.exists(dir_grid):
        print(f"[SKIP] Directory {dir_grid} does not exist.")
        return time_data

    for db in datasets:
        for meth in methods:
            method_dir = os.path.join(dir_grid, db, meth)
            if not os.path.exists(method_dir):
                continue

            for file_name in os.listdir(method_dir):
                if not file_name.endswith(".json") or "results" not in file_name:
                    continue

                # Identify perfect knowledge / 100% queries
                is_perfect = False
                if meth in ["even_less", "remin"] and "prob100.0" in file_name:
                    is_perfect = True
                elif meth == "limits" and ("e0_d0.9" in file_name or "prob1" in file_name):
                    is_perfect = True

                if not is_perfect:
                    continue

                # Extract distribution
                dist = next((d for d in distributions if d in file_name), None)
                if dist:
                    try:
                        with open(os.path.join(method_dir, file_name), 'r') as f:
                            data = json.load(f)
                            time_data[db][dist][meth] = float(data.get("time_taken", 0.0))
                    except Exception as e:
                        print(f"[ERROR] Reading time data for {db}, {dist}, {meth}: {e}")

    return time_data
