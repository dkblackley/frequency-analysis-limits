import os
import re
import json
import itertools
import random
import zlib
import hashlib
import numpy as np
from scipy.spatial import ConvexHull, distance_matrix
from scipy.spatial.distance import pdist, cdist
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

# Shared binary .npz cache directories (never write caches inside ../databases/).
BOX_CACHE_DIR = "../figures/box"
CONVEX_CACHE_DIR = "../figures/convex"
LAMA_CACHE_DIR = "../figures/lama_cache"


def _default_workers(n_tasks, gb_per_worker=1.0):
    """CPUs - 4, capped by MemAvailable / gb_per_worker."""
    if n_tasks <= 0:
        return 1
    by_cpu = max(1, (os.cpu_count() or 4) - 4)
    try:
        with open("/proc/meminfo") as f:
            avail_kb = next(int(line.split()[1]) for line in f if line.startswith("MemAvailable:"))
        by_mem = int(avail_kb / 1024 ** 2 / gb_per_worker)
    except (OSError, StopIteration, ValueError):
        by_mem = by_cpu
    return max(1, min(n_tasks, by_cpu, by_mem))


def _atomic_savez(npz_path, **payload):
    """Atomically write an uncompressed .npz archive (temp file ends in .npz so savez doesn't append one)."""
    os.makedirs(os.path.dirname(npz_path) or ".", exist_ok=True)
    tmp = os.path.splitext(npz_path)[0] + ".tmp.npz"
    np.savez(tmp, **payload)
    os.replace(tmp, npz_path)


def _npz_is_fresh(npz_path, json_path):
    return os.path.exists(npz_path) and (
        not os.path.exists(json_path) or os.path.getmtime(npz_path) >= os.path.getmtime(json_path) - 1.0
    )


def _normalize_meta(meta):
    """Round-trip through JSON so tuples and lists (e.g. LAMA_ALIGN) compare identically."""
    return json.loads(json.dumps(meta, sort_keys=True))


def _space_meta(num_samples):
    return {
        "baseline_space": BASELINE_SPACE,
        "num_samples": int(num_samples),
        "ext_rot_step": EXT_ROT_STEP,
        "ext_extra_rot_step": EXT_EXTRA_ROT_STEP,
        "ext_scales": list(EXT_SCALES),
        "rot_step": ROT_STEP,
    }


def _file_sig(path):
    try:
        st = os.stat(path)
        return [st.st_mtime_ns, st.st_size]
    except FileNotFoundError:
        return None


def _config_source_sigs(base_dir, grid, limits_grid, db, distributions, methods, query_percents, lama_align=None):
    """(mtime_ns, size) signatures of every source file feeding a dataset's box/convex cache."""
    sigs = {}
    for dist in distributions:
        for q in query_percents:
            for meth in methods:
                if meth in ("even_less", "remin"):
                    p = baseline_path(base_dir, grid, db, dist, meth, q)
                    sigs[f"b:{dist}:{meth}:{q:g}"] = _file_sig(p)
                elif meth == "limits":
                    qf = f"{q / 100.0:g}"
                    sigs[f"l:{dist}:{q:g}"] = _file_sig(f"{base_dir}/{limits_grid}/{db}/limits/{db}_{dist}_p{qf}_reconstruction.json")
                    sigs[f"lr:{dist}:{q:g}"] = _file_sig(f"{base_dir}/{limits_grid}/{db}/limits/results_{db}_{dist}_p{qf}.json")
        if "limits" in methods:
            align = (lama_align or {}).get(dist)
            if isinstance(align, (tuple, list)):
                for aq in {float(align[0]), float(FALLBACK_ALIGN_PCT)}:
                    qf = f"{aq / 100.0:g}"
                    sigs[f"ar:{dist}:{aq:g}"] = _file_sig(f"{base_dir}/{limits_grid}/{db}/limits/{db}_{dist}_p{qf}_reconstruction.json")
                    sigs[f"arr:{dist}:{aq:g}"] = _file_sig(f"{base_dir}/{limits_grid}/{db}/limits/results_{db}_{dist}_p{qf}.json")
            elif align is not None and align != "truth":
                qf = f"{float(align) / 100.0:g}"
                sigs[f"ar:{dist}:{float(align):g}"] = _file_sig(f"{base_dir}/{limits_grid}/{db}/limits/{db}_{dist}_p{qf}_reconstruction.json")
    return sigs

# Size of a baseline's (Even Less / Remin) reconstruction space: placements drawn per config. One knob for
# data_loader, main.py, working_rebuttal.py and paper_eval_summary.py. Override: BASELINE_SAMPLES env var.
BASELINE_SAMPLES = int(os.environ.get("BASELINE_SAMPLES", "1000"))
# Same, for the convex-hull line plot only (load_convex_mse_data -> plot_convex_mse.py): 10x more since 2026-12-18.
# LAMa is not affected: it always uses the databases its run wrote (<= 1000). Override: CONVEX_SAMPLES env var.
CONVEX_SAMPLES = int(os.environ.get("CONVEX_SAMPLES", "1000"))
# Rotation step (degrees) of every baseline placement space (grid_placement_space, fit_placement_space,
# fit_placement_mses, the histograms): angles 0, ROT_STEP, 2 ROT_STEP, ... < 360. 3 since 2026-12-16
# (grid space was 1, fit space 10).
ROT_STEP = 3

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


def pairwise_mse(true_pts, recon_pts):
    """Pairwise-distance MSE: mean over record pairs i < j of (|r_i - r_j| - |t_i - t_j|)^2, in squared grid
    cells. Unchanged by shifts, rotations and reflections of the reconstruction (so the 8 grid symmetries,
    which uniform leakage cannot tell apart, all score the same), but NOT by scale: a shrunken or stretched
    copy gets every distance wrong. Records are matched by index (same order in true_pts and recon_pts)."""
    return float(np.mean((pdist(np.asarray(recon_pts, dtype=float)) - pdist(np.asarray(true_pts, dtype=float))) ** 2))


# score name -> function(true_pts, recon_pts) for one database. "mse" = calculate_mse (box plots) / per-record
# squared distance / dims (compute_dataset_metrics); "pairwise" = pairwise_mse.
SCORES = ("mse", "pairwise")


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

def grid_placement_space(embedding, n, num_samples=BASELINE_SAMPLES, seed=0, keep_aspect=False,
                         rot_step=None):
    """
    space="grid" in baseline_space; the default from 2026-12-15 to 2026-12-18 (fit_placement_space, space="fit",
    from 2026-12-09 to 2026-12-15; now grid_extended_placement_space).
    A baseline's (Even Less / Remin) reconstruction space on an n x n grid, without using any plaintext:
    num_samples databases drawn uniformly from every placement of its embedding that lies on the grid.

    A placement = (box size w x h, reflection r, rotation theta, shift):
      1. the embedding's bounding box is scaled to a w x h box of grid cells, w, h in 1..n (keep_aspect=True:
         h follows w by the embedding's aspect ratio); w = h = 1 puts every record in one cell,
         w = h = n fills the grid;
      2. optionally reflected (x -> -x), then rotated by theta in {0, rot_step, 2 rot_step, ...} < 360 degrees about the box
         centre (rot_step None -> ROT_STEP = 3; was 1 until 2026-12-16). Reflection + the rotations also give the horizontal, vertical and both diagonal flips
         (e.g. vertical flip = reflection + 180 degrees), so all flips are covered;
      3. shifted by whole cells, then every coordinate rounded to its grid cell.
    A placement with any record outside [1, n]^2 is not used. Draw: (w, h, r, theta) uniformly, accepted with
    probability (#in-grid shifts) / n^2 (rejection sampling: redrawn otherwise), then a uniform in-grid
    shift, i.e. uniform over all (w, h, r, theta, shift) that stay on the grid.
    Returns a list of (len(embedding), 2) float arrays with integer values in 1..n.
    """
    rot_step = ROT_STEP if rot_step is None else rot_step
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
        rad = np.radians(rot_step * rng.integers(0, -(-360 // rot_step)))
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


def grid_sides(grid):
    """Side lengths of an nD grid name: '50x50' -> (50, 50), '50x50_pad10' -> (70, 70),
    '16x16x14' -> (16, 16, 14), '6x6x6x6' -> (6, 6, 6, 6)."""
    if isinstance(grid, (int, np.integer)):
        return (int(grid),)
    m = re.match(r"^(\d+(?:x\d+)*)(?:_pad(\d+))?", str(grid))
    if not m:
        raise ValueError(f"cannot parse grid dimensions from {grid!r}")
    pad = int(m.group(2)) if m.group(2) else 0
    return tuple(int(s) + 2 * pad for s in m.group(1).split("x"))


def _normalize_sides(n, d):
    """Convert a grid name, scalar side length, or per-axis sequence to a validated (d,) int array."""
    if isinstance(n, str):
        sides = np.asarray(grid_sides(n), dtype=int)
    elif isinstance(n, (int, np.integer)):
        sides = np.full(d, int(n), dtype=int)
    else:
        sides = np.asarray(n, dtype=int)
    if sides.shape != (d,) or not np.all(sides >= 1):
        raise ValueError(f"expected {d} positive grid side lengths, got {n!r}")
    return sides


# grid_extended_placement_space: rotation steps (degrees) and scales (box the rotated embedding is fitted
# in, as a multiple of the grid sides): 0.1, 0.2, ..., 2.5 (up to 2.0 until 2026-12-20).
# Every coordinate plane (i, j) rotates in 45-degree (12.5% of 360) steps across 2D and 3D+.
EXT_ROT_STEP = 45
EXT_EXTRA_ROT_STEP = 45
EXT_SCALES = tuple(i / 10 for i in range(1, 26))


def _rotation_planes(d, rot_step, extra_rot_step):
    """Coordinate planes, rotation steps (degrees), and angle counts for d dimensions."""
    planes = [(i, j) for i in range(d) for j in range(i + 1, d)]
    steps = [rot_step if (i, j) == (0, 1) else extra_rot_step for i, j in planes]
    counts = [-(-360 // s) for s in steps]
    return planes, steps, counts


def _orientation_matrix(d, refl, planes, steps, rot_indices):
    """Build the d x d reflection + sequential Givens rotation matrix (applied to row vectors via e @ M.T)."""
    M = np.eye(d, dtype=float)
    if refl:
        M[0, 0] = -1.0
    for (i, j), step, r in zip(planes, steps, rot_indices):
        if r:
            rad = np.radians(step * r)
            c, s = np.cos(rad), np.sin(rad)
            mi, mj = M[i].copy(), M[j].copy()
            M[i] = mi * c - mj * s
            M[j] = mi * s + mj * c
    return M


def _fit_scale_factor(ext, sides, scale):
    """Largest aspect-preserving factor fitting an extent into scale * sides cells (0-based span)."""
    span = np.maximum(0.0, np.round(scale * sides, 9) - 1.0)
    nz = ext > 1e-12
    return float(np.min(span[nz] / ext[nz])) if np.any(nz) else 0.0


def grid_extended_placement_space(embedding, n, num_samples=BASELINE_SAMPLES, seed=0, rot_step=EXT_ROT_STEP,
                                  scales=EXT_SCALES, extra_rot_step=EXT_EXTRA_ROT_STEP):
    """
    DEFAULT since 2026-12-18 (space="grid_extended"). Generic nD placement space (2D, 3D, 4D, ...): like
    grid_placement_space, but a placement that sticks out of the grid is KEPT, whole, as long as at least one
    record lands inside [1, sides]. No plaintext used. `n` may be a grid name ('16x16x14'), a scalar side
    length (same on every axis), or a per-axis sequence of side lengths. num_samples placements, each:
      1. reflected (x_0 -> -x_0) or not, then rotated in every coordinate plane (i, j): rot_step degrees
         (default 45: 0, 45, ..., 315; 12.5% of 360) in plane (0, 1), and extra_rot_step degrees (default 45: 12.5% of 360)
         in every additional plane (i, j) with j >= 2;
      2. scaled (aspect ratio kept) so that the rotated shape just fits in scale * sides cells, scale in
         scales (default 0.1, 0.2, ..., 2.5);
      3. shifted by whole cells, 0..sides[ax]-1 along each axis from the lower corner (the shape's lowest
         coordinate on axis ax lands on 1..sides[ax]);
      4. rounded to cells. Records off the grid keep their off-grid coordinates (NOT clipped or dropped).
    Drawn uniformly over reflection x rotations x scale x shifts; a draw with no record in [1, sides] is
    redrawn. Returns a list of (len(embedding), d) float arrays with integer values.
    """
    e = np.asarray(embedding, dtype=float)
    if e.ndim != 2 or e.shape[1] < 1:
        raise ValueError(f"expected (n_records, d) embedding, got shape {e.shape}")
    d = e.shape[1]
    sides = _normalize_sides(n, d)
    e = e - e.mean(axis=0)
    planes, steps, counts = _rotation_planes(d, rot_step, extra_rot_step)
    rng = np.random.default_rng(seed)
    clouds = []
    while len(clouds) < num_samples:
        refl = int(rng.integers(0, 2))
        rot_indices = [int(rng.integers(0, cnt)) for cnt in counts]
        M = _orientation_matrix(d, refl, planes, steps, rot_indices)
        p = e @ M.T
        p -= p.min(axis=0)  # rotated shape's lower corner at 0
        scale = scales[int(rng.integers(0, len(scales)))]
        p = np.round(p * _fit_scale_factor(p.max(axis=0), sides, scale))
        cloud = p + 1 + rng.integers(0, sides)  # lowest coordinate on each axis at 1..sides[ax]
        if np.any(np.all((cloud >= 1) & (cloud <= sides), axis=1)):
            clouds.append(cloud)
    return clouds


def grid_extended_placement_mses(embedding, true_pts, n, rot_step=EXT_ROT_STEP, scales=EXT_SCALES, return_keys=False,
                                 extra_rot_step=EXT_EXTRA_ROT_STEP, as_array=False):
    """
    MSE (calculate_mse) to true_pts of EVERY DISTINCT placement in grid_extended_placement_space's space
    (generic nD: 2D, 3D, 4D, ...), instead of a random draw from it: reflection (2) x rotations (rot_step on
    plane (0, 1), extra_rot_step on planes with j >= 2) x scale x shifts 0..sides[ax]-1 per axis, minus those
    with no record inside [1, sides]. Same arithmetic as grid_extended_placement_space, so every database it
    can draw is in here.
    Distinct = the placed integer databases differ. Orientation matrices and rounded shapes (lower corner at
    0) are deduplicated; offsets 1..sides[ax] per axis are distinct already.
    Returns a list of MSEs (one per distinct database) [, set of (shape bytes, o_0, ..., o_{d-1}) if return_keys].
    """
    e = np.asarray(embedding, dtype=float)
    t = np.asarray(true_pts, dtype=float)
    if e.ndim != 2 or e.shape != t.shape or e.shape[1] < 1:
        raise ValueError(f"expected matching (n_records, d) arrays, got {e.shape} and {t.shape}")
    d = e.shape[1]
    sides = _normalize_sides(n, d)
    e = e - e.mean(axis=0)
    planes, steps, counts = _rotation_planes(d, rot_step, extra_rot_step)
    seen_mats, mats = set(), []
    for refl in (0, 1):
        for rs in itertools.product(*(range(c) for c in counts)):
            M = _orientation_matrix(d, refl, planes, steps, rs)
            mk = tuple(np.round(M.ravel(), 9))
            if mk not in seen_mats:
                seen_mats.add(mk)
                mats.append(M.T)
    offsets = [np.arange(1, int(s) + 1) for s in sides]
    outer_ranges = [range(int(sides[ax])) for ax in range(max(0, d - 2))]
    seen, keys, out = set(), set(), []
    for MT in mats:
        q = e @ MT
        q -= q.min(axis=0)
        ext = q.max(axis=0)
        for scale in scales:
            p = np.round(q * _fit_scale_factor(ext, sides, scale))
            shape = p.astype(np.int32).tobytes()
            if shape in seen:
                continue
            seen.add(shape)
            sq, on_bool, on_f32 = [], [], []
            for ax in range(d):
                pos = p[:, ax] + offsets[ax][:, None]  # (offsets, records)
                sq.append(((pos - t[:, ax]) ** 2).mean(axis=1))
                ok = (pos >= 1) & (pos <= sides[ax])
                on_bool.append(ok)
                if d >= 2 and ax >= d - 2:
                    on_f32.append(ok.astype(np.float32))
            if d == 1:
                keep = on_bool[0].any(axis=1)
                vals = sq[0][keep]
                if as_array:
                    out.append(vals.astype(np.float64, copy=False))
                else:
                    out.extend(vals.tolist())
                if return_keys:
                    keys.update((shape, int(offsets[0][i])) for i in np.flatnonzero(keep))
                continue
            for idx in itertools.product(*outer_ranges):
                if idx:
                    mask = on_bool[0][idx[0]]
                    psq = sq[0][idx[0]]
                    for ax in range(1, d - 2):
                        mask = mask & on_bool[ax][idx[ax]]
                        psq = psq + sq[ax][idx[ax]]
                    if not mask.any():
                        continue
                    keep2 = (on_f32[0][:, mask] @ on_f32[1][:, mask].T) > 0.5
                else:
                    psq = 0.0
                    keep2 = (on_f32[0] @ on_f32[1].T) > 0.5
                vals = (psq + sq[d - 2][:, None] + sq[d - 1])[keep2]
                if as_array:
                    out.append(vals.astype(np.float64, copy=False))
                else:
                    out.extend(vals.tolist())
                if return_keys:
                    pre = tuple(int(offsets[ax][idx[ax]]) for ax in range(d - 2))
                    keys.update((shape, *pre, int(offsets[d - 2][i]), int(offsets[d - 1][j]))
                                for i, j in np.argwhere(keep2))
    if as_array:
        out = np.concatenate(out) if out else np.empty(0, dtype=np.float64)
    return (out, keys) if return_keys else out


def fit_placement_space(embedding, n, num_samples=BASELINE_SAMPLES, seed=0, rot_step=ROT_STEP):
    """
    Reconstruction space of a baseline (Even Less / Remin; the default 2026-12-09 .. 2026-12-15) on an n x n grid, without using any
    plaintext: num_samples placements of its RAW embedding (no Procrustes), each drawn as
      1. horizontal flip (x -> -x) with probability 1/2. No separate vertical flip: horizontal flip + a
         180-degree rotation IS a vertical flip ((x, y) -> (-x, y) -> (x, -y)), so 2. already gives it
         (checked 2026-12-10: adding one changed nothing beyond seed noise, 10 seeds);
      2. rotation by theta in {0, 3, ..., 357} degrees (rot_step = ROT_STEP = 3), uniformly (with 1., every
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
    rot_step: rotation angles 0, rot_step, 2 rot_step, ... < 360 (default ROT_STEP = 3: 120 angles, was 10 until 2026-12-16; 1 degree gave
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


def fit_placement_mses(embedding, true_pts, n, rot_step=ROT_STEP, return_keys=False):
    """
    MSE (calculate_mse) to true_pts of EVERY DISTINCT placement in fit_placement_space's space, instead of a
    random draw from it. The space is the full product of fit_placement_space's choices:
    flip (2) x rotation (360 / rot_step) x push (ox, oy) in 0..n-1 (n^2) x anchor corner (4), i.e.
    2 * 120 * 50 * 50 * 4 = 2,400,000 placements at 50x50 (rot_step 3). The arithmetic is the same as fit_placement_space's,
    so every database it can draw is in here, exactly the same (checked by a test).
    Distinct = the placed integer databases differ: many placements give the same database (the corner choice
    also mirrors the shape, so it overlaps the flip; big pushes collapse every record into a few cells). Each
    distinct database is counted ONCE (deduplicated by a 128-bit hash of its cells).
    Returns a list of MSEs (one per distinct database) [, set of the hashes if return_keys].
    """
    e = np.asarray(embedding, dtype=float)
    e = e - e.mean(axis=0)
    t = np.asarray(true_pts, dtype=float)
    tx, ty = t[:, 0], t[:, 1]
    n_rec = len(e)
    pushes = np.arange(n)
    ox = np.repeat(pushes, n)[:, None]  # (n*n, 1): every (ox, oy) pair
    oy = np.tile(pushes, n)[:, None]
    dtype = np.uint8 if n < 255 else np.uint16
    seen, out = set(), []
    for flip in (0, 1):
        x = -e[:, 0] if flip else e[:, 0]
        y = e[:, 1]
        for r in range(-(-360 // rot_step)):
            rad = np.radians(rot_step * r)
            c, s = np.cos(rad), np.sin(rad)
            px, py = x * c - y * s, x * s + y * c
            px, py = px - px.min(), py - py.min()
            ex, ey = max(px.max(), 1e-12), max(py.max(), 1e-12)
            k = np.minimum((n - 1 - ox) / ex, (n - 1 - oy) / ey)  # (n*n, 1) largest scale that fits
            cx = 1 + ox + np.floor(px * k + 1e-9)  # (n*n, n_rec), anchored at the lower-left corner
            cy = 1 + oy + np.floor(py * k + 1e-9)
            ys = []
            for my in (0, 1):  # anchor at the bottom / top edge
                Y = n + 1 - cy if my else cy
                ys.append((((Y - ty) ** 2).sum(axis=1), Y.astype(dtype)))
            for mx in (0, 1):  # anchor at the left / right edge
                X = n + 1 - cx if mx else cx
                sx = ((X - tx) ** 2).sum(axis=1)
                Xi = X.astype(dtype)
                for sy, Yi in ys:
                    mse = (sx + sy) / n_rec
                    block = np.ascontiguousarray(np.concatenate((Xi, Yi), axis=1))
                    raw, width = block.tobytes(), block.shape[1] * block.itemsize
                    for i in range(block.shape[0]):
                        h = hashlib.blake2b(raw[i * width:(i + 1) * width], digest_size=16).digest()
                        if h not in seen:
                            seen.add(h)
                            out.append(float(mse[i]))
    return (out, seen) if return_keys else out


def placement_key(cloud, n):
    """The hash fit_placement_mses uses for one placed (n_rec, 2) database."""
    c = np.asarray(cloud)
    row = np.concatenate((c[:, 0], c[:, 1])).astype(np.uint8 if n < 255 else np.uint16)
    return hashlib.blake2b(row.tobytes(), digest_size=16).digest()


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


def compute_dataset_metrics(point_clouds, true_pts, ball=False, centroid="mass", score="mse"):
    """Per record: convex hull of its positions over all databases -> squared distance (/dims) of the truth to
    the centroid and to the hull's diameter midpoint, averaged over records: (centroid MSE, diameter MSE).
    centroid="mass" (default since 2026-12-15): the record's MEAN position over ALL databases, duplicates
    included, so it sits where most of its reconstructions are (same as mass_centroid_mse).
    centroid="vertices": the old Table II value, the plain mean of the hull VERTICES (not the area centroid:
    every vertex counts once, however many databases put the record there or inside the hull).
    ball=True also returns the MSE of the smallest-enclosing-ball centre (min_enclosing_ball, computed on
    the hull vertices, which have the same enclosing ball as the whole cloud) as a third value.
    score="pairwise": the per-record points (centroids, diameter midpoints, ball centres) instead form three
    point-estimate databases, each scored as a whole with pairwise_mse (distances between records vs the
    truth's; records without a hull vertex left out of both)."""
    if score not in SCORES:
        raise ValueError(f"score must be one of {SCORES}, not {score!r}")
    if centroid not in ("mass", "vertices"):
        raise ValueError(f"centroid must be 'mass' or 'vertices', not {centroid!r}")
    centroid_kind = centroid
    true_arr = np.asarray(true_pts, dtype=np.float64)
    clouds_arr = np.asarray(point_clouds, dtype=np.float64)
    per_rec = np.ascontiguousarray(np.swapaxes(clouds_arr, 0, 1))
    num_points = len(true_arr)
    dims = true_arr.shape[1]
    mass_centroids = clouds_arr.mean(axis=0) if centroid_kind == "mass" else None
    total_cent_mse, total_diam_mse, total_ball_mse, valid_count = 0.0, 0.0, 0.0, 0
    est = {"cent": [], "diam": [], "ball": [], "true": []}  # score="pairwise": point-estimate databases

    for i in range(num_points):
        cloud = per_rec[i]
        if len(cloud) == 0:
            continue
        if len(cloud) == 1 or np.all(cloud == cloud[0]):
            vertices = cloud[:1]
            p0 = vertices[0]
            centroid = p0
            midpoint = p0
            centre = p0
        else:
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

            # Centroid Check
            centroid = mass_centroids[i] if centroid_kind == "mass" else vertices.mean(axis=0)

            # Diameter Midpoint Check (squared Euclidean avoids sqrt for argmax)
            if len(vertices) > 1:
                dist_mat = cdist(vertices, vertices, metric="sqeuclidean")
                idx1, idx2 = np.unravel_index(np.argmax(dist_mat), dist_mat.shape)
                midpoint = (vertices[idx1] + vertices[idx2]) / 2.0
            else:
                midpoint = vertices[0]

            # Smallest enclosing ball centre
            if ball:
                centre, _ = min_enclosing_ball(vertices)

        valid_count += 1
        t_i = true_arr[i]
        total_cent_mse += float(np.sum((centroid - t_i) ** 2) / dims)
        total_diam_mse += float(np.sum((midpoint - t_i) ** 2) / dims)
        est["cent"].append(centroid)
        est["diam"].append(midpoint)
        est["true"].append(t_i)
        if ball:
            total_ball_mse += float(np.sum((centre - t_i) ** 2) / dims)
            est["ball"].append(centre)

    if valid_count == 0:
        return (0.0, 0.0, 0.0) if ball else (0.0, 0.0)
    if score == "pairwise":
        out = tuple(pairwise_mse(est["true"], est[k]) for k in ("cent", "diam", "ball")[:3 if ball else 2])
        return out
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
# By default LAMa databases are scored as saved (Rust's pick_symmetry chose the orientation from leakage alone).
# The box and convex plots can re-orient them with lama_align (see aligned_lama_space); main.py's LAMA_ALIGN does
# so for uniform only (to LAMa's own 1% run 1, no truth). The "truth" mode USES THE GROUND TRUTH, for LAMa only.
# Even Less / Remin: baseline_space -> BASELINE_SPACE (default "grid_extended"; no truth).
# =========================================================

def grid_dim(grid):
    """Effective first side length of a grid name: '50x50' -> 50, '50x50_pad10' -> 70 (base + 2*pad)."""
    return grid_sides(grid)[0]


# Datasets that live on one fixed grid of their own, whatever grid a figure uses for the others. nh = New Hampshire
# (3D): 16x16x14/nh/{even_less,remin} has 3D sampled runs (1/2/5%), placed in 3D by grid_extended_placement_space
# (the Remin files in 50x50/nh are legacy 2D embeddings of the 3D records and are not used).
DATASET_GRID = {"nh": "16x16x14"}


def dataset_grid(db, grid):
    """The grid folder to read for db: its own (DATASET_GRID) or the figure's."""
    return DATASET_GRID.get(db, grid)


def with_own_grid_datasets(base_dir, datasets, distributions, query_percents):
    """datasets + every DATASET_GRID dataset whose sampled LAMa runs ALL exist for these distributions and query
    percents (box / convex plots); prints which runs are missing for one that is left out."""
    out = list(datasets)
    for db, grid in DATASET_GRID.items():
        missing = [f"{dist} {q:g}%" for dist in distributions for q in query_percents if not os.path.exists(
            f"{base_dir}/{grid}/{db}/limits/{db}_{dist}_p{q / 100.0:g}_reconstruction.json")]
        if missing:
            print(f"[SKIP] {db}: no LAMa run for {', '.join(missing)}")
        elif db not in out:
            out.append(db)
    return out


def baseline_path(base_dir, grid, db, dist, method, query_pct):
    tag = "even_less" if method == "even_less" else "classic"
    return f"{base_dir}/{grid}/{db}/{method}/{db}_prob{float(query_pct)}_{dist}_{grid}_{tag}.json"


# Default reconstruction space of the baselines: "grid_extended" since 2026-12-18 ("grid" from 2026-12-15, "fit"
# from 2026-12-09).
BASELINE_SPACE = "grid_extended"


def baseline_space(base_dir, grid, db, dist, method, query_pct, num_samples=BASELINE_SAMPLES, keep_aspect=False,
                   space=None):
    """(true (n,2), reconstruction space of the baseline's embedding), or (None, None) if the file is missing.
    space=None -> BASELINE_SPACE. space="grid_extended" (the default since 2026-12-18):
    grid_extended_placement_space (scales 0.1-2.5 x the grid, shifted right / up only, kept if at least one record is on the grid).
    space="grid" (= "uniform"): grid_placement_space
    (uniform over every placement, scale drawn independently; keep_aspect applies to it only). space="fit":
    fit_placement_space (every rotation/flip/shift; the scale is selected as part of the shift, the largest
    that fits). No truth used. Seeded from the config name, so reruns are identical."""
    space = BASELINE_SPACE if space is None else space
    if space not in ("grid_extended", "grid", "uniform", "fit"):
        raise ValueError(f"unknown baseline space {space!r}")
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
    emb = [p["reconstructed"] for p in data]
    if space == "grid_extended":
        return true, grid_extended_placement_space(emb, grid_sides(grid), num_samples=num_samples, seed=seed)
    n = grid_dim(grid)
    if space == "fit":
        return true, fit_placement_space(emb, n, num_samples=num_samples, seed=seed)
    return true, grid_placement_space(emb, n, num_samples=num_samples, seed=seed, keep_aspect=keep_aspect)


def lama_space(base_dir, grid, db, dist, query_pct, as_array=False):
    """(true, [every database LAMa output, as saved]) for a sampled run, or (None, None) if missing.
    Caches parsed float64 arrays under LAMA_CACHE_DIR keyed by (mtime_ns, size) so large reconstruction JSONs
    are parsed at most once. as_array=True returns dbs as a single (n_dbs, n_rec, d) ndarray."""
    path = f"{base_dir}/{grid}/{db}/limits/{db}_{dist}_p{query_pct / 100.0:g}_reconstruction.json"
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return None, None
    sig = np.array([st.st_mtime_ns, st.st_size], dtype=np.int64)
    hash8 = hashlib.sha1(os.path.abspath(path).encode()).hexdigest()[:8]
    cache_path = os.path.join(LAMA_CACHE_DIR, f"{grid}_{db}_{dist}_p{query_pct / 100.0:g}_{hash8}.npz")
    if os.path.exists(cache_path):
        try:
            with np.load(cache_path, allow_pickle=False) as z:
                if "sig" in z.files and "true" in z.files and "dbs" in z.files and np.array_equal(z["sig"], sig):
                    true = np.asarray(z["true"], dtype=np.float64)
                    dbs = np.asarray(z["dbs"], dtype=np.float64)
                    return true, (dbs if as_array else list(dbs))
        except Exception:
            pass
    with open(path) as f:
        runs = json.load(f)
    non_empty = [run for run in runs if run] if runs else []
    if not non_empty:
        return None, None
    true = np.array([p["true"] for p in non_empty[0]], dtype=np.float64)
    dbs = np.array([[p["reconstructed"] for p in run] for run in non_empty], dtype=np.float64)
    try:
        _atomic_savez(cache_path, sig=sig, true=true, dbs=dbs)
    except OSError:
        pass
    return true, (dbs if as_array else list(dbs))


def grid_symmetries(points, n):
    """The 8 images of 2D grid points (coordinates 0..n-1) under the grid's reflections / rotations; points
    (..., 2). Image 0 = unchanged."""
    p = np.asarray(points, dtype=float)
    out = []
    for q in (p, p[..., ::-1]):
        for fx in (False, True):
            for fy in (False, True):
                out.append(np.stack([n - 1 - q[..., 0] if fx else q[..., 0],
                                     n - 1 - q[..., 1] if fy else q[..., 1]], axis=-1))
    return out


def box_grid_symmetries(points, sides):
    """grid_symmetries for any dimension and unequal sides, coordinates 1..side (the nh files; the 2D LAMa files are
    0..n-1): every reflection x every swap of equally long axes. 16x16x14 -> 16 images. Image 0 = unchanged."""
    p, sides = np.asarray(points, dtype=float), np.asarray(sides)
    out = []
    for perm in itertools.permutations(range(len(sides))):
        if any(sides[a] != sides[i] for i, a in enumerate(perm)):
            continue
        q = p[..., list(perm)]
        for flips in itertools.product((False, True), repeat=len(sides)):
            out.append(np.where(flips, sides + 1 - q, q))
    return out


def lama_run_indices(base_dir, grid, db, dist, query_pct, n_dbs):
    """{run number: [indices of its databases in the reconstruction file]} for a sampled LAMa result. A result that was
    not merged is one run, number 1. merge_runs.py interleaves the runs round-robin (db 0 of every run, then db 1, ...),
    which is undone here from "merged_from". None if that is not possible: databases were dropped as duplicates (or by
    the output limit), so the file does not say which run each one came from."""
    path = f"{base_dir}/{grid}/{db}/limits/results_{db}_{dist}_p{query_pct / 100.0:g}.json"
    try:
        with open(path) as f:
            merged = json.load(f).get("merged_from")
    except FileNotFoundError:
        merged = None
    if not merged:
        return {1: list(range(n_dbs))}
    used = {int(lab.removeprefix("run")): m["used"] for lab, m in merged.items()}
    complete = all(m["used"] == m["returned"] for m in merged.values())
    if sum(used.values()) != n_dbs or not (complete or len(used) == 1):
        return None
    out, k = {r: [] for r in used}, 0
    for i in range(max(used.values())):
        for r in used:
            if i < used[r]:
                out[r].append(k)
                k += 1
    return out


def _reference_run(base_dir, grid, db, dist, query_pct, run):
    """(record IDs, databases) of one LAMa run, for aligned_lama_space(align=(query_pct, run)). If it does not exist:
    the first run there is at query_pct, else LAMa's result at FALLBACK_ALIGN_PCT; prints which one was used."""
    ids, dbs = lama_space(base_dir, grid, db, dist, query_pct)
    if dbs is None:
        ids, dbs = lama_space(base_dir, grid, db, dist, FALLBACK_ALIGN_PCT)
        if dbs is None:
            raise FileNotFoundError(f"{db} {dist} {grid}: no LAMa run at {query_pct:g}% or {FALLBACK_ALIGN_PCT:g}% "
                                    f"to align to")
        print(f"[ALIGN] {db} {dist}: no LAMa run at {query_pct:g}%, aligned to {FALLBACK_ALIGN_PCT:g}% instead")
        query_pct = FALLBACK_ALIGN_PCT
    runs = lama_run_indices(base_dir, grid, db, dist, query_pct, len(dbs))
    if runs is None:  # run unknown per database; database 0 is always the first run's
        return ids, dbs[:1]
    if run not in runs:
        print(f"[ALIGN] {db} {dist}: no run {run} at {query_pct:g}%, aligned to its run {min(runs)} instead")
        run = min(runs)
    return ids, [dbs[i] for i in runs[run]]


# aligned_lama_space(align=(query percent, run)): the query percent used where the reference percent has no result
FALLBACK_ALIGN_PCT = 5.0


def aligned_lama_space(base_dir, grid, db, dist, query_pct, align=None, as_array=False):
    """lama_space with the grid symmetries (8 in 2D, 16 for nh) used to re-orient LAMa's outputs. A symmetry is applied
    to a whole run / file, so the spread between its databases is untouched.
    align=None: as saved.
    align=(query percent, run), e.g. (1.0, 1): every RUN gets the symmetry whose mean database is closest to the mean
      database of that one run (of the same dataset and distribution, as saved). The runs inside a merged file are
      aligned separately; where they cannot be told apart (lama_run_indices is None) every database is aligned on its
      own. Missing reference: see _reference_run. No ground truth: "true" is only used as the record's ID, to match
      records between the two files (their order can differ). The reference's own orientation may be a wrong one, and
      then every run of that dataset and distribution is wrong in the same way.
    align="truth": the symmetry with the lowest mean MSE to the TRUE database, one for the whole file. An oracle: the
      attacker cannot do this, so say so wherever the numbers are reported.
    align=<query percent>, e.g. 5.0: one symmetry for the whole file, closest to the mean of ALL databases at that
      query percent."""
    true, dbs = lama_space(base_dir, grid, db, dist, query_pct, as_array=True)
    if dbs is None:
        return None, None
    if align is None or align == query_pct:
        return true, (dbs if as_array else list(dbs))
    groups = [list(range(len(dbs)))]  # databases that get the same symmetry
    if align == "truth":
        target = true
    else:
        if isinstance(align, (tuple, list)):
            runs = lama_run_indices(base_dir, grid, db, dist, query_pct, len(dbs))
            if align[0] == query_pct:
                if runs is None:
                    ref_ids, ref_dbs = true, dbs[:1]
                else:
                    run_num = align[1]
                    if run_num not in runs:
                        print(f"[ALIGN] {db} {dist}: no run {run_num} at {query_pct:g}%, aligned to its run {min(runs)} instead")
                        run_num = min(runs)
                    ref_ids, ref_dbs = true, dbs[runs[run_num]]
            else:
                ref_ids, ref_dbs = _reference_run(base_dir, grid, db, dist, *align)
            groups = list(runs.values()) if runs is not None else [[i] for i in range(len(dbs))]
        else:
            ref_ids, ref_dbs = lama_space(base_dir, grid, db, dist, align, as_array=True)
            if ref_dbs is None:
                raise FileNotFoundError(f"{db} {dist}: no LAMa run at {align:g}% to align to")
        pos = {tuple(t): p for t, p in zip(ref_ids, np.mean(ref_dbs, axis=0))}
        target = np.array([pos[tuple(t)] for t in true])
    if true.shape[1] == 2:
        images = grid_symmetries(dbs, grid_dim(grid))
    else:
        images = box_grid_symmetries(dbs, grid_sides(grid))
    out = np.empty_like(dbs)
    for idx in groups:
        # truth: mean MSE over the databases; reference run: distance between the two runs' mean databases
        costs = [np.mean(np.sum(((im[idx] if align == "truth" else im[idx].mean(axis=0)) - target) ** 2, axis=-1))
                 for im in images]
        best = images[int(np.argmin(costs))]
        out[idx] = best[idx]
    return true, (out if as_array else list(out))


def _box_task(args):
    """One box of build_box_data: (dist, method, query, [score of every database]) or (..., None) if missing."""
    base_dir, grid, db, dist, m, q, num_samples, score, align = args
    if m == "limits":
        true, space = aligned_lama_space(base_dir, grid, db, dist, q, align, as_array=True)
    else:
        true, space = baseline_space(base_dir, grid, db, dist, m, q, num_samples)
    if space is None:
        return dist, m, q, None
    if score == "mse":
        vals = np.mean(np.sum((np.asarray(space, dtype=np.float64) - true) ** 2, axis=2), axis=1).tolist()
        return dist, m, q, vals
    dt = pdist(np.asarray(true, dtype=np.float64))  # true distances once per box, not once per database
    return dist, m, q, [float(np.mean((pdist(np.asarray(x, dtype=np.float64)) - dt) ** 2)) for x in space]


def box_npz_path(json_path):
    """Binary NumPy MSE sidecar stored next to a box-plot JSON file."""
    return os.path.splitext(json_path)[0] + ".npz"


def _write_box_cache(json_path, meta, data):
    """Write box-plot JSON first, then its binary .npz sidecar so mtime(npz) >= mtime(json)."""
    os.makedirs(os.path.dirname(json_path) or ".", exist_ok=True)
    tmp_json = json_path + ".tmp"
    with open(tmp_json, "w") as f:
        json.dump(data, f)
    os.replace(tmp_json, json_path)

    index = []
    payload = {"_meta": np.array(json.dumps(meta, sort_keys=True))}
    for dist, method_map in data.items():
        for meth, entries in method_map.items():
            for q, vals in entries:
                payload[f"vals:{len(index)}"] = np.asarray(vals, dtype=np.float64)
                index.append([dist, meth, float(q)])
    payload["_index"] = np.array(json.dumps(index))
    _atomic_savez(box_npz_path(json_path), **payload)


def _box_expected_meta(base_dir, db, distributions, methods, query_percents, grid, num_samples, score, lama_align):
    eff_grid = dataset_grid(db, grid)
    return _normalize_meta({
        "grid": eff_grid,
        "distributions": list(distributions),
        "methods": list(methods),
        "query_percents": [float(q) for q in query_percents],
        "score": score,
        "lama_align": lama_align or {},
        "space": _space_meta(num_samples),
        "sources": _config_source_sigs(base_dir, eff_grid, eff_grid, db, distributions, methods,
                                       query_percents, lama_align=lama_align),
    })


def _box_cache_valid(json_path, expected_meta):
    npz_path = box_npz_path(json_path)
    if not (_npz_is_fresh(npz_path, json_path) and os.path.exists(json_path)):
        return False
    try:
        with np.load(npz_path, allow_pickle=False) as z:
            if "_meta" not in z.files or "_index" not in z.files:
                return False
            file_meta = json.loads(str(z["_meta"].item()))
    except Exception:
        return False
    return file_meta == expected_meta


def ensure_box_data(base_dir, db, distributions, methods, query_percents, path, grid="50x50",
                    num_samples=BASELINE_SAMPLES, score="mse", workers=1, lama_align=None, rebuild=False):
    """Build or reuse a dataset's box-plot JSON + binary .npz sidecar; returns path."""
    expected_meta = _box_expected_meta(base_dir, db, distributions, methods, query_percents, grid,
                                       num_samples, score, lama_align)
    if not rebuild and _box_cache_valid(path, expected_meta):
        return path
    data = build_box_data(base_dir, db, distributions, methods, query_percents, grid=grid,
                          num_samples=num_samples, score=score, workers=workers, lama_align=lama_align)
    _write_box_cache(path, expected_meta, data)
    return path


def _build_box_job(args):
    base_dir, db, distributions, methods, query_percents, path, grid, num_samples, score, workers, lama_align, rebuild = args
    return db, ensure_box_data(base_dir, db, distributions, methods, query_percents, path, grid=grid,
                               num_samples=num_samples, score=score, workers=workers,
                               lama_align=lama_align, rebuild=rebuild)


def ensure_box_jsons(base_dir, datasets, distributions, methods, query_percents, grid="50x50", score="mse",
                     lama_align=None, num_samples=BASELINE_SAMPLES, rebuild=False, box_dir=BOX_CACHE_DIR):
    """Check box-plot .npz caches in-process first; build only missing/stale datasets in parallel.
    Returns {db: json_path}."""
    os.makedirs(box_dir, exist_ok=True)
    tag = ("_pairwise" if score == "pairwise" else "") + ("_aligned" if lama_align else "")
    box_paths = {}
    todo = []
    for db in datasets:
        path = f"{box_dir}/{db}_{grid}_mse_distribution_boxplot{tag}.json"
        box_paths[db] = path
        expected_meta = _box_expected_meta(base_dir, db, distributions, methods, query_percents, grid,
                                           num_samples, score, lama_align)
        if not rebuild and _box_cache_valid(path, expected_meta):
            continue
        todo.append((db, path))
    if not todo:
        return box_paths
    max_outer = _default_workers(len(todo), gb_per_worker=1.0)
    inner = 1 if score == "mse" else max(1, max(1, (os.cpu_count() or 4) - 4) // max_outer)
    jobs = [(base_dir, db, distributions, methods, query_percents, path, grid, num_samples,
             score, inner, lama_align, True) for db, path in todo]
    with ProcessPoolExecutor(max_workers=max_outer) as pool:
        futures = {pool.submit(_build_box_job, j): j[1] for j in jobs}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Box JSONs"):
            db, path = fut.result()
            box_paths[db] = path
    return box_paths


def build_box_data(base_dir, db, distributions, methods, query_percents, grid="50x50_pad10", num_samples=BASELINE_SAMPLES,
                   score="mse", workers=1, lama_align=None):
    """Box-plot JSON for plot_mse_boxplots: {dist: {method: [[query, [MSE of every database]], ...]}}.
    score="mse": calculate_mse to the truth; "pairwise": pairwise_mse. LAMa: every output database; baselines:
    num_samples from their space.
    lama_align: {dist: align} for aligned_lama_space (None / missing dist = LAMa as saved).
    workers: processes scoring the (dist, query, method) boxes in parallel (1 = in this process). Pairwise
    scoring is O(records^2) per database (Paris: ~618k pairs), so it is the slow case this is for."""
    if score not in SCORES:
        raise ValueError(f"score must be one of {SCORES}, not {score!r}")
    grid = dataset_grid(db, grid)
    tasks = [(base_dir, grid, db, dist, m, q, num_samples, score, (lama_align or {}).get(dist))
             for dist in distributions for q in query_percents for m in methods]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_box_task, tasks))
    else:
        results = [_box_task(t) for t in tasks]
    out = {dist: {m: [] for m in methods} for dist in distributions}
    for dist, m, q, vals in results:  # same order as the old nested loops
        if vals is None:
            print(f"[SKIP] {db} {dist} {m} {q}%: no file")
            continue
        out[dist][m].append([q, vals])
    return out



def load_convex_mse_data(base_dir, datasets, methods, distributions, grid="50x50_pad10",
                         limits_grid="50x50_pad10", query_percents=(1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0),
                         score="mse", lama_align=None, num_samples=CONVEX_SAMPLES,
                         rebuild=False, cache_dir=CONVEX_CACHE_DIR):
    """
    num_samples: placements drawn per Even Less / Remin run (LAMa: all its output databases, however many).
    grid:        folder (and file-name suffix) of the Even Less / Remin runs, e.g. "50x50_pad10" or "50x50".
    Returns nested[db][dist][method] = [(query, centroid MSE, diameter MSE, ball-centre MSE), ...].
    limits_grid: folder of the LAMa runs.
    score:       "mse" (per-record squared distance / dims) or "pairwise" (pairwise_mse of the centroid /
                 diameter-midpoint / ball-centre databases), see compute_dataset_metrics.
    lama_align:  {dist: align} for aligned_lama_space (None / missing dist = LAMa as saved).
    rebuild:     False reuses per-dataset binary .npz caches under cache_dir when _meta and source signatures match.
    """
    nested_data = {db: {dist: {meth: [] for meth in methods} for dist in distributions} for db in datasets}
    data_dir = f"{base_dir}/{grid}"
    tag = (("_pairwise" if score == "pairwise" else "")
           + ("_aligned" if lama_align else "")
           + (f"_lim_{limits_grid}" if limits_grid != grid else ""))

    # 1. Reuse fresh per-dataset .npz caches; enqueue tasks only for missing/stale datasets.
    tasks = []
    to_cache = {}
    for db in datasets:
        eff_grid = dataset_grid(db, grid)
        eff_limits_grid = dataset_grid(db, limits_grid)
        expected_meta = _normalize_meta({
            "grid": eff_grid,
            "limits_grid": eff_limits_grid,
            "distributions": list(distributions),
            "methods": list(methods),
            "query_percents": [float(q) for q in query_percents],
            "score": score,
            "lama_align": lama_align or {},
            "space": _space_meta(num_samples),
            "sources": _config_source_sigs(base_dir, eff_grid, eff_limits_grid, db, distributions, methods,
                                           query_percents, lama_align=lama_align),
        })
        cache_path = os.path.join(cache_dir, f"{db}_{grid}_convex_mse{tag}.npz") if cache_dir else None
        if not rebuild and cache_path and os.path.exists(cache_path):
            try:
                with np.load(cache_path, allow_pickle=False) as z:
                    if "_meta" in z.files and json.loads(str(z["_meta"].item())) == expected_meta:
                        for dist in distributions:
                            for meth in methods:
                                key = f"rows:{dist}:{meth}"
                                if key in z.files:
                                    arr = np.asarray(z[key], dtype=np.float64)
                                    nested_data[db][dist][meth] = [
                                        (float(r[0]), float(r[1]), float(r[2]), float(r[3])) for r in arr
                                    ]
                        continue
            except Exception:
                pass
        if cache_path:
            to_cache[db] = (cache_path, expected_meta)
        for dist in distributions:
            for query in query_percents:
                tasks.append((db, dist, query, base_dir, data_dir, methods, eff_grid,
                              eff_limits_grid, score, (lama_align or {}).get(dist), num_samples))

    # 2. Compute missing/stale configurations in parallel.
    if tasks:
        target_cores = _default_workers(len(tasks), gb_per_worker=0.8)
        with ProcessPoolExecutor(max_workers=target_cores) as executor:
            all_results = list(tqdm(
                executor.map(_process_single_configuration, tasks),
                total=len(tasks),
                desc="Processing Configurations"
            ))

        # 3. Unpack flat results back into nested dictionary.
        for result_group in all_results:
            for db, dist, method, query, c_mse, d_mse, b_mse in result_group:
                nested_data[db][dist][method].append((query, c_mse, d_mse, b_mse))

        # 4. Save binary .npz cache per freshly computed dataset.
        for db, (cache_path, meta) in to_cache.items():
            payload = {"_meta": np.array(json.dumps(meta, sort_keys=True))}
            for dist in distributions:
                for meth in methods:
                    rows = nested_data[db][dist][meth]
                    if rows:
                        payload[f"rows:{dist}:{meth}"] = np.asarray(rows, dtype=np.float64)
            _atomic_savez(cache_path, **payload)

    return nested_data

def _process_single_configuration(args):
    """Worker function to process one specific dataset/distribution/query combination."""
    db, dist, query, base_dir, data_dir, methods, grid, limits_grid, score, align, num_samples = args
    results = []

    # Even Less / Remin: baseline_space (BASELINE_SPACE, default grid_extended_placement_space)
    for meth in ("even_less", "remin"):
        if meth in methods:
            true_pts, point_clouds = baseline_space(base_dir, grid, db, dist, meth, query, num_samples=num_samples)
            if point_clouds is not None:
                c_mse, d_mse, b_mse = compute_dataset_metrics(point_clouds, true_pts, ball=True, score=score)
                results.append((db, dist, meth, query, c_mse, d_mse, b_mse))
            true_pts = point_clouds = None  # free it before the next one (10000 x 1584 records = 250 MB)

    # LAMa: every output database (as saved, or re-oriented as a whole: aligned_lama_space)
    if "limits" in methods:
        true_pts, point_clouds = aligned_lama_space(base_dir, limits_grid, db, dist, query, align, as_array=True)
        if point_clouds is not None:
            c_mse, d_mse, b_mse = compute_dataset_metrics(point_clouds, true_pts, ball=True, score=score)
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
