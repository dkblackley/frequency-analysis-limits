import os
import json
import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter
from matplotlib.transforms import Bbox
from matplotlib.textpath import TextToPath
from matplotlib.font_manager import FontProperties
from tqdm import tqdm

from data_loader import (calculate_mse, fit_placement_mses, grid_extended_placement_mses, baseline_path, grid_dim, grid_sides,
                         dataset_grid, DATASET_GRID, ROT_STEP, EXT_ROT_STEP, EXT_EXTRA_ROT_STEP, EXT_SCALES)
from globals_vars import (
    FONT_SIZE_BIG_TITLE,
    FONT_SIZE_BIG_LABEL,
    FONT_SIZE_SUBTITLE,
    FONT_SIZE_LABEL,
    FONT_SIZE_TICK,
    FIG_WIDTH,
    ROW_PANEL_HEIGHT,
    SAVE_PAD_INCHES,
    XLABEL_DATASET,
    SUPERTITLE_DATASET,
    SUBTITLE_DATASET,
    should_show,
    compute_row_margins,
    panel_wspace,
    format_db_name,
    format_y_axis,
)

FONT_SIZE_TICK = FONT_SIZE_TICK - 1

HIST_DIR = "../figures/histogram_mse_sol_num"
RECON_MSE_CACHE_DIR = os.path.join(HIST_DIR, "recon_mse_cache")
# Written into each histogram JSON as "_meta"; a cached JSON whose _meta differs is rebuilt.
# Baselines = every distinct placement of the space: "grid_extended" since 2026-12-18, like data_loader.BASELINE_SPACE
# (before: "fit", data_loader.ROT_STEP = 3, was 10, then 1 on 2026-12-16).
HIST_SPACES = {
    "grid_extended": {"space": "grid_extended_right_up_full_distinct", "rot_step": EXT_ROT_STEP,
                      "extra_rot_step": EXT_EXTRA_ROT_STEP, "scales": list(EXT_SCALES)},
    "fit": {"space": "fit_full_distinct", "rot_step": ROT_STEP},
}
HIST_SPACE = HIST_SPACES["grid_extended"]
# Gap (inches) between the rotated dataset name and the left edge of the '# of Solutions' y label.
HIST_NAME_GAP = 0.02


def _fit_ylabel(m, panel_h, text, fontsize, pad=SAVE_PAD_INCHES):
    """A rotated y label longer than the figure is tall gets clipped (bbox_inches='tight' does not
    count it). Grow m['top'] (in place) until the figure is at least as tall as the label, and return
    the label's y (axes coords) so it is centred on the panel but shifted to stay inside the figure."""
    w_pt, _, _ = TextToPath().get_text_width_height_descent(text, FontProperties(size=fontsize), ismath=False)
    length = w_pt / 72.0
    extra = length + 2 * pad - (m['bottom'] + panel_h + m['top'])
    if extra > 0:
        m['top'] += extra
    fig_h = m['bottom'] + panel_h + m['top']
    centre = m['bottom'] + panel_h / 2
    centre = max(min(centre, fig_h - pad - length / 2), pad + length / 2)
    return (centre - m['bottom']) / panel_h


def _tight_artists(fig, ax):
    """bbox_extra_artists for savefig(bbox_inches='tight'): the defaults plus ax's y label, which
    matplotlib otherwise crops to the axes' height (a label longer than the panel lost its end)."""
    return fig.get_default_bbox_extra_artists() + [ax.yaxis.label]


def _place_name_left_of_ylabel(fig, ax, name_text, gap_in):
    """Move the rotated dataset name so its right edge sits gap_in inches left of ax's y label
    (or of its y tick labels if there is no y label). Call after subplots_adjust."""
    fig.canvas.draw()   # y label position is only final after a draw
    renderer = fig.canvas.get_renderer()
    if ax.yaxis.label.get_text():
        left_px = ax.yaxis.label.get_window_extent(renderer).x0
    else:
        left_px = ax.get_tightbbox(renderer).x0
    x_in = left_px / fig.dpi - gap_in
    name_text.set_horizontalalignment('right')
    name_text.set_x(x_in / fig.get_figwidth())


def histogram_json_path(db, dist, hist_dir=HIST_DIR, pad=0):
    pad = int(pad)
    suffix = f"_pad{pad}" if pad else ""
    return f"{hist_dir}/mse_histogram_{db}_{dist}{suffix}.json"


def histogram_npz_path(json_path):
    """Binary NumPy MSE sidecar stored next to a mse_histogram_*.json file."""
    return os.path.splitext(json_path)[0] + ".npz"


def _meta_matches(file_meta, expected_meta):
    return file_meta.get("space") is not None and all(
        file_meta.get(k, 0 if k == "pad" else None) == v for k, v in expected_meta.items()
    )


def _npz_is_fresh(npz_path, json_path):
    return os.path.exists(npz_path) and (
        not os.path.exists(json_path) or os.path.getmtime(npz_path) >= os.path.getmtime(json_path) - 1.0
    )


def _read_npz_meta_and_methods(npz_path):
    """Read only _meta and present method labels from a histogram .npz without loading MSE arrays."""
    with np.load(npz_path, allow_pickle=False) as z:
        meta = json.loads(str(z["_meta"].item())) if "_meta" in z.files else {}
        labels = {k[5:] for k in z.files if k.startswith("mses:")}
    return meta, labels


def _load_npz_arrays(npz_path):
    with np.load(npz_path, allow_pickle=False) as z:
        meta = json.loads(str(z["_meta"].item())) if "_meta" in z.files else {}
        arrays = {k[5:]: np.asarray(z[k], dtype=np.float64) for k in z.files if k.startswith("mses:")}
    return meta, arrays


def _write_hist_npz(npz_path, meta, arrays):
    """Atomically write compact binary float64 MSE arrays plus per-method [count, min, max] stats."""
    payload = {"_meta": np.array(json.dumps(meta, sort_keys=True))}
    for label, arr in arrays.items():
        arr = np.asarray(arr, dtype=np.float64)
        payload[f"mses:{label}"] = arr
        stats = [len(arr), float(arr.min()), float(arr.max())] if len(arr) else [0, 0.0, 0.0]
        payload[f"stats:{label}"] = np.array(stats, dtype=np.float64)
    # Temp filename must end in .npz so np.savez does not append a second .npz suffix.
    tmp = os.path.splitext(npz_path)[0] + ".tmp.npz"
    np.savez(tmp, **payload)
    os.replace(tmp, npz_path)


def _write_hist_json(json_path, meta, arrays, chunk_size=100_000):
    """Stream-write the legacy mse_histogram_*.json format in small chunks (low peak RAM)."""
    tmp = json_path + ".tmp"
    with open(tmp, "w") as f:
        f.write('{"_meta":')
        json.dump(meta, f, separators=(",", ":"))
        for label, arr in arrays.items():
            arr = np.asarray(arr, dtype=np.float64)
            f.write(",")
            json.dump(label, f)
            f.write(":[[")
            for i in range(0, len(arr), chunk_size):
                if i:
                    f.write(",")
                f.write(json.dumps(arr[i:i + chunk_size].tolist(), separators=(",", ":"))[1:-1])
            mn = float(arr.min()) if len(arr) else 0.0
            f.write(f"],{json.dumps(mn)}]")
        f.write("}")
    os.replace(tmp, json_path)


def _lama_recon_path(base_dir, grid, db, dist, query_pct):
    """LAMa's reconstruction JSON: _p<q> (current naming); at 100% also the old perfect _e0_d* names."""
    q = f"{query_pct / 100.0:g}"
    names = [f"{db}_{dist}_p{q}_reconstruction.json"]
    if float(query_pct) == 100.0:
        names += [f"{db}_{dist}_e0_d0.9_reconstruction.json", f"{db}_{dist}_e0_d0.001_reconstruction.json"]
    paths = [f"{base_dir}/{grid}/{db}/limits/{name}" for name in names]
    return next((p for p in paths if os.path.exists(p)), None)


def _histogram_method_mses(args):
    """Worker: (db, dist, method, MSEs ndarray or None if its input is missing, message). LAMa: every output
    database as saved. Even Less / Remin / Remin+: every distinct placement of the embedding in HIST_SPACE
    (data_loader.grid_extended_placement_mses / fit_placement_mses). With pad > 0, baseline true coords are shifted by +pad into an
    (n + 2*pad) x (n + 2*pad) grid (LAMa MSE is translation-invariant)."""
    base_dir, grid, db, dist, method, query_pct, pad = args
    pad = int(pad)
    if method == "limits":
        path = _lama_recon_path(base_dir, grid, db, dist, query_pct)
        if path is None:
            return db, dist, method, None, f"no LAMa reconstruction for {db} {dist} {query_pct}%"
        with open(path) as f:
            runs = json.load(f)
        mses = np.array([float(calculate_mse([p["true"] for p in run], [p["reconstructed"] for p in run]))
                         for run in runs if run], dtype=np.float64)
        return db, dist, method, mses, f"{len(mses)} LAMa DBs ({os.path.basename(path)})"
    path = baseline_path(base_dir, grid, db, dist, method, query_pct)
    if not os.path.exists(path):
        return db, dist, method, None, f"missing {path}"
    with open(path) as f:
        data = json.load(f)
    if not data:
        return db, dist, method, None, f"empty {path}"
    true = [[c + pad for c in p["true"]] for p in data] if pad else [p["true"] for p in data]
    emb = [p["reconstructed"] for p in data]
    sides = tuple(s + 2 * pad for s in grid_sides(grid))
    rot_step, scales = HIST_SPACE["rot_step"], HIST_SPACE.get("scales")
    extra_rot_step = HIST_SPACE.get("extra_rot_step", EXT_EXTRA_ROT_STEP)
    if scales:
        mses = grid_extended_placement_mses(emb, true, sides, rot_step=rot_step, scales=scales,
                                            extra_rot_step=extra_rot_step, as_array=True)
    else:
        mses = np.asarray(fit_placement_mses(emb, true, sides[0], rot_step=rot_step), dtype=np.float64)
    np.round(mses, 4, out=mses)  # 4 dp: JSON size
    # fit: pushed from any of the 4 grid corners; grid_extended: right / up from the lower-left corner only
    if scales:
        d = len(sides)
        n_extra = max(0, d * (d - 1) // 2 - (1 if d >= 2 else 0))
        n_rot = (-(-360 // rot_step) if d >= 2 else 1) * ((-(-360 // extra_rot_step)) ** n_extra)
        total = 2 * n_rot * len(scales) * int(np.prod(sides))
    else:
        total = 2 * -(-360 // rot_step) * sides[0] * sides[0] * 4
    return db, dist, method, mses, f"{len(mses)} distinct placements of {total}"


def _default_hist_workers(n_tasks, gb_per_worker=0.6):
    """CPUs - 4, but no more than MemAvailable allows (scales with (n/50)^2 for padded grids)."""
    by_cpu = max(1, (os.cpu_count() or 4) - 4)
    try:
        with open("/proc/meminfo") as f:
            avail_kb = next(int(line.split()[1]) for line in f if line.startswith("MemAvailable:"))
        by_mem = int(avail_kb / 1024 ** 2 / gb_per_worker)
    except (OSError, StopIteration, ValueError):
        by_mem = by_cpu
    return max(1, min(n_tasks, by_cpu, by_mem))


def ensure_histogram_jsons(base_dir, datasets, distributions, methods, labels, grid="50x50", query_pct=100.0,
                           rebuild=False, workers=None, hist_dir=HIST_DIR, pad=0):
    """Make sure mse_histogram_<db>_<dist>[_pad<pad>].json and its fast binary .npz sidecar exist for every
    (db, dist) before plotting.

    For each config, cached MSEs are validated via "_meta" (grid / query % / pad / space) using the .npz
    sidecar's header when fresh (no full array load), or by migrating a matching legacy .json once into .npz.
    Only missing or stale methods are recomputed: LAMa = its output databases, baselines = every distinct
    placement in HIST_SPACE. With pad > 0, baseline embeddings loaded from `grid` are placed in an
    (n + 2*pad) x (n + 2*pad) grid with true coordinates shifted by +pad (cached in a separate _pad<pad>
    pair so pad=0 files are preserved). Methods whose input is missing are left out (and built on a later run
    once the input exists). rebuild=True ignores existing caches and builds everything again.
    Parallel: one worker process per (db, dist, method); the main process merges and writes.
    Returns {(db, dist): json_path}."""
    os.makedirs(hist_dir, exist_ok=True)
    pad = int(pad)
    # nh is read from its own grid (data_loader.DATASET_GRID), so its _meta differs from the others'
    metas = {db: dict(HIST_SPACE, grid=dataset_grid(db, grid), query_pct=float(query_pct), pad=pad) for db in datasets}
    existing_npz, have, tasks = {}, {}, []
    for db in datasets:
        for dist in distributions:
            path = histogram_json_path(db, dist, hist_dir, pad=pad)
            npz_path = histogram_npz_path(path)
            existing_labels = set()
            if not rebuild:
                if _npz_is_fresh(npz_path, path):
                    file_meta, npz_labels = _read_npz_meta_and_methods(npz_path)
                    if _meta_matches(file_meta, metas[db]):
                        if not os.path.exists(path):
                            _, arrays = _load_npz_arrays(npz_path)
                            _write_hist_json(path, metas[db], arrays)
                            _write_hist_npz(npz_path, metas[db], arrays)
                            del arrays
                        existing_npz[(db, dist)] = npz_path
                        existing_labels = npz_labels
                    else:
                        print(f"[HIST] {npz_path}: built for {file_meta or None}, not {metas[db]}: rebuilding")
                elif os.path.exists(path):
                    with open(path) as f:
                        data = json.load(f)
                    file_meta = data.get("_meta", {})
                    if _meta_matches(file_meta, metas[db]):
                        arrays = {k: np.asarray(v[0], dtype=np.float64) for k, v in data.items() if k != "_meta"}
                        del data
                        _write_hist_npz(npz_path, metas[db], arrays)
                        print(f"[HIST] cached binary MSEs -> {npz_path}")
                        existing_npz[(db, dist)] = npz_path
                        existing_labels = set(arrays)
                        del arrays
                    else:
                        del data
                        print(f"[HIST] {path}: built for {file_meta or None}, not {metas[db]}: rebuilding")
            have[(db, dist)] = {}
            tasks += [(base_dir, dataset_grid(db, grid), db, dist, m, query_pct, pad)
                      for m in methods if labels.get(m, m) not in existing_labels]

    def write(db, dist):
        arrays = _load_npz_arrays(existing_npz[(db, dist)])[1] if (db, dist) in existing_npz else {}
        arrays.update(have[(db, dist)])
        if arrays:
            path = histogram_json_path(db, dist, hist_dir, pad=pad)
            npz_path = histogram_npz_path(path)
            # Always write .json before .npz so mtime(npz) >= mtime(json).
            _write_hist_json(path, metas[db], arrays)
            _write_hist_npz(npz_path, metas[db], arrays)
        del arrays
        have[(db, dist)] = None   # free newly computed arrays right away

    changed = set()
    if tasks:
        eff_n = grid_dim(grid) + 2 * pad
        # measured: 0.41 GB at rot_step 10, 0.63 GB at 3 (highway, 50x50); grows with the number of placements
        gb_per_worker = 0.6 * (eff_n / 50.0) ** 2 * max(1.0, 10.0 / HIST_SPACE["rot_step"]) ** 0.5
        workers = workers or _default_hist_workers(len(tasks), gb_per_worker=gb_per_worker)
        pad_msg = f", pad={pad} -> {eff_n}x{eff_n}" if pad else ""
        print(f"[HIST] building {len(tasks)} histogram entries on {workers} processes "
              f"({grid}, {query_pct:g}%{pad_msg}, rebuild={rebuild})")
        pending = {}
        for t in tasks:
            pending[(t[2], t[3])] = pending.get((t[2], t[3]), 0) + 1
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_histogram_method_mses, t) for t in tasks}
            with tqdm(total=len(futures), desc="Histogram JSONs") as bar:
                for fut in as_completed(futures):
                    db, dist, method, mses, msg = fut.result()
                    futures.discard(fut)   # drop the finished future (and its result) right away
                    bar.update(1)
                    if mses is None:
                        print(f"[SKIP] {db} {dist} {method}: {msg}")
                    else:
                        have[(db, dist)][labels.get(method, method)] = np.asarray(mses, dtype=np.float64)
                        changed.add((db, dist))
                    del mses
                    pending[(db, dist)] -= 1
                    if pending[(db, dist)] == 0 and (db, dist) in changed:
                        write(db, dist)   # write each pair as soon as all its methods are in

    paths = {}
    for (db, dist), data in have.items():
        if data is not None and rebuild and data and (db, dist) not in changed:
            write(db, dist)
        paths[(db, dist)] = histogram_json_path(db, dist, hist_dir, pad=pad)
    return paths


def _format_count_millions(value, tick_number):
    """Y ticks of the reconstruction histograms: >= 100K in millions (100000 -> 0.1M, 1500000 -> 1.5M)."""
    if value >= 100_000:
        return f"{round(value / 1e6, 2):g}M"
    return format_y_axis(value, tick_number)


def _nice_count_ticks(max_count, n_ticks=5):
    """n_ticks y ticks from 0 with a nice integer step; the last tick is the top of the axis and is >= max_count."""
    n_intervals = n_ticks - 1
    raw = max(1.0, max_count / n_intervals)
    mag = 10 ** np.floor(np.log10(raw))
    step = next(s * mag for s in (1, 1.5, 2, 2.5, 3, 5, 10) if s * mag >= raw and float(s * mag).is_integer())
    return np.arange(n_ticks) * step


def _panel_ticks(max_val, n_bars=3, unit=100.0):
    """n_bars + 1 equally spaced x ticks from 0 for one panel: the smallest step (a multiple of `unit`) that
    puts max_val on the axis (1948 -> 0/700/1.4K/2.1K; 0, LAMa with only exact DBs -> 0/100/200/300)."""
    step = max(np.ceil(max_val / n_bars / unit - 1e-9), 1.0) * unit
    return np.arange(n_bars + 1) * step


def _max_rounded_ticks(max_val, n_ticks=4, unit=100.0):
    """n_ticks x ticks (= bin edges) from 0 to max_val rounded up to `unit`; the inner ticks split that
    range equally, each rounded up to `unit` (1948 -> 0/700/1.4K/2K, 2241 -> 0/800/1.6K/2.3K).
    max_val 0 (LAMa at 100% gaussian/beta: every DB exact) -> 0..3 units."""
    n_int = max(1, int(n_ticks) - 1)
    hi = max(np.ceil(max_val / unit - 1e-9) * unit, n_int * unit)
    inner = [np.ceil(hi * i / n_int / unit - 1e-9) * unit for i in range(1, n_int)]
    return np.array([0.0] + inner + [hi])


def _nice_axis_scale(max_val, n_ticks):
    """Smallest clean x_max >= max_val divisible into (n_ticks - 1) nice tick intervals."""
    if max_val <= 0.0:
        return 1.0, np.array([0.0, 0.5, 1.0])
    n_intervals = max(1, int(n_ticks) - 1)
    raw_step = max_val / n_intervals
    if raw_step < 10.0:
        unit = 1.0
    elif raw_step < 50.0:
        unit = 10.0
    elif raw_step < 150.0:
        unit = 50.0
    else:
        unit = 100.0
    step = float(np.ceil(raw_step / unit) * unit)
    x_hi = step * n_intervals
    return x_hi, np.linspace(0.0, x_hi, n_intervals + 1)


def plot_reconstruction_histograms(json_path, dataset, dist, output_dir, method_order, colors, labels,
                                   show_supertitle=None, show_subtitles=None, show_xlabel=None,
                                   x_max=None, n_bins=None, x_ticks="auto",
                                   lama_auto_scale=True, panel_gap=0.30,
                                   lama_x_ticks="auto", name_gap=HIST_NAME_GAP,
                                   lama_small_x_ticks=(0, 500, 1000, 1500),
                                   small_x_ticks=(0, 600, 1200, 1800), bars_per_interval=2,
                                   keep_missing=None):
    """bars_per_interval: bars drawn between each pair of adjacent x ticks (each tick interval is split into
    that many equal bins; the ticks themselves do not change). 1 = one bar per interval, as before.

keep_missing: True = a method without data keeps its column as a 'N/A' panel, so stacked rows stay aligned;
    False = its column is dropped. None = True only for DATASET_GRID datasets (nh: no 3D Even Less / Remin).

lama_x_ticks: LAMa's own x-tick positions, which are also its bin edges (len - 1 bars). Takes
    precedence over lama_auto_scale; None = use lama_auto_scale / the shared x_ticks as before.
    lama_x_ticks="auto" (default): LAMa's panel is fitted to its own MSEs (see x_ticks).
    Every x axis has 4 ticks and every y axis 4 ticks, except LAMa's y axis: always 0/2/4/6/8.

    lama_small_x_ticks: used instead of lama_x_ticks (ticks = bin edges) when every LAMa MSE is <= its last
    tick, so LAMa's axis stops at 1.5K when it can. None = off. (5 ticks to 1.5K, i.e. 0/375/750/1125/1500,
    was tried: '1.125K' overlaps '1.5K' at this panel width.)

    x_ticks="auto" (default): every panel has its OWN axis fitted to its own largest MSE (_panel_ticks): n_bins
    (default 3) equal tick intervals from 0, i.e. 4 ticks, step a multiple of 100. (Until 2026-12-18 all panels
    of a figure shared one axis.) small_x_ticks is not used then.

    small_x_ticks: the other methods' ticks (= bin edges) in the figures where LAMa uses lama_small_x_ticks,
    instead of x_ticks, for each method whose MSEs all fit inside them. None = keep x_ticks.

    name_gap: inches between the rotated dataset name and the '# of Solutions' label (measured from
    the drawn label, so tick width does not matter). None = the old fixed position from compute_row_margins.

    panel_gap: horizontal space between adjacent panels, in inches (figure width stays FIG_WIDTH,
    so a bigger gap makes each panel narrower).

    Bins and x-ticks are tied together so every bar sits cleanly between adjacent ticks:
    - x_ticks = sequence of edges (e.g. (0, 1000, 2000, 3000, 4000)): those exact edges ARE the bins
      (len(x_ticks) - 1 bins) unless n_bins is explicitly overridden.
    - x_ticks = int (e.g. 4): that many equal bins from 0..x_max, with ticks placed at every bin edge.
    - x_ticks = None: auto x_max (1500 unpadded, or data max rounded up to 500 padded), n_bins (default 4)
      equal bins, with ticks at every bin edge.
    - lama_auto_scale=True: gives LAMa its own x-axis from 0 to its max (rounded up to clean tick intervals),
      keeping the same number of bars and ticks as the baselines."""
    npz_path = histogram_npz_path(json_path)
    use_npz = _npz_is_fresh(npz_path, json_path)
    if not use_npz and not os.path.exists(json_path):
        print(f"[SKIP] Histogram JSON not found: {json_path}")
        return

    z = None
    mse_data = None
    try:
        available = set()
        stats = {}
        if use_npz:
            z = np.load(npz_path, allow_pickle=False)
            meta = json.loads(str(z["_meta"].item())) if "_meta" in z.files else {}
            for key in z.files:
                if key.startswith("mses:"):
                    label = key[5:]
                    available.add(label)
                    skey = f"stats:{label}"
                    if skey in z.files:
                        cnt, mn, mx = z[skey]
                        stats[label] = (int(cnt), float(mn), float(mx))
                    else:
                        arr = z[key]
                        stats[label] = (len(arr), float(arr.min()), float(arr.max())) if len(arr) else (0, 0.0, 0.0)
        else:
            with open(json_path, 'r') as f:
                mse_data = json.load(f)
            meta = mse_data.get("_meta", {})
            for label, val in mse_data.items():
                if label == "_meta":
                    continue
                available.add(label)
                vals = val[0]
                stats[label] = (len(vals), float(min(vals)), float(max(vals))) if vals else (0, 0.0, 0.0)

        # Filter to ensure we only plot methods available in the cache file
        plot_methods = [m for m in method_order if m in available or labels.get(m, m) in available]
        if keep_missing is None:
            keep_missing = dataset in DATASET_GRID
        if plot_methods and keep_missing:
            plot_methods = list(method_order)
        n_cols = len(plot_methods)

        if n_cols == 0:
            return

        show_super = should_show(SUPERTITLE_DATASET, dataset, show_supertitle)
        show_sub = should_show(SUBTITLE_DATASET, dataset, show_subtitles)
        has_xlabel = should_show(XLABEL_DATASET, dataset, show_xlabel)

        m = compute_row_margins(has_xlabel=has_xlabel, has_subtitles=show_sub, has_big_title=show_super)
        panel_h = ROW_PANEL_HEIGHT
        ylabel_text, ylabel_size = '# of Solutions', FONT_SIZE_LABEL - 2
        ylabel_y = _fit_ylabel(m, panel_h, ylabel_text, ylabel_size)
        fig_w = FIG_WIDTH
        fig_h = m['bottom'] + panel_h + m['top']

        fig, axes = plt.subplots(1, n_cols, figsize=(fig_w, fig_h), sharey=False)
        if n_cols == 1:
            axes = [axes]
        else:
            axes = axes.flatten()

        fig.set_layout_engine(None)

        def _auto_x_max():
            if x_max is not None:
                return float(x_max)
            pad_meta = meta.get("pad", 0)
            if pad_meta:
                all_max = max(
                    (stats[labels.get(m_k, m_k)][2] for m_k in plot_methods
                     if stats.get(labels.get(m_k, m_k), (0,))[0] > 0),
                    default=1500.0,
                )
                return float(np.ceil(all_max / 500.0) * 500.0)
            return 1500.0

        if isinstance(x_ticks, str):
            if x_ticks != "auto":
                raise ValueError(f"x_ticks={x_ticks!r}: use 'auto', an int, a sequence of edges or None")
            base_max = max((stats[labels.get(m_k, m_k)][2] for m_k in plot_methods
                            if m_k != "limits" and stats.get(labels.get(m_k, m_k), (0,))[0] > 0), default=1500.0)
            eff_n_bins = int(n_bins) if n_bins is not None else 3   # 3 bars = 4 ticks
            auto_hi, _ = _nice_axis_scale(base_max, eff_n_bins + 1)
            bins = np.linspace(0.0, auto_hi, eff_n_bins + 1)
            tick_positions = bins
        elif isinstance(x_ticks, (int, np.integer)):
            eff_n_bins = int(x_ticks)
            bins = np.linspace(0.0, _auto_x_max(), eff_n_bins + 1)
            tick_positions = bins
        elif x_ticks is not None:
            tick_positions = np.asarray(list(x_ticks), dtype=float)
            if n_bins is None:
                bins = tick_positions
            else:
                bins = np.linspace(float(tick_positions[0]), float(tick_positions[-1]), int(n_bins) + 1)
        else:
            eff_n_bins = int(n_bins) if n_bins is not None else 4
            bins = np.linspace(0.0, _auto_x_max(), eff_n_bins + 1)
            tick_positions = bins

        x_lo, x_hi = float(bins[0]), float(bins[-1])
        num_bars = len(bins) - 1
        num_ticks = len(tick_positions)

        lama_cnt, _, lama_mx = stats.get(labels.get("limits", "limits"), (0, 0.0, 0.0))
        lama_small = (lama_x_ticks is not None and lama_small_x_ticks is not None and "limits" in plot_methods
                      and lama_cnt > 0 and lama_mx <= lama_small_x_ticks[-1])

        for ax, method in zip(axes, plot_methods):
            # Rust outputs labels directly for this struct, so we fetch by the label name
            method_key = labels.get(method, method)
            cnt, mn, mx = stats.get(method_key, (0, 0.0, 0.0))
            c = colors.get(method, '#000000')

            if cnt == 0:
                if keep_missing:
                    ax.text(0.5, 0.5, 'N/A', transform=ax.transAxes, ha='center', va='center',
                            fontsize=FONT_SIZE_LABEL, color='0.4')
                    ax.set_xticks([])
                    ax.set_yticks([])
                    if show_sub:
                        ax.set_title(f'{method_key}', fontsize=FONT_SIZE_SUBTITLE)
                continue

            if isinstance(lama_x_ticks if method == "limits" else x_ticks, str):
                # "auto": each panel's own axis, fitted to its own largest MSE
                panel_ticks = _panel_ticks(mx, n_bars=len(tick_positions) - 1)
                panel_bins = panel_ticks
                panel_lo, panel_hi = float(panel_ticks[0]), float(panel_ticks[-1])
            elif lama_x_ticks is not None and method == "limits":
                if lama_small:
                    panel_ticks = np.asarray(list(lama_small_x_ticks), dtype=float)
                else:
                    panel_ticks = np.asarray(list(lama_x_ticks), dtype=float)
                panel_bins = panel_ticks
                panel_lo, panel_hi = float(panel_ticks[0]), float(panel_ticks[-1])
            elif lama_auto_scale and method == "limits":
                l_hi, l_ticks = _nice_axis_scale(mx, num_ticks)
                panel_bins = np.linspace(0.0, l_hi, num_bars + 1)
                panel_lo, panel_hi = 0.0, l_hi
                panel_ticks = l_ticks
            elif (lama_small and small_x_ticks is not None and method != "limits" and not isinstance(x_ticks, str)
                  and small_x_ticks[0] <= mn and mx <= small_x_ticks[-1]):
                # only when all of this method's MSEs fit (Spitz gaussian/beta reach 2177: they keep x_ticks)
                panel_ticks = np.asarray(list(small_x_ticks), dtype=float)
                panel_bins = panel_ticks
                panel_lo, panel_hi = float(panel_ticks[0]), float(panel_ticks[-1])
            else:
                panel_bins = bins
                panel_lo, panel_hi = x_lo, x_hi
                panel_ticks = tick_positions

            # Load one method's MSE array at a time, bin in NumPy, and free it before plotting the next panel.
            mses = (np.asarray(z[f"mses:{method_key}"], dtype=np.float64) if use_npz
                    else np.asarray(mse_data[method_key][0], dtype=np.float64))
            if not isinstance(lama_x_ticks if method == "limits" else x_ticks, str) and lama_x_ticks is not None and method == "limits":
                n_out = int(np.count_nonzero((mses < panel_lo) | (mses > panel_hi)))
                if n_out:
                    print(f"[WARN] {dataset} {dist} LAMa: {n_out} of {cnt} MSEs outside "
                          f"lama_x_ticks [{panel_lo:g}, {panel_hi:g}] (max {mx:.1f}), not shown")

            # bars_per_interval bars between each pair of adjacent ticks (ticks unchanged)
            edges = np.asarray(panel_bins, dtype=float)
            k = max(1, int(bars_per_interval))
            hist_bins = np.concatenate([np.linspace(a, b, k + 1)[:-1] for a, b in zip(edges[:-1], edges[1:])]
                                       + [edges[-1:]])
            counts, _ = np.histogram(mses, bins=hist_bins)
            del mses
            ax.hist(hist_bins[:-1], bins=hist_bins, weights=counts, color=c, alpha=0.55,
                    edgecolor=c, linewidth=0.6, rwidth=0.9)
            ax.set_xlim(panel_lo, panel_hi)

            if show_sub:
                ax.set_title(f'{method_key}', fontsize=FONT_SIZE_SUBTITLE)

            if ax == axes[0]:
                ax.set_ylabel(ylabel_text, fontsize=ylabel_size)
                ax.yaxis.label.set_y(ylabel_y)

            ax.tick_params(axis='x', labelsize=FONT_SIZE_TICK)
            ax.tick_params(axis='y', labelsize=FONT_SIZE_TICK)

            # 4 y ticks; the top of the axis is the last tick
            # LAMa: always 0/2/4/6/8 (at most 8 output DBs at 100%; nh: 16, at most 7 in one bar)
            y_ticks = np.linspace(0, 8, 5) if method == "limits" else _nice_count_ticks(max(counts), n_ticks=4)
            ax.set_yticks(y_ticks)
            ax.set_ylim(0, y_ticks[-1])
            ax.set_xticks(panel_ticks)

            ax.yaxis.set_major_formatter(FuncFormatter(_format_count_millions))
            ax.xaxis.set_major_formatter(FuncFormatter(format_y_axis))

            ax.grid(axis='y', linestyle='--', alpha=0.7)

        axes_mid_x = (m['left'] + (fig_w - m['left'] - m['right']) / 2) / fig_w
        axes_mid_y = (m['bottom'] + panel_h / 2) / fig_h

        # Rotated dataset label on the left
        name_text = fig.text(m['name_x'] / fig_w, axes_mid_y, format_db_name(dataset), va='center', ha='center',
                             rotation='vertical', fontsize=FONT_SIZE_BIG_LABEL, fontweight='bold')

        # Centered global x-label
        if has_xlabel:
            fig.text(axes_mid_x, m['xlabel_y'] / fig_h, 'MSE', va='center', ha='center', fontsize=FONT_SIZE_BIG_LABEL)

        # Centered top big title for the current distribution
        if show_super:
            fig.text(axes_mid_x, (m['bottom'] + panel_h + m['big_title_y']) / fig_h, f'{dist.capitalize()} Dist.',
                     va='center', ha='center', fontsize=FONT_SIZE_BIG_TITLE, fontweight='bold')

        wspace = panel_wspace(n_cols, m['left'], m['right'], panel_gap, fig_w)
        plt.subplots_adjust(left=m['left'] / fig_w, right=1 - m['right'] / fig_w,
                            bottom=m['bottom'] / fig_h, top=(m['bottom'] + panel_h) / fig_h, wspace=wspace)
        if name_gap is not None:
            _place_name_left_of_ylabel(fig, axes[0], name_text, name_gap)

        filename = f'mse_histogram_{dataset}_{dist}.pdf'
        plt.savefig(os.path.join(output_dir, filename), format='pdf', bbox_inches='tight', pad_inches=SAVE_PAD_INCHES,
                    bbox_extra_artists=_tight_artists(fig, axes[0]))
        plt.close(fig)
    finally:
        if z is not None:
            z.close()



def _init_plot_worker(rc):
    """Worker initializer: the parent's matplotlib style (setup_sleek_style). Python 3.14 starts workers
    with forkserver, so rcParams set in the parent are NOT inherited."""
    import matplotlib
    matplotlib.use("Agg")
    plt.rcParams.update(rc)


def _plot_histogram_task(args):
    json_path, db, dist, kwargs = args
    plot_reconstruction_histograms(json_path, db, dist, **kwargs)
    return db, dist


def plot_reconstruction_histograms_parallel(hist_paths, datasets, distributions, output_dir, method_order, colors,
                                            labels, workers=None, gb_per_worker=0.35, **plot_kwargs):
    """plot_reconstruction_histograms for every (db, dist) in parallel, one process per figure.
    With binary .npz sidecars each worker loads only one method's array at a time; workers=None uses
    CPUs - 4 capped by MemAvailable / gb_per_worker."""
    import matplotlib
    tasks = [(hist_paths[(db, dist)], db, dist,
              dict(plot_kwargs, output_dir=output_dir, method_order=method_order, colors=colors, labels=labels))
             for db in datasets for dist in distributions]
    workers = workers or _default_hist_workers(len(tasks), gb_per_worker=gb_per_worker)
    rc = {k: v for k, v in matplotlib.rcParams.items() if k not in ("backend", "backend_fallback")}
    print(f"[HIST] plotting {len(tasks)} histogram figures on {workers} processes")
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_plot_worker, initargs=(rc,)) as pool:
        futures = [pool.submit(_plot_histogram_task, t) for t in tasks]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Histogram plots"):
            fut.result()



def _recon_mse_cache_path(recon_path, suffix="", cache_dir=RECON_MSE_CACHE_DIR):
    abs_path = os.path.abspath(recon_path)
    stem = os.path.splitext(os.path.basename(abs_path))[0]
    digest = hashlib.sha1(abs_path.encode()).hexdigest()[:8]
    return os.path.join(cache_dir, f"{stem}_{digest}{suffix}.npz")


def _load_or_compute_recon_mses(recon_path, compute_fn, suffix="", cache_dir=RECON_MSE_CACHE_DIR):
    """Cache precomputed MSEs for a reconstruction JSON under HIST_DIR/recon_mse_cache/, keyed by (mtime_ns, size)."""
    st = os.stat(recon_path)
    sig = np.array([st.st_mtime_ns, st.st_size], dtype=np.int64)
    cache_path = _recon_mse_cache_path(recon_path, suffix=suffix, cache_dir=cache_dir)
    if os.path.exists(cache_path):
        try:
            with np.load(cache_path, allow_pickle=False) as z:
                if "sig" in z.files and "mses" in z.files and np.array_equal(z["sig"], sig):
                    return np.asarray(z["mses"], dtype=np.float64)
        except Exception:
            pass
    mses = np.asarray(compute_fn(), dtype=np.float64)
    os.makedirs(cache_dir, exist_ok=True)
    tmp = os.path.splitext(cache_path)[0] + ".tmp.npz"
    np.savez(tmp, sig=sig, mses=mses)
    os.replace(tmp, cache_path)
    return mses


def _stream_reconstruction_mses(path, chunk_size=4 * 1024 * 1024):
    """Stream-read a `[ [ {true, reconstructed}, ... ], ... ]` reconstruction JSON file
    one database at a time so multi-GB files (e.g. 1M DBs ~ 13 GB) use O(1) RAM."""
    return [calculate_mse([p["true"] for p in run], [p["reconstructed"] for p in run])
            for run in _iter_reconstruction_runs(path, chunk_size)]


def _iter_reconstruction_runs(path, chunk_size=4 * 1024 * 1024):
    """Yield the databases (`run` = list of {true, reconstructed}) of a reconstruction JSON one at a time."""
    decoder = json.JSONDecoder()
    buf = ""
    idx = 0
    eof = False

    def refill(f):
        nonlocal buf, idx, eof
        if idx > 0:
            buf = buf[idx:]
            idx = 0
        chunk = f.read(chunk_size)
        if not chunk:
            eof = True
            return False
        buf += chunk
        return True

    with open(path, 'r') as f:
        # Advance to opening '[' of the outer list
        while True:
            while idx < len(buf) and buf[idx] in ' \t\r\n':
                idx += 1
            if idx < len(buf):
                if buf[idx] != '[':
                    raise ValueError(f"Expected '[' at start of {path}")
                idx += 1
                break
            if not refill(f):
                return

        # Decode one database (`run`) at a time
        while True:
            while True:
                while idx < len(buf) and buf[idx] in ' \t\r\n,':
                    idx += 1
                if idx < len(buf):
                    break
                if not refill(f):
                    return
            if buf[idx] == ']':
                return

            while True:
                try:
                    run, idx = decoder.raw_decode(buf, idx)
                    break
                except json.JSONDecodeError:
                    if not refill(f):
                        raise

            yield run
            if idx >= chunk_size:
                buf = buf[idx:]
                idx = 0


def plot_lama_flat_distributions(base_dir, dataset, output_dir, grid="50x50_pad10",
                                 show_subtitles=None, show_xlabel=None):
    """Replaces plot_lama_distributions from flat_dist_hist.rs"""
    distributions = ["gaussian", "uniform", "flat"]
    dist_to_mse = {}

    # 1. Load the Data dynamically (new _p1 naming first, legacy _e0_d* fallback for 15x15)
    for dist in distributions:
        candidates = [
            f"{base_dir}/{grid}/{dataset}/limits/{dataset}_{dist}_p1_reconstruction.json",
            f"{base_dir}/{grid}/{dataset}/limits/{dataset}_{dist}_e0_d0.1_reconstruction.json",
            f"{base_dir}/{grid}/{dataset}/limits/{dataset}_{dist}_e0_d0.001_reconstruction.json",
        ]
        path = next((p for p in candidates if os.path.exists(p)), None)
        if path is None:
            print(f"[SKIP] LAMa Flat data not found: {candidates[0]}")
            continue

        mses = _load_or_compute_recon_mses(path, lambda p=path: _stream_reconstruction_mses(p))

        if len(mses):
            print(f"{dataset} ({grid}) {dist}: {len(mses)} DBs, "
                  f"min MSE {min(mses):.2f}, max MSE {max(mses):.2f}")
            dist_to_mse[dist] = mses

    plot_dists = [d for d in distributions if d in dist_to_mse]
    n_cols = len(plot_dists)
    if n_cols == 0:
        return

    # 2. Setup Canvas
    show_sub = should_show(SUBTITLE_DATASET, dataset, show_subtitles)
    has_xlabel = should_show(XLABEL_DATASET, dataset, show_xlabel)
    m = compute_row_margins(has_xlabel=has_xlabel, has_subtitles=show_sub)
    panel_h = ROW_PANEL_HEIGHT
    ylabel_y = _fit_ylabel(m, panel_h, '# of Solutions', FONT_SIZE_LABEL)
    fig_w = FIG_WIDTH
    fig_h = m['bottom'] + panel_h + m['top']

    fig, axes = plt.subplots(1, n_cols, figsize=(fig_w, fig_h), sharey=False)
    if n_cols == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    fig.set_layout_engine(None)
    lama_color = '#0072B2'

    # 3. Plot Histograms
    for i, (ax, dist) in enumerate(zip(axes, plot_dists)):
        mses = dist_to_mse[dist]

        min_mse = 0.0
        raw_max = max(mses)
        all_zero = raw_max <= 0.0
        local_max_mse = 1.0 if all_zero else raw_max * 1.05

        bins = np.linspace(min_mse, local_max_mse, 7)

        ax.hist(mses, bins=bins, color=lama_color, alpha=0.55, edgecolor=lama_color, linewidth=0.6, rwidth=0.9)

        if show_sub:
            ax.set_title(f'{dist.capitalize()} Dist.', fontsize=FONT_SIZE_SUBTITLE)

        if all_zero and len(mses) <= 2:
            ax.set_ylim(0, 2)

        if i == 0:
            ax.set_ylabel('# of Solutions', fontsize=FONT_SIZE_LABEL)
            ax.yaxis.label.set_y(ylabel_y)

        ax.tick_params(axis='x', labelsize=FONT_SIZE_TICK)
        ax.tick_params(axis='y', labelsize=FONT_SIZE_TICK)

        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax.yaxis.set_major_formatter(FuncFormatter(format_y_axis))

        if all_zero:
            ax.set_xticks([0.0, 0.5, 1.0])
            ax.set_xticklabels(['0', '0.5', '1'], fontsize=FONT_SIZE_TICK)
        else:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
            ax.xaxis.set_major_formatter(FuncFormatter(format_y_axis))

        ax.grid(axis='y', linestyle='--', alpha=0.7)

    axes_mid_x = (m['left'] + (fig_w - m['left'] - m['right']) / 2) / fig_w
    axes_mid_y = (m['bottom'] + panel_h / 2) / fig_h

    # 4. Rotated dataset label on the left & global x-label
    fig.text(m['name_x'] / fig_w, axes_mid_y, format_db_name(dataset), va='center', ha='center',
             rotation='vertical', fontsize=FONT_SIZE_BIG_LABEL, fontweight='bold')
    if has_xlabel:
        fig.text(axes_mid_x, m['xlabel_y'] / fig_h, 'MSE', va='center', ha='center', fontsize=FONT_SIZE_BIG_LABEL)

    wspace = panel_wspace(n_cols, m['left'], m['right'], 0.30, fig_w)
    plt.subplots_adjust(left=m['left'] / fig_w, right=1 - m['right'] / fig_w,
                        bottom=m['bottom'] / fig_h, top=(m['bottom'] + panel_h) / fig_h, wspace=wspace)

    filename = f'histogram_{dataset}_lama_flat.pdf'
    plt.savefig(os.path.join(output_dir, filename), format='pdf', bbox_inches='tight', pad_inches=SAVE_PAD_INCHES,
                bbox_extra_artists=_tight_artists(fig, axes[0]))
    plt.close(fig)


def _fit_noise_layout(fig, n_cols, ax_h, gap, margins, name_text, super_text, xlabel_text=None,
                      name_x=0.10, xlabel_y=0.10, big_title_y=0.35,
                      target_width=FIG_WIDTH, pad=SAVE_PAD_INCHES):
    """Place axes and figure texts from margins in inches while keeping total figure width fixed at
    target_width so every stacked row aligns and shares the exact same font scale. Any horizontal
    overflow widens margins by shrinking ax_w; vertical overflow grows fig_h."""
    title_above = ax_h + big_title_y

    def place():
        ax_w = (target_width - margins["left"] - margins["right"] - (n_cols - 1) * gap) / n_cols
        fig_w = target_width
        fig_h = margins["bottom"] + ax_h + margins["top"]
        fig.set_size_inches(fig_w, fig_h)
        fig.subplots_adjust(left=margins["left"] / fig_w, right=1 - margins["right"] / fig_w,
                            bottom=margins["bottom"] / fig_h, top=1 - margins["top"] / fig_h,
                            wspace=gap / ax_w)
        axes_mid_x = (margins["left"] + (fig_w - margins["left"] - margins["right"]) / 2) / fig_w
        name_text.set_position((name_x / fig_w, (margins["bottom"] + ax_h / 2) / fig_h))
        if xlabel_text is not None:
            xlabel_text.set_position((axes_mid_x, xlabel_y / fig_h))
        if super_text is not None:
            super_text.set_position((axes_mid_x, (margins["bottom"] + title_above) / fig_h))
        return fig_w, fig_h

    fig_w, fig_h = place()
    renderer = fig.canvas.get_renderer()
    fig.canvas.draw()
    labels = [lab for ax in fig.axes for lab in (ax.xaxis.label, ax.yaxis.label) if lab.get_text()]
    content = Bbox.union([fig.get_tightbbox(renderer)] +
                         [lab.get_window_extent(renderer).transformed(fig.dpi_scale_trans.inverted())
                          for lab in labels])
    grow = {"left": pad - content.x0, "bottom": pad - content.y0,
            "right": content.x1 - (fig_w - pad), "top": content.y1 - (fig_h - pad)}
    for side, extra in grow.items():
        if extra > 0:
            margins[side] += extra
    place()


def _noise_recon_path(base_dir, grids, dataset, dist, query_pct, noise):
    """First existing <grid>/<dataset>/limits/<dataset>_<dist>_p<q>_noise<tv>_reconstruction.json over grids
    (in order), as (grid, path); (None, None) if no grid has it. q as Rust f64 Display (1.0 -> "1")."""
    name = f"{dataset}_{dist}_p{float(query_pct):g}_noise{noise:g}_reconstruction.json"
    for grid in ([grids] if isinstance(grids, str) else grids):
        path = f"{base_dir}/{grid}/{dataset}/limits/{name}"
        if os.path.exists(path):
            return grid, path
    return None, None


def _square_side(grid):
    """n of an 'n x n[_...]' grid dir name (50x50, 50x50_pad10 -> 50), None if it is not a square 2D grid.
    Padded runs write coordinates unpadded (0..n-1, two_d.rs), and the padded grid has the same centre."""
    import re
    mt = re.match(r"^(\d+)x(\d+)(?:_|$)", grid)
    return int(mt.group(1)) if mt and mt.group(1) == mt.group(2) else None


def _symmetry_space_mses(runs, n):
    """MSE of every DISTINCT image of every database in runs under the 8 symmetries of the n x n grid.
    Under uniform the 8 images have identical leakage, so they are all part of the reconstruction space."""
    hi = n - 1
    maps = [lambda x, y: (x, y), lambda x, y: (hi - x, y), lambda x, y: (x, hi - y), lambda x, y: (hi - x, hi - y),
            lambda x, y: (y, x), lambda x, y: (hi - y, x), lambda x, y: (y, hi - x), lambda x, y: (hi - y, hi - x)]
    seen, mses = set(), []
    for run in runs:
        true = [p["true"] for p in run]
        for f in maps:
            img = tuple(f(*p["reconstructed"][:2]) for p in run)
            if img in seen:
                continue
            seen.add(img)
            mses.append(calculate_mse(true, [list(q) for q in img]))
    return mses


def plot_lama_noise_distributions(base_dir, dataset, output_dir, dist="gaussian", noises=(0.01, 0.03, 0.05),
                                  grid=("50x50", "50x50_pad10"), query_pct=0.3, min_uniform_dbs=8,
                                  show_xlabel=None,
                                  show_titles=None, show_supertitle=None, show_subtitles=None):
    """Like plot_lama_flat_distributions, but one column per TV distance of the known query distribution
    from the true one (noise sweep, results <dataset>_<dist>_p<query_pct>_noise<tv>).

    grid: one grid dir, or a sequence searched in order per TV level (default 50x50, then 50x50_pad10;
    was "15x15"). MSE is translation-invariant, so padded and unpadded runs are on the same scale.
    query_pct: query fraction of the runs (default 0.3; main.py plots 0.05 and 0.3: sampled, attacker
    unaware of the noise; 1.0 = perfect setting, where at 50x50 gaussian/beta lack several TV levels).
    Missing TV levels get an empty panel so stacked rows stay aligned.
    min_uniform_dbs: under uniform, a run with fewer output databases than this (default 8) is shown as its
    full reconstruction space instead: every distinct image of its outputs under the 8 grid symmetries
    (identical uniform leakage). None/0 = off.
    Files are stream-read (several 50x50 p1 ones are 1-2 GB).

    show_titles: optional override for both the per-column 'TV <x>' subtitles and the '<Dist> Distribution'
    super title; None = use SUPERTITLE_DATASET / SUBTITLE_DATASET from globals_vars.py.
    show_xlabel: draw the 'MSE' x label under the middle column; None = use XLABEL_DATASET."""
    show_super = should_show(SUPERTITLE_DATASET, dataset, show_supertitle if show_supertitle is not None else show_titles)
    show_sub = should_show(SUBTITLE_DATASET, dataset, show_subtitles if show_subtitles is not None else show_titles)
    show_xlabel = should_show(XLABEL_DATASET, dataset, show_xlabel)
    noise_to_mse = {}

    for noise in noises:
        used_grid, path = _noise_recon_path(base_dir, grid, dataset, dist, query_pct, noise)
        if path is None:
            print(f"[SKIP] LAMa noise data not found: {dataset} {dist} p{float(query_pct):g} TV {noise:g} in {grid}")
            continue

        keep = min_uniform_dbs if (dist == "uniform" and min_uniform_dbs) else 0

        def _compute_noise_mses(p=path, ug=used_grid, k=keep):
            mses_local, first_runs = [], []
            for run in _iter_reconstruction_runs(p):
                mses_local.append(calculate_mse([pt["true"] for pt in run], [pt["reconstructed"] for pt in run]))
                if len(first_runs) < k:
                    first_runs.append(run)
            if mses_local and len(mses_local) < k:
                n = _square_side(ug)
                if n is None:
                    print(f"[WARN] {ug} is not a square 2D grid: no symmetry expansion for {p}")
                else:
                    n_out = len(mses_local)
                    mses_local = _symmetry_space_mses(first_runs, n)
                    print(f"{dataset} {dist} p{float(query_pct):g} TV {noise:g} ({ug}): {n_out} DBs "
                          f"-> {len(mses_local)} with the 8 grid symmetries")
            return mses_local

        mses = _load_or_compute_recon_mses(path, _compute_noise_mses, suffix=f"_sym{keep}" if keep else "")
        if len(mses) == 0:
            print(f"[SKIP] LAMa noise data empty: {path}")
            continue
        noise_to_mse[noise] = mses
        print(f"{dataset} {dist} p{float(query_pct):g} TV {noise:g} ({used_grid}): {len(mses)} DBs, "
              f"min MSE {min(mses):.2f}, max MSE {max(mses):.2f}")

    if not noise_to_mse:
        return

    # keep every requested TV as a column (empty if missing), so rows of one figure line up
    plot_noises = list(noises)
    n_cols = len(plot_noises)

    # Fixed FIG_WIDTH layout in inches: axes keep the same width across stacked rows.
    m = compute_row_margins(has_xlabel=show_xlabel, has_subtitles=show_sub, has_big_title=show_super)
    ax_h, gap = ROW_PANEL_HEIGHT, 0.30
    margins = {"left": m["left"], "right": m["right"], "bottom": m["bottom"], "top": m["top"]}

    fig, axes = plt.subplots(1, n_cols, figsize=(FIG_WIDTH, 1.0), sharey=False)
    axes = [axes] if n_cols == 1 else axes.flatten()
    fig.set_layout_engine(None)
    lama_color = '#0072B2'

    for i, (ax, noise) in enumerate(zip(axes, plot_noises)):
        if show_sub:
            ax.set_title(f'TV {noise:g}', fontsize=FONT_SIZE_SUBTITLE)
        if i == 0:
            ax.set_ylabel('# of Solutions', fontsize=FONT_SIZE_LABEL)
        if noise not in noise_to_mse:
            ax.text(0.5, 0.5, 'no result', transform=ax.transAxes, ha='center', va='center',
                    fontsize=FONT_SIZE_TICK, color='0.4')
            ax.set_xticks([])
            ax.set_yticks([])
            continue

        # Plot MSEs rounded to 2 dp (e.g. 0.006 counts as 0.01), so bars sit on the 0.01 ticks
        mses = np.round(noise_to_mse[noise], 2)
        local_max_mse = max(mses)
        all_zero = local_max_mse <= 0.0
        local_max_mse = 1.0 if all_zero else local_max_mse * 1.05

        bins = np.linspace(0.0, local_max_mse, 7)
        ax.hist(mses, bins=bins, color=lama_color, alpha=0.55, edgecolor=lama_color, linewidth=0.6, rwidth=0.9)

        ax.tick_params(axis='x', labelsize=FONT_SIZE_TICK)
        ax.tick_params(axis='y', labelsize=FONT_SIZE_TICK)

        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax.yaxis.set_major_formatter(FuncFormatter(format_y_axis))

        if all_zero:
            # Every reconstruction is exact: show a 0..1 axis instead of a degenerate one
            ax.set_xticks([0.0, 0.5, 1.0])
            ax.set_xticklabels(['0', '0.5', '1'], fontsize=FONT_SIZE_TICK)
        elif local_max_mse < 1.0:
            # Small (rounded) MSEs: ticks on multiples of 0.01 labelled to 2 dp, instead of 0.002, 0.004, ...
            n_hundredths = int(np.floor(local_max_mse / 0.01 + 1e-9))   # >= 1: the largest MSE is >= 0.01
            step = next(s for s in (1, 2, 5, 10, 20, 25, 50) if n_hundredths / s <= 3)   # at most 3 intervals
            ax.set_xticks(np.arange(0, n_hundredths + 1, step) * 0.01)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{round(v, 2):g}"))
        else:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
            ax.xaxis.set_major_formatter(FuncFormatter(format_y_axis))

        ax.grid(axis='y', linestyle='--', alpha=0.7)

    name_text = fig.text(0, 0, format_db_name(dataset), va='center', ha='center',
                         rotation='vertical', fontsize=FONT_SIZE_BIG_LABEL, fontweight='bold')
    xlabel_text = fig.text(0, 0, 'MSE', va='center', ha='center',
                           fontsize=FONT_SIZE_BIG_LABEL) if show_xlabel else None
    super_text = fig.text(0, 0, f'{dist.capitalize()} Distribution', va='center', ha='center',
                          fontsize=FONT_SIZE_BIG_TITLE, fontweight='bold') if show_super else None

    _fit_noise_layout(fig, n_cols, ax_h, gap, margins, name_text, super_text,
                      xlabel_text=xlabel_text, name_x=m['name_x'],
                      xlabel_y=m['xlabel_y'], big_title_y=m['big_title_y'])

    pct_suffix = "" if float(query_pct) == 1.0 else f"_p{float(query_pct):g}"
    filename = f'histogram_{dataset}_{dist}{pct_suffix}_tv.pdf'
    plt.savefig(os.path.join(output_dir, filename), format='pdf')
    plt.close(fig)
