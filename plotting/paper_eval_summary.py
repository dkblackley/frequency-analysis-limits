"""
Text summary of the realistic-case (sampled queries) results for writing Section 6.2 of the paper.
Run from the plotting folder:  python paper_eval_summary.py [--grid 50x50] [--qs 1,2,3,5,10,20,30] [-j 8] > summary.md
Configs are scored in parallel (-j worker processes, default 8: a 1000-DB highway run needs ~1.1 GB per worker);
progress goes to stderr.

Reads only existing outputs in ../databases (never re-runs anything); a missing file is printed as MISSING.
Every number is computed the same way as the figure / table it feeds:
  * Box plots (fig:big_combined_figure): data_loader.build_box_data -> MSE (calculate_mse, not /dims) of every
    database in each method's reconstruction space (LAMa: its output DBs; Even Less / Remin: 1000 draws).
  * Output quality (fig:worst_case): data_loader.compute_dataset_metrics -> hull centroid / diameter MSE (/dims).
  * tab:output_quality: max over records of the Euclidean distance between the record's centroid (diameter
    midpoint) placement and its true value, i.e. the worst-case distance of a single reconstructed point.
  * Higher dimensions: hull centroid MSE of the gaussian 30% runs (grid 2D..6D, New Hampshire).
LAMa's databases are scored as saved (no orientation from the truth; data_loader ORIENTATION note).
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist

from data_loader import baseline_space, compute_dataset_metrics, lama_space
from globals_vars import format_db_name

BASE_DIR = "../databases"
DATASETS = ["spitz", "cali", "busstop", "drink", "highway", "shopparis"]
DISTS = ["uniform", "gaussian", "beta"]
METHODS = ["limits", "even_less", "remin"]
LABEL = {"limits": "LAMa", "even_less": "Even Less", "remin": "Remin"}
HIGHDIM = [("2D", "6x6", "grid"), ("3D", "6x6x6", "grid"), ("4D", "6x6x6x6", "grid"),
           ("5D", "6x6x6x6x6", "grid"), ("6D", "6x6x6x6x6x6", "grid"), ("New Hampshire", "16x16x14", "nh")]
M = "MISSING"


def f(v, nd=1):
    if v is None:
        return M
    if isinstance(v, str):
        return v
    return f"{v:.{nd}f}" if abs(v) < 1e4 else f"{v:.2e}"


def table(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join("---" for _ in header) + "|")
    for r in rows:
        print("| " + " | ".join(f(c) if not isinstance(c, int) else str(c) for c in r) + " |")
    print()


def load_results(grid, db, dist, q):
    try:
        with open(f"{BASE_DIR}/{grid}/{db}/limits/results_{db}_{dist}_p{q / 100:g}.json") as fh:
            return json.load(fh)
    except FileNotFoundError:
        return None


def space(grid, db, dist, method, q):
    if method == "limits":
        return lama_space(BASE_DIR, grid, db, dist, q)
    return baseline_space(BASE_DIR, grid, db, dist, method, q)


def hull_stats(A, true):
    """One convex hull per record over all databases (A: (#DBs, #records, dims)). Returns
    (centroid MSE, diameter MSE) exactly as data_loader.compute_dataset_metrics, plus the max over records of
    the Euclidean distance of the hull centroid / diameter midpoint to the truth (tab:output_quality)."""
    cents, mids = np.empty_like(true), np.empty_like(true)
    for i in range(true.shape[0]):
        v = np.unique(A[:, i], axis=0)
        if len(v) > 2:
            try:
                v = v[ConvexHull(v).vertices]
            except Exception:
                pass
        cents[i] = v.mean(0)
        if len(v) > 1:
            dm = cdist(v, v)
            a, b = np.unravel_index(dm.argmax(), dm.shape)
            mids[i] = (v[a] + v[b]) / 2
        else:
            mids[i] = v[0]
    dc, dd = cents - true, mids - true
    dims = true.shape[1]
    return (float(np.mean(np.sum(dc ** 2, 1) / dims)), float(np.mean(np.sum(dd ** 2, 1) / dims)),
            float(np.linalg.norm(dc, axis=1).max()), float(np.linalg.norm(dd, axis=1).max()))


def config_stats(grid, db, dist, q, method):
    true, sp = space(grid, db, dist, method, q)
    if sp is None:
        return None
    true = np.asarray(true, dtype=float)
    A = np.stack(sp).astype(float)
    del sp
    mses = np.mean(np.sum((A - true) ** 2, axis=2), axis=1)  # calculate_mse per database
    cent, diam, eps_cent, eps_diam = hull_stats(A, true)
    return {"k": len(A), "median": float(np.median(mses)), "q1": float(np.percentile(mses, 25)),
            "q3": float(np.percentile(mses, 75)), "cent": cent, "diam": diam,
            "eps_cent": eps_cent, "eps_diam": eps_diam}


def _job(args):
    global BASE_DIR
    BASE_DIR = args[0]
    return args[1:], config_stats(*args[1:])


def all_stats(keys, jobs):
    """{(grid, db, dist, q, method): config_stats} for every key, in `jobs` processes (largest files first)."""
    def size(k):
        grid, db, dist, q, m = k
        p = (f"{BASE_DIR}/{grid}/{db}/limits/{db}_{dist}_p{q / 100:g}_reconstruction.json" if m == "limits"
             else "")
        return os.path.getsize(p) if p and os.path.exists(p) else 0
    keys = sorted(keys, key=size, reverse=True)
    out = {}
    if jobs <= 1:
        for n, k in enumerate(keys, 1):
            out[k] = config_stats(*k)
            print(f"\r[{n}/{len(keys)}] {' '.join(map(str, k))}      ", end="", file=sys.stderr, flush=True)
    else:
        with ProcessPoolExecutor(jobs) as ex:
            futs = [ex.submit(_job, (BASE_DIR,) + k) for k in keys]
            for n, fu in enumerate(as_completed(futs), 1):
                k, v = fu.result()
                out[k] = v
                print(f"\r[{n}/{len(keys)}] {' '.join(map(str, k))}      ", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    return out


def trend(vals):
    """'flat' if max - min <= 10% of the mean, else 'down' if non-increasing, 'down*' if only last < first, else 'up'."""
    v = [x for x in vals if x is not None]
    if len(v) < 2:
        return M
    if max(v) - min(v) <= 0.1 * max(abs(np.mean(v)), 1e-9):
        return "flat"
    if all(b <= a + 1e-9 for a, b in zip(v, v[1:])):
        return "down"
    return "down*" if v[-1] < v[0] else "up"


def main():
    global BASE_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", default="../databases")
    ap.add_argument("--grid", default="50x50")
    ap.add_argument("--qs", default="1,2,3,5,10,20,30", help="query percents (missing ones are reported)")
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--dists", default=",".join(DISTS))
    ap.add_argument("--no-highdim", action="store_true")
    ap.add_argument("-j", "--jobs", type=int, default=8, help="worker processes (~1.1 GB each for big runs)")
    a = ap.parse_args()
    BASE_DIR = a.base_dir
    grid, qs = a.grid, [float(x) for x in a.qs.split(",")]
    dbs, dists = a.datasets.split(","), a.dists.split(",")

    R = all_stats([(grid, db, dist, q, m) for db in dbs for dist in dists for q in qs for m in METHODS], a.jobs)
    S = {k[1:]: v for k, v in R.items()}
    g = lambda db, dist, q, m, key: (S[(db, dist, q, m)] or {}).get(key)
    present = [q for q in qs if any(S[(db, dist, q, "limits")] for db in dbs for dist in dists)]

    print(f"# Realistic-case summary, {grid}\n")
    print(f"Query %s with LAMa results: {', '.join(f'{q:g}%' for q in present) or 'none'}. "
          f"Requested but absent: {', '.join(f'{q:g}%' for q in qs if q not in present) or 'none'}.\n")

    # ---- 0. Coverage / consistency
    print("## 0. LAMa runs: #DBs output / all pairs within eps / eps\n")
    rows = []
    for db in dbs:
        for dist in dists:
            row = [format_db_name(db), dist]
            for q in qs:
                res = load_results(grid, db, dist, q)
                k = g(db, dist, q, "limits", "k")
                if res is None and k is None:
                    row.append(M)
                    continue
                lns = (res or {}).get("lns") or {}
                ok = {True: "yes", False: "NO"}.get(lns.get("output_is_consistent"), "?")
                row.append(f"{k} / {ok} / {res['eps']:.4f}" if res else f"{k} / ?")
            rows.append(row)
    table(["Dataset", "Dist"] + [f"{q:g}%" for q in qs], rows)
    ks = [g(db, dist, q, m, "k") for db in dbs for dist in dists for q in qs for m in METHODS]
    lk = [g(db, dist, q, "limits", "k") for db in dbs for dist in dists for q in qs]
    lk = [k for k in lk if k]
    if lk:
        print(f"LAMa reconstructions per config: {min(lk)}-{max(lk)} (median {int(np.median(lk))}); baselines: "
              f"{sorted({k for k, m in zip(ks, METHODS * (len(ks) // 3)) if k and m != 'limits'})}.\n")

    # ---- 1. Box plots
    print("## 1. Box plots (fig:big_combined_figure): median MSE per query %\n")
    rows, ratios, wins, tot = [], {q: [] for q in qs}, 0, 0
    tr = {m: {} for m in METHODS}
    for db in dbs:
        for dist in dists:
            for m in METHODS:
                med = [g(db, dist, q, m, "median") for q in qs]
                tr[m][(db, dist)] = trend(med)
                rows.append([format_db_name(db), dist, LABEL[m]] + med + [tr[m][(db, dist)]])
            for q in qs:
                lm = g(db, dist, q, "limits", "median")
                bs = [g(db, dist, q, m, "median") for m in METHODS[1:]]
                if lm is None or None in bs:
                    continue
                tot += 1
                wins += lm < min(bs)
                ratios[q].append((min(bs) / max(lm, 1e-9), db, dist))
    table(["Dataset", "Dist", "Method"] + [f"{q:g}%" for q in qs] + ["trend"], rows)
    print(f"LAMa median below both SOTAs in {wins}/{tot} configs.\n")
    print("Best SOTA median / LAMa median, per query % (min / median / max over datasets x dists):\n")
    table(["Query %", "min", "median", "max", "max at"],
          [[f"{q:g}%", min(r)[0], float(np.median([x[0] for x in r])), max(r)[0],
            f"{format_db_name(max(r)[1])} {max(r)[2]}"] for q, r in ratios.items() if r])
    for m in METHODS:
        c = {}
        for t in tr[m].values():
            c[t] = c.get(t, 0) + 1
        print(f"- {LABEL[m]} median trend over query %: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
    print("  (down = non-increasing; down* = last < first but not monotone; flat = within 10%)\n")
    iqr = {m: [g(db, dist, q, m, "q3") - g(db, dist, q, m, "q1") for db in dbs for dist in dists for q in qs
               if g(db, dist, q, m, "q1") is not None] for m in METHODS}
    print("Median box height (IQR) over all configs: " +
          ", ".join(f"{LABEL[m]} {f(float(np.median(v)))}" for m, v in iqr.items() if v) + "\n")

    # ---- 2. Output quality
    print("## 2. Output quality (fig:worst_case): hull centroid / diameter MSE per query %\n")
    rows, below, tot2 = [], 0, 0
    tc = {m: {} for m in METHODS}
    for db in dbs:
        for dist in dists:
            for m in METHODS:
                cs = [g(db, dist, q, m, "cent") for q in qs]
                ds = [g(db, dist, q, m, "diam") for q in qs]
                tc[m][(db, dist)] = (trend(cs), trend(ds))
                rows.append([format_db_name(db), dist, LABEL[m]] +
                            [f"{f(c)} / {f(d)}" if c is not None else M for c, d in zip(cs, ds)] +
                            [f"{tc[m][(db, dist)][0]} / {tc[m][(db, dist)][1]}"])
            for q in qs:
                for key in ("cent", "diam"):
                    lv = g(db, dist, q, "limits", key)
                    bs = [g(db, dist, q, m, key) for m in METHODS[1:]]
                    if lv is None or None in bs:
                        continue
                    tot2 += 1
                    below += lv < min(bs)
    table(["Dataset", "Dist", "Method"] + [f"{q:g}%" for q in qs] + ["trend cent / diam"], rows)
    print(f"LAMa below both SOTAs in {below}/{tot2} (config, strategy) pairs.\n")
    for m in METHODS:
        c = {}
        for pair in tc[m].values():
            for t in pair:
                c[t] = c.get(t, 0) + 1
        print(f"- {LABEL[m]} trend (cent + diam): " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
    print()

    # ---- 3. tab:output_quality
    q_tab = 30.0 if 30.0 in qs else qs[-1]
    print(f"## 3. tab:output_quality at {q_tab:g}%: worst-case distance (cent / diam), max over the dists "
          f"(and per dist below)\n")
    for dsel in [dists] + [[d] for d in dists]:
        rows = []
        for m in METHODS:
            row = [LABEL[m]]
            for db in dbs:
                for key in ("eps_cent", "eps_diam"):
                    v = [g(db, d, q_tab, m, key) for d in dsel]
                    v = [x for x in v if x is not None]
                    row.append(max(v) if v else None)
            rows.append(row)
        print(f"Dists: {', '.join(dsel)}\n")
        table(["Method"] + [f"{format_db_name(db)} {k}" for db in dbs for k in ("cent", "diam")], rows)

    # ---- 4. Higher dimensions
    if not a.no_highdim:
        print("## 4. Higher dimensions: gaussian 30%, hull centroid MSE (/dims), #DBs\n")
        rows = []
        for name, hgrid, db in HIGHDIM:
            true, sp = lama_space(BASE_DIR, hgrid, db, "gaussian", 30.0)
            if sp is None:
                rows.append([name, M, M, M])
                continue
            cent, diam = compute_dataset_metrics(sp, np.asarray(true, dtype=float))
            rows.append([name, len(sp), cent, diam])
        table(["Data", "#DBs", "cent. MSE", "diam. MSE"], rows)


if __name__ == "__main__":
    main()
