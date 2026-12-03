#!/usr/bin/env python3
"""Replace every MERGED sampled result (results JSON with "merged_from") by ONE of the runs it was merged from.

    python3 promote_best_run.py                 # dry run: table of every run per merged config + the pick
    python3 promote_best_run.py --apply         # promote the pick, delete the merge and every other run copy
    python3 promote_best_run.py --name spitz --dist gaussian,beta --prob 0.01,0.02   # filters

The pick USES THE GROUND TRUTH (the user's choice, 2026-12-03): among the runs whose output is fully consistent
(if none is, among all runs) the one with the lowest ORIENTED mean MSE = mean over its output databases of
calculate_mse(truth, db) with each db in its best of the 8 grid symmetries, exactly as the plots compute it
(data_loader.lama_space(oriented=True) + calculate_mse). This is unlike keep-better / merge_runs.py, which
never look at the truth. The promoted results JSON gets a "promoted_from" field saying so, with every run's MSE.

--apply, per config:
  - copies <grid>_<run>/<name>/limits/{results_,}<stem>{.json,_reconstruction.json} of the pick over the merge
    in <grid>/<name>/limits/ (through .tmp + rename)
  - deletes that config's files in every <grid>_run*/<name>/limits/ (the pick included: it now lives in
    <grid>/) and in every archive_* folder under those and under <grid>/<name>/limits/
  - appends a line to logs/promote_best_run.tsv
If any run of a config has no reconstruction JSON, the whole config is SKIPPED (left merged): it cannot be\nscored, and deleting it unscored would lose it.
"""
import argparse
import glob
import json
import os
import shutil
import sys

import numpy as np


def grid_symmetries(a, n):
    """Same as plotting/data_loader.grid_symmetries: (..., k, 2) -> (8, ..., k, 2)."""
    x, y, m = a[..., 0], a[..., 1], n + 1
    orients = [(x, y), (m - y, x), (m - x, m - y), (y, m - x), (y, x), (m - x, y), (m - y, m - x), (x, m - y)]
    return np.stack([np.stack(o, axis=-1) for o in orients])


def oriented_mean_mse(rec_path, n):
    """Mean over databases of calculate_mse(truth, db oriented by orient_to_truth). (mse, #dbs)."""
    with open(rec_path) as f:
        runs = [r for r in json.load(f) if r]
    true = np.array([p["true"] for p in runs[0]], dtype=float)
    mses = []
    for i in range(0, len(runs), 100):  # chunks keep memory small for the 1584-record datasets
        chunk = runs[i:i + 100]
        dbs = np.array([[p["reconstructed"] for p in db] for db in chunk], dtype=float)
        # records must line up with runs[0]'s truth (lama_space assumes the same; check it)
        tr = np.array([[p["true"] for p in db] for db in chunk], dtype=float)
        if not np.array_equal(tr, np.broadcast_to(true, tr.shape)):
            order = [np.lexsort(t.T[::-1]) for t in tr]
            ref = np.lexsort(true.T[::-1])
            dbs = np.stack([d[o][np.argsort(ref)] for d, o in zip(dbs, order)])
        s = grid_symmetries(dbs, n)                       # (8, b, k, 2)
        per = ((s - true) ** 2).sum(-1).mean(-1)          # (8, b) = calculate_mse per orientation
        mses.extend(per.min(0).tolist())
    return float(np.mean(mses)), len(mses)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="databases")
    ap.add_argument("--grid", default="50x50")
    ap.add_argument("--name", default="")
    ap.add_argument("--dist", default="")
    ap.add_argument("--prob", default="", help="as in the file names: 0.01,0.02")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    filt = lambda s: set(s.replace(",", " ").split())
    names, dists, probs = filt(a.name), filt(a.dist), filt(a.prob)
    n = int(a.grid.split("x")[0])

    configs = []
    for res_path in sorted(glob.glob(os.path.join(a.root, a.grid, "*", "limits", "results_*.json"))):
        res = json.load(open(res_path))
        if "merged_from" not in res:
            continue
        name = res_path.split(os.sep)[-3]
        stem = os.path.basename(res_path)[len("results_"):-len(".json")]
        rest = stem[len(name) + 1:]
        if "_noise" in rest:
            continue
        dist, prob = rest.split("_p", 1)
        if (names and name not in names) or (dists and dist not in dists) or (probs and prob not in probs):
            continue
        configs.append((name, dist, prob, stem, res_path, res))

    log = []
    for name, dist, prob, stem, res_path, res in configs:
        print(f"\n== {stem}  (merge: {res.get('number_of_databases')} DBs, "
              f"merged_from {', '.join(res['merged_from'])})")
        cands, missing = [], []
        for run_dir in sorted(glob.glob(os.path.join(a.root, f"{a.grid}_run*"))):
            lab = run_dir.rsplit("_", 1)[1]
            lim = os.path.join(run_dir, name, "limits")
            r, c = os.path.join(lim, f"results_{stem}.json"), os.path.join(lim, f"{stem}_reconstruction.json")
            if not os.path.exists(r):
                continue
            rr = json.load(open(r))
            lns = rr.get("lns") or {}
            cons = bool(lns.get("output_is_consistent"))
            if not os.path.exists(c):
                print(f"   {lab}: no recon (consistent={cons}, returned={lns.get('returned')})")
                missing.append(lab)
                continue
            mse, ndb = oriented_mean_mse(c, n)
            print(f"   {lab}: consistent={cons!s:5} DBs={ndb:4d} oriented mean MSE={mse:10.3f}")
            cands.append((lab, cons, mse, ndb, r, c))
        if missing or not cands:
            print(f"   SKIPPED, left as is: {'no scorable run' if not cands else 'cannot score ' + ', '.join(missing)}")
            continue
        pool = [x for x in cands if x[1]] or cands
        best = min(pool, key=lambda x: x[2])
        print(f"   -> pick {best[0]} (MSE {best[2]:.3f}{'' if best[1] else ', NOT consistent'})")
        log.append((stem, best[0], best[2], best[1], {x[0]: round(x[2], 4) for x in cands}))
        if not a.apply:
            continue

        out_dir = os.path.dirname(res_path)
        out_rec = os.path.join(out_dir, f"{stem}_reconstruction.json")
        shutil.copyfile(best[5], out_rec + ".tmp")
        os.replace(out_rec + ".tmp", out_rec)
        promoted = json.load(open(best[4]))
        promoted["promoted_from"] = {
            "run": best[0], "selected_by": "lowest oriented mean MSE to the TRUTH among consistent runs",
            "date": "2026-12-03", "oriented_mean_mse_per_run": {x[0]: x[2] for x in cands},
            "consistent_per_run": {x[0]: x[1] for x in cands}}
        with open(res_path + ".tmp", "w") as fh:
            json.dump(promoted, fh, indent=2)
        os.replace(res_path + ".tmp", res_path)

        doomed = []
        for lim in [out_dir] + glob.glob(os.path.join(a.root, f"{a.grid}_run*", name, "limits")):
            pats = [os.path.join(lim, "archive_*", "**", f)
                    for f in (f"results_{stem}.json", f"{stem}_reconstruction.json")]
            if lim != out_dir:
                pats += [os.path.join(lim, f"results_{stem}.json"), os.path.join(lim, f"{stem}_reconstruction.json")]
            for p in pats:
                doomed += glob.glob(p, recursive=True)
        for f in sorted(set(doomed)):
            os.remove(f)
        print(f"   promoted {best[0]} into {out_dir}; deleted {len(set(doomed))} other files")

    if a.apply and log:
        os.makedirs("logs", exist_ok=True)
        with open(os.path.join("logs", "promote_best_run.tsv"), "a") as fh:
            for stem, lab, mse, cons, per in log:
                fh.write(f"{stem}\t{lab}\t{mse:.4f}\t{cons}\t{json.dumps(per)}\n")
    print(f"\n{len(log)} configs {'promoted' if a.apply else 'would be promoted (dry run; --apply to do it)'}")


if __name__ == "__main__":
    sys.exit(main())
