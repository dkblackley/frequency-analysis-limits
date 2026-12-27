#!/usr/bin/env python3
"""Merge the independent sampled-setting LAMa runs of one 2D config into the main grid directory.

    python3 merge_runs.py --grid 50x50 --name drink --dist beta --prob 0.03 [--runs 4] [--outputs 1000]

Sources: databases/<grid>_run<k>/<name>/limits/{results_,}<name>_<dist>_p<q>{.json,_reconstruction.json},
k = 1..runs. run_me.sh runs every 2D config RUNS (4) times with --lns-outputs OUTPUTS/RUNS (250) and
--require-consistent, so every run that wrote a result is fully consistent (an inconsistent source, e.g.
from older code, is skipped). A missing run (gave up after MAX_ATTEMPTS) is skipped too, if at least one
run has a result; run_me.sh only calls this once no run of the config is still queued/running.

Merge: each run's databases are already sorted by its own total error; they are interleaved round-robin
(db 0 of every run, then db 1, ...), duplicates dropped (a database = the set of (true point,
reconstructed point) pairs, so record order does not matter), and cut at --outputs. Every database is
written with records sorted by true point (one fixed order for all of them).

NOTE: each run draws its own query sample (and epsilon), so a merged database is consistent with the
sample of the run it came from, not necessarily with the others. "merged_from" records which run gave
how many databases.

Whatever was in databases/<grid>/<name>/limits/ before is OVERWRITTEN. The run results in <grid>_run<k>/
are never touched. Up to date (merge newer than every run result, same runs) -> does nothing, unless --force.
Exit code: 0 merged / up to date, 2 no usable run.
"""
import argparse
import json
import os
import sys


def canonical(db):
    """Database -> (hashable key, records sorted by true point)."""
    recs = sorted(db, key=lambda r: tuple(r["true"]))
    key = tuple((tuple(r["true"]), tuple(r["reconstructed"])) for r in recs)
    return key, recs


def mse_info(dbs):
    """Info only (uses the truth): centroid MSE, mean per-database MSE, MSE of database 0."""
    if not dbs or not dbs[0]:
        return None, None, None
    sq = lambda a, b: sum((x - y) ** 2 for x, y in zip(a, b))
    db_mse = lambda db: sum(sq(r["true"], r["reconstructed"]) for r in db) / len(db)
    n, dims = len(dbs[0]), len(dbs[0][0]["true"])
    cent = 0.0
    for i in range(n):  # records are in the same (sorted) order in every merged database
        mean = [sum(db[i]["reconstructed"][d] for db in dbs) / len(dbs) for d in range(dims)]
        cent += sq(dbs[0][i]["true"], mean)
    return cent / n, sum(db_mse(db) for db in dbs) / len(dbs), db_mse(dbs[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="databases")
    ap.add_argument("--grid", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--dist", required=True)
    ap.add_argument("--prob", required=True, help="as in the file names (Rust f64 Display: 0.01, 0.1, 0.3)")
    ap.add_argument("--noise", default="0", help="TV distance as in the file names (0 = noiseless)")
    ap.add_argument("--runs", type=int, default=4)
    ap.add_argument("--outputs", type=int, default=1000)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    noise_str = a.noise if a.noise and float(a.noise) > 0 else ""
    stem = f"{a.name}_{a.dist}_p{a.prob}" + (f"_noise{noise_str}" if noise_str else "")
    out_dir = os.path.join(a.root, a.grid, a.name, "limits")
    out_res = os.path.join(out_dir, f"results_{stem}.json")
    out_rec = os.path.join(out_dir, f"{stem}_reconstruction.json")

    sources, skipped = [], []  # (label, results dict, reconstruction path)
    for k in range(1, a.runs + 1):
        d = os.path.join(a.root, f"{a.grid}_run{k}", a.name, "limits")
        r, c = os.path.join(d, f"results_{stem}.json"), os.path.join(d, f"{stem}_reconstruction.json")
        if not (os.path.exists(r) and os.path.exists(c)):
            skipped.append(f"run{k} missing")
            continue
        with open(r) as fh:
            res = json.load(fh)
        if not (res.get("lns") or {}).get("output_is_consistent"):
            skipped.append(f"run{k} inconsistent")
            continue
        sources.append((f"run{k}", res, r, c))
    if not sources:
        print(f"{stem}: no consistent run ({', '.join(skipped)}); not merging")
        return 2

    labels = [lab for lab, _, _, _ in sources]
    if os.path.exists(out_res) and not a.force:
        with open(out_res) as fh:
            old = json.load(fh)
        newest = max(os.path.getmtime(r) for _, _, r, _ in sources)
        if sorted(old.get("merged_from", {}), key=lambda s: int(s.removeprefix("run"))) == labels and os.path.getmtime(out_res) >= newest:
            print(f"{stem}: merge is up to date")
            return 0

    per_source = {lab: {"returned": res["lns"].get("returned"), "eps": res.get("eps"),
                        "time_taken": res.get("time_taken"),
                        "pipeline_attempt": res["lns"].get("pipeline_attempt"), "used": 0}
                  for lab, res, _, _ in sources}
    streams = []
    for lab, _, _, c in sources:
        with open(c) as fh:
            streams.append((lab, json.load(fh)))
    merged, seen, i = [], set(), 0
    while len(merged) < a.outputs and any(i < len(dbs) for _, dbs in streams):
        for lab, dbs in streams:
            if i < len(dbs) and len(merged) < a.outputs:
                key, recs = canonical(dbs[i])
                if key not in seen:
                    seen.add(key)
                    merged.append(recs)
                    per_source[lab]["used"] += 1
        i += 1

    # results: the run with the most databases (then lowest error) as the base, LNS counters summed
    base = max(sources, key=lambda s: (s[1]["lns"].get("returned", 0), -s[1]["lns"].get("best_total_error", 0)))[1]
    out = json.loads(json.dumps(base))
    l = out["lns"]
    l["returned"] = len(merged)
    l["target_outputs"] = a.outputs
    l["output_is_consistent"] = True
    l["restarts_consistent"] = sum(s[1]["lns"].get("restarts_consistent", 0) for s in sources)
    l["true_db_in_output"] = any(s[1]["lns"].get("true_db_in_output") for s in sources)
    l["hit_deadline"] = any(s[1]["lns"].get("hit_deadline") for s in sources)
    l["pool_saturated"] = any(s[1]["lns"].get("pool_saturated") for s in sources)
    out["number_of_databases"] = len(merged)
    l["centroid_mse"], l["mean_db_mse"], l["first_db_mse"] = mse_info(merged)
    out["merged_from"] = per_source
    out["merge_skipped"] = skipped
    out["time_taken_per_run"] = {lab: s["time_taken"] for lab, s in per_source.items()}

    os.makedirs(out_dir, exist_ok=True)
    pid = os.getpid()
    tmp_rec = f"{out_rec}.tmp.{pid}"
    tmp_res = f"{out_res}.tmp.{pid}"
    with open(tmp_rec, "w") as fh:
        json.dump(merged, fh)
    os.replace(tmp_rec, out_rec)
    with open(tmp_res, "w") as fh:
        json.dump(out, fh, indent=2)
    os.replace(tmp_res, out_res)
    used = ", ".join(f"{lab} {s['used']}" for lab, s in per_source.items())
    print(f"{stem}: merged {len(merged)} databases ({used}{'; ' + ', '.join(skipped) if skipped else ''})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
