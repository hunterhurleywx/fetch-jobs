"""Gate for the Rust download engine (research/87): the same model steps downloaded twice, once by the Python path
(POGS_RUST=0) and once through pogsrs (POGS_RUST=1), into two separate caches; then every array of every cache file
is compared. Nothing else in the pipeline changes.

    python verify_rust.py plan 2026-12-12 --leads 4 2 1 --per-model 6 --out tasks.json [--models ...]
    python verify_rust.py run tasks.json --cache /tmp/cache_py   (env POGS_RUST=0 / 1 decides the path)
    python verify_rust.py compare /tmp/cache_py /tmp/cache_rs --out verify_report.json

`run` uses fetch.download_all exactly as download_case.py does (same worker counts, decode pool).
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime

import numpy as np

ALL_SETS = ["gfs", "gfs_x", "gfs_snd", "gefs", "gefs_x", "gefs_pl", "hres", "hres_x", "hres_snd", "eps", "eps_x",
            "eps_z", "eps_pl", "hrrr", "hrrr_ci", "rap", "rap_ci", "rrfs", "rrfs_ci", "refs", "refs_ci",
            "hrrr_cd", "rap_cd", "rrfs_cd", "refs_cd", "hrrr_lr", "rap_lr", "rrfs_lr", "refs_lr",
            "gfs_add", "gefs_add", "hres_add", "eps_add", "hrrr_add", "rap_add", "hrrr_sfc"]


def plan(a):
    from download_case import case_tasks
    conv_day = datetime.strptime(a.date, "%Y-%m-%d")
    tasks = case_tasks(conv_day, a.leads, a.models)
    keep, per = [], defaultdict(int)
    for m, i, fh in sorted(tasks, key=lambda t: (t[0], -t[1].timestamp(), t[2])):  # newest runs first
        if per[m] < a.per_model:
            keep.append([m, f"{i:%Y%m%d%H}", fh])
            per[m] += 1
    json.dump(keep, open(a.out, "w"))
    print(f"{len(keep)} model-steps: " + ", ".join(f"{m} {n}" for m, n in sorted(per.items())))


def run(a):
    os.environ["POGS_CACHE"] = a.cache
    sys.path.insert(0, ".")
    import fetch
    fetch.init_decode_pool(a.decode_procs)
    tasks = [(m, datetime.strptime(i, "%Y%m%d%H"), fh) for m, i, fh in json.load(open(a.tasks))]
    t0 = time.time()
    secs = fetch.download_all(tasks, a.ncep_workers, a.ec_workers, log=lambda s: print(s, flush=True))
    print(f"RUN {json.dumps({'rust': fetch.RS is not None, 'seconds': secs, 'wall': time.time() - t0, 'py_bytes': fetch.STATS['bytes'], 'rs': fetch.RS.stats() if fetch.RS is not None else None})}", flush=True)


def compare(a):
    rows = defaultdict(lambda: {"files": 0, "only_py": 0, "only_rs": 0, "arrays": 0, "identical": 0, "key_mismatch": 0,
                                "max_abs": 0.0, "max_rel": 0.0, "nan_mismatch": 0, "examples": []})
    files = {}
    for root, tag in ((a.py, "py"), (a.rs, "rs")):
        for d, _, names in os.walk(root):
            for n in names:
                if n.endswith(".npz"):
                    rel = os.path.relpath(os.path.join(d, n), root)
                    files.setdefault(rel, {})[tag] = os.path.join(d, n)
    for rel, pair in sorted(files.items()):
        model = rel.split(os.sep)[0]
        r = rows[model]
        if "py" not in pair or "rs" not in pair:
            r["only_py" if "py" in pair else "only_rs"] += 1
            continue
        r["files"] += 1
        with np.load(pair["py"]) as zp, np.load(pair["rs"]) as zr:
            if set(zp.files) != set(zr.files):
                r["key_mismatch"] += 1
                r["examples"].append(f"{rel}: keys differ {sorted(set(zp.files) ^ set(zr.files))[:6]}")
            for k in set(zp.files) & set(zr.files):
                x, y = zp[k].astype(np.float64), zr[k].astype(np.float64)
                r["arrays"] += 1
                if x.shape != y.shape:
                    r["examples"].append(f"{rel}:{k} shape {x.shape} vs {y.shape}")
                    continue
                fx, fy = np.isfinite(x), np.isfinite(y)
                nm = int((fx != fy).sum())
                r["nan_mismatch"] += nm
                both = fx & fy
                d = np.abs(x - y)[both]
                if nm == 0 and (d.size == 0 or d.max() == 0):
                    r["identical"] += 1
                else:
                    r["max_abs"] = max(r["max_abs"], float(d.max()) if d.size else 0.0)
                    rel_d = d / np.maximum(np.abs(x[both]), 1e-12)
                    r["max_rel"] = max(r["max_rel"], float(rel_d.max()) if rel_d.size else 0.0)
                    if len(r["examples"]) < 5:
                        r["examples"].append(f"{rel}:{k} max abs {float(d.max()) if d.size else 0:.3g} nan mismatch {nm}")
    out = {m: dict(v) for m, v in sorted(rows.items())}
    json.dump(out, open(a.out, "w"), indent=1)
    ok = True
    print(f"{'set':10s} {'files':>6s} {'arrays':>7s} {'identical':>9s} {'max_abs':>10s} {'max_rel':>10s} nan  only_py only_rs keys")
    for m, v in out.items():
        print(f"{m:10s} {v['files']:6d} {v['arrays']:7d} {v['identical']:9d} {v['max_abs']:10.3g} {v['max_rel']:10.3g} "
              f"{v['nan_mismatch']:4d} {v['only_py']:7d} {v['only_rs']:7d} {v['key_mismatch']:4d}")
        ok &= v["identical"] == v["arrays"] and not v["only_py"] and not v["only_rs"] and not v["key_mismatch"]
        for e in v["examples"]:
            print("     ", e)
    print("ALL IDENTICAL" if ok else "DIFFERENCES FOUND")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("date")
    p.add_argument("--leads", type=int, nargs="+", default=[4, 2, 1])
    p.add_argument("--models", nargs="+", default=ALL_SETS)
    p.add_argument("--per-model", type=int, default=6)
    p.add_argument("--out", default="tasks.json")
    r = sub.add_parser("run")
    r.add_argument("tasks")
    r.add_argument("--cache", required=True)
    r.add_argument("--ncep-workers", type=int, default=48)
    r.add_argument("--ec-workers", type=int, default=48)
    r.add_argument("--decode-procs", type=int, default=4)
    c = sub.add_parser("compare")
    c.add_argument("py")
    c.add_argument("rs")
    c.add_argument("--out", default="verify_report.json")
    a = ap.parse_args()
    {"plan": plan, "run": run, "compare": compare}[a.cmd](a)
