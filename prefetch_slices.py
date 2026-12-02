"""Slices for the split download (prefetch.yml): which model sets each parallel runner fetches and pushes to R2.

    python prefetch_slices.py plan 2026-04-25 --leads 8 7 6 5 4 3 2 1 --addons 1      # table
    python prefetch_slices.py plan ... --github-output "$GITHUB_OUTPUT"               # matrix for prefetch.yml
    python prefetch_slices.py check                                                    # coverage vs case.yml

One source of truth for the workflow's matrix (plan job) and for remote_case.py --split (how many GitHub jobs a
prefetch run takes, for --max-parallel). Every set case.yml downloads (MAIN_MODELS, X_MODELS, UA_MODELS, and with
add-ons ADD_MODELS + EPS_ADD) is in exactly one slice; `check` reads case.yml and fails if that ever drifts.
Not covered on purpose: SRH_MODELS (srh=native tests; case.yml fetches them itself) and hres_pcl / eps_pcl (derived
from the upper-air sets by derive_parcel.py inside case.yml, not downloaded).

Slices with no model-steps for this date / leads / env (e.g. the ensembles on a Day 2-1 real-time run, config.ens_skipped)
are dropped, so they cost no runner. POGS_POOL_END and POGS_CAM_RUNS are read exactly as case.yml's download reads them.
"""
import argparse
import json
import os
import re
import sys
from contextlib import contextmanager
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))

# name, sets always fetched, sets fetched only with add-ons, cycle parts, download threads (NCEP, ECMWF).
# Balanced on ECMWF bytes, which dominate: ~0.85 MB per EC field (EC open data, 0.25 deg global; consistent with the
# 25 Apr 2026 AWS bytes: upper air 208 GB / main 84 / x 30 before the Day 2-1 ensemble skip), while GEFS / GFS fields
# are small and cost decode time (~390 EC / ~600 GEFS fields/s with 4 decode procs) and request latency rather than
# bandwidth (one runner pulls ~125-140 MB/s from the EC mirror at 32-64 threads; research/19_pipeline_speed).
# A brand-new 8-lead case with the ensembles skipped at Days 2-1 (field decodes; ~EC GB):
#   eps_pl 154k (~130 GB) -> 3 parts of ~51k (~43 GB); eps + eps_z 58k (~49 GB); eps_x 25k (~21 GB) + gefs + gefs_x 81k;
#   gefs_pl 149k (GEFS: ~4 min decode); GFS/HRES incl. full columns 38k (~8 GB EC + GFS 0.25 deg); CAMs ~1.5k;
#   add-ons: eps_add 62k (~53 GB) -> 2 parts; gefs_add 81k; gfs/hres/CAM add-ons ride with their models.
SLICES = [
    {"name": "eps_pl", "models": ["eps_pl"], "add": [], "parts": 3, "ncep": 8, "ec": 32},
    {"name": "eps", "models": ["eps", "eps_z"], "add": [], "parts": 1, "ncep": 8, "ec": 32},
    {"name": "eps_x_gefs", "models": ["eps_x", "gefs", "gefs_x"], "add": [], "parts": 1, "ncep": 48, "ec": 24},
    {"name": "gefs_pl", "models": ["gefs_pl"], "add": [], "parts": 1, "ncep": 64, "ec": 4},
    {"name": "gfs_hres", "models": ["gfs", "gfs_x", "gfs_snd", "hres", "hres_x", "hres_snd"], "add": ["gfs_add", "hres_add"],
     "parts": 1, "ncep": 48, "ec": 24},
    {"name": "cam", "models": ["hrrr", "rap", "rrfs", "refs", "hrrr_ci", "rap_ci", "rrfs_ci", "refs_ci"],
     "add": ["hrrr_add", "rap_add", "hrrr_sfc"], "parts": 1, "ncep": 64, "ec": 4},
    {"name": "eps_add", "models": [], "add": ["eps_add"], "parts": 2, "ncep": 8, "ec": 32},
    {"name": "gefs_add", "models": [], "add": ["gefs_add"], "parts": 1, "ncep": 64, "ec": 4},
]


@contextmanager
def _env(**kw):
    """Temporarily set POGS_* env vars (None = leave as is), as case.yml sets them for its download step."""
    old = {k: os.environ.get(k) for k in kw}
    for k, v in kw.items():
        if v is not None:
            os.environ[k] = v
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def entries(addons=True):
    """Every (slice, models, part) runner before pruning; part is "" or "K/N"."""
    out = []
    for s in SLICES:
        models = s["models"] + (s["add"] if addons else [])
        if not models:
            continue
        for k in range(1, s["parts"] + 1):
            part = f"{k}/{s['parts']}" if s["parts"] > 1 else ""
            out.append({"slice": s["name"] + (f"-{k}of{s['parts']}" if part else ""), "models": " ".join(models),
                        "part": part, "ncep": s["ncep"], "ec": s["ec"]})
    return out


def plan(date, leads, addons=True, cam_runs=None, pool_end=None):
    """The matrix for one case: entries() with model-step counts, empty runners dropped.

    cam_runs / pool_end: None = use the current env (the workflow sets POGS_CAM_RUNS / POGS_POOL_END); a string sets it
    for this call (remote_case.py)."""
    from download_case import case_tasks, part_filter  # date arithmetic only (no fetch / eccodes import)
    conv_day = datetime.strptime(date, "%Y-%m-%d")
    leads = [int(x) for x in leads]
    out = []
    with _env(POGS_CAM_RUNS=cam_runs, POGS_POOL_END=pool_end):
        for e in entries(addons):
            n = len(part_filter(case_tasks(conv_day, leads, e["models"].split()), e["part"]))
            if n:
                out.append(dict(e, steps=n))
    return out


def case_yml_sets(path=None):
    """Model lists from case.yml's env block (plain regex: no PyYAML needed on the runner)."""
    path = path or os.path.join(HERE, ".github", "workflows", "case.yml")
    txt = open(path, encoding="utf-8").read()
    out = {}
    for key in ("MAIN_MODELS", "X_MODELS", "UA_MODELS", "ADD_MODELS", "EPS_ADD"):
        m = re.search(rf"^\s+{key}:\s*([^#\n]+)", txt, re.M)
        if not m:
            raise SystemExit(f"case.yml: {key} not found")
        out[key] = m.group(1).split()
    return out


def check(path=None):
    """Each set case.yml downloads is in exactly one slice (with and without add-ons). Returns a list of problems."""
    s = case_yml_sets(path)
    problems = []
    for addons in (False, True):
        want = s["MAIN_MODELS"] + s["X_MODELS"] + s["UA_MODELS"] + ((s["ADD_MODELS"] + s["EPS_ADD"]) if addons else [])
        got = [m for sl in SLICES for m in sl["models"] + (sl["add"] if addons else [])]
        tag = "add-ons" if addons else "no add-ons"
        for m in sorted(set(want) - set(got)):
            problems.append(f"{tag}: case.yml downloads {m} but no prefetch slice has it")
        for m in sorted(set(got) - set(want)):
            problems.append(f"{tag}: slice set {m} is not downloaded by case.yml")
        for m in sorted({m for m in got if got.count(m) > 1}):
            problems.append(f"{tag}: {m} is in more than one slice")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["plan", "check"])
    ap.add_argument("date", nargs="?")
    ap.add_argument("--leads", nargs="+", default=["8", "7", "6", "5", "4", "3", "2", "1"])
    ap.add_argument("--addons", default="1")
    ap.add_argument("--github-output", default="", help="append matrix=<json> and count=<n> to this file")
    a = ap.parse_args()
    problems = check()
    for p in problems:
        print("COVERAGE:", p)
    if a.action == "check":
        print("coverage OK: every case.yml download set is in exactly one slice" if not problems else "coverage FAILED")
        return 1 if problems else 0
    if problems:
        return 1  # the case run still downloads whatever prefetch leaves out, but fix the slice list first
    if not a.date:
        ap.error("plan needs a date")
    rows = plan(a.date, a.leads, a.addons != "0")
    for r in rows:
        print(f"{r['slice']:12s} {r['part'] or '-':4s} {r['steps']:5d} model-steps  {r['models']}")
    print(f"{len(rows)} runners")
    if a.github_output:
        with open(a.github_output, "a") as f:
            f.write(f"matrix={json.dumps(rows)}\ncount={len(rows)}\n")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    sys.exit(main())
