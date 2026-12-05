"""Download (and cache) every model step a case needs.

    python download_case.py 2025-05-16 [--leads 7 6 5] [--models gfs gefs hres eps] [--part 1/2]

--part K/N keeps only this part's cycles (part_filter), so one big set (e.g. eps_pl) can be split across
parallel runners (prefetch.yml). r2_cache.py takes the same --part, so each runner pulls / pushes only its bundles.
"""
import argparse
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta

from config import CACHE_DIR, CAM_MODELS, MODELS, cam_pools, case_setup, ens_skipped, fh_available


def case_tasks(conv_day, leads, models):
    valid, pools = case_setup(conv_day, leads)
    inits = sorted({i for p in pools.values() for i in p})
    hourly = [valid[0] + timedelta(hours=k) for k in range(int((valid[-1] - valid[0]).total_seconds() // 3600) + 1)]
    tasks = []
    for model in models:
        base = model.replace("_ci", "").replace("_x", "").replace("_add", "").replace("_sfc", "").replace("_srh", "").replace("_cd", "").replace("_lr", "")
        if base in CAM_MODELS:  # CAMs: their own Day 2-1 run pools; storm signal hourly
            cinits = sorted({i for L in leads for i in cam_pools(conv_day, L).get(base, [])})
            times = hourly if model.endswith("_ci") or model == "hrrr_sfc" else valid
        else:  # globals: every lead's pool, except leads where the ensembles are skipped (Days 2-1)
            cinits = sorted({i for L, p in pools.items() if not ens_skipped(base, L) for i in p})
            times = valid
        for init in cinits:
            for v in times:
                fh = int((v - init).total_seconds() // 3600)
                if fh_available(model, init, fh):
                    tasks.append((model, init, fh))
    return tasks


def part_filter(tasks, part):
    """Keep only part K of N ("K/N", 1-based) of each model's cycles; "" keeps everything.

    Cycles are whole R2 bundles (cache/<model>/<cycle>.tar), so parts never write the same bundle. Each model's cycles
    are dealt largest first to the part with the fewest model-steps so far (EC 06/18Z runs stop at 144 h, so a plain
    odd/even split would give one part all the long 00/12Z runs). Deterministic: the same date, leads and env give the
    same split on every runner and in remote_case.py.
    """
    if not part:
        return tasks
    k, n = (int(x) for x in part.split("/"))
    if not 1 <= k <= n:
        raise ValueError(f"bad --part {part}")
    per_model = defaultdict(Counter)
    for m, i, _ in tasks:
        per_model[m][i] += 1
    keep = set()
    for m, cnt in per_model.items():
        load = [0] * n
        for init, c in sorted(cnt.items(), key=lambda x: (-x[1], x[0])):
            j = min(range(n), key=lambda q: (load[q], q))
            load[j] += c
            if j == k - 1:
                keep.add((m, init))
    return [t for t in tasks if (t[0], t[1]) in keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("date")
    ap.add_argument("--leads", type=int, nargs="+", default=[7, 6, 5])
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--ncep-workers", type=int, default=24)
    ap.add_argument("--ec-workers", type=int, default=8)
    ap.add_argument("--decode-procs", type=int, default=8)
    ap.add_argument("--part", default="", help="K/N: only part K of N of each model's cycles (split download)")
    a = ap.parse_args()
    import faulthandler  # a pass that runs long prints every thread's stack every 15 min, so a hang shows where it is
    faulthandler.dump_traceback_later(900, repeat=True, file=sys.stderr)
    import fetch  # here, not at the top: case_tasks / part_filter stay importable without eccodes (prefetch plan)
    fetch.init_decode_pool(a.decode_procs)
    conv_day = datetime.strptime(a.date, "%Y-%m-%d")
    tasks = part_filter(case_tasks(conv_day, a.leads, a.models), a.part)
    os.makedirs(CACHE_DIR, exist_ok=True)
    for m in a.models:
        print(f"  {m}: {sum(t[0] == m for t in tasks)} model-steps" + (f" (part {a.part})" if a.part else ""))
    secs = fetch.download_all(tasks, a.ncep_workers, a.ec_workers,
                              log=lambda s: print(s, flush=True))
    print(f"DONE in {secs / 60:.1f} min, {fetch.STATS['bytes'] / 1e9:.2f} GB, "
          f"{fetch.STATS['requests']} requests, {fetch.STATS['retries']} retries", flush=True)


if __name__ == "__main__":
    sys.exit(main())
