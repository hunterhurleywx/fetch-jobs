"""Run whole cases in the cloud (run-case workflow) and bring home only the results.

    python remote_case.py 2025-03-14 2025-03-15 ... [--leads 8 7 6 5 4 3 2 1] [--max-parallel 20]
    python remote_case.py 2026-04-25 --split [--dry-run]     # brand-new case: split download first (prefetch.yml)

Each date is one GitHub Actions job (SPC files, downloads, scoring, verification, CI layer).
The job's artifact (the case folder, ~50 MB) is downloaded into cases/<date>/, overwriting the
files it contains. Raw model data never comes home. Maps are drawn locally afterwards
(plot_vs_spc.py etc.) from the small result files.

--split (brand-new cases; research/48_split_download): per date, first prefetch.yml (one runner per download slice,
each pushing its piece to R2), then the usual case.yml with the same inputs, which finds everything in R2 and only
scores. --max-parallel counts every GitHub job: a prefetch run takes one job per slice (prefetch_slices.plan), the case
run one. --dry-run prints the plan and the dispatch commands without calling GitHub.
"""
import argparse
import json
import os
import shlex
import shutil
import subprocess
import tempfile
import time

import numpy as np

from config import CASES_DIR, PROJECT_DIR

REPO = "hunterhurleywx/fetch-jobs"
WORKFLOW = "case.yml"  # --backend aws: aws_case.yml (same inputs and artifact, run on an AWS spot machine)
PREFETCH = "prefetch.yml"  # --split: parallel download slices to R2 before the case run


def gh(*args, capture=True, check=True):
    r = subprocess.run(["gh", *args], capture_output=capture, text=True, check=check)
    return r.stdout.strip() if capture else None


def runs(limit=100, workflow=None):
    return json.loads(gh("run", "list", "-R", REPO, "-w", workflow or WORKFLOW, "--json",
                         "databaseId,displayTitle,status,conclusion", "-L", str(limit)))


def run_title(date, leads, cam_runs="", ec_cin="1", addons="1", aws=False, pool_end="", srh="2pt", skip="", track=False, mode=False, window="", vanilla=False):
    """The run-name each workflow gives a dispatch: must mirror the `run-name:` line of case.yml / aws_case.yml exactly
    (they differ in order and content; 10 Nov 2026 a mismatch left the launcher waiting forever)."""
    t = f"case {date} | {' '.join(leads)}" + (" | latest CAMs" if cam_runs else "")
    if aws:  # aws_case.yml: CAMs, pool, EC CIN, add-ons, then " | aws" (no srh / skip / track / mode tags)
        return t + (f" | pool to {pool_end}" if pool_end else "") + (" | no EC CIN" if ec_cin == "0" else "") + \
            (" | no add-ons" if addons == "0" else "") + " | aws"
    return t + (" | no EC CIN" if ec_cin == "0" else "") + (" | no add-ons" if addons == "0" else "") + \
        (f" | pool to {pool_end}" if pool_end else "") + (f" | srh {srh}" if srh != "2pt" else "") + \
        (" | frozen" if skip else "") + (" | track" if track else "") + (" | mode" if mode else "") +         (f" | window {window}" if window else "") + (" | vanilla" if vanilla else "")


def trigger(date, leads, cam_runs="", ec_cin="1", addons="1", aws=False, attempts="", pool_end="", srh="2pt", skip="", track=False, mode=False, window="", vanilla=False):
    """Dispatch one case and return its run id, matched by run-name."""
    title = run_title(date, leads, cam_runs, ec_cin, addons, aws, pool_end, srh, skip, track, mode, window, vanilla)
    before = {r["databaseId"] for r in runs()}
    gh("workflow", "run", WORKFLOW, "-R", REPO, "-f", f"date={date}", "-f", f"leads={' '.join(leads)}",
       "-f", f"cam_runs={cam_runs}", "-f", f"ec_cin={ec_cin}", "-f", f"addons={addons}",
       *(["-f", f"attempts={attempts}"] if aws and attempts else []), *(["-f", f"pool_end={pool_end}"] if pool_end else []),
       *(["-f", f"srh={srh}"] if srh != "2pt" else []), *(["-f", f"skip={skip}"] if skip else []), *(["-f", "track=1"] if track else []), *(["-f", "mode=1"] if mode else []),
       *(["-f", f"window={window}"] if window else []), *(["-f", "vanilla=1"] if vanilla else []))
    while True:
        time.sleep(3)
        new = [r["databaseId"] for r in runs(30) if r["databaseId"] not in before and r["displayTitle"] == title]
        if new:
            return new[0]


def prefetch_title(date, leads, cam_runs="", addons="1", pool_end="", skip=""):
    """Must mirror the `run-name:` line of prefetch.yml exactly (see run_title)."""
    return f"prefetch {date} | {' '.join(leads)}" + (" | latest CAMs" if cam_runs else "") + \
        (" | no add-ons" if addons == "0" else "") + (f" | pool to {pool_end}" if pool_end else "") + (" | frozen" if skip else "")


def prefetch_args(date, leads, cam_runs="", addons="1", pool_end="", skip=""):
    return ["workflow", "run", PREFETCH, "-R", REPO, "-f", f"date={date}", "-f", f"leads={' '.join(leads)}",
            "-f", f"cam_runs={cam_runs}", "-f", f"addons={addons}",
            *(["-f", f"pool_end={pool_end}"] if pool_end else []), *(["-f", f"skip={skip}"] if skip else [])]


def trigger_prefetch(date, leads, cam_runs="", addons="1", pool_end="", skip=""):
    """Dispatch prefetch.yml for one case and return its run id, matched by run-name."""
    title = prefetch_title(date, leads, cam_runs, addons, pool_end, skip)
    before = {r["databaseId"] for r in runs(workflow=PREFETCH)}
    gh(*prefetch_args(date, leads, cam_runs, addons, pool_end, skip))
    while True:
        time.sleep(3)
        new = [r["databaseId"] for r in runs(30, PREFETCH) if r["databaseId"] not in before and r["displayTitle"] == title]
        if new:
            return new[0]


def prefetch_jobs(date, leads, cam_runs="", addons="1", pool_end=""):
    """The prefetch runners this case needs (same plan as prefetch.yml's plan job), for --max-parallel accounting."""
    from prefetch_slices import plan
    return plan(date, leads, addons != "0", cam_runs, pool_end)


def collect_track(date, run_id, log=print):
    """Only the track-record maps and summary (artifact track-<date>, a few MB) into pages/pasttrack."""
    dest = os.path.join(PROJECT_DIR, "pages", "pasttrack")
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run(["gh", "run", "download", str(run_id), "-R", REPO, "-n", f"track-{date}", "-D", tmp],
                           capture_output=True, text=True)
        if r.returncode != 0:
            log(f"[{date}] no track artifact: {r.stderr.strip()[:200]}")
            return False
        os.makedirs(os.path.join(dest, "maps"), exist_ok=True)
        for f in os.listdir(tmp):  # global-share test results (experimental/global_share_test.py)
            if f.startswith("gstest_") and f.endswith(".json"):
                gd = os.path.join(PROJECT_DIR, "research", "26_global_share")
                os.makedirs(gd, exist_ok=True)
                shutil.copy2(os.path.join(tmp, f), os.path.join(gd, f))
            if f.startswith("wfeat_") and f.endswith(".npz"):  # weighting test features (experimental/weight_features.py)
                wd = os.path.join(PROJECT_DIR, "research", "30_weighting", "features")
                os.makedirs(wd, exist_ok=True)
                shutil.copy2(os.path.join(tmp, f), os.path.join(wd, f))
        n = 0
        for f in os.listdir(os.path.join(tmp, "maps")):
            shutil.copy2(os.path.join(tmp, "maps", f), os.path.join(dest, "maps", f))
            n += 1
        jp = os.path.join(dest, "cases.json")
        allc = {c["date"]: c for c in (json.load(open(jp)) if os.path.exists(jp) else [])}
        allc.update({c["date"]: c for c in json.load(open(os.path.join(tmp, "cases.json")))})
        json.dump(sorted(allc.values(), key=lambda c: c["date"]), open(jp, "w"), indent=1)
        log(f"[{date}] track: {n} maps -> {dest}")
    return True


def collect(date, run_id, log=print, suffix=""):
    """Download the run's artifact into cases/<date>/ (whatever the job managed to produce).

    suffix: stored as <name><suffix>.npz instead (e.g. "_noeccin" for a backtest variant), never merged into the main files."""
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run(["gh", "run", "download", str(run_id), "-R", REPO, "-n", f"case-{date}", "-D", tmp],
                           capture_output=True, text=True)
        if r.returncode != 0:
            log(f"[{date}] no artifact: {r.stderr.strip()[:200]}")
            return False
        dest = os.path.join(CASES_DIR, date)
        n = 0
        only = [x for x in os.environ.get("POGS_COLLECT_ONLY", "").split(",") if x]   # 5 Dec 2026: keep only these .npz
        for root, _, files in os.walk(tmp):
            for f in files:
                if only and f.endswith(".npz") and not f.startswith(tuple(only)):
                    continue
                src = os.path.join(root, f)
                out = os.path.join(dest, os.path.relpath(src, tmp))
                if suffix and f.endswith(".npz"):
                    out = out[:-4] + suffix + ".npz"
                os.makedirs(os.path.dirname(out), exist_ok=True)
                if f.endswith(".npz") and os.path.exists(out) and not suffix:
                    # merge, so a run with fewer leads (e.g. tonight's Day 4) keeps earlier leads' keys
                    with np.load(out) as old, np.load(src) as new:
                        merged = {k: old[k] for k in old.files}
                        merged.update({k: new[k] for k in new.files})
                    np.savez_compressed(out, **merged)
                else:
                    shutil.copy2(src, out)
                n += 1
        log(f"[{date}] {n} files -> {dest}")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dates", nargs="+")
    ap.add_argument("--leads", nargs="+", default=["8", "7", "6", "5", "4", "3", "2", "1"])
    ap.add_argument("--max-parallel", type=int, default=20, help="GitHub runs at most 20 jobs at once (Free plan)")
    ap.add_argument("--cam-runs", default="", help='Day 1 CAM override, e.g. "hrrr:2026102919,2026102920;rap:2026102923"')
    ap.add_argument("--no-ec-cin", action="store_true", help="score ECMWF without derive_parcel.py CIN (backtests)")
    ap.add_argument("--no-addons", action="store_true", help="skip the checklist add-on downloads (scoring-only runs, e.g. backtests)")
    ap.add_argument("--backend", choices=["github", "aws"], default="github", help="aws: run each case on a 64-core AWS spot machine")
    ap.add_argument("--srh", default="2pt", choices=["2pt", "4a", "4b", "native"], help="tornado helicity: proxy (2pt live), LM2 tests 4a/4b, or native CAM HLCY (placement test); GitHub backend only")
    ap.add_argument("--pool-end", default="", help="real-time: end the global pool at this cycle (YYYYMMDDHH) instead of SPC's issue time")
    ap.add_argument("--skip", default="", help='real-time: runs that count as missing (POGS_SKIP), e.g. "hres:2026103118,eps:2026103118"')
    ap.add_argument("--track", action="store_true", help="re-blend all leads with track-record weights in the cloud; "
                    "download ONLY the maps + summary (track-<date>) into pages/pasttrack, not the case files")
    ap.add_argument("--window", default="", choices=["", "full", "classic"], help="default = whole convective day 12Z-12Z; classic = 18Z-06Z (GitHub only; "
                    "keeps the 18-06Z side products day0618 / w0618)")
    ap.add_argument("--vanilla", action="store_true", help="past-case rerun with the case's original models "
                    "(POGS_USE_RETIRED=1, POGS_D21_ENS=1; GitHub only)")
    ap.add_argument("--realtime", action="store_true", help="aws: on-demand machines only (never reclaimed); backfills default to spot first, then on-demand")
    ap.add_argument("--suffix", default="", help='store the .npz results as <name><suffix>.npz, e.g. "_noeccin"')
    ap.add_argument("--split", action="store_true", help="brand-new cases: parallel download slices to R2 first (prefetch.yml), "
                    "then the usual case run, which only scores; --max-parallel counts every slice job. GitHub backend only")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and dispatch commands; no GitHub calls")
    a = ap.parse_args()
    global WORKFLOW
    if a.backend == "aws":
        WORKFLOW = "aws_case.yml"
    log = lambda s: print(s, flush=True)
    if a.split and a.backend != "github":
        ap.error("--split is for the GitHub backend (an AWS machine downloads everything in one place)")
    if a.split:
        return main_split(a, log)
    if a.dry_run:
        for d in a.dates:
            log(f"[{d}] would dispatch {WORKFLOW}: '" + run_title(d, a.leads, a.cam_runs, "0" if a.no_ec_cin else "1",
                "0" if a.no_addons else "1", a.backend == "aws", a.pool_end, a.srh, a.skip, a.track, window=a.window, vanilla=a.vanilla) + "'")
        log(f"at most {a.max_parallel} at once")
        return
    t0 = time.time()
    queue, active = list(a.dates), {}
    while queue or active:
        while queue and len(active) < a.max_parallel:
            d = queue.pop(0)
            active[d] = trigger(d, a.leads, a.cam_runs, "0" if a.no_ec_cin else "1", "0" if a.no_addons else "1", a.backend == "aws",
                                "ondemand ondemand" if a.realtime else "", a.pool_end, a.srh, a.skip, a.track,
                                window=a.window, vanilla=a.vanilla)
            log(f"[{d}] run {active[d]} started")
        time.sleep(30)
        status = {r["databaseId"]: r for r in runs()}
        for d, rid in list(active.items()):
            r = status.get(rid)
            if r and r["status"] == "completed":
                log(f"[{d}] {r['conclusion']} after {(time.time() - t0) / 60:.0f} min")
                collect_track(d, rid, log) if a.track else collect(d, rid, log, a.suffix)
                del active[d]
    log(f"all done in {(time.time() - t0) / 60:.1f} min")


def fits(used, n, max_parallel, any_active):
    """Room to start a date whose first phase takes n jobs (a date larger than the cap starts alone)."""
    return not any_active or used + n <= max_parallel


def main_split(a, log):
    """--split: per date prefetch.yml (N slice jobs) -> case.yml (1 job); at most a.max_parallel GitHub jobs at once.

    A finished prefetch hands its date to case.yml whatever its conclusion: case.yml pulls what the slices pushed and
    downloads anything still missing itself, so a failed slice costs time, not data."""
    ec_cin, addons = "0" if a.no_ec_cin else "1", "0" if a.no_addons else "1"
    plans = {d: prefetch_jobs(d, a.leads, a.cam_runs, addons, a.pool_end) for d in a.dates}
    cost = {d: max(len(rows), 1) for d, rows in plans.items()}  # first phase: N slices, or the case job itself
    for d, rows in plans.items():
        log(f"[{d}] prefetch: {len(rows)} slice jobs, then 1 case job")
        for r in rows:
            log(f"    {r['slice']:12s} {r['part'] or '-':4s} {r['steps']:5d} model-steps  {r['models']}")
        if len(rows) > a.max_parallel:
            log(f"[{d}] note: {len(rows)} slice jobs > --max-parallel {a.max_parallel}: it starts alone (GitHub queues the rest)")
    if a.dry_run:
        for d in a.dates:
            log(f"[{d}] gh {shlex.join(prefetch_args(d, a.leads, a.cam_runs, addons, a.pool_end, a.skip))}")
            log(f"[{d}]   waits for run-name '{prefetch_title(d, a.leads, a.cam_runs, addons, a.pool_end, a.skip)}'")
            log(f"[{d}]   then {WORKFLOW} run-name '"
                + run_title(d, a.leads, a.cam_runs, ec_cin, addons, False, a.pool_end, a.srh, a.skip, a.track) + "'")
        # the schedule the loop below would follow if every prefetch and every case took one time step
        queue, active, t, order, peak = list(a.dates), {}, 0, [], 0
        while queue or active:
            used = sum(v[1] for v in active.values())
            while queue and fits(used, cost[queue[0]], a.max_parallel, bool(active)):
                d = queue.pop(0)
                active[d] = ("prefetch" if plans[d] else "case", cost[d])
                used += cost[d]
                order.append(f"t{t}: start {d} {'prefetch x' + str(cost[d]) if plans[d] else 'case'} (jobs in use {used})")
            peak = max(peak, used)
            t += 1
            for d, (ph, c) in list(active.items()):
                if ph == "prefetch":
                    active[d] = ("case", 1)
                    order.append(f"t{t}: {d} prefetch done -> case")
                else:
                    del active[d]
                    order.append(f"t{t}: {d} case done")
        log("dry-run schedule (one step per phase):\n  " + "\n  ".join(order) + f"\npeak jobs in use: {peak}")
        return
    t0 = time.time()
    queue, active = list(a.dates), {}  # date -> [phase, run id, jobs]
    while queue or active:
        used = sum(v[2] for v in active.values())
        while queue and fits(used, cost[queue[0]], a.max_parallel, bool(active)):
            d = queue.pop(0)
            if plans[d]:
                rid = trigger_prefetch(d, a.leads, a.cam_runs, addons, a.pool_end, a.skip)
                active[d] = ["prefetch", rid, cost[d]]
                log(f"[{d}] prefetch run {rid} started ({cost[d]} slice jobs)")
            else:
                rid = trigger(d, a.leads, a.cam_runs, ec_cin, addons, False, "", a.pool_end, a.srh, a.skip, a.track)
                active[d] = ["case", rid, 1]
                log(f"[{d}] nothing to prefetch; case run {rid} started")
            used += cost[d]
        time.sleep(30)
        status = {r["databaseId"]: r for r in runs()}
        pstatus = {r["databaseId"]: r for r in runs(workflow=PREFETCH)} if any(v[0] == "prefetch" for v in active.values()) else {}
        for d, (phase, rid, n) in list(active.items()):
            r = (pstatus if phase == "prefetch" else status).get(rid)
            if not r or r["status"] != "completed":
                continue
            log(f"[{d}] {phase} {r['conclusion']} after {(time.time() - t0) / 60:.0f} min")
            if phase == "prefetch":
                cid = trigger(d, a.leads, a.cam_runs, ec_cin, addons, False, "", a.pool_end, a.srh, a.skip, a.track)
                active[d] = ["case", cid, 1]
                log(f"[{d}] case run {cid} started (scores from R2)")
            else:
                collect_track(d, rid, log) if a.track else collect(d, rid, log, a.suffix)
                del active[d]
    log(f"all done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
