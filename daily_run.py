"""Automatic daily HHwx guidance run (roadmap step C; design in research/54_daily_pipeline/README.md).

    python daily_run.py plan [--now 2026-12-02T09:40] [--cycle auto|00|12|YYYYMMDDHH] [--days 1 2 3] [--offline]
                             [--github-output FILE]
    python daily_run.py products 2026-12-03 --lead 2 --run 2026120200 --out daily_out [--calibration repo|promoted]
    python daily_run.py publish --in daily_in --plan plan.json [--archive r2|<dir>] [--pages-dir site] [--dry-run]
    python daily_run.py checkin [--runs 3]

plan      (daily.yml plan job) Picks the global pool end and the CAM runs from what is actually posted, the way it is done
          by hand: probe the .idx / .index of the last forecast hour each run must reach. Pool end = newest 6-hourly cycle
          whose GFS and GEFS reach the farthest day; ECMWF HRES / EPS at that cycle are skipped (POGS_SKIP) if not
          complete yet. Days 1-2 get cam_runs per the real-time rules (HRRR and REFS 00/06/12/18Z runs, RAP 03/09/15/21Z
          runs from 03Z the day before, RRFS for display only; newest 4 posted runs that cover >= 3 of the 5 valid times).
          Days 3-8 need no CAM override. Day N = today + N - 1 (Day 1 = today); pipeline lead = N.
          --offline: no network; availability from a typical-latency table (dry runs and tests).
products  (inside case.yml, only when called from daily.yml with daily=1) After scoring one day: track-record blend
          (consistency_blend.py --mode track), the 2x2 maps (redraw_latest.py), the 21-03Z 2x2 (experimental/block_maps.py
          --combine b00 b03), then copies only the small outputs to <out>/<date>/: panel PNGs, probs.npz (calibrated
          grids as drawn + raw blend index + model weights), summary.json.
publish   (daily.yml publish job) Uploads every day's outputs to the archive (R2 prefix daily/<run>/<date>/), writes
          daily/<run>/summary.json, daily/latest.json and daily/index.json; optionally builds a static site for gh-pages.
checkin   (local, for Claude's short daily check-in; needs only the gh CLI) Status of the last daily / verify runs, failed
          jobs, and the latest verification report (artifact verify-report of verify.yml).

The raw index is never labelled a percentage; only the calibrated grids are probabilities.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import date, datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from config import CASES_DIR, VALID_OFFSETS, fh_available  # noqa: E402

REPO = "hunterhurleywx/fetch-jobs"
R2_PREFIX = "daily/"
SYNOPTIC = (0, 6, 12, 18)
# hours after init until a run is complete through the hours we use (dry runs / --offline only; the cloud probes)
LATENCY_H = {"gfs": 5.0, "gefs": 6.5, "hres": 7.0, "eps": 8.5, "hrrr": 2.0, "rap": 2.0, "refs": 5.0, "rrfs": 4.0}
# real-time CAM rules (memory: model weighting rules; SESSION 2 Dec): init hours, newest N posted runs
CAM_RULES = {"hrrr": (0, 6, 12, 18), "rap": (3, 9, 15, 21), "refs": (0, 6, 12, 18), "rrfs": (0, 6, 12, 18)}
CAM_MAX_RUNS = 4
MIN_VALID_COVERED = 3  # a CAM run must reach at least 3 of the 5 valid times (18/21/00/03/06Z)
MODEL_ORDER = ("eps", "gefs", "hres", "gfs", "hrrr", "refs", "rap", "rrfs")


def utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------------------------------------------------------
# Archive: R2 (cloud) or a local folder (tests, dry runs). Keys are relative to the daily/ prefix.
# ---------------------------------------------------------------------------------------------------------------
def r2_client():
    """Same client as r2_cache.client() (kept here so verification jobs need not import the GRIB stack)."""
    keys = ("R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_ENDPOINT")
    if not all(os.environ.get(k) for k in keys):
        return None
    import boto3
    from botocore.config import Config
    return boto3.client("s3", endpoint_url=os.environ["R2_ENDPOINT"], region_name="auto",
                        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
                        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
                        config=Config(max_pool_connections=16, retries={"max_attempts": 5}))


class LocalArchive:
    def __init__(self, root):
        self.root = root

    def _p(self, key):
        return os.path.join(self.root, *key.split("/"))

    def put(self, src, key):
        os.makedirs(os.path.dirname(self._p(key)), exist_ok=True)
        shutil.copyfile(src, self._p(key))

    def put_bytes(self, data, key):
        os.makedirs(os.path.dirname(self._p(key)), exist_ok=True)
        with open(self._p(key), "wb") as f:
            f.write(data)

    def get_bytes(self, key):
        p = self._p(key)
        if not os.path.exists(p):
            return None
        with open(p, "rb") as f:
            return f.read()

    def get(self, key, dest):
        b = self.get_bytes(key)
        if b is None:
            return False
        os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
        with open(dest, "wb") as f:
            f.write(b)
        return True

    def list(self, prefix=""):
        base = self._p(prefix) if prefix else self.root
        out = []
        for dp, _, fs in os.walk(base):
            for f in fs:
                out.append(os.path.relpath(os.path.join(dp, f), self.root).replace(os.sep, "/"))
        return sorted(out)

    def dirs(self, prefix=""):
        base = self._p(prefix) if prefix else self.root
        return sorted(d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))) if os.path.isdir(base) else []

    def __repr__(self):
        return f"local:{self.root}"


class R2Archive:
    def __init__(self, s3, bucket, prefix=R2_PREFIX):
        self.s3, self.bucket, self.prefix = s3, bucket, prefix

    def put(self, src, key):
        self.s3.upload_file(src, self.bucket, self.prefix + key)

    def put_bytes(self, data, key):
        self.s3.put_object(Bucket=self.bucket, Key=self.prefix + key, Body=data)

    def get_bytes(self, key):
        try:
            return self.s3.get_object(Bucket=self.bucket, Key=self.prefix + key)["Body"].read()
        except self.s3.exceptions.NoSuchKey:
            return None

    def get(self, key, dest):
        b = self.get_bytes(key)
        if b is None:
            return False
        os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
        with open(dest, "wb") as f:
            f.write(b)
        return True

    def list(self, prefix=""):
        out = []
        for page in self.s3.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=self.prefix + prefix):
            out += [o["Key"][len(self.prefix):] for o in page.get("Contents", [])]
        return sorted(out)

    def dirs(self, prefix=""):
        out = []
        for page in self.s3.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=self.prefix + prefix,
                                                                      Delimiter="/"):
            out += [p["Prefix"][len(self.prefix + prefix):].rstrip("/") for p in page.get("CommonPrefixes", [])]
        return sorted(out)

    def __repr__(self):
        return f"r2://{self.bucket}/{self.prefix}"


def open_archive(spec):
    """'r2' = the R2 bucket (R2_* env; bucket R2_BUCKET or hhwx-model-cache), anything else = a local folder."""
    if spec == "r2":
        s3 = r2_client()
        if s3 is None:
            raise SystemExit("archive r2: R2 credentials (R2_ACCESS_KEY_ID / R2_SECRET_ACCESS_KEY / R2_ENDPOINT) not set")
        return R2Archive(s3, os.environ.get("R2_BUCKET", "hhwx-model-cache"))
    os.makedirs(spec, exist_ok=True)
    return LocalArchive(spec)


# ---------------------------------------------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------------------------------------------
def window(conv):
    d12 = datetime(conv.year, conv.month, conv.day, 12)
    return [d12 + timedelta(hours=h) for h in VALID_OFFSETS]


def last_fh(model, init, target_h):
    """Largest forecast hour <= target the run has (None if none)."""
    for fh in range(int(target_h), 0, -1):
        if fh_available(model, init, fh):
            return fh
    return None


def probe_url(model, init, fh):
    import fetch  # GRIB stack (eccodes); only needed for online probing
    if model == "gfs":
        return [fetch.gfs_url(init, fh) + ".idx"]
    if model == "gefs":  # last member, a-file: the slowest piece of a GEFS step
        return [fetch.gefs_url(init, fh, "p30", "a") + ".idx"]
    if model in ("hres", "eps"):
        u = fetch.ec_base(init, fh, model) + ".index"
        return [u, u.replace(fetch.EC_BUCKET, fetch.EC_DIRECT)]  # Google mirror first, then ECMWF itself
    if model in ("hrrr", "rap"):
        return [fetch.CAM_URL[model](init, fh) + ".idx"]
    if model == "rrfs":
        return [fetch.RRFS_2D_URL(init, fh) + ".idx"]
    if model == "refs":
        return [fetch.REFS_URL("2dfld", init, fh, "m005") + ".idx"]
    raise ValueError(model)


class Availability:
    """Is (model, init) posted through forecast hour fh? Online: HTTP HEAD on the index file. Offline: latency table."""

    def __init__(self, now, offline):
        self.now, self.offline, self.seen = now, offline, {}

    def __call__(self, model, init, fh):
        key = (model, init, fh)
        if key in self.seen:
            return self.seen[key]
        if self.offline:
            # latency to the last hour, scaled a little with forecast length (a 384 h GFS finishes later than f120)
            ok = self.now >= init + timedelta(hours=LATENCY_H[model] * (0.75 + 0.25 * min(fh, 384) / 192))
        else:
            import requests
            ok = False
            for u in probe_url(model, init, fh):
                try:
                    r = requests.head(u, timeout=20, allow_redirects=True)
                    if r.status_code == 200:
                        ok = True
                        break
                except requests.RequestException:
                    pass
        self.seen[key] = ok
        return ok


def cam_runs_for(conv, now, avail, notes):
    """'hrrr:..;rap:..;refs:..;rrfs:..' for a Day 1-2 convective day (newest posted runs per the real-time rules)."""
    vt = window(conv)
    parts = []
    first_rap = datetime(conv.year, conv.month, conv.day, 3) - timedelta(days=1)  # RAP from 03Z the day before
    for m, hours in CAM_RULES.items():
        cands = []
        t = datetime(now.year, now.month, now.day, now.hour)
        start = vt[0] - timedelta(hours=96)
        while t >= start:
            if t.hour in hours and (m != "rap" or t >= first_rap):
                cover = [v for v in vt if fh_available(m, t, int((v - t).total_seconds() // 3600))]
                if len(cover) >= MIN_VALID_COVERED:
                    fh = int((cover[-1] - t).total_seconds() // 3600)
                    if avail(m, t, fh):
                        cands.append(t)
                    if len(cands) >= CAM_MAX_RUNS:
                        break
            t -= timedelta(hours=1)
        if cands:
            parts.append(f"{m}:" + ",".join(f"{c:%Y%m%d%H}" for c in sorted(cands)))
        else:
            notes.append(f"{conv:%Y-%m-%d}: no posted {m} run covers the window yet")
    return ";".join(parts)


def make_plan(now, cycle="auto", days=None, offline=False):
    """The run's pool end, ECMWF skips and one matrix row per day (see module docstring)."""
    avail = Availability(now, offline)
    today = (now - timedelta(hours=6)).date()  # convective-day convention: before 06Z it is still yesterday locally
    notes = []
    want = list(days) if days else None

    def target(ce, n_max):  # hours from cycle ce to the end of the farthest day's window (06Z after it)
        last_day = today + timedelta(days=n_max - 1)
        return (window(last_day)[-1] - ce).total_seconds() / 3600

    n_max = max(want) if want else 8
    if cycle not in ("", "auto"):
        ce = datetime.strptime(cycle, "%Y%m%d%H") if len(cycle) == 10 else \
            datetime(today.year, today.month, today.day, int(cycle))
        for m in ("gfs", "gefs"):
            fh = last_fh(m, ce, target(ce, n_max))
            if fh and not avail(m, ce, fh):
                notes.append(f"{m} {ce:%Y%m%d%H} not complete to f{fh} yet (forced cycle; its missing steps are skipped)")
    else:
        t = datetime(now.year, now.month, now.day, now.hour // 6 * 6)
        ce = None
        for k in range(6):
            c = t - timedelta(hours=6 * k)
            ok = all(avail(m, c, last_fh(m, c, target(c, n_max))) for m in ("gfs", "gefs"))
            if ok:
                ce = c
                break
            notes.append(f"{c:%Y%m%d%H}: GFS/GEFS not complete to the Day {n_max} window yet")
        if ce is None:
            raise SystemExit("no complete GFS/GEFS cycle in the last 36 h: " + "; ".join(notes))
    skip = []
    for m in ("hres", "eps"):
        fh = last_fh(m, ce, target(ce, n_max))
        if fh and not avail(m, ce, fh):
            skip.append(f"{m}:{ce:%Y%m%d%H}")
            notes.append(f"ECMWF {m} {ce:%Y%m%d%H} not complete to f{fh}: left out of the pool (as by hand)")
    if want is None:
        want = list(range(1, 9)) if ce.hour in (0, 6) else list(range(2, 9))  # 12Z run: Day 1 is already under way
    rows = []
    for n in sorted(set(want)):
        conv = today + timedelta(days=n - 1)
        cam = cam_runs_for(datetime(conv.year, conv.month, conv.day), now, avail, notes) if n <= 2 else ""
        rows.append(dict(day=n, date=conv.isoformat(), lead=str(n), cam_runs=cam, skip=",".join(skip),
                         pool_end=f"{ce:%Y%m%d%H}", weekday=f"{conv:%a %d %b}"))
    return dict(run=f"{ce:%Y%m%d%H}", pool_end=f"{ce:%Y%m%d%H}", cycle_hour=ce.hour, now=now.strftime("%Y-%m-%dT%H:%MZ"),
                today=today.isoformat(), skip=",".join(skip), offline=offline, days=rows, notes=notes)


def cmd_plan(a):
    now = datetime.strptime(a.now, "%Y-%m-%dT%H:%M") if a.now else utcnow()
    p = make_plan(now, a.cycle or "auto", [int(x) for x in a.days] if a.days else None, a.offline)
    log(f"daily plan at {p['now']} ({'offline latency table' if p['offline'] else 'probed'}): run {p['run']} "
        f"(global pool end), ECMWF skip: {p['skip'] or 'none'}")
    for r in p["days"]:
        log(f"  Day {r['day']} {r['weekday']} ({r['date']}): lead {r['lead']}"
            + (f"; cam_runs {r['cam_runs']}" if r["cam_runs"] else "; globals (no CAM override)"))
    for n in p["notes"]:
        log("  note:", n)
    if a.json_out:
        with open(a.json_out, "w") as f:
            json.dump(p, f, indent=1)
    if a.github_output:
        with open(a.github_output, "a") as f:
            f.write(f"matrix={json.dumps(p['days'])}\ncount={len(p['days'])}\nrun={p['run']}\nplan={json.dumps(p)}\n")
    return p


# ---------------------------------------------------------------------------------------------------------------
# products (cloud, inside case.yml after scoring)
# ---------------------------------------------------------------------------------------------------------------
def install_calibration(mode, log_=log):
    """calib/*.json -> CASES_DIR (as case.yml's track step). mode 'promoted': overlay daily/calibration/current/ from R2."""
    os.makedirs(CASES_DIR, exist_ok=True)
    for f in glob.glob(os.path.join(HERE, "calib", "*.json")):
        shutil.copy2(f, CASES_DIR)
    version = "repo calib/ (14-case fit)"
    if mode == "promoted":
        s3 = r2_client()
        if s3 is None:
            log_("calibration=promoted but no R2 credentials: using calib/")
        else:
            arch = R2Archive(s3, os.environ.get("R2_BUCKET", "hhwx-model-cache"))
            got = [k for k in arch.list("calibration/current/") if k.endswith(".json")]
            for k in got:
                arch.get(k, os.path.join(CASES_DIR, k.split("/")[-1]))
            if got:
                meta = json.load(open(os.path.join(CASES_DIR, "calibration_anysevere_14case.json")))
                version = f"promoted {meta.get('version', '?')}"
    return version


def fetch_afternoon_spc(conv, lead):
    """12Z runs: SPC's afternoon Day 2 (1730Z) / Day 3 (1930Z, 2030Z in winter) outlooks, which fetch_spc.fetch_case
    does not get; returns the env override that makes the maps outline them."""
    import fetch_spc
    out = os.path.join(CASES_DIR, conv.isoformat(), "spc")
    os.makedirs(out, exist_ok=True)
    src = []
    issue = conv - timedelta(days=lead - 1)
    if lead == 2:
        fetch_spc.otlk(out, src, 2, issue, "1730", f"day2_1730z_issued_{issue:%Y%m%d}", fetch_spc.HAZ,
                       f"{fetch_spc.SPC}/products/outlook/archive/{issue:%Y}/day2otlk_{issue:%Y%m%d}_1730.html")
        return {"POGS_SPC_D2": "1730"}
    if lead == 3:
        fetch_spc.otlk(out, src, 3, issue, "1930", f"day3_1930z_issued_{issue:%Y%m%d}", ("cat", "prob"),
                       f"{fetch_spc.SPC}/products/outlook/archive/{issue:%Y}/day3otlk_{issue:%Y%m%d}_1930.html")
        return {"POGS_SPC_D3": "1930"}
    return {}


def run_step(name, args, logdir, env, steps):
    t0 = time.time()
    with open(os.path.join(logdir, f"{name}.log"), "w", encoding="utf-8") as fh:
        r = subprocess.run([sys.executable, "-u", *args], cwd=HERE, env=env, stdout=fh, stderr=subprocess.STDOUT)
    steps.append(dict(step=name, ok=r.returncode == 0, seconds=round(time.time() - t0, 1)))
    log(f"  {name}: {'ok' if r.returncode == 0 else 'FAILED (exit %d)' % r.returncode} in {time.time() - t0:.0f} s")
    return r.returncode == 0


def maxima(grids, us):
    import numpy as np
    from config import GRID_LATS, GRID_LONS
    out = {}
    for k, g in grids.items():
        p = np.where(us, g, -1.0)
        i, j = np.unravel_index(int(np.argmax(p)), p.shape)
        out[k] = dict(max=round(float(max(p[i, j], 0)), 1), lat=float(GRID_LATS[i]), lon=float(GRID_LONS[j]))
    return out


def cmd_products(a):
    import numpy as np
    conv = date.fromisoformat(a.date)
    L, day = a.lead, a.day or a.lead
    out = os.path.join(a.out, a.date)
    os.makedirs(out, exist_ok=True)
    O = os.path.join(CASES_DIR, a.date, "output")
    cyc_hour = int(a.run[-2:]) if a.run else 0
    plan = [["consistency_blend.py", a.date, "--lead", str(L), "--hazards", "--mode", "track", "--no-draw"],
            ["redraw_latest.py", a.date, "--pool", str(L), "--day", str(day), "--spc-lead", str(L)],
            [os.path.join("experimental", "block_maps.py"), a.date, "--combine", "b00", "b03", "--lead", str(L),
             "--spc-lead", str(L)]]
    if a.dry_run:
        log(f"[dry-run] Day {day} {a.date}: calibration={a.calibration}; "
            + ("afternoon SPC outline fetch; " if cyc_hour >= 12 and L in (2, 3) else ""))
        for p in plan:
            log("  python -u " + " ".join(p))
        log(f"  -> {out}/: panel_blend.png, panel_2103_blend.png, panel_<model>.png, probs.npz, summary.json")
        return
    env = dict(os.environ)
    failures, steps = [], []
    cal_version = install_calibration(a.calibration)
    if cyc_hour >= 12 and L in (2, 3):
        try:
            env.update(fetch_afternoon_spc(conv, L))
        except Exception as e:  # outline only; never fatal
            failures.append(f"afternoon SPC outlook fetch: {e}")
    names = ("blend", "maps", "maps_2103")
    for nm, p in zip(names, plan):
        if not run_step(nm, p, out, env, steps):
            failures.append(f"{nm} step failed (see {nm}.log)")
            if nm == "blend":
                break  # nothing to draw without the blend
    # small outputs only
    pngs = {f"hhwx_d{day}latest_panel_blend.png": "panel_blend.png",
            f"hhwx_d{L}_b00-b03_panel_blend.png": "panel_2103_blend.png"}
    for f in glob.glob(os.path.join(O, f"hhwx_d{day}latest_panel_*.png")):
        b = os.path.basename(f)
        if b != f"hhwx_d{day}latest_panel_blend.png":
            pngs[b] = "panel_" + b.split("latest_panel_")[1]
    copied = []
    for src, dst in pngs.items():
        if os.path.exists(os.path.join(O, src)):
            shutil.copy2(os.path.join(O, src), os.path.join(out, dst))
            copied.append(dst)
    arrays, summ = {}, {}
    pf = os.path.join(O, f"probs_d{day}.npz")
    if os.path.exists(pf):
        with np.load(pf) as z:
            arrays.update({k: z[k] for k in ("sev", "tor", "wind", "hail")}, us=z["us"])
    else:
        failures.append("no calibrated grids (probs npz) from the maps step")
    bf = os.path.join(O, f"block_b00-b03_d{L}.npz")
    if os.path.exists(bf):
        with np.load(bf) as z:
            for k, nm in (("sev", "Overall severe"), ("tor", "Tornado"), ("wind", "Wind"), ("hail", "Hail")):
                if nm in z.files:
                    arrays[f"b_{k}"] = z[nm].astype(np.float32)
    else:
        failures.append("no 21-03Z grids")
    rf = os.path.join(O, f"consistency_raw_d{L}.npz")
    weights = {}
    if os.path.exists(rf):
        with np.load(rf) as z:
            for k in ("sev", "tor", "wind", "hail"):
                if k in z.files:
                    arrays[f"raw_{k}"] = z[k].astype(np.float32)  # raw index 0-1 (NOT a probability; recalibration input)
            weights = {k[2:]: round(float(z[k]), 3) for k in z.files if k.startswith("w_")}
    if arrays:
        np.savez_compressed(os.path.join(out, "probs.npz"), **arrays)
    if "us" in arrays:
        summ["full_day"] = maxima({k: arrays[k] for k in ("sev", "tor", "wind", "hail") if k in arrays}, arrays["us"])
        summ["21_03z"] = maxima({k[2:]: arrays[k] for k in ("b_sev", "b_tor", "b_wind", "b_hail") if k in arrays}, arrays["us"])
    runs = []
    try:
        import redraw_latest as rl
        res = np.load(os.path.join(O, "results.npz"))
        d03 = f"{conv - timedelta(days=1):%Y%m%d}03"
        runs = [[n, r] for n, r in rl.runs_text(res, L, [m for m in MODEL_ORDER if m in weights], d03)]
    except Exception as e:
        failures.append(f"runs list: {e}")
    summary = dict(date=a.date, day=day, lead=L, run=a.run, weekday=f"{conv:%A %d %B %Y}",
                   generated_utc=utcnow().strftime("%Y-%m-%d %H:%MZ"), calibration=cal_version,
                   pool_end=os.environ.get("POGS_POOL_END", ""), cam_runs=os.environ.get("POGS_CAM_RUNS", ""),
                   skip=os.environ.get("POGS_SKIP", ""), code=os.environ.get("GITHUB_SHA", "local"),
                   spc_outline={k: v for k, v in env.items() if k in ("POGS_SPC_D2", "POGS_SPC_D3")},
                   weights=weights, runs_used=runs, maxima=summ, files=sorted(copied) + (["probs.npz"] if arrays else []),
                   steps=steps, failures=failures)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    log(f"Day {day} {a.date}: {len(copied)} PNGs, {'probs.npz, ' if arrays else ''}summary.json -> {out}"
        + (f"; FAILURES: {failures}" if failures else ""))
    if "full_day" in summ:
        log("  full day max " + ", ".join(f"{k} {v['max']}% at {v['lat']}N {v['lon']}" for k, v in summ["full_day"].items()))
    return 0  # never fail the case job over products; publish reports the failures


# ---------------------------------------------------------------------------------------------------------------
# publish
# ---------------------------------------------------------------------------------------------------------------
def build_site(run_summary, src_dir, site, with_models=False):
    """Static page for gh-pages: the latest run only (the branch is force-pushed as one commit, so it never grows)."""
    os.makedirs(os.path.join(site, "img"), exist_ok=True)
    cards = []
    for d in sorted(run_summary["days"], key=lambda s: s["day"]):
        imgs = []
        for f, cap in (("panel_blend.png", "Full day (12-12Z)"), ("panel_2103_blend.png", "21-03Z")):
            p = os.path.join(src_dir, d["date"], f)
            if os.path.exists(p):
                dst = f"img/d{d['day']}_{f}"
                shutil.copy2(p, os.path.join(site, dst))
                imgs.append(f'<figure><a href="{dst}"><img src="{dst}" alt="Day {d["day"]} {cap}" loading="lazy"></a>'
                            f"<figcaption>{cap}</figcaption></figure>")
        models = ""
        if with_models:
            links = []
            for p in sorted(glob.glob(os.path.join(src_dir, d["date"], "panel_*.png"))):
                b = os.path.basename(p)
                if b in ("panel_blend.png", "panel_2103_blend.png"):
                    continue
                dst = f"img/d{d['day']}_{b}"
                shutil.copy2(p, os.path.join(site, dst))
                links.append(f'<a href="{dst}">{b[6:-4].upper()}</a>')
            models = f'<p class="models">Single models: {" · ".join(links)}</p>' if links else ""
        fail = "".join(f"<li>{x}</li>" for x in d.get("failures", []))
        cards.append(f'<section><h2>Day {d["day"]}: {d["weekday"]}</h2>{"".join(imgs) or "<p>No maps.</p>"}{models}'
                     + (f'<ul class="fail">{fail}</ul>' if fail else "") + "</section>")
    gen = run_summary["published_utc"]
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>HHwx Daily Guidance</title><style>
:root{{--bg:#ffffff;--fg:#1b1b1b;--muted:#5a5a5a;--card:#f5f5f3;--line:#ddd}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151515;--fg:#eee;--muted:#aaa;--card:#202020;--line:#333}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:16px/1.45 system-ui,sans-serif}}
main{{max-width:1100px;margin:0 auto;padding:16px}} h1{{font-size:1.5rem;margin:.2em 0}}
section{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;margin:16px 0}}
figure{{margin:8px 0}} img{{max-width:100%;height:auto;display:block}} figcaption,.meta,.models{{color:var(--muted);font-size:.9rem}}
.fail{{color:#b3261e}}</style></head><body><main>
<h1>HHwx Daily Guidance</h1>
<p class="meta">Run {run_summary['run'][:8]} {run_summary['run'][8:]}Z global pool · published {gen} UTC ·
Day 1 = today. Calibrated probability of a severe report within 25 miles; SPC outline dashed. Experimental guidance, not an official forecast.</p>
{''.join(cards)}
</main></body></html>"""
    with open(os.path.join(site, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)
    with open(os.path.join(site, "summary.json"), "w") as f:
        json.dump(run_summary, f, indent=1)
    open(os.path.join(site, ".nojekyll"), "w").close()


def cmd_publish(a):
    plan = json.load(open(a.plan))
    run = plan["run"]
    days, failures = [], []
    for d in plan["days"]:
        p = os.path.join(a.inp, d["date"], "summary.json")
        if not os.path.exists(p):
            failures.append(f"Day {d['day']} {d['date']}: no products (case job or products step failed)")
            continue
        s = json.load(open(p))
        days.append(s)
        failures += [f"Day {s['day']} {s['date']}: {x}" for x in s.get("failures", [])]
    rs = dict(run=run, published_utc=utcnow().strftime("%Y-%m-%d %H:%M"), plan=plan, days=days, failures=failures,
              github_run=os.environ.get("GITHUB_RUN_ID", ""))
    os.makedirs(a.inp, exist_ok=True)
    with open(os.path.join(a.inp, "summary.json"), "w") as f:
        json.dump(rs, f, indent=1)
    log(f"run {run}: {len(days)}/{len(plan['days'])} days with products; {len(failures)} failure notes")
    for x in failures:
        log("  FAIL:", x)
    uploads = []
    for d in days:
        for f in sorted(os.listdir(os.path.join(a.inp, d["date"]))):
            if f.endswith((".png", ".npz", ".json", ".log")):
                uploads.append((os.path.join(a.inp, d["date"], f), f"{run}/{d['date']}/{f}"))
    if a.dry_run or not a.archive:
        log(f"[dry-run] would upload {len(uploads)} files + {run}/summary.json, latest.json, index.json"
            + (f" to {a.archive}" if a.archive else ""))
    else:
        arch = open_archive(a.archive)
        for src, key in uploads:
            arch.put(src, key)
        body = json.dumps(rs, indent=1).encode()
        arch.put_bytes(body, f"{run}/summary.json")
        arch.put_bytes(body, "latest.json")
        idx = json.loads(arch.get_bytes("index.json") or b"[]")
        idx = [r for r in idx if r["run"] != run] + [dict(run=run, published_utc=rs["published_utc"], days=len(days),
                                                          failures=len(failures))]
        arch.put_bytes(json.dumps(sorted(idx, key=lambda r: r["run"]), indent=0).encode(), "index.json")
        log(f"uploaded {len(uploads) + 3} objects to {arch}")
    if a.pages_dir:
        build_site(rs, a.inp, a.pages_dir, a.pages_models)
        log(f"site -> {a.pages_dir}")
    return 0


# ---------------------------------------------------------------------------------------------------------------
# checkin (local; gh CLI only)
# ---------------------------------------------------------------------------------------------------------------
def gh(*args):
    r = subprocess.run(["gh", *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


def cmd_checkin(a):
    for wf in ("daily.yml", "verify.yml"):
        rows = json.loads(gh("run", "list", "-R", REPO, "-w", wf, "-L", str(a.runs), "--json",
                             "databaseId,displayTitle,status,conclusion,createdAt") or "[]")
        print(f"== {wf}: last {len(rows)} runs")
        for r in rows:
            print(f"  {r['createdAt']}  {r['status']:10s} {r.get('conclusion') or '':10s} {r['databaseId']}  {r['displayTitle']}")
        if rows and wf == "daily.yml":
            jobs = json.loads(gh("run", "view", str(rows[0]["databaseId"]), "-R", REPO, "--json", "jobs") or "{}").get("jobs", [])
            bad = [j for j in jobs if j.get("conclusion") not in ("success", "skipped", None)]
            print(f"  latest daily run: {len(jobs)} jobs, {len(bad)} not successful"
                  + "".join(f"\n    - {j['name']}: {j.get('conclusion')}" for j in bad))
            with tempfile.TemporaryDirectory() as tmp:  # the publish job's run summary (failure notes per day)
                if subprocess.run(["gh", "run", "download", str(rows[0]["databaseId"]), "-R", REPO, "-n", "daily-summary",
                                   "-D", tmp], capture_output=True).returncode == 0:
                    rs = json.load(open(os.path.join(tmp, "summary.json")))
                    print(f"  run {rs['run']}: {len(rs['days'])}/{len(rs['plan']['days'])} days published"
                          + "".join(f"\n    FAIL {x}" for x in rs["failures"]))
                    for d in rs["days"]:
                        fd = d.get("maxima", {}).get("full_day", {})
                        print(f"    Day {d['day']} {d['date']}: " + ", ".join(f"{k} {v['max']}%" for k, v in fd.items()))
        if rows and wf == "verify.yml":
            done = [r for r in rows if r["status"] == "completed"]
            if done:
                with tempfile.TemporaryDirectory() as tmp:
                    if subprocess.run(["gh", "run", "download", str(done[0]["databaseId"]), "-R", REPO, "-n",
                                       "verify-report", "-D", tmp], capture_output=True).returncode == 0:
                        print(open(os.path.join(tmp, "checkin.txt"), encoding="utf-8").read())
                    else:
                        print("  (no verify-report artifact on the latest completed verify run)")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("plan")
    p.add_argument("--now", default="", help="UTC 'YYYY-MM-DDTHH:MM' (default: the clock)")
    p.add_argument("--cycle", default="auto", help="auto | 00 | 12 | YYYYMMDDHH (global pool end)")
    p.add_argument("--days", nargs="*", default=None, help="display days (1 = today); default 1-8 (00Z) / 2-8 (12Z)")
    p.add_argument("--offline", action="store_true", help="no network: typical-latency table instead of probes")
    p.add_argument("--json-out", default="")
    p.add_argument("--github-output", default="")
    p = sp.add_parser("products")
    p.add_argument("date")
    p.add_argument("--lead", type=int, required=True)
    p.add_argument("--day", type=int, default=None, help="display day (default = lead)")
    p.add_argument("--run", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--calibration", default="repo", choices=["repo", "promoted"])
    p.add_argument("--dry-run", action="store_true")
    p = sp.add_parser("publish")
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--plan", required=True)
    p.add_argument("--archive", default="", help="r2 or a local folder; empty = no upload")
    p.add_argument("--pages-dir", default="")
    p.add_argument("--pages-models", action="store_true", help="also put single-model panels on the page")
    p.add_argument("--dry-run", action="store_true")
    p = sp.add_parser("checkin")
    p.add_argument("--runs", type=int, default=3)
    a = ap.parse_args(argv)
    if a.cmd == "plan" and a.days and len(a.days) == 1 and " " in a.days[0]:
        a.days = a.days[0].split()
    return {"plan": cmd_plan, "products": cmd_products, "publish": cmd_publish, "checkin": cmd_checkin}[a.cmd](a)


if __name__ == "__main__":
    r = main()
    sys.exit(r if isinstance(r, int) else 0)
