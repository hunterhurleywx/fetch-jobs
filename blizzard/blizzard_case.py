"""Blizzard Conditions Index, severe-style (experimental, cloud only; 28 Nov 2026).

  python blizzard/blizzard_case.py --start 2026112900 --end 2026112915 --last-ncep 2026112818 --out out

Same hourly score as the March prototype (blizzard_prob*.py): ramp(10 m wind, 10 m/s -> 35 mph) x CSNOW, plus a gust
version (NWS: sustained OR frequent gusts >= 35 mph): ramp(gust, 25 -> 35 mph) x CSNOW. New here, as the severe system:
  - every model's lagged runs (synoptic cycles 6 h apart, last 4; RAP 03/09/15Z from 03Z the day before; REFS 5 members),
  - duration: each run scored on its worst 3 consecutive hours (3-h running mean, max over the window; GFS 3-hourly:
    max over valid times),
  - per model: mean of its runs (REFS: member mean per cycle first),
  - blend (Day 1 rule: HRRR + RAP + REFS; RRFS and GFS shown only) weighted by run-to-run consistency^2, cap 0.40.
Uncalibrated index 0-1 (never a %). Output: blizzard_case.npz (small) + blizzard_meta.json.
"""
import argparse
import importlib.util
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "snow_case", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "snow", "snow_case.py"))
sc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sc)

# grid: High Plains / Upper Midwest box at 0.1 deg (overrides snow_case's St. Louis box)
LAT0, LAT1, LON0, LON1, D = 33.0, 49.0, -112.0, -90.0, 0.1


def set_grid():
    sc.LAT0, sc.LAT1, sc.LON0, sc.LON1, sc.D = LAT0, LAT1, LON0, LON1, D
    sc.LATS = np.round(np.arange(LAT0, LAT1 + 1e-6, D), 2)
    sc.LONS = np.round(np.arange(LON0, LON1 + 1e-6, D), 2)
    sc.NY, sc.NX = len(sc.LATS), len(sc.LONS)
    sc.LAT2, sc.LON2 = np.meshgrid(sc.LATS, sc.LONS, indexing="ij")


set_grid()
MPH35 = 35 * 0.44704
CAMS = ("hrrr", "rap", "refs", "rrfs")
BLEND = ("hrrr", "rap", "refs")
REFS_MEMS = [f"m{i:03d}" for i in range(1, 6)]


def ramp(x, a, b):
    return np.clip((x - a) / (b - a), 0.0, 1.0)


def pick(lines, fh):
    inst = {f"{fh} hour fcst"} | ({f"{fh // 24} day fcst"} if fh and fh % 24 == 0 else set())
    sel = {}
    for var, lev, desc, extra, s, e in lines:
        if desc in inst:
            if var in ("UGRD", "VGRD") and lev == "10 m above ground":
                sel.setdefault(var, (s, e))
            elif var == "GUST" and lev == "surface":
                sel.setdefault("GUST", (s, e))
            elif var == "CSNOW" and lev == "surface":
                sel["CSNOW"] = (s, e)
            elif var == "TMP" and lev == "2 m above ground":
                sel.setdefault("T2", (s, e))
        elif var == "CSNOW" and lev == "surface" and "CSNOW" not in sel:
            m = re.match(r"(\d+)-(\d+) hour ave fcst$", desc)
            if m and int(m.group(2)) == fh:
                sel["CSNOW"] = (s, e)
    return sel


def url(model, init, fh, mem):
    d, H = f"{init:%Y%m%d}", f"{init:%H}"
    return {
        "hrrr": f"{sc.HRRR}/hrrr.{d}/conus/hrrr.t{H}z.wrfsfcf{fh:02d}.grib2",
        "rap": f"{sc.RAP}/rap.{d}/rap.t{H}z.awp130pgrbf{fh:02d}.grib2",
        "rrfs": f"{sc.RRFS}/rrfs.{d}/{H}/rrfs.t{H}z.2dfld.3km.f{fh:03d}.conus.grib2",
        "refs": f"{sc.RRFS}/rrfsens.{d}/{H}/{mem}/rrfs.t{H}z.{mem}.2dfldnomads.3km.f{fh:03d}.conus.grib2",
        "gfs": f"{sc.GFS}/gfs.{d}/{H}/atmos/gfs.t{H}z.pgrb2.0p25.f{fh:03d}",
    }[model]


def task(model, init_s, fh, mem):
    set_grid()
    init = datetime.strptime(init_s, "%Y%m%d%H")
    u = url(model, init, fh, mem)
    try:
        sel = pick(sc.ncep_lines(sc.get(u + ".idx").decode()), fh)
    except sc.Missing:
        return model, init_s, mem, fh, None
    if not {"UGRD", "VGRD", "CSNOW"} <= set(sel):
        return model, init_s, mem, fh, None
    f = {k: sc._decode(sc.get(u, se)) for k, se in sel.items()}
    wind = np.hypot(f["UGRD"], f["VGRD"])
    snow = np.clip(np.nan_to_num(f["CSNOW"]), 0, 1)
    s_sus = ramp(wind, 10.0, MPH35) * snow
    s_gst = np.maximum(s_sus, ramp(f["GUST"], 25 * 0.44704, MPH35) * snow) if "GUST" in f else s_sus
    return model, init_s, mem, fh, (s_sus.astype(np.float32), s_gst.astype(np.float32), wind.max())


def cycles(last, every, n, offset=0, first=None):
    c, out = last, []
    while len(out) < n:
        if (c.hour - offset) % every == 0 and (first is None or c >= first):
            out.append(c)
        c -= timedelta(hours=1)
        if first is not None and c < first:
            break
    return out[::-1]


def wcorr(a, b, m):
    a, b = a[m], b[m]
    if a.size < 10 or a.std() < 1e-6 or b.std() < 1e-6:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--last-ncep", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=0)
    a = ap.parse_args()
    start, end, last = (datetime.strptime(x, "%Y%m%d%H") for x in (a.start, a.end, a.last_ncep))
    day_before_03 = datetime(start.year, start.month, start.day) - timedelta(days=1) + timedelta(hours=3)
    runs = {"hrrr": cycles(last, 6, 4), "rrfs": cycles(last, 6, 4), "refs": cycles(last, 6, 4),
            "rap": cycles(last, 6, 4, offset=3, first=day_before_03),
            "gfs": cycles(last - timedelta(hours=6), 6, 4)}  # newest GFS posts ~3.5 h after its cycle
    span = int((end - start).total_seconds() // 3600)
    tasks = []
    for m, rr in runs.items():
        step = 3 if m == "gfs" else 1
        for i in rr:
            h0 = int((start - i).total_seconds() // 3600)
            for fh in range(h0, h0 + span + 1, step):
                for mem in (REFS_MEMS if m == "refs" else [None]):
                    tasks.append((m, f"{i:%Y%m%d%H}", fh, mem))
    print(f"{len(tasks)} file-hours; runs:", {m: [f"{r:%d/%HZ}" for r in v] for m, v in runs.items()}, flush=True)
    t0, store, miss = time.time(), {}, []
    with ProcessPoolExecutor(a.procs or max(8, 6 * os.cpu_count())) as ex:
        futs = [ex.submit(task, *t) for t in tasks]
        for n, fu in enumerate(as_completed(futs), 1):
            try:
                m, i, mem, fh, r = fu.result()
            except Exception as e:
                print("task error:", repr(e)[:200], flush=True)
                continue
            if r is None:
                miss.append(f"{m}|{i}|{mem}|f{fh}")
                continue
            store.setdefault((m, i, mem), {})[fh] = r
            if n % 100 == 0:
                print(f"  {n}/{len(tasks)} in {time.time() - t0:.0f} s", flush=True)
    print(f"downloads + scoring {time.time() - t0:.0f} s; {len(miss)} missing file-hours", flush=True)

    out, meta = {}, {"runs": {}, "missing": miss, "grid": [LAT0, LAT1, LON0, LON1, D], "window": [a.start, a.end],
                     "weights": {}, "consistency": {}}
    model_f = {}
    for m, rr in runs.items():
        per_run = {0: [], 1: []}
        used = []
        for i in rr:
            i_s = f"{i:%Y%m%d%H}"
            mems = REFS_MEMS if m == "refs" else [None]
            fields = {0: [], 1: []}
            for mem in mems:
                byh = store.get((m, i_s, mem), {})
                if len(byh) < 0.8 * len(range(0, span + 1, 3 if m == "gfs" else 1)):
                    continue
                hrs = sorted(byh)
                for k in (0, 1):
                    S = np.stack([byh[h][k] for h in hrs])
                    if m != "gfs" and len(hrs) >= 3:  # worst 3 consecutive hours
                        S = (S[:-2] + S[1:-1] + S[2:]) / 3.0
                    fields[k].append(S.max(axis=0))
            if fields[0]:
                used.append(i_s)
                for k in (0, 1):
                    f = np.mean(fields[k], axis=0)
                    per_run[k].append(f)
                    out[f"{('sus', 'gst')[k]}|{m}|{i_s}"] = f.astype(np.float32)
        meta["runs"][m] = used
        if per_run[0]:
            for k in (0, 1):
                model_f[(m, k)] = np.mean(per_run[k], axis=0)
                out[f"{('sus', 'gst')[k]}|{m}|mean"] = model_f[(m, k)].astype(np.float32)
            v = per_run[0]
            act = np.max(v, axis=0) > 0.05
            pairs = [wcorr(v[j], v[j + 1], act) for j in range(len(v) - 1)]
            pairs = [p for p in pairs if np.isfinite(p)]
            meta["consistency"][m] = float(np.mean(pairs)) if pairs else None
    # blend weights: consistency^2 (neutral 0.98 when undefined), capped at 0.40, renormalised
    bl = [m for m in BLEND if (m, 0) in model_f]
    w = {m: max(meta["consistency"].get(m) if meta["consistency"].get(m) is not None else 0.98, 0) ** 2 for m in bl}
    tot = sum(w.values()) or 1.0
    w = {m: v / tot for m, v in w.items()}
    for _ in range(10):
        over = {m for m, v in w.items() if v > 0.40 + 1e-9}
        if not over:
            break
        free = sum(v for m, v in w.items() if m not in over)
        spare = 1.0 - 0.40 * len(over)
        w = {m: (0.40 if m in over else (v / free * spare if free else spare / max(len(w) - len(over), 1)))
             for m, v in w.items()}
    meta["weights"] = w
    for k in (0, 1):
        if bl:
            out[f"{('sus', 'gst')[k]}|blend"] = sum(w[m] * model_f[(m, k)] for m in bl).astype(np.float32)
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "blizzard_case.npz"), **out)
    json.dump(meta, open(os.path.join(a.out, "blizzard_meta.json"), "w"), indent=1)
    for key in sorted(k for k in out if k.endswith(("mean", "blend"))):
        f = out[key]
        i, j = np.unravel_index(int(f.argmax()), f.shape)
        print(f"  {key:16s} max {f.max():.2f} at {sc.LATS[i]:.1f}N {sc.LONS[j]:.1f}", flush=True)
    print("weights:", {m: round(v, 2) for m, v in w.items()}, "consistency:", meta["consistency"], flush=True)


if __name__ == "__main__":
    main()
