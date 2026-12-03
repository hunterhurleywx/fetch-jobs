"""Convective-initiation (CI) and sustained-CI layers, combined with the environment score.

    python ci.py 2025-06-16 --leads 8 7 6 5 4 3 2 1

Layers (per member of every run in the lead's pool, then pooled and blended like the
environment score):
  P_model  -- did the model's own convection fire near the point? Fraction of members/runs
              with 18Z-06Z convective precipitation >= 1 mm (GFS/GEFS ACPCP) or total
              precipitation >= 2 mm with CAPE >= 250 J/kg (ECMWF tp; cp is not in open data
              before Oct 2026), within one 0.5-deg grid cell (~55 km).
              CAMs (hourly REFC): hours a run cannot reach are unknown, filled with the globals' storm start for
              those 3-h blocks (3 Dec 2026, case 2025-03-14 Day 2; saved: <lead>|<cam>|coverage, |hrs<init>,
              |p_model_cam = the old layer).
  P_lift   -- physical lift able to start storms: max of synoptic ascent (700/500 hPa w),
              10 m and 850 hPa convergence, times a CIN-removal term (strong ascent can erode
              a cap). Max over the 18-06Z valid times.
  S        -- sustained CI: mid-level moisture (700/500 hPa RH; dry air entrains weak
              updrafts, Marquis et al. 2023) unless CAPE is large enough to overwhelm it.
  P_CI     = 0.6 P_model + 0.4 P_lift
Time blocks (Hunter, 31 Oct 2026: separate 21Z, 00Z, 03Z and 06Z guidance as well as the whole day): the same
  P_model / P_lift for the 3-h blocks b21 = 18-21Z, b00 = 21-00Z, b03 = 00-03Z, b06 = 03-06Z, saved as
  <lead>|b21|p_model etc. (GEFS convective precip: 3-h buckets end at 03/09/15/21Z, 6-h buckets at 00/06/12/18Z, so a
  block ending at 00 or 06Z is the 6-h bucket minus the 3-h one.)
Final candidates (all uncalibrated; compared against reports):
  env              -- environment score (v2 blend) alone
  env*ci           -- env x P_CI
  env*(.3+.7ci)    -- env x (0.3 + 0.7 P_CI)
  env*ci*S         -- env x (0.3 + 0.7 P_CI) x (0.5 + 0.5 S)
  sqrt(env*ci)     -- geometric mean of env and P_CI
"""
import argparse
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter

import run_case
import scoring
from config import CAM_MODELS, CASES_DIR, EC_CIN, GRID_LATS, MODELS, cam_pools, case_setup, ens_skipped, fh_available
import fetch
from fetch import cache_path

DY = 0.5 * 111.2e3
DX = DY * np.cos(np.deg2rad(GRID_LATS))[:, None]


def load(model, init, fh, mem):
    return fetch.read_cached(model, init, fh, mem)  # CAM winds rotated to earth-relative


def convergence(u, v):
    du = np.gradient(np.nan_to_num(u), axis=1) / DX
    dv = np.gradient(np.nan_to_num(v), axis=0) / DY
    return -(du + dv)


def ramp(x, lo, hi):
    return np.clip((x - lo) / (hi - lo), 0, 1)


CAM_DBZ = 40.0  # CAM "storm fired": composite reflectivity >= 40 dBZ anywhere in the cell, any hour
# EXPERIMENTAL (10 Nov 2026, Nadocast lesson B1): the same "fired" test on 2-5 km updraft helicity (hourly max) >= 25
# m2/s2 (HREF's low UH threshold; Nadocast's top weather input). Computed from the same hourly files and saved as
# extra keys <lead>|<model>|p_model_uh; the live product still uses REFC. RAP has no UH (no key is written for it).
CAM_UH = 25.0
_UH_HITS = {}  # (model, init, mem) -> bool map from the last cam_fired call over the full window
_UH_LAYER = {}  # (model, init, mem) -> UH-based p_model (3x3 dilated), set by member_layers
# CAM WINDOW COVERAGE (bug fix 3 Dec 2026, case 2025-03-14 Day 2; research/74_bugfix_cam_coverage_weights): at Day 2 the
# CAM runs SPC could see (cutoff 00Z of the issue day) end before the 12Z-12Z window does (HRRR 48 h, RAP 51 h, REFS 60 h),
# so their storm-start layer saw only the first half of the day and read the rest as "no storm": HRRR / RAP p_model 0.00
# at SPC's Moderate centre while GFS / HRES had 1.00. Now each CAM member-run's hours past its last forecast hour are
# UNKNOWN, not "no storm": they are filled with the global models' storm-start for exactly those 3-h blocks
# (p = 1 - (1 - p_cam)(1 - q_globals)). A run that covers the whole window is unchanged.
_CAM_HOURS = {}  # (model, init, mem) -> valid hours the last cam_fired call could read
_CAM_COV = {}  # (model, init, mem) -> hours covered over the full window (kept by member_layers)


def cam_fired(model, init, valid, mem="det"):
    """Explicit-convection indicator from the hourly 18Z-06Z REFC files (None if too few hours).
    Also records the UH >= CAM_UH indicator for the same hours in _UH_HITS (if the files carry uh25)
    and the hours actually read in _CAM_HOURS (window coverage)."""
    hits, uh, n, hrs = None, None, 0, []
    t, end = valid[0], valid[-1]
    while t <= end:
        fh = int((t - init).total_seconds() // 3600)
        r = load(f"{model}_ci", init, fh, mem) if fh_available(model, init, fh) else None
        if r is not None:
            f = np.nan_to_num(r["refc"], nan=-99) >= CAM_DBZ
            hits = f if hits is None else (hits | f)
            if r.get("uh25") is not None:
                u = np.nan_to_num(r["uh25"], nan=0) >= CAM_UH
                uh = u if uh is None else (uh | u)
            n += 1
            hrs.append(t)
        t += timedelta(hours=1)
    _UH_HITS[(model, init, mem)] = uh if n >= 3 else None
    _CAM_HOURS[(model, init, mem)] = hrs
    return hits if n >= 3 else None


def window_hours(valid):
    """Every hour of the window, valid[0] .. valid[-1] inclusive (the hours cam_fired reads)."""
    n = int((valid[-1] - valid[0]).total_seconds() // 3600)
    return [valid[0] + timedelta(hours=k) for k in range(n + 1)]


def global_fill(covered, valid, windows, gblk, cache):
    """Storm-start fill for the hours a CAM run does not cover (bug fix 3 Dec 2026, see _CAM_COV).

    covered: the hours the run could read; windows: window_times(valid); gblk: {global model: [per member-run
    {block: uint8 p_model}]}. The fill is, per global model, the mean over its member-runs of "fired in ANY of the
    uncovered 3-h blocks" (union per member, so a storm spanning two blocks is not double counted), then the plain
    mean over the global models. None when the run covers the whole window (or no global block layers exist)."""
    unc = set(window_hours(valid)) - set(covered)
    blocks = tuple(sorted(n for n, (t0, t1) in windows.items() if n != "w0618" and any(t0 < h <= t1 for h in unc)))
    if not blocks or not gblk:
        return None
    if blocks not in cache:
        per_model = []
        for runs in gblk.values():
            u = [np.max([r[b] for b in blocks if b in r], axis=0) for r in runs if any(b in r for b in blocks)]
            if u:
                per_model.append(np.mean(u, axis=0))
        cache[blocks] = np.mean(per_model, axis=0) if per_model else None
    return cache[blocks]


def _fired(model, init, extra, cape_any, t0, t1, cam, valid, mem="det"):
    """Did the member's convection fire between valid times t0 and t1 (bool map), or None if it cannot tell."""
    vt = sorted(extra)
    if t0 not in extra or t1 not in extra:
        return None
    if cam:
        return cam_fired(model, init, [t0, t1], mem)
    if model == "gfs" and "acpcp" in extra[t0] and "acpcp" in extra[t1]:
        return extra[t1]["acpcp"] - extra[t0]["acpcp"] >= 1.0
    if model == "nam12":
        b = [extra[v]["acpcpb"] for v in vt if t0 < v <= t1 and "acpcpb" in extra[v]]
        return np.sum(b, axis=0) >= 1.0 if b else None
    if model == "gefs":  # 3-h bucket at hour % 6 == 3, 6-h bucket at hour % 6 == 0 (assumes 3-h blocks)
        if "acpcpb" not in extra[t1]:
            return None
        if t1.hour % 6 == 3:
            return extra[t1]["acpcpb"] >= 1.0
        if (t1 - t0).total_seconds() > 6 * 3600:  # multi-bucket span (e.g. the 18-06Z side window): sum 6-h buckets
            b = [extra[v]["acpcpb"] for v in vt if t0 < v <= t1 and v.hour % 6 == 0 and "acpcpb" in extra[v]]
            return np.sum(b, axis=0) >= 1.0 if b else None
        if "acpcpb" not in extra[t0]:
            return None
        return extra[t1]["acpcpb"] - extra[t0]["acpcpb"] >= 1.0
    if model in ("hres", "eps") and "cp" in extra[t0] and "cp" in extra[t1]:
        return 1000.0 * (extra[t1]["cp"] - extra[t0]["cp"]) >= 1.0
    if model in ("hres", "eps") and "tp" in extra[t0] and "tp" in extra[t1]:
        return (1000.0 * (extra[t1]["tp"] - extra[t0]["tp"]) >= 2.0) & (cape_any >= 250)
    return None


def member_layers(model, init, mem, valid, windows=None):
    """P_model indicator, lift and sustain maps for one member of one run (None if incomplete).

    windows: optional {name: (t0, t1)}; then a 4th item {name: (p_model, p_lift)} for those windows is returned."""
    cam = model in CAM_MODELS and model != "nam12"  # NAM 12 km: global-type convective-precip path
    main, extra = {}, {}
    for v in valid:
        fh = int((v - init).total_seconds() // 3600)
        if not fh_available(model, init, fh):
            continue
        a = load(model, init, fh, mem)
        if EC_CIN and a is not None and model in ("hres", "eps"):  # ECMWF ML90 CIN for the lift term (derive_parcel.py)
            pcl = load(f"{model}_pcl", init, fh, mem)
            if pcl is not None:
                a.update(pcl)
        b = a if cam else load(f"{model}_x", init, fh, mem)  # CAM main files carry the extra fields
        if a is not None and b is not None:
            main[v], extra[v] = a, (b if cam else {**a, **b})  # main fields (850 winds etc.) behind the extras
    if len(main) < 2:
        return None
    vt = sorted(main)
    # --- precipitation in the 18Z-06Z window
    first, last = vt[0], vt[-1]
    cape_any = np.max([np.nan_to_num(main[v].get("cape90", main[v].get("cape180", main[v].get("capemu"))))
                       for v in vt], axis=0)
    uh_hits = None
    if cam:
        fired = cam_fired(model, init, valid, mem)
        if fired is None:
            return None
        uh_hits = _UH_HITS.get((model, init, mem))  # full window; the block calls below overwrite _UH_HITS
        _CAM_COV[(model, init, mem)] = list(_CAM_HOURS.get((model, init, mem), []))  # (likewise _CAM_HOURS)
    elif model == "gfs" and "acpcp" in extra[first] and "acpcp" in extra[last]:
        pr = extra[last]["acpcp"] - extra[first]["acpcp"]
        fired = pr >= 1.0
    elif model == "nam12":  # 3-h convective-precip buckets at the valid times it reaches
        buckets = [extra[v]["acpcpb"] for v in vt if extra.get(v) is not None and "acpcpb" in extra[v]]
        if not buckets:
            return None
        fired = np.sum(buckets, axis=0) >= 1.0
    elif model == "gefs":
        # 6-h buckets ending at 00Z / 06Z (and 18Z / 12Z in the full-day window); the first valid time opens the window
        buckets = [extra[v]["acpcpb"] for v in vt if v.hour % 6 == 0 and v > vt[0] and "acpcpb" in extra[v]]
        if not buckets:
            return None
        fired = np.sum(buckets, axis=0) >= 1.0
    elif model in ("hres", "eps") and "cp" in extra[first] and "cp" in extra[last]:
        fired = 1000.0 * (extra[last]["cp"] - extra[first]["cp"]) >= 1.0  # convective precip (since Oct 2026)
    elif model in ("hres", "eps") and "tp" in extra[first] and "tp" in extra[last]:
        pr = 1000.0 * (extra[last]["tp"] - extra[first]["tp"])
        fired = (pr >= 2.0) & (cape_any >= 250)
    else:
        return None
    p_model = maximum_filter(fired.astype(float), size=3)
    _UH_LAYER[(model, init, mem)] = None if uh_hits is None else maximum_filter(uh_hits.astype(float), size=3)
    # --- physical lift and sustainment
    lift, sus = [], []
    for v in vt:
        f, x = main[v], extra[v]
        asc = ramp(-scoring.gauss(0.5 * (f["w500"] + f["w700"]), 150), 0.02, 0.15)
        c10 = ramp(scoring.gauss(convergence(f["u10"], f["v10"]), 100), 0.5e-5, 3e-5)
        c85 = ramp(scoring.gauss(convergence(x["u850"], x["v850"]), 100), 0.5e-5, 3e-5)
        cin = f.get("cin90", f.get("cin180"))
        cin_ok = np.ones_like(asc) if cin is None else ramp(np.nan_to_num(cin), -150, -25)
        lift.append(np.maximum(asc, np.maximum(c10, c85)) * np.maximum(cin_ok, 0.7 * asc))
        cape = np.nan_to_num(f.get("cape90", f.get("cape180", f.get("capemu"))))
        rh = 0.5 * (x["rh700"] + x["rh500"])
        sus.append(0.4 + 0.6 * np.maximum(ramp(rh, 30, 65), ramp(cape, 1000, 2500)))
    if windows is None:
        return p_model, np.max(lift, axis=0), np.max(sus, axis=0)
    win = {}
    for name, (t0, t1) in windows.items():
        fw = _fired(model, init, extra, cape_any, t0, t1, cam, valid, mem)
        lw = [l for v, l in zip(vt, lift) if t0 <= v <= t1]
        win[name] = (None if fw is None else maximum_filter(fw.astype(float), size=3), np.max(lw, axis=0) if lw else None)
    return p_model, np.max(lift, axis=0), np.max(sus, axis=0), win


# 3-h blocks by UTC hour (start, end); the full-day window (POGS_WINDOW=full) adds the morning / overnight blocks and
# 'w0618' = the classic 18Z-06Z window as a side product for like-for-like comparisons
WINDOWS = {"b21": (18, 21), "b00": (21, 0), "b03": (0, 3), "b06": (3, 6)}
FULL_WINDOWS = {"b15": (12, 15), "b18": (15, 18), "b09": (6, 9), "b12": (9, 12), "w0618": (18, 6)}


def window_times(valid):
    """{name: (t0, t1)} valid-time pairs for the blocks this window contains."""
    day12 = valid[0].replace(hour=12)
    at = lambda h: day12 + timedelta(hours=(h - 12) % 24 if h != 12 else 0)
    wins = dict(WINDOWS, **(FULL_WINDOWS if valid[0] < day12 + timedelta(hours=6) else {}))
    out = {}
    for n, (h0, h1) in wins.items():
        t0 = at(h0)
        t1 = t0 + timedelta(hours=(h1 - h0) % 24 or 24)
        if t0 in valid and t1 in valid:
            out[n] = (t0, t1)
    return out


def layers_for_lead(inits, valid, lead=None, cams=None, win_out=None, uh_out=None, cov_out=None):
    """cams: {model: [inits]} for the CAMs that join this lead (config.cam_pools).

    win_out: optional dict, filled with {name: (per_model {m: (p_model, p_lift)}, blend (p_model, p_lift))}.
    uh_out: optional dict, filled with {model: UH-based p_model} for CAMs whose files carry uh25 (experimental).
    cov_out: optional dict, filled per explicit-convection CAM with {"hours": n window hours, "runs": {init: uint8
    mask of the window hours any member of that run covers}, "p_model_cam": p_model with uncovered hours read as no
    storm (the pre-fix layer, diagnostics only), "filled": member-runs that got a global fill}."""
    cams = cams or {}
    windows = window_times(valid)
    hours = window_hours(valid)
    out, wacc = {}, {n: {} for n in windows}
    gblk, fill_cache = {}, {}  # global models' per member-run 3-h block storm-start (fill for uncovered CAM hours)
    for m in MODELS + [c for c in CAM_MODELS if c in cams]:
        if lead is not None and ens_skipped(m, lead):  # Days 2-1: no EPS / GEFS
            continue
        cam = m in CAM_MODELS and m != "nam12"
        acc = [[], [], []]
        acc_uh, n_ok = [], 0
        raw_pm, cov_runs, n_fill = [], {}, 0
        wa = {n: ([], []) for n in windows}
        for init in cams.get(m, inits):
            for mem in run_case.members_of(m):
                r = member_layers(m, init, mem, valid, windows)
                if r is not None:
                    r = list(r)
                    if m in MODELS and cams:  # keep this member-run's block layers (uint8: small even for EPS)
                        gblk.setdefault(m, []).append({n: (pm_w >= 0.5).astype(np.uint8) for n, (pm_w, _) in r[3].items()
                                                       if pm_w is not None and n != "w0618"})
                    if cam:  # coverage-aware storm start (bug fix 3 Dec 2026, case 2025-03-14 Day 2; see _CAM_COV)
                        got = set(_CAM_COV.get((m, init, mem), hours))
                        mask = np.array([h in got for h in hours], np.uint8)
                        cov_runs[init] = mask if init not in cov_runs else np.maximum(cov_runs[init], mask)
                        raw_pm.append(r[0])
                        q = global_fill(got, valid, windows, gblk, fill_cache)
                        if q is not None:
                            r[0] = 1.0 - (1.0 - r[0]) * (1.0 - q)
                            n_fill += 1
                    n_ok += 1
                    if _UH_LAYER.get((m, init, mem)) is not None:
                        acc_uh.append(_UH_LAYER[(m, init, mem)])
                    for k in range(3):
                        acc[k].append(r[k])
                    for n, (pm_w, pl_w) in r[3].items():
                        if pm_w is not None and pl_w is not None:
                            wa[n][0].append(pm_w)
                            wa[n][1].append(pl_w)
        out[m] = [np.mean(a, axis=0) if a else None for a in acc]
        if cam and cov_runs:
            union = np.max(list(cov_runs.values()), axis=0)
            print(f"  D{lead} {m}: window coverage {int(union.sum())}/{len(hours)} h (union of runs); per run "
                  + ", ".join(f"{i:%d/%HZ} {int(c.sum())}" for i, c in sorted(cov_runs.items()))
                  + f"; {n_fill}/{len(raw_pm)} member-runs filled from the globals ({', '.join(gblk) or 'none'})", flush=True)
            if cov_out is not None:
                cov_out[m] = {"hours": len(hours), "runs": cov_runs, "p_model_cam": np.mean(raw_pm, axis=0), "filled": n_fill}
        if uh_out is not None and acc_uh and len(acc_uh) == n_ok:  # only when every member-run had UH
            uh_out[m] = np.mean(acc_uh, axis=0)
        for n in windows:
            wacc[n][m] = tuple(np.mean(a, axis=0) if a else None for a in wa[n])
    blend = []
    for k in range(3):
        blend.append(scoring.blend({m: out[m][k] for m in out}, lead))
    if win_out is not None:
        for n in windows:
            win_out[n] = (wacc[n], tuple(scoring.blend({m: wacc[n][m][k] for m in wacc[n]}, lead) for k in range(2)))
    return out, blend


def finals(env, p_model, p_lift, sus):
    p_ci = 0.6 * p_model + 0.4 * p_lift
    return p_ci, {
        "env": env,
        "env*ci": env * p_ci,
        "env*(.3+.7ci)": env * (0.3 + 0.7 * p_ci),
        "env*ci*S": env * (0.3 + 0.7 * p_ci) * (0.5 + 0.5 * sus),
        "sqrt(env*ci)": np.sqrt(env * p_ci),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("date")
    ap.add_argument("--leads", type=int, nargs="+", default=[8, 7, 6, 5, 4, 3, 2, 1])
    ap.add_argument("--env", default="v2", help="environment scheme key in results.npz")
    ap.add_argument("--out", default="ci_layers.npz", help="output file name (e.g. ci_layers_v3.npz)")
    a = ap.parse_args()
    import verify_case as vc
    case, conv_day = a.date, datetime.strptime(a.date, "%Y-%m-%d")
    outdir = os.path.join(CASES_DIR, case, "output")
    res = dict(np.load(os.path.join(outdir, "results.npz")))
    valid, pools = case_setup(conv_day, a.leads)
    rpath = os.path.join(CASES_DIR, case, "spc", f"reports_{conv_day:%Y%m%d}.csv")
    have_reports = os.path.exists(rpath) and len(pd.read_csv(rpath)) > 0  # real-time cases: none yet
    if have_reports:
        rep = pd.read_csv(rpath)
        rep = rep[(rep.lat > 24) & (rep.lat < 50) & (rep.lon > -126) & (rep.lon < -66)]
        tor, wind = rep.type.str.startswith("torn").values, rep.type.str.startswith("wind").values
        ri = np.rint((rep.lat.values - 20) / 0.5).astype(int)
        rj = np.rint((rep.lon.values + 130) / 0.5).astype(int)
        label = vc.report_mask(rep)
    rows, save = [], {}
    for lead in a.leads:
        win, uh, cov = {}, {}, {}
        per_model, (pm, pl, s) = layers_for_lead(pools[lead], valid, lead, cam_pools(conv_day, lead), win, uh, cov)
        for m, puh in uh.items():  # EXPERIMENTAL UH-based storm-start layer (not used by any live product)
            save[f"{lead}|{m}|p_model_uh"] = puh
        for m, c in cov.items():  # CAM window coverage (bug fix 3 Dec 2026; consistency_blend scales CAM weights by it)
            union = np.max(list(c["runs"].values()), axis=0)
            save[f"{lead}|{m}|coverage"] = np.float64(union.sum() / c["hours"])
            for i, mask in c["runs"].items():
                save[f"{lead}|{m}|hrs{i:%Y%m%d%H}"] = mask  # uint8 per window hour: covered by this run
            if c["filled"]:
                save[f"{lead}|{m}|p_model_cam"] = c["p_model_cam"]  # pre-fix layer (uncovered hours = no storm)
        env = res[f"{a.env}|{lead}|blend|day"]
        p_ci, fin = finals(env, pm, pl, s)
        save.update({f"{lead}|p_model": pm, f"{lead}|p_lift": pl, f"{lead}|sustain": s, f"{lead}|p_ci": p_ci})
        for n, (wm, (wpm, wpl)) in win.items():  # 3-h block storm-start layers (time-block guidance)
            if wpm is not None and wpl is not None:
                save.update({f"{lead}|{n}|p_model": wpm, f"{lead}|{n}|p_lift": wpl})
            for m, (mpm, mpl) in wm.items():
                if mpm is not None and mpl is not None:
                    save.update({f"{lead}|{m}|{n}|p_model": mpm, f"{lead}|{m}|{n}|p_lift": mpl})
        for m, lay in per_model.items():  # each model's own layers and env x CI, for per-model maps
            env_m = res.get(f"{a.env}|{lead}|{m}|day")
            if env_m is None or any(x is None for x in lay):
                continue
            save.update({f"{lead}|{m}|p_model": lay[0], f"{lead}|{m}|p_lift": lay[1], f"{lead}|{m}|sustain": lay[2],
                         f"{lead}|{m}|env*ci": finals(env_m, *lay)[1]["env*ci"]})
        for name, f in fin.items():
            save[f"{lead}|{name}"] = f
            if not have_reports:
                continue
            t5 = vc.top_area_mask(f, 0.05)[ri, rj]
            rows.append(dict(lead=lead, method=name, auc=vc.auc(f, label, vc.W),
                             top5_tor=t5[tor].mean() if tor.any() else np.nan,
                             top5_wind=t5[wind].mean() if wind.any() else np.nan, top5_all=t5.mean()))
        print(f"D{lead} done", flush=True)
    np.savez_compressed(os.path.join(outdir, a.out), **{k.replace("|", "__"): v for k, v in save.items()})
    if not have_reports:
        print("no reports yet: layers saved, verification skipped")
        return
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(outdir, a.out.replace("ci_layers", "ci_experiment").replace(".npz", ".csv")), index=False)
    pd.set_option("display.width", 200)
    print(df.groupby("method")[["auc", "top5_tor", "top5_wind", "top5_all"]].mean().round(3).to_string())
    print(df.pivot_table(index="lead", columns="method", values="auc").round(3).to_string())


if __name__ == "__main__":
    main()


def plot_layers(case, leads, view="central"):
    """Environment, CI layers and the final product side by side for each lead."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import plots
    conv_day = datetime.strptime(case, "%Y-%m-%d")
    outdir = os.path.join(CASES_DIR, case, "output")
    z = np.load(os.path.join(outdir, "ci_layers.npz"))
    rep = plots.load_reports(case, conv_day)
    panels = [("env", "Favourable environment (v2)"), ("p_model", "P(model convection fires)"),
              ("p_lift", "Physical lift / CIN removal"), ("sustain", "Sustained CI (mid-level RH / CAPE)"),
              ("p_ci", "P(CI) = 0.6 model + 0.4 lift"), ("env*ci", "FINAL: environment x P(CI)")]
    for lead in leads:
        fig, axes = plt.subplots(2, 3, figsize=(19, 11), subplot_kw={"projection": plots.PROJ})
        polys, iscat = plots.spc_lead_polys(case, conv_day, lead)
        for ax, (k, title) in zip(axes.flat, panels):
            plots.base_ax(ax, view)
            plots.draw_prob(ax, z[f"{lead}__{k}"])
            plots.draw_spc(ax, polys, iscat)
            plots.draw_reports(ax, rep, 4)
            ax.set_title(title, fontsize=11)
        cf = axes.flat[0].collections[-1] if axes.flat[0].collections else None
        fig.suptitle(f"{case} Day {lead}: environment x convective initiation (uncalibrated)", fontsize=13)
        fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.04, wspace=0.04, hspace=0.12)
        fig.savefig(os.path.join(outdir, f"ci_layers_D{lead}_{view}.png"), dpi=100)
        plt.close(fig)
