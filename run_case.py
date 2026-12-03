"""Score a cached case and write result arrays + figures.

    python run_case.py 2025-05-16 [--leads 7 6 5]

Run download_case.py first. Outputs go to cases/<date>/output/.
"""
import argparse
import os
import time
import zipfile
from datetime import datetime, timedelta

import numpy as np

from config import (CAM_MODELS, CASES_DIR, EC_CIN, EPS_MEMBERS, GEFS_MEMBERS, MODELS, REFS_MEMBERS, SRH_MODE, UA_SET, cam_pools, ens_skipped,
                    case_setup, fh_available)
import fetch
from fetch import cache_path
import scoring

SCHEMES = ("current", "v2", "v3") + scoring.HAZARDS  # v3, tor/hail/wind = experimental (scoring.py)
# EXPERIMENTAL (28 Nov 2026, research/41_hslc_placement): HSLC low-CAPE placement variant of the overall (v2) and wind
# environments, always computed alongside and saved as extra schemes; no live product reads them. Only the day and
# per-cycle keys (and n|) are saved for these (no per-valid-time keys), to keep results.npz small.
EXTRA = ("v2h", "windh")
# EXPERIMENTAL (2 Dec 2026, research/53_regime_lowcape): regime-aware v2h / windh (0-3 km lapse rate, low-level shear,
# low-CAPE deep-shear saturation); saved like v2h / windh, read by no live product (POGS_HSLC=r opts in for maps).
EXTRA = EXTRA + ("v2r", "windr")
SCHEMES = SCHEMES + EXTRA
LLR_KEYS = ("t2m", "zs", "sp") + tuple(f"{k}{p}" for p in (1000, 975, 950, 925, 900, 850, 800, 750, 700, 650, 600,
                                                            550, 500, 450, 400, 300) for k in ("z", "t"))
_LLR_LOG = {}  # model -> [member-times with LLR, without]


def llr_for(model, init, fh, mem, f):
    """0-3 km lapse rate (K/km) for v2r from the model's upper-air set (research/53 README, 'LLR per model'), or None.

    Column: T / Z at every pressure level the set carries (GFS gfs_snd 21 levels, HRES hres_snd 12, GEFS gefs_pl /
    EPS eps_pl 7) plus T2m from the same set. Surface height: GFS 'zs' (model terrain); else the model's own surface
    pressure ('sp' of the set or of the main file, HRES / EPS) placed on the column in ln p; else (GEFS: no sp in its
    sets) the static GFS terrain scoring.orography(). CAMs carry no column without add-ons: None (live behaviour).
    Read on its own (never merged into f), so no live field can change."""
    if model not in UA_SET:
        return None
    p = fetch.cache_path(UA_SET[model], init, fh, mem if model in ("gefs", "eps") else "det")
    if fetch.skipped(UA_SET[model], init) or not os.path.exists(p):
        return None
    shp = f["u10"].shape
    try:
        with np.load(p) as z:
            ua = {}
            for k in LLR_KEYS:
                if k in z.files:
                    a = z[k]
                    a = a if a.shape == shp else a[::2, ::2]  # gfs_snd / hres_snd: 0.25 deg, same corner
                    if a.shape == shp:
                        ua[k] = a.astype(float)
    except (zipfile.BadZipFile, EOFError, ValueError, OSError):
        return None
    pl = [(int(k[1:]), ua[k], ua[f"t{k[1:]}"]) for k in ua if k.startswith("z") and k != "zs" and f"t{k[1:]}" in ua]
    if "t2m" not in ua or len(pl) < 3:
        return None
    if "zs" in ua:
        zs = ua["zs"]
    elif "sp" in ua or "sp" in f:
        zs = scoring.surface_height_from_sp(ua.get("sp", f.get("sp")), ua["t2m"], pl)
    else:
        zs = scoring.orography()
    return scoring.lapse_rate_0_3km(ua["t2m"], zs, [(z_, t_) for _, z_, t_ in pl])


DIAG_KEYS = ("cape_v2", "shear", "omega", "lr75", "q2", "pwat", "z500")


def members_of(model):
    return {"gefs": GEFS_MEMBERS, "eps": EPS_MEMBERS, "refs": REFS_MEMBERS}.get(model, ["det"])  # deterministic: GFS, HRES, CAMs


def load(model, init, fh, member):
    return fetch.read_cached(model, init, fh, member)  # CAM winds rotated to earth-relative


def height_fall(model, init, mem, t0, t1):
    """12-h 500 hPa height change t0 -> t1 (m; negative = falls) for one member, or None."""
    src = "eps_z" if model == "eps" else model  # EPS geopotential is fetched separately
    z = []
    for t in (t0, t1):
        fh = int((t - init).total_seconds() // 3600)
        f = load(src, init, fh, mem) if fh_available(model, init, fh) else None
        if f is None or "z500" not in f:
            return None
        z.append(f["z500"])
    return z[1] - z[0]


def score_pool(model, inits, valid):
    """Score every member of every run in a pool.

    Returns per scheme: {'vt': {vt: [member fields]}, 'day': [member day-max],
    'cyc': {init: [member day-max]}} plus mean diagnostics at the 00Z valid time.
    """
    out = {s: {"vt": {v: [] for v in valid}, "day": [], "day0618": [], "cyc": {}} for s in SCHEMES}
    diag_sum, diag_n = {}, {}
    day12 = valid[0].replace(hour=12)  # 12Z of the convective day (valid[0] is 18Z, or 12Z with POGS_WINDOW=full)
    t18, t06 = day12 + timedelta(hours=6), day12 + timedelta(hours=18)
    v00 = day12 + timedelta(hours=12)
    full = valid[0] < t18  # whole-day window: also keep the classic 18-06Z day field ('day0618')
    fhof = lambda init, v: int((v - init).total_seconds() // 3600)
    for init in inits:
        for mem in members_of(model):
            dz12 = height_fall(model, init, mem, t18, t06)  # 12-h height fall 18Z -> 06Z (same in both windows)
            per_vt = {s: [] for s in SCHEMES}
            core = {s: [] for s in SCHEMES}
            for v in valid:
                fh = fhof(init, v)
                if not fh_available(model, init, fh):
                    continue
                f = load(model, init, fh, mem)
                if f is None:
                    continue
                if model in MODELS:  # 850 hPa wind (v3, hazards) and 700/500 hPa RH (wind); v2 uses neither
                    x = load(f"{model}_x", init, fh, mem)
                    if x is not None:
                        f.update({k: x[k] for k in ("u850", "v850", "rh700", "rh500") if k in x})
                if EC_CIN and model in ("hres", "eps"):  # ECMWF CIN / surface-based share (derive_parcel.py)
                    pcl = load(f"{model}_pcl", init, fh, mem)
                    if pcl is not None:
                        f.update(pcl)
                if SRH_MODE != "2pt" and model in UA_SET:  # LM2 test: 925 / 700 hPa winds for the helicity proxy
                    ua = load(UA_SET[model], init, fh, mem if model in ("gefs", "eps") else "det")
                    if ua is not None:
                        shp = f["u10"].shape  # gfs_snd / hres_snd are 0.25 deg (same corner): every other point is the 0.5 deg grid
                        f.update({k: (ua[k] if ua[k].shape == shp else ua[k][::2, ::2]) for k in ("u925", "v925", "z925", "u700", "v700")
                                  if k in ua and (ua[k].shape == shp or ua[k][::2, ::2].shape == shp)})
                if SRH_MODE == "native" and model in CAM_MODELS:  # placement test: native 0-1 / 0-3 km helicity
                    h = load(f"{model}_srh", init, fh, mem)
                    if h is not None:
                        f.update(h)
                ing = scoring.ingredients(model, f)
                hs = scoring.hslc_terms(ing)  # EXPERIMENTAL HSLC variant (research/41): extra keys v2h / windh
                llr = llr_for(model, init, fh, mem, f)  # EXPERIMENTAL regime-aware variant (research/53): v2r / windr
                _LLR_LOG.setdefault(model, [0, 0])[llr is None] += 1
                rg = scoring.regime_terms(ing, hs, llr)
                v2, v2h, v2r = scoring.score_v2(ing, fh, hslc=hs, regime=rg)
                sc = {"current": scoring.score_current(ing, fh), "v2": v2, "v3": scoring.score_v3(ing, fh, dz12), "v2h": v2h,
                      "v2r": v2r}
                sc.update(scoring.hazard_scores(ing, f, sc["v2"], dz12, hslc=hs, regime=rg))
                for s in SCHEMES:
                    out[s]["vt"][v].append(sc[s])  # v2h / windh too: the window maps use them (Hunter 2 Dec)
                    per_vt[s].append(sc[s])
                    if t18 <= v <= t06:
                        core[s].append(sc[s])
                if v == v00:
                    for k in DIAG_KEYS:
                        if ing[k] is not None:
                            diag_sum[k] = diag_sum.get(k, 0) + np.nan_to_num(ing[k])
                            diag_n[k] = diag_n.get(k, 0) + 1
            for s in SCHEMES:
                if per_vt[s]:
                    dmax = np.max(per_vt[s], axis=0)
                    out[s]["day"].append(dmax)
                    out[s]["cyc"].setdefault(init, []).append(dmax)
                if full and core[s]:
                    out[s]["day0618"].append(np.max(core[s], axis=0))
    diag = {k: v / diag_n[k] for k, v in diag_sum.items()}
    return out, diag


def combine(lst, scheme, model):
    if not lst:
        return None
    return scoring.pool_combine(np.stack(lst), scheme, model not in ("gefs", "eps", "refs"))


def compute(conv_day, leads, log=print):
    valid, pools = case_setup(conv_day, leads)
    res = {}
    for lead, inits in pools.items():
        log(f"Day {lead}: cycles {inits[0]:%m/%d %HZ} .. {inits[-1]:%m/%d %HZ}")
        cams = cam_pools(conv_day, lead)
        # per-cycle keys for every global cycle plus any newer CAM run (real-time POGS_CAM_RUNS overrides)
        cyc_inits = sorted(set(inits) | {i for runs in cams.values() for i in runs})
        by_model = {s: {"day": {}, "day0618": {}, "vt": {v: {} for v in valid}, "cyc": {i: {} for i in cyc_inits}} for s in SCHEMES}
        for model in MODELS + [m for m in CAM_MODELS if m in cams]:
            if ens_skipped(model, lead):  # Days 2-1: EPS / GEFS not downloaded (regional-only blend)
                continue
            t0 = time.time()
            n_llr = list(_LLR_LOG.get(model, [0, 0]))
            minits = cams.get(model, inits)
            out, diag = score_pool(model, minits, valid)
            if model in cams and not out["v2"]["day"]:
                log(f"  {model:5s}    0 member-runs (not downloaded)")
                continue
            for k, v in diag.items():
                res[f"diag|{lead}|{model}|{k}"] = v
            for s in SCHEMES:
                d = combine(out[s]["day"], s, model)
                by_model[s]["day"][model] = d
                if out[s]["day0618"]:
                    by_model[s]["day0618"][model] = combine(out[s]["day0618"], s, model)
                res[f"n|{s}|{lead}|{model}"] = np.array(len(out[s]["day"]))
                for v in valid:
                    by_model[s]["vt"][v][model] = combine(out[s]["vt"][v], s, model)
                for i in cyc_inits:
                    by_model[s]["cyc"][i][model] = combine(out[s]["cyc"].get(i, []), s, model)
            got, miss = (a - b for a, b in zip(_LLR_LOG.get(model, [0, 0]), n_llr))
            llr_note = f"  v2r LLR {got}/{got + miss}" + ("  (no 0-3 km column: R2 off, live behaviour)" if got == 0 else "")
            log(f"  {model:5s} {len(out['v2']['day']):4d} member-runs  {time.time() - t0:5.1f}s{llr_note}")
        for s in SCHEMES:
            def put(tag, fields):
                for m, f in fields.items():
                    if f is not None:
                        res[f"{s}|{lead}|{m}|{tag}"] = f
                b = scoring.blend(fields, lead)
                if b is not None:
                    res[f"{s}|{lead}|blend|{tag}"] = b
            put("day", by_model[s]["day"])
            if by_model[s]["day0618"]:
                put("day0618", by_model[s]["day0618"])
            for v in valid:
                put(f"vt{v:%Y%m%d%H}", by_model[s]["vt"][v])
            for i in cyc_inits:
                put(f"cyc{i:%Y%m%d%H}", by_model[s]["cyc"][i])
    return res, valid, pools


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("date")
    ap.add_argument("--leads", type=int, nargs="+", default=[7, 6, 5])
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--replot", action="store_true", help="redraw figures from saved results.npz")
    a = ap.parse_args()
    conv_day = datetime.strptime(a.date, "%Y-%m-%d")
    outdir = os.path.join(CASES_DIR, a.date, "output")
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    if a.replot:
        res = dict(np.load(os.path.join(outdir, "results.npz")))
        valid, pools = case_setup(conv_day, a.leads)
    else:
        res, valid, pools = compute(conv_day, a.leads)
        np.savez_compressed(os.path.join(outdir, "results.npz"), **res)
        print(f"scored in {time.time() - t0:.0f}s -> {outdir}")
    if not a.no_plots:
        import plots
        t1 = time.time()
        plots.make_all(a.date, res, valid, pools, outdir)
        print(f"plotted in {time.time() - t1:.0f}s")


if __name__ == "__main__":
    main()
