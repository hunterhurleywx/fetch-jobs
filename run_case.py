"""Score a cached case and write result arrays + figures.

    python run_case.py 2025-05-16 [--leads 7 6 5]

Run download_case.py first. Outputs go to cases/<date>/output/.
"""
import argparse
import os
import time
from datetime import datetime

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
SCHEMES = SCHEMES + EXTRA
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
    out = {s: {"vt": {v: [] for v in valid}, "day": [], "cyc": {}} for s in SCHEMES}
    diag_sum, diag_n = {}, {}
    v00 = valid[2]
    fhof = lambda init, v: int((v - init).total_seconds() // 3600)
    for init in inits:
        for mem in members_of(model):
            dz12 = height_fall(model, init, mem, valid[0], valid[-1])
            per_vt = {s: [] for s in SCHEMES}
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
                v2, v2h = scoring.score_v2(ing, fh, hslc=hs)
                sc = {"current": scoring.score_current(ing, fh), "v2": v2, "v3": scoring.score_v3(ing, fh, dz12), "v2h": v2h}
                sc.update(scoring.hazard_scores(ing, f, sc["v2"], dz12, hslc=hs))
                for s in SCHEMES:
                    out[s]["vt"][v].append(sc[s])  # v2h / windh too: the window maps use them (Hunter 2 Dec)
                    per_vt[s].append(sc[s])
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
        by_model = {s: {"day": {}, "vt": {v: {} for v in valid}, "cyc": {i: {} for i in cyc_inits}} for s in SCHEMES}
        for model in MODELS + [m for m in CAM_MODELS if m in cams]:
            if ens_skipped(model, lead):  # Days 2-1: EPS / GEFS not downloaded (regional-only blend)
                continue
            t0 = time.time()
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
                res[f"n|{s}|{lead}|{model}"] = np.array(len(out[s]["day"]))
                for v in valid:
                    by_model[s]["vt"][v][model] = combine(out[s]["vt"][v], s, model)
                for i in cyc_inits:
                    by_model[s]["cyc"][i][model] = combine(out[s]["cyc"].get(i, []), s, model)
            log(f"  {model:5s} {len(out['v2']['day']):4d} member-runs  {time.time() - t0:5.1f}s")
        for s in SCHEMES:
            def put(tag, fields):
                for m, f in fields.items():
                    if f is not None:
                        res[f"{s}|{lead}|{m}|{tag}"] = f
                b = scoring.blend(fields, lead)
                if b is not None:
                    res[f"{s}|{lead}|blend|{tag}"] = b
            put("day", by_model[s]["day"])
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
