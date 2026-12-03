#!/usr/bin/env python
"""obs_case2.py: phase-2 case diagnosis (CLOUD ONLY: GitHub Actions obs_case2.yml). Built for 29 Nov 2026.

Subcommands (each one GitHub job; outputs are small PNG/CSV/JSON):
  profiles --src rap|hrrrHH|rrfsHH  model point soundings (RAP 00 h + forecasts, HRRR wrfprs, RRFS prslev+2dfld) at
                                    the tornado cluster, points along the low track, SPC Slight centroid, our core
                                    and three RAOB sites; values only at points (JSON)
  rtmaru                            RTMA-RU 15-min surface frames over W KY: theta-e, winds, 1-h pressure change,
                                    vorticity/convergence, low centre, veer line; tornado positions relative to them
  sat                               GOES-19 visible (meso 1-min if a sector covered W KY, else CONUS), IR cooling
                                    and first-cold-top times, water vapour 6.2/6.9/7.3 um, GLM flashes and jumps
  mrms                              MRMS zoom on the tornadic cells (lowest-altitude reflectivity, echo tops,
                                    rotation) and echo-top stats vs TN Valley / Alabama
  final --prof DIR                  sounding parameters (incl. effective inflow layer), skew-T/hodograph PNGs,
                                    tables, run-to-run signal timeline, RAOB sanity check
"""
import argparse
import json
import math
import os
import re
import sys
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import obs_case as oc  # noqa: E402

OUT = "obs2_out"
DAY = None
KT = oc.KT
SUM = {}
POINTS2 = {"TOR_MEAN": (37.64, -87.38), "TRK_A": (37.30, -88.00), "TRK_B": (37.00, -88.60), "LOW20": (37.85, -88.24),
           "SLGT": (34.26, -86.72), "CORE": (32.00, -87.00), "OHX": (36.25, -86.56), "ILX": (40.15, -89.34),
           "SGF": (37.23, -93.40)}
CORE_PTS = ["TOR_MEAN", "TRK_A", "TRK_B", "LOW20", "SLGT", "CORE"]
LEVELS = list(range(1000, 175, -25))
LEVSET = set(LEVELS)
ZOOM = (-90.5, -85.0, 35.6, 39.4)  # W KY / S IL / S IN
C_TOR, C_SLGT, C_CORE = "#D55E00", "#0072B2", "#009E73"


def log(*a):
    oc.log(*a)


def save(fig, name, dpi=90):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log("  wrote", name, f"{os.path.getsize(path) / 1024:.0f} KB")


def reports():
    R = []
    for kind, hhmm, la, lo, loc in oc.EMBEDDED_REPORTS[f"{DAY:%Y-%m-%d}"]:
        t = DAY + timedelta(hours=int(hhmm[:2]) + (24 if int(hhmm[:2]) < 12 else 0), minutes=int(hhmm[2:]))
        R.append(dict(kind=kind, time=t, lat=la, lon=lo, loc=loc))
    return R


def dump(name, obj):
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=1, default=str)


# ================================================================================================ model profiles
SFC_WANT = {("PRES", "surface"): "ps", ("HGT", "surface"): "zs", ("TMP", "2 m above ground"): "t2",
            ("DPT", "2 m above ground"): "td2", ("UGRD", "10 m above ground"): "u10",
            ("VGRD", "10 m above ground"): "v10", ("CAPE", "surface"): "m_sbcape", ("CIN", "surface"): "m_sbcin",
            ("CAPE", "90-0 mb above ground"): "m_mlcape", ("CAPE", "255-0 mb above ground"): "m_mucape",
            ("CAPE", "0-3000 m above ground"): "m_cape03", ("HLCY", "1000-0 m above ground"): "m_srh01",
            ("HLCY", "3000-0 m above ground"): "m_srh03", ("MSLMA", "mean sea level"): "mslp",
            ("REFC", "entire atmosphere"): "refc"}


def want_profile(e):
    fc = e["fc"]
    if not (fc == "anl" or re.fullmatch(r"\d+ hour fcst", fc)):
        return None
    m = re.fullmatch(r"(\d+) mb", e["lev"])
    if m:
        p = int(m.group(1))
        if p in LEVSET and e["var"] in ("HGT", "TMP", "DPT", "RH", "UGRD", "VGRD"):
            return f"{e['var']}_{p}"
        return None
    return SFC_WANT.get((e["var"], e["lev"]))


_PG = {}
PT_MAXD = 0.15  # max nearest-grid-point distance (deg, lon scaled); obs_points raises it for 0.25 deg global grids


def ptgeom(h):
    E = oc.ecc()
    g = E.codes_get
    gt = g(h, "gridType")
    try:
        ni, nj = g(h, "Ni"), g(h, "Nj")
    except Exception:
        ni, nj = g(h, "Nx"), g(h, "Ny")
    key = (gt, ni, nj, round(g(h, "latitudeOfFirstGridPointInDegrees"), 3),
           round(g(h, "longitudeOfFirstGridPointInDegrees"), 3))
    if key not in _PG:
        lat = E.codes_get_array(h, "latitudes").reshape(nj, ni)
        lon = E.codes_get_array(h, "longitudes").reshape(nj, ni)
        lon = np.where(lon > 180, lon - 360, lon)
        idx, ang = {}, {}
        for name, (pl, po) in POINTS2.items():
            d = (lat - pl) ** 2 + ((lon - po) * math.cos(math.radians(pl))) ** 2
            j, i = np.unravel_index(np.argmin(d), d.shape)
            if d[j, i] > PT_MAXD ** 2:
                continue
            i2 = i + 1 if i + 1 < ni else i - 1
            sg = 1 if i2 > i else -1
            dla = (lat[j, i2] - lat[j, i]) * sg
            dlo = (lon[j, i2] - lon[j, i]) * sg * math.cos(math.radians(pl))
            ang[name] = math.atan2(dla, dlo)
            idx[name] = int(j * ni + i)
        _PG[key] = (idx, ang)
        log("   grid", key, "points", len(idx))
    return _PG[key]


def extract(url, want=want_profile):
    E = oc.ecc()
    ents = oc.read_idx(url)
    if ents is None:
        return None
    has_dpt = any(e["var"] == "DPT" and e["lev"].endswith(" mb") for e in ents)

    def w(e):
        n = want(e)
        if n and has_dpt and n.startswith("RH_"):
            return None
        return n
    groups = {}
    for e in ents:
        groups.setdefault(e["off"], []).append(e)
    sel = [(o, g) for o, g in sorted(groups.items()) if any(w(e) for e in g)]
    out, meta = {}, {}

    def fetch(item):
        o, g = item
        return item, oc.http(url, rng=(o, g[0]["end"]))
    with ThreadPoolExecutor(12) as ex:
        for (o, g), blob in ex.map(fetch, sel):
            with tempfile.NamedTemporaryFile(suffix=".grb2", delete=False) as tf:
                tf.write(blob)
                tmp = tf.name
            try:
                with open(tmp, "rb") as fh:
                    k = 0
                    while True:
                        h = E.codes_grib_new_from_file(fh)
                        if h is None:
                            break
                        try:
                            e = g[k] if k < len(g) else None
                            name = w(e) if e else None
                            if name and name not in out:
                                idx, ang = ptgeom(h)
                                vals = E.codes_get_values(h)
                                miss = E.codes_get(h, "missingValue") if E.codes_get(h, "bitmapPresent") else None
                                out[name] = {p: (None if (miss is not None and vals[i] == miss) else float(vals[i]))
                                             for p, i in idx.items()}
                                meta["ang"] = ang
                                if name.startswith(("UGRD", "VGRD", "u10", "v10")):
                                    try:
                                        meta["uvgrid"] = int(E.codes_get(h, "uvRelativeToGrid"))
                                    except Exception:
                                        pass
                        finally:
                            E.codes_release(h)
                        k += 1
            finally:
                os.unlink(tmp)
    if meta.get("uvgrid"):
        ang = meta["ang"]
        for a, b in [(f"UGRD_{p}", f"VGRD_{p}") for p in LEVELS] + [("u10", "v10")]:
            if a in out and b in out:
                for pt in out[a]:
                    u, v = out[a][pt], out[b].get(pt)
                    if pt in ang and u is not None and v is not None:
                        c, s = math.cos(ang[pt]), math.sin(ang[pt])
                        out[a][pt], out[b][pt] = u * c - v * s, u * s + v * c
    return out


def hrrr_prs(init, fh):
    return f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{init:%Y%m%d}/conus/hrrr.t{init:%H}z.wrfprsf{fh:02d}.grib2"


def rrfs_urls(init, fh):
    b = f"https://noaa-rrfs-ops-pds.s3.amazonaws.com/rrfs.{init:%Y%m%d}/{init:%H}/rrfs.t{init:%H}z"
    return [f"{b}.prslev.3km.f{fh:03d}.conus.grib2", f"{b}.2dfld.3km.f{fh:03d}.conus.grib2"]


def jobs_for(src):
    valids = [DAY + timedelta(hours=h) for h in (18, 20, 21, 22, 24)]
    J = []
    if src == "rap":
        for v in valids:
            J.append(("RAP", "anl", v, 0, [oc.rap_url(v, 0)]))
        for run in (12, 15):
            init = DAY + timedelta(hours=run)
            for v in valids:
                fh = int((v - init).total_seconds() // 3600)
                J.append(("RAP", f"{run:02d}Z", v, fh, [oc.rap_url(init, fh)]))
    else:
        run = int(src[4:])
        init = DAY + timedelta(hours=run)
        for v in valids:
            fh = int((v - init).total_seconds() // 3600)
            if fh < 0:
                continue
            if src.startswith("hrrr"):
                J.append(("HRRR", f"{run:02d}Z", v, fh, [hrrr_prs(init, fh)]))
            else:
                J.append(("RRFS", f"{run:02d}Z", v, fh, rrfs_urls(init, fh)))
    return J


def cmd_profiles(a):
    recs = []
    for model, run, v, fh, urls in jobs_for(a.src):
        t0 = time.time()
        F, err = {}, None
        try:
            for u in urls:
                f = extract(u)
                if f is None:
                    err = f"missing {u}"
                    break
                F.update(f)
        except Exception as e:
            err = repr(e)
            traceback.print_exc()
        log(f" {model} {run} f{fh:02d} valid {v:%d/%HZ}: {len(F)} fields {err or ''} ({time.time() - t0:.0f} s)")
        recs.append(dict(model=model, run=run, fh=fh, valid=f"{v:%Y-%m-%dT%HZ}", fields=F, error=err))
    dump(f"prof_{a.src}.json", recs)


# ------------------------------------------------------------------------------------------------ sounding maths
def td_from_rh(tc, rh):
    rh = min(max(rh, 1.0), 100.0)
    es = 6.112 * math.exp(17.67 * tc / (tc + 243.5))
    lnr = math.log(rh / 100.0 * es / 6.112)
    return 243.5 * lnr / (17.67 - lnr)


def build_profile(F, pt):
    def get(k):
        return F.get(k, {}).get(pt)
    ps, zs, t2, td2 = get("ps"), get("zs"), get("t2"), get("td2")
    if None in (ps, zs, t2, td2):
        return None
    ps /= 100.0
    rows = [(ps, zs, t2 - 273.15, min(td2, t2) - 273.15, get("u10") or 0.0, get("v10") or 0.0)]
    for p in LEVELS:
        if p >= ps - 2:
            continue
        z, t = get(f"HGT_{p}"), get(f"TMP_{p}")
        if z is None or t is None or z <= zs + 15:
            continue
        td = get(f"DPT_{p}")
        if td is None:
            rh = get(f"RH_{p}")
            if rh is None:
                continue
            td = td_from_rh(t - 273.15, rh) + 273.15
        u, v = get(f"UGRD_{p}"), get(f"VGRD_{p}")
        if u is None or v is None:
            continue
        rows.append((p, z, t - 273.15, min(td, t) - 273.15, u, v))
    a = np.array(rows, float)
    a = a[np.argsort(-a[:, 0])]
    return dict(p=a[:, 0], z=a[:, 1], T=a[:, 2], Td=a[:, 3], u=a[:, 4], v=a[:, 5])


def raob_profile(rows):
    a = np.array([[np.nan if x is None else float(x) for x in r] for r in rows], float)
    a = a[np.isfinite(a).all(axis=1)]
    a = a[np.argsort(-a[:, 0])]
    _, ui = np.unique(-a[:, 0], return_index=True)
    a = a[np.sort(ui)]
    spd = a[:, 5] / KT
    return dict(p=a[:, 0], z=a[:, 1], T=a[:, 2], Td=np.minimum(a[:, 3], a[:, 2]),
                u=-spd * np.sin(np.deg2rad(a[:, 4])), v=-spd * np.cos(np.deg2rad(a[:, 4])))


def params2(P, eff=True):
    import metpy.calc as mpcalc
    from metpy.units import units
    p, z, T, Td, u, v = P["p"], P["z"], P["T"], P["Td"], P["u"], P["v"]
    out = {}
    zagl = z - z[0]
    PP, TT, DD = p * units.hPa, T * units.degC, Td * units.degC

    def hgt_at(pv):
        if pv is None or not np.isfinite(pv):
            return None
        return float(np.interp(np.log(pv), np.log(p[::-1]), zagl[::-1]))
    out["sfc_p"], out["sfc_t_f"], out["sfc_td_f"] = round(p[0], 1), T[0] * 1.8 + 32, Td[0] * 1.8 + 32
    try:
        prof = mpcalc.parcel_profile(PP, TT[0], DD[0])
        c, ci = mpcalc.cape_cin(PP, TT, DD, prof)
        out["sbcape"], out["sbcin"] = float(c.m), float(ci.m)
        lp, _ = mpcalc.lcl(PP[0], TT[0], DD[0])
        out["lcl_m"] = hgt_at(lp.m)
        lf, _ = mpcalc.lfc(PP, TT, DD, prof)
        out["lfc_m"] = hgt_at(lf.m)
        el, _ = mpcalc.el(PP, TT, DD, prof)
        out["el_m"] = hgt_at(el.m)
        tp = prof.to("degC").m
        hs = np.arange(0, 3001, 25.0)
        te = np.interp(hs, zagl, T) + 273.15
        tpp = np.interp(hs, zagl, tp) + 273.15
        out["cape03"] = float(9.81 * np.trapezoid(np.clip((tpp - te) / te, 0, None), hs))
    except Exception as e:
        log("   sb fail", e)
    try:
        c, ci = mpcalc.mixed_layer_cape_cin(PP, TT, DD, depth=100 * units.hPa)
        out["mlcape"], out["mlcin"] = float(c.m), float(ci.m)
    except Exception:
        pass
    try:
        mu = mpcalc.most_unstable_parcel(PP, TT, DD, depth=300 * units.hPa)
        out["lpl_m"] = float(zagl[int(mu[3])])
        c, ci = mpcalc.most_unstable_cape_cin(PP, TT, DD, depth=300 * units.hPa)
        out["mucape"], out["mucin"] = float(c.m), float(ci.m)
    except Exception:
        pass
    if out.get("lfc_m") is not None and out.get("lcl_m") is not None:
        out["lfc_minus_lcl_m"] = out["lfc_m"] - out["lcl_m"]
    for d, k in ((1000, "lr01"), (3000, "lr03")):
        if zagl[-1] > d:
            out[k] = float((T[0] - np.interp(d, zagl, T)) / (d / 1000.0))
    if p.min() < 500 < 700 < p.max():
        lp_ = np.log(p[::-1])
        t7, t5 = np.interp(np.log(700), lp_, T[::-1]), np.interp(np.log(500), lp_, T[::-1])
        z7, z5 = np.interp(np.log(700), lp_, z[::-1]), np.interp(np.log(500), lp_, z[::-1])
        out["lr75"] = float((t7 - t5) / ((z5 - z7) / 1000.0))
    hs = np.arange(0, 6001, 25.0)
    uh, vh = np.interp(hs, zagl, u), np.interp(hs, zagl, v)
    for d, k in ((1000, "shear01_kt"), (6000, "shear06_kt")):
        i = int(d / 25)
        out[k] = float(math.hypot(uh[i] - uh[0], vh[i] - vh[0]) * KT)
    um, vm = uh.mean(), vh.mean()
    su = uh[hs >= 5500].mean() - uh[hs <= 500].mean()
    sv = vh[hs >= 5500].mean() - vh[hs <= 500].mean()
    sm = math.hypot(su, sv) or 1.0
    cx, cy = um + 7.5 * sv / sm, vm - 7.5 * su / sm
    out["bunkers_rm"] = [round(cx * KT, 1), round(cy * KT, 1)]
    for d, k in ((500, "srh0500"), (1000, "srh01"), (3000, "srh03")):
        out[k] = float(oc.srh_from(uh, vh, hs, cx, cy, d))
    m5 = hs <= 500
    out["srinflow0500_kt"] = float(np.mean(np.hypot(uh[m5] - cx, vh[m5] - cy)) * KT)
    out["sfc_wind_kt"] = float(math.hypot(u[0], v[0]) * KT)
    out["sfc_wdir"] = float((math.degrees(math.atan2(-u[0], -v[0])) + 360) % 360)
    try:
        out["pwat_in"] = float(mpcalc.precipitable_water(PP, DD).to("inch").m)
    except Exception:
        pass
    te = oc.thetae(p, T + 273.15, Td + 273.15)
    m = p >= 500
    out["thetae_sfc"] = float(te[0])
    out["thetae_deficit"] = float(te[0] - te[m].min())
    if eff:
        ok = []
        for k in range(len(p)):
            if p[k] < p[0] - 300:
                break
            try:
                prof = mpcalc.parcel_profile(PP[k:], TT[k], DD[k])
                c, ci = mpcalc.cape_cin(PP[k:], TT[k:], DD[k:], prof)
                ok.append(bool(c.m >= 100 and ci.m >= -250))
            except Exception:
                ok.append(False)
        if any(ok):
            b = ok.index(True)
            t_ = b
            while t_ + 1 < len(ok) and ok[t_ + 1]:
                t_ += 1
            out["eff_base_m"], out["eff_top_m"] = float(zagl[b]), float(zagl[t_])
            if zagl[t_] > zagl[b]:
                he = np.arange(zagl[b], zagl[t_] + 1, 25.0)
                out["esrh"] = float(oc.srh_from(np.interp(he, zagl, u), np.interp(he, zagl, v), list(he - he[0]),
                                                cx, cy, he[-1] - he[0]))
            else:
                out["esrh"] = 0.0
        else:
            out["eff_base_m"] = out["eff_top_m"] = None
            out["esrh"] = 0.0
    return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in out.items()}


# ------------------------------------------------------------------------------------------------ final: soundings
def cmd_final(a):
    import csv
    import glob
    recs = []
    for f in sorted(glob.glob(os.path.join(a.prof, "**", "prof_*.json"), recursive=True)):
        recs += json.load(open(f))
    log("profile records", len(recs))
    SUM["profile_records"] = len(recs)
    SUM["profile_errors"] = [f"{r['model']} {r['run']} f{r['fh']} {r['valid']}: {r['error']}" for r in recs if r["error"]]
    PROF, PAR = {}, {}
    for r in recs:
        if r["error"]:
            continue
        for pt in POINTS2:
            if pt not in CORE_PTS and not r["valid"].endswith("T00Z"):
                continue
            P = build_profile(r["fields"], pt)
            if P is None or len(P["p"]) < 10:
                continue
            key = (r["model"], r["run"], r["valid"], pt)
            PROF[key] = P
            try:
                prm = params2(P, eff=pt in CORE_PTS)
            except Exception as e:
                log("params fail", key, e)
                continue
            prm["fh"] = r["fh"]
            for mk in ("m_sbcape", "m_mlcape", "m_mucape", "m_cape03", "m_srh01", "m_srh03", "mslp", "refc"):
                v = r["fields"].get(mk, {}).get(pt)
                if v is not None:
                    prm[mk] = round(v / (100.0 if mk == "mslp" else 1.0), 1)
            PAR[key] = prm
    log("profiles", len(PROF))
    # RAOB sanity at 00Z
    t00 = DAY + timedelta(hours=24)
    for pt, stn in (("OHX", "KOHX"), ("ILX", "KILX"), ("SGF", "KSGF")):
        pr = oc.iem_raob(t00, stn)
        if pr:
            P = raob_profile(pr[0][1])
            key = ("RAOB", "obs", f"{t00:%Y-%m-%dT%HZ}", pt)
            PROF[key] = P
            PAR[key] = params2(P, eff=False)
            PAR[key]["fh"] = 0
    keys = ["sbcape", "sbcin", "mlcape", "mlcin", "mucape", "mucin", "lpl_m", "cape03", "lcl_m", "lfc_m",
            "lfc_minus_lcl_m", "el_m", "lr01", "lr03", "lr75", "srh0500", "srh01", "srh03", "esrh", "eff_base_m",
            "eff_top_m", "shear01_kt", "shear06_kt", "srinflow0500_kt", "bunkers_rm", "pwat_in", "thetae_sfc",
            "thetae_deficit", "sfc_t_f", "sfc_td_f", "sfc_wind_kt", "sfc_wdir", "sfc_p", "m_sbcape", "m_mlcape",
            "m_mucape", "m_cape03", "m_srh01", "m_srh03", "mslp", "refc"]
    with open(os.path.join(OUT, "model_sounding_params.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["model", "run", "fh", "valid", "point"] + keys)
        for (m, run, v, pt), prm in sorted(PAR.items(), key=lambda x: (x[0][3], x[0][2], x[0][0], x[0][1])):
            wr.writerow([m, run, prm.get("fh"), v, pt] + [prm.get(k) for k in keys])
    SUM["tor_21z"] = {f"{m} {run} f{PAR[(m, run, v, pt)]['fh']}": {k: PAR[(m, run, v, pt)].get(k) for k in keys[:30]}
                      for (m, run, v, pt) in PAR if pt == "TOR_MEAN" and v.endswith("T21Z")}
    plots = [plot_models_tor, plot_overlay, plot_runs_tor, plot_lowlevel, plot_sanity, plot_timeline, plot_table]
    for fn in plots:
        try:
            fn(PROF, PAR)
        except Exception as e:
            log("plot fail", fn.__name__, e)
            traceback.print_exc()
    dump("summary2_soundings.json", SUM)


def _skew(fig, subplot, P, title, prm=None, color=("r", "g"), lw=1.8, pmin=150, hodo=True, label=None, skew=None,
          barbs=True):
    from metpy.plots import SkewT, Hodograph
    import metpy.calc as mpcalc
    from metpy.units import units
    if skew is None:
        skew = SkewT(fig, rotation=45, subplot=subplot)
        skew.plot_dry_adiabats(alpha=0.15)
        skew.plot_moist_adiabats(alpha=0.15)
        skew.plot_mixing_lines(alpha=0.15)
        skew.ax.set_ylim(1050, pmin)
        skew.ax.set_xlim(-25, 35)
        skew.ax.set_title(title, fontsize=8.5, loc="left")
    skew.plot(P["p"], P["T"], color[0], lw=lw, label=label)
    skew.plot(P["p"], P["Td"], color[1], lw=lw, ls="--" if color[0] == color[1] else "-")
    if prm is not None:
        try:
            prof = mpcalc.parcel_profile(P["p"] * units.hPa, P["T"][0] * units.degC, P["Td"][0] * units.degC).to("degC")
            skew.plot(P["p"], prof, "k", lw=0.9, ls=":")
            skew.shade_cape(P["p"] * units.hPa, P["T"] * units.degC, prof, alpha=0.25)
        except Exception:
            pass
    if barbs:
        m = P["p"] >= pmin
        skew.plot_barbs(P["p"][m][::2], (P["u"] * KT)[m][::2], (P["v"] * KT)[m][::2], length=5, linewidth=0.5,
                        xloc=1.0 if color[0] == "r" else 0.95)
    if hodo:
        from mpl_toolkits.axes_grid1.inset_locator import inset_axes
        axh = inset_axes(skew.ax, "38%", "38%", loc="upper right")
        h = Hodograph(axh, component_range=60)
        h.add_grid(increment=20, lw=0.4)
        zagl = P["z"] - P["z"][0]
        m = zagl <= 9000
        h.plot_colormapped(P["u"][m] * KT, P["v"][m] * KT, zagl[m], cmap="viridis", lw=1.6)
        if prm and prm.get("bunkers_rm"):
            axh.plot(*prm["bunkers_rm"], "ko", ms=3)
        axh.set_xticklabels([])
        axh.set_yticklabels([])
    if prm is not None:
        f = lambda k, fmt="{:.0f}": "-" if prm.get(k) is None else fmt.format(prm[k])  # noqa: E731
        txt = (f"SB {f('sbcape')}/{f('sbcin')} ML {f('mlcape')} MU {f('mucape')} (LPL {f('lpl_m')} m)\n"
               f"3CAPE {f('cape03')} LCL {f('lcl_m')} LFC {f('lfc_m')} EL {f('el_m')} m\n"
               f"LR 0-1 {f('lr01', '{:.1f}')} 0-3 {f('lr03', '{:.1f}')} 7-5 {f('lr75', '{:.1f}')}\n"
               f"SRH .5/1/3 {f('srh0500')}/{f('srh01')}/{f('srh03')} ESRH {f('esrh')}\n"
               f"Shr 0-1/0-6 {f('shear01_kt')}/{f('shear06_kt')} kt  SRinflow {f('srinflow0500_kt')} kt\n"
               f"Sfc {f('sfc_t_f')}/{f('sfc_td_f')}F {f('sfc_wdir')}/{f('sfc_wind_kt')} kt  dThE {f('thetae_deficit')}")
        skew.ax.text(0.01, 0.01, txt, transform=skew.ax.transAxes, fontsize=6.3, family="monospace", va="bottom",
                     bbox=dict(fc="white", ec="0.7", alpha=0.9, pad=1.5))
    return skew


def _find(PAR, PROF, model, run, valid, pt):
    k = (model, run, valid, pt)
    return (PROF.get(k), PAR.get(k), k) if k in PROF else (None, None, k)


def plot_models_tor(PROF, PAR):
    for hh in (20, 21):
        v = f"{DAY + timedelta(hours=hh):%Y-%m-%dT%HZ}"
        panels = [("RAP", "anl"), ("RAP", "15Z"), ("HRRR", "18Z"), ("HRRR", "12Z"), ("RRFS", "18Z"), ("RRFS", "12Z")]
        fig = plt.figure(figsize=(19, 12.5))
        for k, (m, run) in enumerate(panels):
            P, prm, key = _find(PAR, PROF, m, run, v, "TOR_MEAN")
            if P is None:
                continue
            lab = f"{m} {'00 h analysis' if run == 'anl' else run + ' f%02d' % prm['fh']}"
            _skew(fig, (2, 3, k + 1), P, f"{lab}  at tornado cluster 37.64N 87.38W, valid {hh}Z", prm)
        fig.suptitle(f"Model soundings at the tornadoes, {DAY:%d %b %Y} {hh}Z (FCST/ANL). Dotted = surface parcel; "
                     f"hodograph 0-9 km (kt), dot = Bunkers RM", fontsize=11, x=0.01, ha="left")
        save(fig, f"snd_models_tor_{hh}z.png")


def plot_overlay(PROF, PAR):
    from metpy.plots import Hodograph
    sets = [("RAP", "anl", 20), ("RAP", "anl", 21), ("HRRR", "18Z", 21), ("RRFS", "18Z", 21)]
    fig = plt.figure(figsize=(22, 11))
    for k, (m, run, hh) in enumerate(sets):
        v = f"{DAY + timedelta(hours=hh):%Y-%m-%dT%HZ}"
        skew = None
        axh = fig.add_axes((0.04 + 0.245 * k, 0.05, 0.17, 0.3))
        h = Hodograph(axh, component_range=70)
        h.add_grid(increment=20, lw=0.4)
        for pt, colr, lab in (("TOR_MEAN", C_TOR, "Tornadoes (W KY)"), ("SLGT", C_SLGT, "SPC Slight centroid"),
                              ("CORE", C_CORE, "HHwx core (C AL)")):
            P, prm, _ = _find(PAR, PROF, m, run, v, pt)
            if P is None:
                continue
            skew = _skew(fig, None, P, "", None, color=(colr, colr), lw=1.6, pmin=300, hodo=False, label=lab,
                         skew=skew if skew is not None else _new_skew(fig, (0.04 + 0.245 * k, 0.42, 0.2, 0.5),
                                                                       f"{m} {run} valid {hh}Z: tornadoes vs Slight vs core"),
                         barbs=False)
            zagl = P["z"] - P["z"][0]
            mm = zagl <= 6000
            axh.plot(P["u"][mm] * KT, P["v"][mm] * KT, color=colr, lw=1.8)
            if prm and prm.get("bunkers_rm"):
                axh.plot(*prm["bunkers_rm"], "o", color=colr, ms=4)
        axh.set_title("0-6 km hodographs (kt), dots = Bunkers RM", fontsize=8)
        if skew is not None:
            skew.ax.legend(fontsize=7, loc="upper left")
    save(fig, "snd_overlay_tor_slgt_core.png")


def _new_skew(fig, rect, title):
    from metpy.plots import SkewT
    skew = SkewT(fig, rotation=45, rect=rect)
    skew.plot_dry_adiabats(alpha=0.15)
    skew.plot_moist_adiabats(alpha=0.15)
    skew.ax.set_ylim(1050, 300)
    skew.ax.set_xlim(-20, 30)
    skew.ax.set_title(title, fontsize=8.5, loc="left")
    return skew


def _run_color(m, run):
    if m == "RAP" and run == "anl":
        return "black"
    base = {"HRRR": plt.cm.Blues, "RRFS": plt.cm.Greens, "RAP": plt.cm.Oranges}[m]
    hr = int(run[:2])
    return base(0.35 + 0.6 * (hr - 6) / 12.0)


def plot_runs_tor(PROF, PAR):
    from metpy.plots import Hodograph
    fig = plt.figure(figsize=(18, 8.5))
    for k, hh in enumerate((20, 21)):
        v = f"{DAY + timedelta(hours=hh):%Y-%m-%dT%HZ}"
        skew = _new_skew(fig, (0.03 + 0.5 * k, 0.08, 0.27, 0.82), f"All runs at the tornado cluster, valid {hh}Z "
                                                                  f"(lowest 700 hPa)")
        skew.ax.set_ylim(1020, 600)
        skew.ax.set_xlim(-5, 25)
        axh = fig.add_axes((0.33 + 0.5 * k, 0.45, 0.16, 0.42))
        h = Hodograph(axh, component_range=70)
        h.add_grid(increment=20, lw=0.4)
        for (m, run, vv, pt), P in sorted(PROF.items()):
            if vv != v or pt != "TOR_MEAN" or m == "RAOB":
                continue
            c = _run_color(m, run)
            lab = f"{m} {run}" + ("" if run == "anl" else f" f{PAR.get((m, run, vv, pt), {}).get('fh', 0):02d}")
            skew.plot(P["p"], P["T"], color=c, lw=1.4, label=lab)
            skew.plot(P["p"], P["Td"], color=c, lw=1.0, ls="--")
            zagl = P["z"] - P["z"][0]
            mm = zagl <= 3000
            axh.plot(P["u"][mm] * KT, P["v"][mm] * KT, color=c, lw=1.4)
        skew.ax.legend(fontsize=6.5, loc="upper left", ncol=2)
        axh.set_title("0-3 km hodographs (kt)", fontsize=8)
    fig.suptitle("Run-to-run: did earlier HRRR / RRFS / RAP runs show the tornado-cluster profile? "
                 "(solid T, dashed Td; black = RAP 00 h analysis)", fontsize=11, x=0.01, ha="left")
    save(fig, "snd_runs_tor.png")


def plot_lowlevel(PROF, PAR):
    fig = plt.figure(figsize=(18, 8))
    sets = [("RAP", "anl"), ("HRRR", "12Z"), ("RRFS", "12Z")]
    cols = {18: "#9ecae1", 20: "#4292c6", 21: "#08519c", 22: "#08306b", 24: "#525252"}
    for k, (m, run) in enumerate(sets):
        skew = _new_skew(fig, (0.03 + 0.33 * k, 0.08, 0.28, 0.82), f"{m} {run} at the tornado cluster: "
                                                                    f"18Z to 00Z (lowest 400 hPa)")
        skew.ax.set_ylim(1020, 600)
        skew.ax.set_xlim(-5, 25)
        for hh, c in cols.items():
            v = f"{DAY + timedelta(hours=hh):%Y-%m-%dT%HZ}"
            P, prm, _ = _find(PAR, PROF, m, run, v, "TOR_MEAN")
            if P is None:
                continue
            lab = (f"{hh % 24:02d}Z  LR0-1 {prm.get('lr01') or 0:.1f}  LR0-3 {prm.get('lr03') or 0:.1f}  "
                   f"SB {prm.get('sbcape') or 0:.0f}  MU {prm.get('mucape') or 0:.0f}")
            skew.plot(P["p"], P["T"], color=c, lw=1.6, label=lab)
            skew.plot(P["p"], P["Td"], color=c, lw=1.0, ls="--")
        skew.ax.legend(fontsize=7, loc="upper left")
    fig.suptitle("Low-level evolution at the tornado cluster (does the 0-1 / 0-3 km lapse rate steepen as the dry slot "
                 "arrives?)", fontsize=11, x=0.01, ha="left")
    save(fig, "snd_lowlevel_evolution_tor.png")


def plot_sanity(PROF, PAR):
    v = f"{DAY + timedelta(hours=24):%Y-%m-%dT%HZ}"
    fig = plt.figure(figsize=(19, 7.5))
    for k, pt in enumerate(("OHX", "ILX", "SGF")):
        skew = _new_skew(fig, (0.03 + 0.33 * k, 0.08, 0.29, 0.82), f"{pt} 00Z 30 Nov: observed RAOB vs models")
        skew.ax.set_ylim(1050, 250)
        rows = []
        for (m, run), c in ((("RAOB", "obs"), "black"), (("RAP", "anl"), "#e6550d"), (("HRRR", "18Z"), "#3182bd"),
                            (("RRFS", "18Z"), "#31a354")):
            P, prm, _ = _find(PAR, PROF, m, run, v, pt)
            if P is None:
                continue
            skew.plot(P["p"], P["T"], color=c, lw=1.6 if m == "RAOB" else 1.1, label=f"{m} {run}")
            skew.plot(P["p"], P["Td"], color=c, lw=1.0, ls="--")
            g = lambda k: prm.get(k) or 0  # noqa: E731
            rows.append(f"{m:4s} {run:3s} SB {g('sbcape'):4.0f} MU {g('mucape'):4.0f} "
                        f"SRH1 {g('srh01'):4.0f} S06 {g('shear06_kt'):3.0f} LR03 {g('lr03'):.1f}")
        skew.ax.legend(fontsize=7, loc="upper left")
        skew.ax.text(0.01, 0.01, "\n".join(rows), transform=skew.ax.transAxes, fontsize=6.5, family="monospace",
                     bbox=dict(fc="white", ec="0.7", alpha=0.9))
    save(fig, "snd_sanity_00z.png")


def plot_timeline(PROF, PAR):
    flds = [("sbcape", "SBCAPE (J/kg)"), ("mucape", "MUCAPE (J/kg)"), ("cape03", "0-3 km CAPE, surface parcel (J/kg)"),
            ("lr01", "0-1 km lapse rate (C/km)"), ("lr03", "0-3 km lapse rate (C/km)"), ("srh0500", "0-500 m SRH (m2/s2)"),
            ("esrh", "Effective SRH (m2/s2)"), ("lfc_m", "LFC height (m AGL)"), ("thetae_deficit", "Theta-e deficit (K)")]
    series = {}
    for (m, run, v, pt), prm in PAR.items():
        if pt != "TOR_MEAN" or m == "RAOB":
            continue
        series.setdefault((m, run), []).append((datetime.strptime(v, "%Y-%m-%dT%HZ").replace(tzinfo=timezone.utc), prm))
    fig, axs = plt.subplots(3, 3, figsize=(18, 12), sharex=True)
    for ax, (k, title) in zip(axs.ravel(), flds):
        for (m, run), lst in sorted(series.items()):
            lst.sort(key=lambda x: x[0])
            x = [(t - DAY).total_seconds() / 3600 for t, _ in lst]
            y = [np.nan if p.get(k) is None else p[k] for _, p in lst]
            ax.plot(x, y, color=_run_color(m, run), lw=2.2 if run == "anl" else 1.5, marker="o", ms=3.5,
                    label=f"{m} {run}")
        ax.axvspan(20.5, 21.35, color="0.88", zorder=0)
        ax.set_title(title, fontsize=9, loc="left")
        ax.grid(color="0.92", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in axs[-1]:
        ax.set_xticks([18, 20, 21, 22, 24])
        ax.set_xticklabels(["18Z", "20Z", "21Z", "22Z", "00Z"])
    axs[0, 0].legend(fontsize=7, ncol=2)
    fig.suptitle("Tornado-cluster profile by model run and valid time (gray = tornado times). Earlier runs = lighter "
                 "shades; black = RAP 00 h analysis", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "snd_signal_timeline_tor.png")


def plot_table(PROF, PAR):
    cols = ["sbcape", "mlcape", "mucape", "lpl_m", "cape03", "sbcin", "lcl_m", "lfc_m", "el_m", "lr01", "lr03",
            "lr75", "srh0500", "srh01", "srh03", "esrh", "eff_base_m", "eff_top_m", "shear01_kt", "shear06_kt",
            "srinflow0500_kt", "pwat_in", "thetae_deficit"]
    heads = ["SB", "ML", "MU", "LPL", "3CAPE", "SBCIN", "LCL", "LFC", "EL", "LR01", "LR03", "LR75", "SRH.5", "SRH1",
             "SRH3", "ESRH", "EIbase", "EItop", "S01", "S06", "SRin.5", "PW", "dThE"]
    for pt in ("TOR_MEAN", "SLGT", "CORE"):
        rows, labels = [], []
        for (m, run, v, p_), prm in sorted(PAR.items(), key=lambda x: (x[0][2], x[0][0], x[0][1])):
            if p_ != pt or not (v.endswith("T20Z") or v.endswith("T21Z")):
                continue
            labels.append(f"{v[-3:]} {m} {run}" + ("" if run == "anl" else f" f{prm['fh']:02d}"))
            rows.append(["" if prm.get(c) is None else (f"{prm[c]:.1f}" if c in ("lr01", "lr03", "lr75", "pwat_in")
                                                        else f"{prm[c]:.0f}") for c in cols])
        if not rows:
            continue
        fig, ax = plt.subplots(figsize=(20, 0.32 * len(rows) + 1.2))
        ax.axis("off")
        tb = ax.table(cellText=rows, rowLabels=labels, colLabels=heads, loc="center", cellLoc="center")
        tb.auto_set_font_size(False)
        tb.set_fontsize(7.5)
        tb.scale(1, 1.25)
        ax.set_title(f"Model sounding parameters at {pt} (heights m AGL, CAPE J/kg, LR C/km, SRH m2/s2, shear/inflow kt)",
                     fontsize=10, loc="left")
        save(fig, f"snd_table_{pt.lower()}.png")


# ================================================================================================ maps
def zoom_ax(fig, pos, ext):
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    proj = ccrs.LambertConformal(central_longitude=(ext[0] + ext[1]) / 2, central_latitude=(ext[2] + ext[3]) / 2,
                                 standard_parallels=(33, 45))
    ax = fig.add_subplot(*pos, projection=proj) if isinstance(pos, tuple) else fig.add_axes(pos, projection=proj)
    ax.set_extent(ext, ccrs.PlateCarree())
    ax.add_feature(cfeature.STATES.with_scale("50m"), edgecolor="#333333", linewidth=0.7, facecolor="none", zorder=6)
    ax.add_feature(cfeature.RIVERS.with_scale("50m"), edgecolor="#4a90d9", linewidth=0.6, zorder=6)
    return ax


def tor_marks(ax, t=None, light=False, labels=True):
    import cartopy.crs as ccrs
    pc = ccrs.PlateCarree()
    ink = "white" if light else "black"
    for r in reports():
        if r["kind"] != "tornado":
            ax.plot(r["lon"], r["lat"], "s", ms=4, mfc="#1f5fd6", mec=ink, mew=0.5, transform=pc, zorder=10)
            continue
        near = t is not None and abs((r["time"] - t).total_seconds()) <= 900
        ax.plot(r["lon"], r["lat"], "v", ms=10 if near else 7, mfc="#ff0000" if near else "#ff9999", mec=ink, mew=0.8,
                transform=pc, zorder=11)
        if labels:
            ax.text(r["lon"], r["lat"] - 0.07, f"{r['time']:%H%M}", fontsize=6.5, color=ink, ha="center", va="top",
                    transform=pc, zorder=11)


# ================================================================================================ RTMA-RU
def cmd_rtmaru(a):
    from scipy.ndimage import gaussian_filter
    import cartopy.crs as ccrs
    pc = ccrs.PlateCarree()
    oc.CASE["pad"] = (ZOOM[0] - 1.0, ZOOM[1] + 1.0, ZOOM[2] - 1.0, ZOOM[3] + 1.0)
    times = [DAY + timedelta(hours=17, minutes=15 * k) for k in range(21)]  # 17:00-22:00
    want = {("TMP", "2 m above ground"): "t2", ("DPT", "2 m above ground"): "td2", ("UGRD", "10 m above ground"): "u",
            ("VGRD", "10 m above ground"): "v", ("PRES", "surface"): "ps", ("HGT", "surface"): "zs"}

    def one(t):
        url = f"https://noaa-rtma-pds.s3.amazonaws.com/rtma2p5_ru.{t:%Y%m%d}/rtma2p5_ru.t{t:%H%M}z.2dvaranl_ndfd.grb2"
        try:
            return t, oc.grib_fields(url, lambda e: want.get((e["var"], e["lev"])))
        except Exception as e:
            log(" RU fail", t, e)
            return t, None
    with ThreadPoolExecutor(6) as ex:
        res = dict(ex.map(one, times))
    D = {}
    for t, f in res.items():
        if not f or "t2" not in f:
            continue
        G = f["_g"]
        meta = G["meta"]
        dx = meta.get("dx", 2539.703)
        sg = 1.0 if meta.get("jpos", 1) == 1 else -1.0
        us, vs = gaussian_filter(f["u"], 3), gaussian_filter(f["v"], 3)
        vort = (np.gradient(vs, dx, axis=1) - sg * np.gradient(us, dx, axis=0)) * 1e4
        conv = -(np.gradient(us, dx, axis=1) + sg * np.gradient(vs, dx, axis=0)) * 1e4
        tv = f["t2"] + 0.0065 * f["zs"] / 2
        mslp = f["ps"] / 100.0 * np.exp(9.81 * f["zs"] / (287.0 * tv))
        ue, ve = oc.to_earth(f["u"], f["v"], G["lon"], meta)
        wdir = (np.degrees(np.arctan2(-gaussian_filter(ue, 4), -gaussian_filter(ve, 4))) + 360) % 360
        D[t] = dict(lat=G["lat"], lon=G["lon"], te=oc.thetae(f["ps"] / 100.0, f["t2"], f["td2"]), td=oc.k2f(f["td2"]),
                    t=oc.k2f(f["t2"]), u=ue, v=ve, vort=vort, conv=conv, ps=f["ps"] / 100.0, mslp=gaussian_filter(mslp, 6),
                    wdir=wdir)
    log(" RTMA-RU frames", len(D))
    SUM["rtmaru_frames"] = len(D)
    if not D:
        raise RuntimeError("no RTMA-RU")
    # low centre, isallobaric centre
    lows = []
    for t in sorted(D):
        X = D[t]
        m = (X["lat"] > ZOOM[2]) & (X["lat"] < ZOOM[3]) & (X["lon"] > ZOOM[0]) & (X["lon"] < ZOOM[1])
        ms = np.where(m, X["mslp"], np.inf)
        i = np.unravel_index(np.argmin(ms), ms.shape)
        rec = dict(t=f"{t:%H%M}", low_lat=round(float(X["lat"][i]), 2), low_lon=round(float(X["lon"][i]), 2),
                   low_mslp=round(float(X["mslp"][i]), 1))
        t1 = t - timedelta(hours=1)
        if t1 in D:
            dp = gaussian_filter(X["ps"] - D[t1]["ps"], 4)
            X["dp1"] = dp
            dpm = np.where(m, dp, np.inf)
            j = np.unravel_index(np.argmin(dpm), dpm.shape)
            rec.update(fall_lat=round(float(X["lat"][j]), 2), fall_lon=round(float(X["lon"][j]), 2),
                       max_1h_fall=round(float(dp[j]), 2))
        X["low"] = (float(X["lat"][i]), float(X["lon"][i]))
        lows.append(rec)
    SUM["rtmaru_low_track"] = lows
    # tornado-relative diagnostics
    tr = []
    for r in reports():
        if r["kind"] != "tornado":
            continue
        t = min(D, key=lambda x: abs((x - r["time"]).total_seconds()))
        X = D[t]
        d = (X["lat"] - r["lat"]) ** 2 + ((X["lon"] - r["lon"]) * math.cos(math.radians(r["lat"]))) ** 2
        i = np.unravel_index(np.argmin(d), d.shape)
        la, lo = X["low"]
        dy, dx_ = (r["lat"] - la) * 111.2, (r["lon"] - lo) * 111.2 * math.cos(math.radians(la))
        veer = (np.abs(X["wdir"] - 225) < 7) & (X["lat"] > r["lat"] - 1.5) & (X["lat"] < r["lat"] + 1.5)
        dv = np.sqrt(d[veer]).min() * 111.2 if veer.any() else None
        tep = X["te"]
        ring = d < (0.5 ** 2)
        rec = dict(time=f"{r['time']:%H%M}", rtmaru=f"{t:%H%M}", loc=r["loc"], dist_from_low_km=round(math.hypot(dx_, dy)),
                   bearing_from_low=round((math.degrees(math.atan2(dx_, dy)) + 360) % 360),
                   thetae=round(float(tep[i]), 1), thetae_max_50km=round(float(tep[ring].max()), 1),
                   td_f=round(float(X["td"][i]), 1), t_f=round(float(X["t"][i]), 1), wdir=round(float(X["wdir"][i])),
                   wspd_kt=round(float(math.hypot(X["u"][i], X["v"][i]) * KT), 1), vort_e4=round(float(X["vort"][i]), 2),
                   vort_max_25km_e4=round(float(X["vort"][d < 0.25 ** 2].max()), 2), conv_e4=round(float(X["conv"][i]), 2),
                   dp1h=round(float(X["dp1"][i]), 2) if "dp1" in X else None,
                   dist_to_225deg_veer_line_km=None if dv is None else round(float(dv)))
        tr.append(rec)
    SUM["rtmaru_at_tornadoes"] = tr
    frames = [DAY + timedelta(hours=19, minutes=30), DAY + timedelta(hours=20), DAY + timedelta(hours=20, minutes=15),
              DAY + timedelta(hours=20, minutes=30), DAY + timedelta(hours=20, minutes=45), DAY + timedelta(hours=21)]
    for kind in ("thetae", "vort"):
        fig = plt.figure(figsize=(19, 11.5))
        for k, t in enumerate(frames):
            if t not in D:
                continue
            X = D[t]
            ax = zoom_ax(fig, (2, 3, k + 1), ZOOM)
            if kind == "thetae":
                cf = ax.contourf(X["lon"], X["lat"], X["te"], np.arange(300, 334, 2), cmap="Spectral_r", extend="both",
                                 transform=pc)
                ax.contour(X["lon"], X["lat"], X["wdir"], [225], colors="#08306b", linewidths=2.2, transform=pc)
                if "dp1" in X:
                    cs = ax.contour(X["lon"], X["lat"], X["dp1"], [-3, -2, -1.5, -1], colors="#6a00a8", linewidths=1.0,
                                    linestyles="--", transform=pc)
                    ax.clabel(cs, fontsize=6, fmt="%.1f")
                sl = (slice(5, None, 11), slice(5, None, 11))
                ax.barbs(X["lon"][sl], X["lat"][sl], (X["u"] * KT)[sl], (X["v"] * KT)[sl], length=4.8, linewidth=0.5,
                         transform=pc, zorder=7)
                ttl = f"RTMA-RU {t:%H%MZ}: theta-e (K), 10 m wind, 225-deg veer line (navy), 1-h dp (purple, hPa)"
            else:
                cf = ax.contourf(X["lon"], X["lat"], X["vort"], [-6, -4, -2, -1, 1, 2, 4, 6, 8, 10], cmap="RdBu_r",
                                 extend="both", transform=pc)
                cs = ax.contour(X["lon"], X["lat"], X["conv"], [1, 2, 3], colors="k", linewidths=0.8, transform=pc)
                ax.clabel(cs, fontsize=6, fmt="%d")
                ttl = f"RTMA-RU {t:%H%MZ}: 10 m rel. vorticity (fill, 1e-4/s), convergence (black, 1e-4/s)"
            ax.text(X["low"][1], X["low"][0], "L", color="#d00000", fontsize=17, fontweight="bold", ha="center",
                    va="center", transform=pc, zorder=12)
            tor_marks(ax, t)
            ax.set_title(ttl, fontsize=8, loc="left")
        fig.colorbar(cf, ax=fig.axes, shrink=0.55, pad=0.01,
                     label="theta-e (K)" if kind == "thetae" else "relative vorticity (1e-4 /s)")
        fig.suptitle(f"RTMA-RU 15-min analyses (OBS analysis), {DAY:%d %b %Y}. Bright red triangles = tornadoes within "
                     f"15 min of the frame; L = RTMA-RU reduced-pressure minimum", fontsize=11, x=0.01, ha="left")
        save(fig, f"rtmaru_frames_{kind}.png")
    dump("summary2_rtmaru.json", SUM)


# ================================================================================================ satellite
def abi_read(key, ext, step=1):
    import xarray as xr
    import cartopy.crs as ccrs
    data = oc.http(f"https://noaa-goes19.s3.amazonaws.com/{key}", timeout=300)
    with tempfile.NamedTemporaryFile(suffix=".nc", delete=False) as tf:
        tf.write(data)
        tmp = tf.name
    try:
        ds = xr.open_dataset(tmp, engine="h5netcdf")
        pr = ds["goes_imager_projection"].attrs
        H = float(pr["perspective_point_height"])
        crs = ccrs.Geostationary(central_longitude=float(pr["longitude_of_projection_origin"]), satellite_height=H,
                                 sweep_axis=str(pr["sweep_angle_axis"]),
                                 globe=ccrs.Globe(semimajor_axis=float(pr["semi_major_axis"]),
                                                  semiminor_axis=float(pr["semi_minor_axis"])))
        W, E, S_, N = ext
        bl = np.r_[np.linspace(W, E, 30), np.full(30, E), np.linspace(E, W, 30), np.full(30, W)]
        bt = np.r_[np.full(30, S_), np.linspace(S_, N, 30), np.full(30, N), np.linspace(N, S_, 30)]
        xy = crs.transform_points(ccrs.PlateCarree(), bl, bt)
        x, y = ds["x"].values * H, ds["y"].values * H
        ix = np.where((x >= xy[:, 0].min()) & (x <= xy[:, 0].max()))[0]
        iy = np.where((y >= xy[:, 1].min()) & (y <= xy[:, 1].max()))[0]
        if len(ix) < 10 or len(iy) < 10:
            ds.close()
            return None
        sub = ds["CMI"].isel(x=slice(ix.min(), ix.max() + 1, step), y=slice(iy.min(), iy.max() + 1, step)).values
        xs, ys = x[ix.min():ix.max() + 1:step], y[iy.min():iy.max() + 1:step]
        full = (ix.min() > 0 and ix.max() < len(x) - 1 and iy.min() > 0 and iy.max() < len(y) - 1)
        ds.close()
    finally:
        os.unlink(tmp)
    st = datetime.strptime(re.search(r"_s(\d{11})", key).group(1), "%Y%j%H%M").replace(tzinfo=timezone.utc)
    return dict(crs=crs, xs=xs, ys=ys, v=sub, t=st, full=full)


def abi_keys(prod, sector, band, t0, t1):
    keys = []
    t = t0.replace(minute=0)
    while t <= t1:
        doy = t.timetuple().tm_yday
        pre = f"{prod}/{t:%Y}/{doy:03d}/{t:%H}/OR_{prod}{sector}-M6C{band:02d}_G19_s"
        keys += oc.s3_list("noaa-goes19", pre)
        t += timedelta(hours=1)
    out = []
    for k in keys:
        st = datetime.strptime(re.search(r"_s(\d{11})", k).group(1), "%Y%j%H%M").replace(tzinfo=timezone.utc)
        if t0 <= st <= t1:
            out.append((st, k))
    return sorted(out)


def nearest_key(keys, t):
    return min(keys, key=lambda x: abs((x[0] - t).total_seconds()))[1] if keys else None


def lonlat_of(img):
    import cartopy.crs as ccrs
    XX, YY = np.meshgrid(img["xs"], img["ys"])
    ll = ccrs.PlateCarree().transform_points(img["crs"], XX, YY)
    return ll[..., 1], ll[..., 0]


def cmd_sat(a):
    import cartopy.crs as ccrs
    t19, t22 = DAY + timedelta(hours=19), DAY + timedelta(hours=22)
    # 1. meso sector coverage
    sector, vis_keys = None, []
    for sec in ("1", "2"):
        ks = abi_keys("ABI-L2-CMIPM", sec, 2, DAY + timedelta(hours=20), DAY + timedelta(hours=20, minutes=3))
        if not ks:
            continue
        img = abi_read(ks[0][1], (-88.0, -86.8, 37.3, 38.0))
        if img is not None and img["full"]:
            sector = sec
            break
    SUM["meso_sector_over_tornadoes"] = f"M{sector}" if sector else None
    log(" meso sector:", sector)
    frames = [DAY + timedelta(hours=19, minutes=30), DAY + timedelta(hours=19, minutes=50),
              DAY + timedelta(hours=20, minutes=10), DAY + timedelta(hours=20, minutes=25),
              DAY + timedelta(hours=20, minutes=40), DAY + timedelta(hours=21)]
    if sector:
        vis_keys = abi_keys("ABI-L2-CMIPM", sector, 2, t19, t22)
        ir_tor_keys = abi_keys("ABI-L2-CMIPM", sector, 13, DAY + timedelta(hours=18, minutes=30), t22)
    else:
        vis_keys = abi_keys("ABI-L2-CMIPC", "", 2, t19, t22)
        ir_tor_keys = []
    vz = (-89.6, -85.8, 36.4, 38.9)
    fig = plt.figure(figsize=(19, 12))
    for k, t in enumerate(frames):
        key = nearest_key(vis_keys, t)
        if not key:
            continue
        img = abi_read(key, vz, step=1)
        if img is None:
            continue
        ax = zoom_ax(fig, (2, 3, k + 1), vz)
        ax.imshow(np.sqrt(np.clip(img["v"], 0, 1)), origin="upper", extent=(img["xs"].min(), img["xs"].max(),
                  img["ys"].min(), img["ys"].max()), transform=img["crs"], cmap="gray", vmin=0, vmax=0.9,
                  regrid_shape=1100, interpolation="nearest")
        tor_marks(ax, img["t"], light=True)
        ax.set_title(f"GOES-19 {'M' + sector if sector else 'CONUS'} visible {img['t']:%H%MZ}", fontsize=9, loc="left")
    fig.suptitle(f"Visible imagery over W KY, {DAY:%d %b %Y} (OBS). Bright red = tornado within 15 min", fontsize=11,
                 x=0.01, ha="left")
    save(fig, "sat_vis_frames_wky.png")
    # 2. IR cooling: CONUS 5-min C13 over the whole region (tornado box vs TN Valley vs AL)
    boxes = {"TOR box (37.3-38.0N, 88.0-86.8W)": (37.3, 38.0, -88.0, -86.8),
             "Near-low W KY/S IL wider (36.6-38.6N, 89.5-86.3W)": (36.6, 38.6, -89.5, -86.3),
             "TN Valley / N AL (33.5-35.5N, 88.5-85.5W)": (33.5, 35.5, -88.5, -85.5),
             "Central AL core (31.0-33.0N, 88.0-86.0W)": (31.0, 33.0, -88.0, -86.0)}
    ir_keys = abi_keys("ABI-L2-CMIPC", "", 13, DAY + timedelta(hours=18), t22)
    reg = (-91.0, -84.5, 30.5, 39.5)
    series = {b: [] for b in boxes}
    first = None
    LAT = LON = None

    def get(k):
        try:
            return abi_read(k[1], reg, step=1)
        except Exception as e:
            log(" ir fail", e)
            return None
    with ThreadPoolExecutor(6) as ex:
        imgs = list(ex.map(get, ir_keys))
    for img in imgs:
        if img is None:
            continue
        if LAT is None:
            LAT, LON = lonlat_of(img)
            first = np.full(img["v"].shape, np.nan)
        v = img["v"]
        if v.shape != LAT.shape:
            continue
        mins = (img["t"] - DAY).total_seconds() / 60.0
        newly = np.isnan(first) & (v < 250)
        first[newly] = mins
        for b, (s, n, w, e) in boxes.items():
            m = (LAT >= s) & (LAT <= n) & (LON >= w) & (LON <= e)
            vv = v[m]
            series[b].append((mins, float(np.nanmin(vv)), float(np.nanpercentile(vv, 5)), float(np.mean(vv < 240))))
    SUM["ir_series"] = {b: [dict(t=f"{int(x[0] // 60):02d}{int(x[0] % 60):02d}", min=round(x[1], 1),
                                 p05=round(x[2], 1), frac_lt240=round(x[3], 3)) for x in s] for b, s in series.items()}
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    cols = [C_TOR, "#cc79a7", C_SLGT, C_CORE]
    for (b, s), c in zip(series.items(), cols):
        if not s:
            continue
        x = np.array([q[0] for q in s]) / 60.0
        axs[0].plot(x, [q[1] for q in s], color=c, lw=1.8, label=b)
        axs[1].plot(x, [q[2] for q in s], color=c, lw=1.8)
        p5 = np.array([q[2] for q in s])
        rate = np.r_[np.nan, np.nan, np.nan, (p5[3:] - p5[:-3])]  # 15-min change (5-min data)
        axs[2].plot(x, rate, color=c, lw=1.8)
    for ax, t_ in zip(axs, ("Minimum 10.3 um BT in box (K)", "5th-percentile BT (K)", "15-min change of 5th-pct BT (K)")):
        ax.axvspan(20.5, 21.35, color="0.88", zorder=0)
        ax.set_title(t_, fontsize=9, loc="left")
        ax.grid(color="0.92")
        ax.set_xlabel("UTC hour")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].legend(fontsize=7)
    fig.suptitle("GOES-19 CONUS IR (5-min): cloud-top cooling, tornado area vs TN Valley vs central AL (OBS; gray = "
                 "tornado times)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "sat_ir_cooling.png")
    if first is not None:
        fig = plt.figure(figsize=(11, 9))
        ax = zoom_ax(fig, (1, 1, 1), (-90.8, -84.8, 33.8, 39.2))
        pcm = ax.pcolormesh(LON, LAT, first / 60.0, cmap="viridis", vmin=18, vmax=22, shading="auto",
                            transform=ccrs.PlateCarree())
        plt.colorbar(pcm, ax=ax, shrink=0.7, label="first time 10.3 um BT < 250 K (UTC hour; from 18Z)")
        tor_marks(ax)
        ax.set_title("When did cold (< 250 K) tops first appear? GOES-19 CONUS 5-min IR, 18-22Z (OBS)", fontsize=9,
                     loc="left")
        save(fig, "sat_ir_first_cold_time.png")
    # meso 1-min IR in the tornado box
    if ir_tor_keys:
        with ThreadPoolExecutor(8) as ex:
            imgs = list(ex.map(lambda k: abi_read(k[1], (-88.0, -86.8, 37.3, 38.0)), ir_tor_keys))
        s1 = [((i["t"] - DAY).total_seconds() / 3600, float(np.nanmin(i["v"])), float(np.nanpercentile(i["v"], 5)))
              for i in imgs if i is not None]
        SUM["ir_meso_tor_box"] = [dict(t=f"{x[0]:.3f}", min=round(x[1], 1), p05=round(x[2], 1)) for x in s1]
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.plot([q[0] for q in s1], [q[1] for q in s1], color=C_TOR, lw=1.5, label="min BT")
        ax.plot([q[0] for q in s1], [q[2] for q in s1], color="0.3", lw=1.2, label="5th pct BT")
        for r in reports():
            if r["kind"] == "tornado":
                ax.axvline((r["time"] - DAY).total_seconds() / 3600, color="#d00000", lw=0.8, ls="--")
        ax.set_title(f"GOES-19 M{sector} 1-min IR in the tornado box (37.3-38.0N, 88.0-86.8W); red = tornado times",
                     fontsize=9, loc="left")
        ax.legend(fontsize=8)
        ax.grid(color="0.92")
        save(fig, "sat_ir_meso_tor_box.png")
    # 3. water vapour
    t20 = DAY + timedelta(hours=20)
    fig = plt.figure(figsize=(20, 6.5))
    for k, band in enumerate((8, 9, 10)):
        ks = abi_keys("ABI-L2-CMIPC", "", band, t20, t20 + timedelta(minutes=4))
        if not ks:
            continue
        img = abi_read(ks[0][1], (-96, -81, 29, 41))
        ax = zoom_ax(fig, (1, 3, k + 1), (-95, -82, 30, 40))
        im = ax.imshow(img["v"], origin="upper", extent=(img["xs"].min(), img["xs"].max(), img["ys"].min(),
                       img["ys"].max()), transform=img["crs"], cmap="BrBG_r" if band != 10 else "BrBG_r",
                       vmin=215, vmax=260, regrid_shape=900)
        tor_marks(ax, labels=False)
        ax.set_title(f"GOES-19 band {band} ({ {8: '6.2', 9: '6.9', 10: '7.3'}[band] } um) {img['t']:%H%MZ}", fontsize=9,
                     loc="left")
    fig.colorbar(im, ax=fig.axes, shrink=0.6, pad=0.01, label="brightness temperature (K); brown = dry")
    save(fig, "sat_wv_20z.png")
    # 4. GLM
    glm(a)
    dump("summary2_sat.json", SUM)


def glm(a):
    import xarray as xr
    import pandas as pd
    keys = []
    for h in range(18, 23):
        t = DAY + timedelta(hours=h)
        doy = t.timetuple().tm_yday
        keys += oc.s3_list("noaa-goes19", f"GLM-L2-LCFA/{t:%Y}/{doy:03d}/{t:%H}/")
    log(" GLM files", len(keys))

    def one(k):
        try:
            b = oc.http(f"https://noaa-goes19.s3.amazonaws.com/{k}", tries=3)
            with tempfile.NamedTemporaryFile(suffix=".nc", delete=False) as tf:
                tf.write(b)
                tmp = tf.name
            ds = xr.open_dataset(tmp, engine="h5netcdf")
            la, lo = ds["flash_lat"].values, ds["flash_lon"].values
            tt = ds["flash_time_offset_of_first_event"].values
            ar = ds["flash_area"].values if "flash_area" in ds else np.full(len(la), np.nan)
            ds.close()
            os.unlink(tmp)
            m = (la > 29) & (la < 41) & (lo > -96) & (lo < -81)
            return pd.DataFrame(dict(time=pd.to_datetime(tt[m]), lat=la[m], lon=lo[m], area=ar[m]))
        except Exception as e:
            log(" glm fail", k, e)
            return None
    with ThreadPoolExecutor(16) as ex:
        frames = [f for f in ex.map(one, keys) if f is not None]
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["time", "lat", "lon", "area"])
    df.to_csv(os.path.join(OUT, "glm_flashes.csv.gz"), index=False, compression="gzip")
    SUM["glm_flashes_region"] = int(len(df))
    boxes = {"Near-low W KY/S IL/S IN (36.8-38.4N, 88.8-86.4W)": (36.8, 38.4, -88.8, -86.4),
             "TN Valley / N AL (33.5-35.5N, 88.5-85.5W)": (33.5, 35.5, -88.5, -85.5),
             "Central AL core (31.0-33.0N, 88.0-86.0W)": (31.0, 33.0, -88.0, -86.0)}
    t0 = pd.Timestamp((DAY + timedelta(hours=18)).replace(tzinfo=None))
    tt = pd.to_datetime(df["time"])
    if getattr(tt.dt, "tz", None) is not None:
        tt = tt.dt.tz_localize(None)
    mins = (tt - t0).dt.total_seconds() / 60.0
    bins = np.arange(0, 301, 2)
    fig, axs = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True)
    out = {}
    for (b, (s, n, w, e)), c in zip(boxes.items(), (C_TOR, C_SLGT, C_CORE)):
        m = (df["lat"] >= s) & (df["lat"] <= n) & (df["lon"] >= w) & (df["lon"] <= e)
        h, _ = np.histogram(mins[m], bins)
        rate = h / 2.0
        x = 18 + bins[:-1] / 60.0
        axs[0].plot(x, rate, color=c, lw=1.4, label=f"{b}: {int(m.sum())} flashes")
        # sigma lightning-jump (Schultz et al. 2009 style on 2-min rates)
        dfr = np.r_[np.nan, np.diff(rate)] / 2.0
        jumps = []
        for i in range(6, len(rate)):
            prev = dfr[i - 5:i]
            sd = np.nanstd(prev)
            if rate[i] >= 1.0 and sd > 0 and dfr[i] > 2 * sd:
                jumps.append(round(float(x[i]), 3))
        out[b] = dict(flashes=int(m.sum()), peak_rate_per_min=float(rate.max()),
                      first_flash=None if not m.any() else f"{tt[m].min():%H:%M}", jumps_utc_hour=jumps)
        axs[1].plot(x, np.nancumsum(h), color=c, lw=1.4)
        for j in jumps:
            axs[0].plot(j, rate[int(round((j - 18) * 30))], "^", color=c, ms=6)
    for ax in axs:
        ax.axvspan(20.5, 21.35, color="0.88", zorder=0)
        ax.grid(color="0.92")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].set_title("GLM flash rate (flashes/min, 2-min bins; triangles = 2-sigma jumps) (OBS)", fontsize=9, loc="left")
    axs[1].set_title("Cumulative flashes", fontsize=9, loc="left")
    axs[0].legend(fontsize=7.5)
    axs[1].set_xlabel("UTC hour")
    save(fig, "glm_timeseries.png")
    SUM["glm_boxes"] = out
    import cartopy.crs as ccrs
    fig = plt.figure(figsize=(11, 9))
    ax = zoom_ax(fig, (1, 1, 1), (-91.5, -84.0, 31.0, 39.5))
    m = (mins >= 60) & (mins <= 300)
    sc = ax.scatter(df["lon"][m], df["lat"][m], c=18 + mins[m] / 60.0, s=3, cmap="plasma", vmin=19, vmax=23,
                    transform=ccrs.PlateCarree(), zorder=8)
    plt.colorbar(sc, ax=ax, shrink=0.7, label="flash time (UTC hour)")
    tor_marks(ax, labels=False)
    ax.set_title("GOES-19 GLM flashes 19-23Z (OBS)", fontsize=9, loc="left")
    save(fig, "glm_map.png")


# ================================================================================================ MRMS zoom
def mrms_box(key, box, step=1):
    E = oc.ecc()
    import gzip
    raw = gzip.decompress(oc.http(f"https://noaa-mrms-pds.s3.amazonaws.com/{key}"))
    with tempfile.NamedTemporaryFile(suffix=".grb2", delete=False) as tf:
        tf.write(raw)
        tmp = tf.name
    try:
        with open(tmp, "rb") as fh:
            h = E.codes_grib_new_from_file(fh)
            g = E.codes_get
            ni, nj = g(h, "Ni"), g(h, "Nj")
            la1, lo1 = g(h, "latitudeOfFirstGridPointInDegrees"), g(h, "longitudeOfFirstGridPointInDegrees")
            di, dj = g(h, "iDirectionIncrementInDegrees"), g(h, "jDirectionIncrementInDegrees")
            jpos = g(h, "jScansPositively")
            v = E.codes_get_values(h).astype(np.float32).reshape(nj, ni)
            E.codes_release(h)
    finally:
        os.unlink(tmp)
    lo1 = lo1 - 360 if lo1 > 180 else lo1
    lats = la1 + (np.arange(nj) * dj if jpos else -np.arange(nj) * dj)
    lons = lo1 + np.arange(ni) * di
    W, E_, S_, N = box
    r = np.where((lats >= S_) & (lats <= N))[0]
    c = np.where((lons >= W) & (lons <= E_))[0]
    return lats[r.min():r.max() + 1:step], lons[c.min():c.max() + 1:step], v[r.min():r.max() + 1:step,
                                                                              c.min():c.max() + 1:step]


def cmd_mrms(a):
    import cartopy.crs as ccrs
    pc = ccrs.PlateCarree()
    oc.CASE["W"] = -95  # unused by mrms_box; keeps oc helpers happy
    z = (-88.7, -86.3, 36.95, 38.25)
    panels = [("ReflectivityAtLowestAltitude_00.50", 20, 30, "refl"), ("ReflectivityAtLowestAltitude_00.50", 20, 45, "refl"),
              ("ReflectivityAtLowestAltitude_00.50", 21, 0, "refl"), ("ReflectivityAtLowestAltitude_00.50", 21, 15, "refl"),
              ("EchoTop_18_00.50", 20, 46, "et"), ("RotationTrack30min_00.50", 21, 24, "rot")]
    fig = plt.figure(figsize=(19, 11))
    for k, (prod, hh, mm, kind) in enumerate(panels):
        t = DAY + timedelta(hours=hh, minutes=mm)
        try:
            key = oc.mrms_file(prod, t)
            if key is None and kind == "rot":
                prod = "RotationTrack60min_00.50"
                key = oc.mrms_file(prod, t)
            if key is None:
                log(" MRMS missing", prod, t)
                continue
            la, lo, v = mrms_box(key, z)
        except Exception as e:
            log(" MRMS fail", prod, e)
            continue
        ax = zoom_ax(fig, (2, 3, k + 1), z)
        ft = re.search(r"(\d{8}-\d{6})", key).group(1)
        if kind == "refl":
            v = np.where(v >= 10, v, np.nan)
            pcm = ax.pcolormesh(lo, la, v, cmap="turbo", vmin=10, vmax=65, transform=pc, shading="auto")
            lab = "dBZ (lowest altitude)"
        elif kind == "et":
            v = np.where(v > 0, v, np.nan)
            pcm = ax.pcolormesh(lo, la, v, cmap="viridis", vmin=2, vmax=12, transform=pc, shading="auto")
            lab = "18 dBZ echo top (km)"
        else:
            v = np.where(v > 0, v, np.nan)
            if np.nanmax(v) < 1:
                v = v * 1000
            pcm = ax.pcolormesh(lo, la, v, cmap="inferno_r", vmin=3, vmax=20, transform=pc, shading="auto")
            lab = "0-2 km rotation track (1e-3/s)"
        plt.colorbar(pcm, ax=ax, shrink=0.75, pad=0.01, label=lab)
        tor_marks(ax, t)
        ax.set_title(f"MRMS {prod.split('_00')[0]} {ft[-6:-2]}Z", fontsize=9, loc="left")
    fig.suptitle(f"MRMS zoom on the tornadic storms (OBS), {DAY:%d %b %Y}", fontsize=11, x=0.01, ha="left")
    save(fig, "mrms_zoom_tornadic.png")
    # echo-top stats: at each tornado vs TN Valley / AL boxes
    st = {}
    for r in reports():
        if r["kind"] != "tornado":
            continue
        key = oc.mrms_file("EchoTop_18_00.50", r["time"])
        if not key:
            continue
        la, lo, v = mrms_box(key, (r["lon"] - 0.3, r["lon"] + 0.3, r["lat"] - 0.25, r["lat"] + 0.25))
        st[f"tor {r['time']:%H%M}"] = round(float(np.nanmax(np.where(v > 0, v, np.nan))), 1)
    for b, box in {"TN Valley / N AL": (-88.5, -85.5, 33.5, 35.5), "Central AL": (-88.0, -86.0, 31.0, 33.0),
                   "Near-low W KY": (-88.8, -86.4, 36.8, 38.4)}.items():
        key = oc.mrms_file("EchoTop_18_00.50", DAY + timedelta(hours=21))
        if not key:
            continue
        la, lo, v = mrms_box(key, box, step=2)
        vv = v[v > 0]
        st[f"{b} 21Z max / p95"] = [round(float(vv.max()), 1), round(float(np.percentile(vv, 95)), 1)] if vv.size else None
    SUM["echo_tops_km"] = st
    dump("summary2_mrms.json", SUM)


def main():
    global DAY, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["profiles", "rtmaru", "sat", "mrms", "final"])
    ap.add_argument("--date", default="2026-11-29")
    ap.add_argument("--src", default="rap")
    ap.add_argument("--prof", default="prof")
    ap.add_argument("--out", default="obs2_out")
    a = ap.parse_args()
    OUT = a.out
    os.makedirs(OUT, exist_ok=True)
    DAY = datetime.strptime(a.date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    oc.CASE.update(day=DAY, W=-95, E=-82, S=30, N=40, pad=(-97.5, -79.5, 28.5, 43.0))
    t0 = time.time()
    try:
        {"profiles": cmd_profiles, "rtmaru": cmd_rtmaru, "sat": cmd_sat, "mrms": cmd_mrms, "final": cmd_final}[a.cmd](a)
        SUM[f"{a.cmd}_ok"] = True
    except Exception as e:
        SUM[f"{a.cmd}_error"] = repr(e)
        traceback.print_exc()
        dump(f"summary2_{a.cmd}_error.json", SUM)
    log(f"{a.cmd} done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
