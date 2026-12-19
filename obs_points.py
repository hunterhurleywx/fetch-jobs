#!/usr/bin/env python
"""obs_points.py: point soundings for ANY date + named points (CLOUD ONLY: GitHub Actions obs_points.yml).

Generalises the sounding half of obs_case2.py (which is hard-wired to 29 Nov 2026). Reuses its GRIB point
extraction (byte-range reads of only the needed messages), profile builder, parameter maths and skew-T helper.

Subcommands (each one GitHub job; outputs are small PNG/CSV/JSON, no grids):
  profiles --src SRC                point profiles at --valids (hours after 00Z of --date; 24 = 00Z next day). SRC:
                                      rap             RAP 00 h analyses (13 km awp130)
                                      rapHH / hrrrHH  RAP / HRRR (wrfprs) HHZ run of --date
                                      rrfsHH / refsHH RRFS control / REFS members m001-m005 HHZ run of --date (AWS)
                                      gfsYYYYMMDDHH   GFS 0.25 deg (AWS noaa-gfs-bdp-pds) run at that cycle
                                      hresYYYYMMDDHH  ECMWF HRES 0.25 deg open data (Google mirror; oper 00/12Z, scda 06/18Z;
                                                      pressure levels 1000/925/850/700/600/500/400/300/250/200 only)
  raob --times 12,24,36             observed RAOBs (IEM JSON; all sites at that time, so specials are included)
  final --prof DIR                  parameters (SB/ML/MU CAPE, CIN, LCL, LFC, lapse rates, SRH, shear, PWAT, 850 wind,
                                    omega 500/700, effective layer for named points), skew-T + hodograph PNGs per named
                                    point, RAOB PNGs, tables, CSV; with a grid/transect also the along-axis line plots
  gridplots --csv sounding_params.csv   only the along-axis line plots, from an existing CSV (runs anywhere, no GRIB)

Points: --points "NAME:lat:lon,..." (lon negative west) and/or a SOUNDING GRID (Hunter's design, 3 Dec 2026):
  --grid "LAT,LON,HALF_KM,STEP_KM"  centre C + points every STEP_KM along the N-S and E-W axes out to +/-HALF_KM
                                    (names N025..N200, S025.., E025.., W025..; 4*HALF/STEP+1 points)
  --transect "LAT,LON"              points every STEP_KM on the great circle from C to this target (T025, T050, ...,
                                    plus the target itself as T<dist>)
Grid/transect points get line plots (forecast sources vs RAP 00 h analysis, x = signed distance from C); the skew-T,
overlay and table PNGs are drawn for C and the named --points only.
Example (14 Mar 2025 Day 3; research/73_case_2025-03-14_day3/00_findings.md):
  gh workflow run obs_points.yml -f date=2025-03-14 -f grid="31.5,-90.0,200,25" -f transect="37.25,-89.62" \
     -f points="SPC30:37.25:-89.62,RPT_MS:33.5:-90.1" -f valids="18,21,24,27,30" \
     -f srcs='["rap","gfs2025031200","hres2025031200"]'
"""
import argparse
import csv
import glob
import json
import math
import os
import re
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
import obs_case2 as o2  # noqa: E402

OUT = "pts_out"
DAY = None
KT = oc.KT
RAOB_SITES = ["KSGF", "KLZK", "KILX", "KDVN", "KTOP", "KOAX", "KOHX", "KJAN", "KLCH", "KSHV", "KLIX", "KBMX",
              "KFWD", "KOUN", "KILN", "KAPX", "KGRB", "KMPX", "KABR", "KLBF", "KDDC", "KAMA", "KMAF", "KCRP", "KBRO"]
KEYS = ["sbcape", "sbcin", "mlcape", "mlcin", "mucape", "mucin", "lpl_m", "cape03", "lcl_m", "lfc_m", "el_m",
        "lr01", "lr03", "lr75", "srh0500", "srh01", "srh03", "esrh", "eff_base_m", "eff_top_m", "shear01_kt",
        "shear06_kt", "srinflow0500_kt", "bunkers_rm", "pwat_in", "thetae_sfc", "thetae_deficit", "sfc_t_f",
        "sfc_td_f", "sfc_wind_kt", "sfc_wdir", "sfc_p", "w850_kt", "w850_dir", "omega500", "omega700", "m_pwat_in",
        "m_sbcape", "m_mlcape", "m_mucape", "m_srh01", "m_srh03", "mslp", "refc"]
GRID_RE = re.compile(r"^(C|[NSEWT]\d{3,4})$")
EC_BUCKET = "https://storage.googleapis.com/ecmwf-open-data"


def log(*a):
    oc.log(*a)


def save(fig, name, dpi=85):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log("  wrote", name, f"{os.path.getsize(path) / 1024:.0f} KB")


def dump(name, obj):
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=1, default=str)


def parse_points(s):
    P = {}
    for item in (s or "").split(","):
        item = item.strip()
        if not item:
            continue
        n, la, lo = item.split(":")
        P[n.strip()] = (float(la), float(lo))
    return P


# ------------------------------------------------------------------------------------------- sounding grid / transect
def _offset(lat, lon, north_km, east_km):
    return lat + north_km / 111.2, lon + east_km / (111.2 * math.cos(math.radians(lat)))


def gc_km(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def _gc_point(a, b, f):
    """Point a fraction f of the way along the great circle a -> b (lat, lon degrees)."""
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    d = gc_km(a, b) / 6371.0
    if d < 1e-9:
        return a
    A, B = math.sin((1 - f) * d) / math.sin(d), math.sin(f * d) / math.sin(d)
    x = A * math.cos(la1) * math.cos(lo1) + B * math.cos(la2) * math.cos(lo2)
    y = A * math.cos(la1) * math.sin(lo1) + B * math.cos(la2) * math.sin(lo2)
    zz = A * math.sin(la1) + B * math.sin(la2)
    return math.degrees(math.atan2(zz, math.hypot(x, y))), math.degrees(math.atan2(y, x))


def make_grid_points(center, half_km=200, step_km=25, target=None):
    """Ordered {name: (lat, lon)}: C, then N/S/E/W every step_km to half_km, then the transect C -> target (T###)."""
    la, lo = center
    P = {"C": (round(la, 3), round(lo, 3))}
    n = int(half_km // step_km)
    for ax, (dn, de) in (("N", (1, 0)), ("S", (-1, 0)), ("E", (0, 1)), ("W", (0, -1))):
        for k in range(1, n + 1):
            d = int(round(k * step_km))
            p = _offset(la, lo, dn * d, de * d)
            P[f"{ax}{d:03d}"] = (round(p[0], 3), round(p[1], 3))
    if target is not None:
        dist = gc_km(center, target)
        k = 1
        while k * step_km < dist - 5:
            p = _gc_point(center, target, k * step_km / dist)
            P[f"T{int(round(k * step_km)):03d}"] = (round(p[0], 3), round(p[1], 3))
            k += 1
        P[f"T{int(round(dist)):03d}"] = (round(target[0], 3), round(target[1], 3))
    return P


def axis_of(name):
    """(axis, signed km) for grid/transect point names; None for named points. C belongs to every axis at 0."""
    if name == "C":
        return "C", 0.0
    m = re.fullmatch(r"([NSEWT])(\d{3,4})", name)
    if not m:
        return None
    d = float(m.group(2))
    return {"N": ("NS", d), "S": ("NS", -d), "E": ("EW", d), "W": ("EW", -d), "T": ("TR", d)}[m.group(1)]


def all_points(a):
    P = {}
    if getattr(a, "grid", ""):
        la, lo, half, step = [float(x) for x in a.grid.split(",")]
        tgt = tuple(float(x) for x in a.transect.split(",")) if getattr(a, "transect", "") else None
        P.update(make_grid_points((la, lo), half, step, tgt))
    P.update(parse_points(a.points))
    return P


def named(PTS):
    return [p for p in PTS if not (GRID_RE.match(p) and p != "C")]


# ------------------------------------------------------------------------------------------------ profile sources
def want_ext(e):
    """obs_case2.want_profile + omega 500/700, PWAT, PRMSL (GFS has no MSLMA)."""
    n = o2.want_profile(e)
    if n:
        return n
    if e["fc"] != "anl" and not re.fullmatch(r"\d+ hour fcst", e["fc"]):
        return None
    if e["var"] == "VVEL" and e["lev"] in ("500 mb", "700 mb"):
        return f"VVEL_{e['lev'][:3]}"
    if e["var"] == "PWAT" and e["lev"].startswith("entire atmosphere"):
        return "PWAT"
    if e["var"] == "PRMSL" and e["lev"] == "mean sea level":
        return "mslp"
    return None


def gfs_url(init, fh):
    return (f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{init:%Y%m%d}/{init:%H}/atmos/"
            f"gfs.t{init:%H}z.pgrb2.0p25.f{fh:03d}")


def ec_base(init, fh):
    post50r1 = init >= datetime(2026, 5, 12, 6, tzinfo=timezone.utc)  # 06/18Z moved from scda to oper (Cy50r1)
    stream = "oper" if (init.hour in (0, 12) or post50r1) else "scda"
    return f"{EC_BUCKET}/{init:%Y%m%d}/{init:%H}z/ifs/0p25/{stream}/{init:%Y%m%d%H}0000-{fh}h-{stream}-fc"


EC_PL = {"gh": "HGT", "t": "TMP", "r": "RH", "q": "SPFH", "u": "UGRD", "v": "VGRD", "w": "VVEL"}
EC_SFC = {"sp": "ps", "2t": "t2", "2d": "td2", "10u": "u10", "10v": "v10", "tcwv": "PWAT", "msl": "mslp",
          "mucape": "m_mucape", "cape": "m_mucape"}


def ec_extract(base):
    """ECMWF open-data point extraction (JSON-lines .index); same output layout as obs_case2.extract."""
    E = oc.ecc()
    txt = oc.http(base + ".index", ok404=True)
    if txt is None:
        return None
    sel = []
    for ln in txt.decode().splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        lt, par, lev = r.get("levtype"), r.get("param"), r.get("levelist")
        name = None
        if lt == "pl" and par in EC_PL and lev is not None and int(lev) in o2.LEVSET:
            if par == "w" and int(lev) not in (500, 700):
                continue
            name = f"{EC_PL[par]}_{int(lev)}"
        elif lt == "sfc" and par in EC_SFC:
            name = EC_SFC[par]
        if name:
            sel.append((r["_offset"], r["_offset"] + r["_length"] - 1, name))
    out = {}

    def fetch(item):
        return item, oc.http(base + ".grib2", rng=(item[0], item[1]))
    with ThreadPoolExecutor(12) as ex:
        for (o, e, name), blob in ex.map(fetch, sel):
            if name in out:
                continue
            with tempfile.NamedTemporaryFile(suffix=".grb2", delete=False) as tf:
                tf.write(blob)
                tmp = tf.name
            try:
                with open(tmp, "rb") as fh:
                    h = E.codes_grib_new_from_file(fh)
                    try:
                        idx, _ = o2.ptgeom(h)
                        vals = E.codes_get_values(h)
                        out[name] = {p: float(vals[i]) for p, i in idx.items()}
                    finally:
                        E.codes_release(h)
            finally:
                os.unlink(tmp)
    # dew point from specific humidity (exact; RH kept as fallback), terrain height from sp + pressure-level heights
    for p in o2.LEVELS:
        if f"SPFH_{p}" in out:
            d = {}
            for pt, q in out[f"SPFH_{p}"].items():
                q = max(q, 1e-7)
                ev = q * p / (0.622 + 0.378 * q)
                d[pt] = 273.15 + 243.5 * math.log(ev / 6.112) / (17.67 - math.log(ev / 6.112))
            out[f"DPT_{p}"] = d
    if "ps" in out:
        zs = {}
        for pt, ps in out["ps"].items():
            lv = [(p, out[f"HGT_{p}"][pt]) for p in sorted(o2.LEVELS, reverse=True)
                  if f"HGT_{p}" in out and pt in out[f"HGT_{p}"]]
            if len(lv) < 2:
                continue
            lp = np.log([x[0] for x in lv])
            zz = np.array([x[1] for x in lv])
            x = math.log(ps / 100.0)
            if x >= lp[0]:  # below the lowest level: extrapolate with the lowest two levels
                zs[pt] = float(zz[0] + (zz[1] - zz[0]) * (x - lp[0]) / (lp[1] - lp[0]))
            else:
                zs[pt] = float(np.interp(-x, -lp, zz))
        out["zs"] = zs
    return out


def jobs_for(src, valids):
    J = []
    if src == "rap":
        for v in valids:
            J.append(("RAP", "anl", v, 0, [oc.rap_url(v, 0)]))
        return J
    m = re.fullmatch(r"(gfs|hres)(\d{10})", src)
    if m:
        init = datetime.strptime(m.group(2), "%Y%m%d%H").replace(tzinfo=timezone.utc)
        model = m.group(1).upper()
        for v in valids:
            fh = int((v - init).total_seconds() // 3600)
            if fh < 0 or (model == "HRES" and (fh % 3 or fh > (144 if init.hour in (0, 12) else 90))):
                continue
            url = gfs_url(init, fh) if model == "GFS" else "EC:" + ec_base(init, fh)
            J.append((model, f"{init:%d/%HZ}", v, fh, [url]))
        return J
    m = re.fullmatch(r"(rrfs|refs)(\d{2})", src)          # 5 Dec 2026: RRFS control + REFS members m001-m005 (AWS)
    if m:
        run = int(m.group(2)); init = DAY + timedelta(hours=run)
        base = "https://noaa-rrfs-ops-pds.s3.amazonaws.com"
        fmax = (84 if m.group(1) == "rrfs" else 60) if run % 6 == 0 else 18
        mems = [None] if m.group(1) == "rrfs" else [f"m{i:03d}" for i in range(1, 6)]
        for mem in mems:
            for v in valids:
                fh = int((v - init).total_seconds() // 3600)
                if fh < 0 or fh > fmax:
                    continue
                if mem is None:
                    urls = [f"{base}/rrfs.{init:%Y%m%d}/{init:%H}/rrfs.t{init:%H}z.{k}.3km.f{fh:03d}.conus.grib2" for k in ("prslev", "2dfld")]
                    J.append(("RRFS", f"{run:02d}Z", v, fh, urls))
                else:
                    urls = [f"{base}/rrfsens.{init:%Y%m%d}/{init:%H}/{mem}/rrfs.t{init:%H}z.{mem}.{k}nomads.3km.f{fh:03d}.conus.grib2"
                            for k in ("prslev", "2dfld")]
                    J.append(("REFS", f"{run:02d}Z {mem}", v, fh, urls))
        return J
    model, digits = ("RAP", src[3:]) if src.startswith("rap") else ("HRRR", src[4:])
    if len(digits) == 10:  # rapYYYYMMDDHH / hrrrYYYYMMDDHH: any run, e.g. the night before the case date (19 Dec 2026)
        init = datetime.strptime(digits, "%Y%m%d%H").replace(tzinfo=timezone.utc)
        label = f"{init:%d/%H}Z"
    else:
        init = DAY + timedelta(hours=int(digits))
        label = f"{int(digits):02d}Z"
    for v in valids:
        fh = int((v - init).total_seconds() // 3600)
        if fh < 0 or fh > (51 if model == "RAP" else 48):
            continue
        url = oc.rap_url(init, fh) if model == "RAP" else o2.hrrr_prs(init, fh)
        J.append((model, label, v, fh, [url]))
    return J


def cmd_profiles(a):
    o2.POINTS2 = all_points(a)
    o2.PT_MAXD = 0.3
    valids = [DAY + timedelta(hours=int(h)) for h in a.valids.split(",")]
    recs = []
    for model, run, v, fh, urls in jobs_for(a.src, valids):
        t0 = time.time()
        F, err = {}, None
        try:
            for u in urls:
                f = ec_extract(u[3:]) if u.startswith("EC:") else o2.extract(u, want=want_ext)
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


def cmd_raob(a):
    recs = []
    for h in a.times.split(","):
        ts = DAY + timedelta(hours=int(h))
        got = oc.iem_raob(ts)
        keep = [(s, rows) for s, rows in got if s in RAOB_SITES]
        log(f" RAOB {ts:%d/%HZ}: {len(got)} profiles, {len(keep)} in site list: {[s for s, _ in keep]}")
        for s, rows in keep:
            recs.append(dict(station=s, valid=f"{ts:%Y-%m-%dT%HZ}", rows=rows))
        # sites missing from the bulk call: ask one by one (IEM sometimes omits some)
        have = {s for s, _ in keep}
        for s in a.sites.split(","):
            if s in have:
                continue
            one = oc.iem_raob(ts, s)
            for s2, rows in one:
                recs.append(dict(station=s2, valid=f"{ts:%Y-%m-%dT%HZ}", rows=rows))
                log(f"   {s2} {ts:%d/%HZ} fetched singly")
            time.sleep(1.0)
        time.sleep(2.0)
    dump("raob_profiles.json", recs)


def _fmt(prm, c):
    v = prm.get(c)
    if v is None:
        return ""
    if c in ("lr01", "lr03", "lr75", "pwat_in"):
        return f"{v:.1f}" if c != "pwat_in" else f"{v:.2f}"
    if isinstance(v, list):
        return "/".join(f"{x:.0f}" for x in v)
    return f"{v:.0f}"


TAB_COLS = ["sbcape", "sbcin", "mlcape", "mucape", "lcl_m", "lfc_m", "lr01", "lr03", "lr75", "srh01", "srh03",
            "esrh", "shear01_kt", "shear06_kt", "pwat_in", "sfc_t_f", "sfc_td_f"]
TAB_HEAD = ["SBCAPE", "SBCIN", "MLCAPE", "MUCAPE", "LCL", "LFC", "LR0-1", "LR0-3", "LR7-5", "SRH1", "SRH3", "ESRH",
            "S01kt", "S06kt", "PW in", "T F", "Td F"]


def table_png(rows, labels, title, name):
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(17, 0.3 * len(rows) + 1.1))
    ax.axis("off")
    tb = ax.table(cellText=rows, rowLabels=labels, colLabels=TAB_HEAD, loc="center", cellLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(7.5)
    tb.scale(1, 1.22)
    ax.set_title(title, fontsize=9.5, loc="left")
    save(fig, name)


def _extras(P, F, pt):
    """850 hPa wind (from the profile), model omega 500/700 (Pa/s), model PWAT (in)."""
    x = {}
    p = P["p"]
    if p.min() < 850 < p.max():
        lp = np.log(p[::-1])
        u = float(np.interp(math.log(850), lp, P["u"][::-1]))
        v = float(np.interp(math.log(850), lp, P["v"][::-1]))
        x["w850_kt"] = round(math.hypot(u, v) * KT, 1)
        x["w850_dir"] = round((math.degrees(math.atan2(-u, -v)) + 360) % 360)
    for lev in (500, 700):
        w = F.get(f"VVEL_{lev}", {}).get(pt)
        if w is not None:
            x[f"omega{lev}"] = round(w, 3)
    pw = F.get("PWAT", {}).get(pt)
    if pw is not None:
        x["m_pwat_in"] = round(pw / 25.4, 2)
    return x


def _param_job(item):
    key, P, eff = item
    try:
        return key, o2.params2(P, eff=eff)
    except Exception as e:  # noqa: BLE001
        return key, {"_error": repr(e)}


def cmd_final(a):
    PTS = all_points(a)
    o2.POINTS2 = PTS
    o2.DAY = DAY
    NAMED = set(named(PTS))
    recs = []
    for f in sorted(glob.glob(os.path.join(a.prof, "**", "prof_*.json"), recursive=True)):
        recs += json.load(open(f))
    log("profile records", len(recs), "points", len(PTS), "named", len(NAMED))
    errs = [f"{r['model']} {r['run']} f{r['fh']} {r['valid']}: {r['error']}" for r in recs if r["error"]]
    PROF, EXTRA, jobs = {}, {}, []
    for r in recs:
        if r["error"]:
            continue
        for pt in PTS:
            P = o2.build_profile(r["fields"], pt)
            if P is None or len(P["p"]) < 8:
                continue
            key = (r["model"], r["run"], r["valid"], pt)
            PROF[key] = P
            ex = _extras(P, r["fields"], pt)
            ex["fh"] = r["fh"]
            for mk in ("m_sbcape", "m_mlcape", "m_mucape", "m_srh01", "m_srh03", "mslp", "refc"):
                v = r["fields"].get(mk, {}).get(pt)
                if v is not None:
                    ex[mk] = round(v / (100.0 if mk == "mslp" else 1.0), 1)
            EXTRA[key] = ex
            jobs.append((key, P, pt in NAMED))
    t0 = time.time()
    from multiprocessing import Pool
    with Pool(max(1, os.cpu_count() or 1)) as pool:
        done = pool.map(_param_job, jobs, chunksize=8)
    PAR = {}
    for key, prm in done:
        if "_error" in prm:
            log("params fail", key, prm["_error"])
            continue
        prm.update(EXTRA[key])
        PAR[key] = prm
    log("model profiles", len(PAR), f"params {time.time() - t0:.0f} s")
    # observed RAOBs
    RPROF, RPAR = {}, {}
    hits = glob.glob(os.path.join(a.prof, "**", "raob_profiles.json"), recursive=True)
    if hits:
        for r in json.load(open(hits[0])):
            try:
                P = o2.raob_profile(r["rows"])
                if len(P["p"]) < 10:
                    continue
                key = (r["station"], r["valid"])
                RPROF[key] = P
                RPAR[key] = o2.params2(P, eff=True)
            except Exception as e:
                log("raob fail", r.get("station"), r.get("valid"), e)
    log("raob profiles", len(RPROF))
    # CSV (models + RAOB)
    csvp = os.path.join(OUT, "sounding_params.csv")
    with open(csvp, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["source", "run", "fh", "valid", "point", "lat", "lon"] + KEYS)
        for (m, run, v, pt), prm in sorted(PAR.items(), key=lambda x: (x[0][3], x[0][2], x[0][0], x[0][1])):
            wr.writerow([m, run, prm.get("fh"), v, pt, *PTS[pt]] + [prm.get(k) for k in KEYS])
        for (s, v), prm in sorted(RPAR.items(), key=lambda x: (x[0][1], x[0][0])):
            la, lo = oc.RAOB_TABLE.get(s, (None, None, None))[1:] if s in oc.RAOB_TABLE else (None, None)
            wr.writerow(["RAOB", "obs", 0, v, s, la, lo] + [prm.get(k) for k in KEYS])
    valids = sorted({k[2] for k in PAR})
    srcs = sorted({(k[0], k[1]) for k in PAR})
    # per named point: ANL vs forecasts, one column per valid time (skew-T on top, 0-9 km hodograph below)
    for pt in [p for p in PTS if p in NAMED]:
        vs = [v for v in valids if any(k[2] == v and k[3] == pt for k in PAR)]
        if vs:
            compare_png(pt, PTS[pt], vs, srcs, PROF, PAR)
    # comparison overlay per valid: named points, RAP analysis, lowest 300 hPa + hodographs
    from metpy.plots import Hodograph
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for v in valids:
        keys = [("RAP", "anl", v, pt) for pt in PTS if pt in NAMED and ("RAP", "anl", v, pt) in PAR]
        if not keys:
            continue
        fig = plt.figure(figsize=(15, 7.5))
        skew = o2._new_skew(fig, (0.04, 0.08, 0.45, 0.84), f"RAP 00 h analysis, valid {v}: named points")
        axh = fig.add_axes((0.56, 0.1, 0.4, 0.8))
        h = Hodograph(axh, component_range=80)
        h.add_grid(increment=20, lw=0.4)
        for j, k in enumerate(keys):
            P, prm = PROF[k], PAR[k]
            c = colors[j % 10]
            skew.plot(P["p"], P["T"], color=c, lw=1.4, label=f"{k[3]} SB{_fmt(prm, 'sbcape')} "
                                                              f"S06 {_fmt(prm, 'shear06_kt')} SRH1 {_fmt(prm, 'srh01')}")
            skew.plot(P["p"], P["Td"], color=c, lw=1.0, ls="--")
            zagl = P["z"] - P["z"][0]
            mm = zagl <= 9000
            axh.plot(P["u"][mm] * KT, P["v"][mm] * KT, color=c, lw=1.6, label=k[3])
            if prm.get("bunkers_rm"):
                axh.plot(*prm["bunkers_rm"], "o", color=c, ms=4)
        skew.ax.legend(fontsize=6.5, loc="upper left")
        axh.legend(fontsize=7)
        axh.set_title("0-9 km hodographs (kt), dots = Bunkers RM", fontsize=8)
        save(fig, f"snd_overlay_{v[-3:].lower()}_{v[8:10]}.png")
    # parameter tables (named points)
    rows, labels = [], []
    for pt in [p for p in PTS if p in NAMED]:
        for v in valids:
            k = ("RAP", "anl", v, pt)
            if k in PAR:
                labels.append(f"{pt} {v[8:10]}/{v[-3:]}")
                rows.append([_fmt(PAR[k], c) for c in TAB_COLS])
    table_png(rows, labels, f"RAP 00 h analysis parameters at the points ({DAY:%d %b %Y}); m AGL, J/kg, C/km, m2/s2",
              "table_rap_anl.png")
    rows, labels = [], []
    for (m, run, v, pt), prm in sorted(PAR.items(), key=lambda x: (x[0][3], x[0][2], x[0][0], x[0][1])):
        if (m == "RAP" and run == "anl") or pt not in NAMED:
            continue
        labels.append(f"{pt} {v[8:10]}/{v[-3:]} {m} {run} f{prm['fh']:02d}")
        rows.append([_fmt(prm, c) for c in TAB_COLS])
    table_png(rows, labels, "Model forecast parameters at the points (FCST)", "table_fcst.png")
    rows, labels = [], []
    for (s, v), prm in sorted(RPAR.items(), key=lambda x: (x[0][1], x[0][0])):
        labels.append(f"{s} {v[8:10]}/{v[-3:]}")
        rows.append([_fmt(prm, c) for c in TAB_COLS])
    table_png(rows, labels, "Observed RAOB parameters (OBS)", "table_raob.png")
    # RAOB skew-Ts: one sheet per time, sites in a grid
    for v in sorted({k[1] for k in RPROF}):
        sites = [s for s in RAOB_SITES if (s, v) in RPROF]
        if not sites:
            continue
        nc = 4
        nr = int(np.ceil(len(sites) / nc))
        fig = plt.figure(figsize=(6.0 * nc, 7.0 * nr))
        for i, s in enumerate(sites):
            o2._skew(fig, (nr, nc, i + 1), RPROF[(s, v)], f"RAOB {s} {v} (OBS)", RPAR[(s, v)])
        fig.suptitle(f"Observed soundings {v}", fontsize=12, x=0.01, ha="left")
        save(fig, f"raob_{v[8:10]}{v[-3:-1]}z.png", dpi=70)
    if any(axis_of(p) and axis_of(p)[0] != "C" for p in PTS):
        gridplots(csvp)
    dump("summary_points.json", dict(points=PTS, named=sorted(NAMED), valids=valids, sources=srcs, errors=errs,
                                     n_model=len(PAR), n_raob=len(RPAR), raob=sorted(f"{s} {v}" for s, v in RPAR)))


def _src_style(m, run, srcs):
    """ANL black thick; the newest cycle of each forecast model solid, older cycles thinner/lighter."""
    if m == "RAP" and run == "anl":
        return dict(color="black", lw=2.2, ls="-", zorder=5)
    runs = sorted((r for mm, r in srcs if mm == m), key=lambda r: (r[:2], r[3:]))
    rank = len(runs) - 1 - runs.index(run)
    cmap = {"GFS": plt.cm.Oranges, "HRES": plt.cm.Blues, "HRRR": plt.cm.Greens, "RAP": plt.cm.Purples,
            "RRFS": plt.cm.Reds, "REFS": plt.cm.copper}.get(m, plt.cm.Greys)
    return dict(color=cmap(0.85 - 0.22 * min(rank, 2)), lw=1.6 if rank == 0 else 0.9, ls="-" if rank == 0 else "--",
                zorder=4 - min(rank, 3))


def compare_png(pt, ll, vs, srcs, PROF, PAR):
    from metpy.plots import Hodograph
    n = len(vs)
    fig = plt.figure(figsize=(4.6 * n, 9.6))
    for i, v in enumerate(vs):
        x0 = i / n
        skew = o2._new_skew(fig, (x0 + 0.03, 0.44, 1.0 / n - 0.04, 0.50), f"{pt} valid {v[8:10]}/{v[-3:]}")
        skew.ax.set_ylim(1050, 200)
        skew.ax.set_xlim(-30, 35)
        axh = fig.add_axes((x0 + 0.05, 0.03, 1.0 / n - 0.08, 0.24))
        h = Hodograph(axh, component_range=80)
        h.add_grid(increment=20, lw=0.4)
        txt = []
        for m, run in sorted(srcs, key=lambda s: (s != ("RAP", "anl"), s)):
            k = (m, run, v, pt)
            if k not in PROF:
                continue
            P, prm, st = PROF[k], PAR.get(k, {}), _src_style(m, run, srcs)
            lab = "RAP anl" if run == "anl" else f"{m} {run} f{prm.get('fh', 0):02d}"
            skew.plot(P["p"], P["T"], color=st["color"], lw=st["lw"], ls=st["ls"], zorder=st["zorder"], label=lab)
            skew.plot(P["p"], P["Td"], color=st["color"], lw=st["lw"] * 0.8, ls=":", zorder=st["zorder"])
            zagl = P["z"] - P["z"][0]
            mm = zagl <= 9000
            axh.plot(P["u"][mm] * KT, P["v"][mm] * KT, color=st["color"], lw=st["lw"], ls=st["ls"])
            if st["ls"] == "-":
                txt.append(f"{lab[:15]:15s} SB{_fmt(prm, 'sbcape'):>5} ML{_fmt(prm, 'mlcape'):>5} MU{_fmt(prm, 'mucape'):>5} "
                           f"S06 {_fmt(prm, 'shear06_kt'):>3} SRH1 {_fmt(prm, 'srh01'):>4} Td {_fmt(prm, 'sfc_td_f'):>3}F")
        skew.ax.legend(fontsize=6.3, loc="upper left")
        axh.set_title("0-9 km hodographs (kt)", fontsize=7.5)
        fig.text(x0 + 0.01, 0.395,"\n".join(txt), fontsize=6.2, family="monospace", va="top")
    fig.suptitle(f"{pt} {ll[0]:.2f}N {abs(ll[1]):.2f}W: RAP 00 h analysis (black, ANL) vs model forecasts (FCST; GFS "
                 f"oranges, HRES blues; newest cycle solid). Solid T, dotted Td", fontsize=10, x=0.01, ha="left")
    save(fig, f"snd_cmp_{pt.lower()}.png", dpi=75)


LINE_SHEETS = {
    "thermo": [("sbcape", "SBCAPE J/kg"), ("mlcape", "MLCAPE J/kg"), ("mucape", "MUCAPE J/kg"), ("sbcin", "SBCIN J/kg"),
               ("mlcin", "MLCIN J/kg"), ("lcl_m", "LCL m AGL"), ("lfc_m", "LFC m AGL"), ("lr01", "LR 0-1 km C/km"),
               ("lr03", "LR 0-3 km C/km"), ("lr75", "LR 700-500 C/km"), ("sfc_td_f", "2 m Td F"), ("pwat_in", "PWAT in")],
    "kinem": [("srh01", "SRH 0-1 km m2/s2"), ("srh03", "SRH 0-3 km m2/s2"), ("shear01_kt", "Shear 0-1 km kt"),
              ("shear06_kt", "Shear 0-6 km kt"), ("w850_kt", "850 hPa wind kt"), ("omega500", "omega 500 Pa/s"),
              ("omega700", "omega 700 Pa/s"), ("mslp", "MSLP hPa")],
}
AXIS_LAB = {"NS": "distance from C (km; + north, - south)", "EW": "distance from C (km; + east, - west)",
            "TR": "distance along transect from C (km)"}


def gridplots(csvp):
    import pandas as pd
    df = pd.read_csv(csvp)
    df = df[df.source != "RAOB"].copy()
    ax_ = df.point.map(axis_of)
    df = df[ax_.notna()].copy()
    df["axis"] = df.point.map(lambda p: axis_of(p)[0])
    df["dist"] = df.point.map(lambda p: axis_of(p)[1])
    valids = sorted(df.valid.unique())
    srcs = sorted({(m, r) for m, r in zip(df.source, df.run)})
    for axis in ("NS", "EW", "TR"):
        sub = df[(df.axis == axis) | (df.axis == "C")]
        if (sub.axis == axis).sum() == 0:
            continue
        for sheet, params in LINE_SHEETS.items():
            fig, axs = plt.subplots(len(params), len(valids), figsize=(3.3 * len(valids), 1.85 * len(params)),
                                    sharex=True, squeeze=False)
            for j, v in enumerate(valids):
                for i, (col, lab) in enumerate(params):
                    ax = axs[i, j]
                    for m, run in sorted(srcs, key=lambda s: (s == ("RAP", "anl"), s)):
                        s = sub[(sub.source == m) & (sub.run == run) & (sub.valid == v)].sort_values("dist")
                        if s.empty or s[col].isna().all():
                            continue
                        st = _src_style(m, run, srcs)
                        ax.plot(s.dist, s[col], color=st["color"], lw=st["lw"], ls=st["ls"], zorder=st["zorder"],
                                label="RAP anl" if run == "anl" else f"{m} {run}")
                    ax.axvline(0, color="0.5", lw=0.6)
                    ax.grid(alpha=0.3)
                    ax.tick_params(labelsize=7)
                    if j == 0:
                        ax.set_ylabel(lab, fontsize=7.5)
                    if i == 0:
                        ax.set_title(f"valid {v[8:10]}/{v[-3:]}", fontsize=9)
                    if i == len(params) - 1:
                        ax.set_xlabel(AXIS_LAB[axis], fontsize=7.5)
            h, l = axs[0, 0].get_legend_handles_labels()
            fig.legend(h, l, loc="upper right", fontsize=8, ncol=min(len(l), 6))
            fig.suptitle(f"{DAY:%d %b %Y}: {sheet} parameters along the {axis} axis (black = RAP 00 h analysis, ANL; "
                         f"colours = model forecasts, FCST); x = 0 is grid centre C", fontsize=10, x=0.01, ha="left")
            fig.tight_layout(rect=(0, 0, 1, 0.97))
            save(fig, f"line_{axis.lower()}_{sheet}.png", dpi=70)


def main():
    global DAY, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["profiles", "raob", "final", "gridplots"])
    ap.add_argument("--date", required=True)
    ap.add_argument("--src", default="rap")
    ap.add_argument("--points", default="")
    ap.add_argument("--grid", default="", help="LAT,LON,HALF_KM,STEP_KM")
    ap.add_argument("--transect", default="", help="LAT,LON of the transect target (needs --grid)")
    ap.add_argument("--valids", default="18,21,24,27")
    ap.add_argument("--times", default="12,24,36")
    ap.add_argument("--sites", default="KSGF,KLZK,KILX,KDVN,KTOP,KOAX,KOHX,KJAN,KLCH,KSHV")
    ap.add_argument("--prof", default="prof")
    ap.add_argument("--csv", default="")
    ap.add_argument("--out", default="pts_out")
    a = ap.parse_args()
    OUT = a.out
    os.makedirs(OUT, exist_ok=True)
    DAY = datetime.strptime(a.date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    oc.CASE.update(day=DAY)
    t0 = time.time()
    try:
        {"profiles": cmd_profiles, "raob": cmd_raob, "final": cmd_final,
         "gridplots": lambda x: gridplots(x.csv)}[a.cmd](a)
    except Exception as e:
        traceback.print_exc()
        dump(f"error_{a.cmd}.json", {"error": repr(e)})
    log(f"{a.cmd} done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
