#!/usr/bin/env python
"""obs_case.py: observation diagnosis of one convective day. CLOUD ONLY (GitHub Actions: obs_case.yml).

Pulls, for a region and day:
  raob  - upper-air soundings (IEM JSON, U. Wyoming fallback) at 12Z / 00Z (+ any 18Z/21Z/06Z specials):
          SB/ML/MU CAPE, CIN, LCL, 0-3 km and 700-500 lapse rates, 0-1/0-3/0-6 km shear, 0-500 m / 0-1 km SRH
          (Bunkers right mover), PWAT; skew-T + hodograph PNGs for key sites
  rtma  - RTMA 2.5 km hourly (noaa-rtma-pds): 2 m T/Td, 10 m wind, mixing ratio, theta-e, moisture convergence
  rap   - RAP 13 km 00 h analyses hourly (noaa-rap-pds): CAPE/CIN, SRH (RAP + own 0-500 m), shear, lapse rates,
          LCL, 850/500 winds, 500 hPa height/vorticity, MSLP low track; 2x2 mesoanalysis maps
  sfc   - IEM ASOS METARs: station plots, min-SLP station, 3-h pressure change
  hrrr  - HRRR 12Z / 06Z forecasts at the same hours (forecast vs observed / analysed)
  combo - surface-based CAPE/CIN at points from RTMA surface + RAP column above (observation-corrected parcel)
  goes  - GOES-19 ABI CONUS visible (C02) / IR (C13) images and cloudiness at points
  mrms  - MRMS 60-min rotation tracks (low/mid level) and composite reflectivity
Writes ONLY small outputs (PNG, CSV, JSON) to $POGS_OBS_OUT; no grids. Each part is independent: a failure is
recorded in summary.json and the rest still runs.
"""
import argparse
import gzip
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
import requests
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.environ.get("POGS_OBS_OUT", os.path.abspath("obs_out"))
S = requests.Session()
S.headers.update({"User-Agent": "pogs-obs-case/1.0 (research script)"})
SUMMARY = {"parts": {}, "notes": [], "points": {}}
ROWS = []  # long point table: source, valid, field, point, nearest, mean40, max40, max100
DPI = 90
KT = 1.943844

# Okabe-Ito (CVD-safe) for the three reference locations in line charts
C_TOR, C_SLGT, C_CORE = "#D55E00", "#0072B2", "#009E73"


def log(*a):
    print(f"[{datetime.now(timezone.utc):%H:%M:%S}]", *a, flush=True)


def http(url, rng=None, tries=5, timeout=120, ok404=False):
    hdr = {"Range": f"bytes={rng[0]}-{'' if rng[1] is None else rng[1]}"} if rng else {}
    last = ""
    for k in range(tries):
        try:
            r = S.get(url, headers=hdr, timeout=timeout)
            if r.status_code == 404:
                if ok404:
                    return None
                raise RuntimeError(f"404 {url}")
            if r.status_code in (200, 206):
                return r.content
            last = f"HTTP {r.status_code}"
        except RuntimeError:
            raise
        except Exception as e:  # network
            last = repr(e)
        time.sleep(2 + 4 * k)
    raise RuntimeError(f"{url}: {last}")


def s3_list(bucket, prefix):
    keys, token = [], None
    while True:
        url = f"https://{bucket}.s3.amazonaws.com/?list-type=2&prefix={prefix}"
        if token:
            url += "&continuation-token=" + requests.utils.quote(token, safe="")
        txt = http(url).decode()
        keys += re.findall(r"<Key>([^<]+)</Key>", txt)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", txt)
        if not m:
            return keys
        token = m.group(1)


# ----------------------------------------------------------------------------------------------- case setup
EMBEDDED_REPORTS = {  # fallback if SPC is unreachable (from D:/pogs_cases/2026-11-29/spc/reports_20261129.csv)
    "2026-11-29": [
        ("tornado", "2031", 37.59, -87.64, "6 NE Dixon KY"), ("tornado", "2037", 37.63, -87.54, "2 NW Sebree KY"),
        ("tornado", "2055", 37.63, -87.32, "7 NW Calhoun KY"), ("tornado", "2120", 37.72, -87.02, "2 SW Philpot KY"),
        ("wind", "1630", 35.47, -91.35, "Spriggs Mill AR"), ("wind", "1925", 34.15, -89.63, "Water Valley MS"),
        ("wind", "2015", 37.13, -88.13, "Dycusburg KY"), ("wind", "2028", 36.48, -89.70, "Portageville MO"),
        ("wind", "2046", 37.27, -87.61, "Earlington KY"), ("wind", "2110", 37.75, -87.08, "Owensboro KY"),
    ]
}
EMBEDDED_SPC = {  # 1300Z Day 1 categorical polygons (SLGT, MRGL) for 2026-11-29
    "2026-11-29": {
        "SLGT": [[-86.32, 35.36], [-85.68, 35.23], [-85.32, 34.79], [-85.25, 33.81], [-85.78, 33.26], [-87.75, 32.91],
                 [-88.36, 33.13], [-88.46, 33.89], [-87.93, 34.85], [-86.32, 35.36]],
        "MRGL": [[-85.45, 29.37], [-86.46, 30.07], [-87.77, 29.88], [-88.41, 29.86], [-89.51, 28.62], [-89.44, 30.63],
                 [-89.58, 31.99], [-90.01, 32.81], [-92.06, 35.45], [-92.02, 36.06], [-90.09, 37.27], [-85.46, 38.94],
                 [-84.71, 38.69], [-84.29, 38.35], [-83.93, 36.14], [-84.21, 35.17], [-83.92, 34.24], [-84.18, 33.31],
                 [-85.18, 32.39], [-85.52, 31.56], [-85.45, 29.37]],
    }
}

CASE = {}


def setup_case(args):
    d = datetime.strptime(args.date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    W, E, Sth, N = [float(x) for x in args.region.split(",")]
    CASE.update(day=d, W=W, E=E, S=Sth, N=N)
    CASE["pad"] = (W - 2.5, E + 2.5, Sth - 1.5, N + 3.0)  # data subset box (low may run north)
    hrs = [int(h) for h in args.hours.split()]
    CASE["plot_times"] = [d + timedelta(hours=h + (24 if h < 12 else 0)) for h in hrs]
    CASE["hourly"] = [d + timedelta(hours=h) for h in range(15, 28)]  # 15Z .. 03Z
    mt = sorted(set([t for t in CASE["plot_times"] if t.hour != 12] + [d + timedelta(hours=20)]))
    CASE["map_times"] = mt
    # reports
    reps = []
    try:
        url = f"https://www.spc.noaa.gov/climo/reports/{d:%y%m%d}_rpts_filtered.csv"
        txt = http(url, tries=3).decode("utf-8", "replace")
        kind = None
        for line in txt.splitlines():
            if line.startswith("Time,"):
                c2 = line.split(",")[1]
                kind = {"F_Scale": "tornado", "Speed": "wind", "Size": "hail"}.get(c2)
                continue
            f = line.split(",")
            if kind and len(f) >= 7:
                try:
                    reps.append((kind, f[0].zfill(4), float(f[5]), float(f[6]), f"{f[2]} {f[4]}"))
                except ValueError:
                    pass
        SUMMARY["notes"].append(f"reports from {url}: {len(reps)}")
    except Exception as e:
        SUMMARY["notes"].append(f"SPC reports fetch failed ({e}); using embedded list")
    if not reps:
        reps = EMBEDDED_REPORTS.get(args.date, [])
    R = []
    for kind, hhmm, la, lo, loc in reps:
        t = d + timedelta(hours=int(hhmm[:2]) + (24 if int(hhmm[:2]) < 12 else 0), minutes=int(hhmm[2:]))
        R.append(dict(kind=kind, time=t, lat=la, lon=lo, loc=loc))
    if getattr(args, "local_reports", False):  # keep only reports inside the padded case box (19 Dec 2026)
        W0, E0, S0, N0 = CASE["pad"]
        R = [r for r in R if W0 <= r["lon"] <= E0 and S0 <= r["lat"] <= N0]
        SUMMARY["notes"].append(f"reports kept inside the case box: {len(R)}")
    CASE["reports"] = R
    # SPC polygons
    polys = {}
    try:
        url = f"https://www.spc.noaa.gov/products/outlook/archive/{d:%Y}/day1otlk_{d:%Y%m%d}_1300_cat.lyr.geojson"
        g = json.loads(http(url, tries=3))
        for ft in g["features"]:
            lab = ft["properties"].get("LABEL")
            if lab not in ("SLGT", "MRGL", "ENH", "MDT", "HIGH"):
                continue
            geo = ft["geometry"]
            ps = geo["coordinates"] if geo["type"] == "MultiPolygon" else [geo["coordinates"]]
            polys.setdefault(lab, []).extend([p[0] for p in ps if p])
    except Exception as e:
        SUMMARY["notes"].append(f"SPC outlook fetch failed ({e}); using embedded polygons")
    if not polys and args.date in EMBEDDED_SPC:
        polys = {k: [v] for k, v in EMBEDDED_SPC[args.date].items()}
    CASE["spc"] = polys
    # points
    P = {}
    tors = [r for r in R if r["kind"] == "tornado"]
    for i, r in enumerate(tors, 1):
        P[f"TOR{i}"] = (r["lat"], r["lon"])
    if tors:
        P["TOR_MEAN"] = (float(np.mean([r["lat"] for r in tors])), float(np.mean([r["lon"] for r in tors])))
    for i, r in enumerate([r for r in R if r["kind"] != "tornado"], 1):
        P[f"{r['kind'][:3].upper()}{i}"] = (r["lat"], r["lon"])
    for lab in ("MDT", "ENH", "SLGT"):
        if lab in polys:
            pts = np.array([c for p in polys[lab] for c in p])
            P[f"{lab}_CENTROID"] = (float(pts[:, 1].mean()), float(pts[:, 0].mean()))
            CASE["spc_ref"] = f"{lab}_CENTROID"
            break
    cl, co = [float(x) for x in args.core.split(",")]
    P["AL_CORE"] = (cl, co)
    CASE["points"] = P
    SUMMARY["points"] = {k: [round(v[0], 3), round(v[1], 3)] for k, v in P.items()}
    SUMMARY["reports"] = [dict(kind=r["kind"], time=f"{r['time']:%Y-%m-%d %H%MZ}", lat=r["lat"], lon=r["lon"],
                               loc=r["loc"]) for r in R]
    CASE["low_track"] = []  # (time, lat, lon, hPa) from RAP


def ref_points():
    """Three reference locations for line charts: tornado cluster, SPC risk centroid, our Day 1 core."""
    out = []
    if "TOR_MEAN" in CASE["points"]:
        out.append(("TOR_MEAN", "Tornado reports (mean)", C_TOR))
    if CASE.get("spc_ref"):
        out.append((CASE["spc_ref"], f"SPC {CASE['spc_ref'].split('_')[0]} centroid", C_SLGT))
    out.append(("AL_CORE", "HHwx Day 1 core (central AL)", C_CORE))
    return out


# ----------------------------------------------------------------------------------------------- points
class Sampler:
    def __init__(self, lat, lon):
        self.d = {}
        for name, (pl, po) in CASE["points"].items():
            dy = (lat - pl) * 111.2
            dx = (lon - po) * 111.2 * math.cos(math.radians(pl))
            self.d[name] = np.hypot(dx, dy)

    def sample(self, arr, name):
        dist = self.d[name]
        a = np.asarray(arr, dtype=float)
        i = np.unravel_index(np.argmin(dist), dist.shape)
        if dist[i] > 30:  # point outside grid
            return [np.nan] * 4
        m40, m100 = dist <= 40, dist <= 100
        with np.errstate(all="ignore"):
            f = lambda x: float(x) if np.isfinite(x) else np.nan  # noqa: E731
            return [f(a[i]),
                    f(np.nanmean(a[m40])) if m40.any() else np.nan,
                    f(np.nanmax(a[m40])) if m40.any() and np.isfinite(a[m40]).any() else np.nan,
                    f(np.nanmax(a[m100])) if m100.any() and np.isfinite(a[m100]).any() else np.nan]

    def nearest_index(self, name):
        dist = self.d[name]
        i = np.unravel_index(np.argmin(dist), dist.shape)
        return i if dist[i] <= 30 else None


def add_rows(source, valid, fields, sampler):
    for fld, arr in fields.items():
        for name in CASE["points"]:
            v = sampler.sample(arr, name)
            ROWS.append([source, f"{valid:%Y-%m-%dT%H:%MZ}", fld, name] + [None if not np.isfinite(x) else round(x, 3)
                                                                             for x in v])


def rows_get(source, field, point, col=4):
    """time series {valid: value} from ROWS (col 4 nearest, 5 mean40, 6 max40, 7 max100)."""
    return {r[1]: r[col] for r in ROWS if r[0] == source and r[2] == field and r[3] == point}


# ----------------------------------------------------------------------------------------------- maps
_CARTO = {}


def carto():
    if not _CARTO:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        _CARTO["ccrs"], _CARTO["cfeature"] = ccrs, cfeature
        _CARTO["proj"] = ccrs.LambertConformal(central_longitude=(CASE["W"] + CASE["E"]) / 2,
                                               central_latitude=(CASE["S"] + CASE["N"]) / 2,
                                               standard_parallels=(30, 45))
        _CARTO["pc"] = ccrs.PlateCarree()
    return _CARTO


def base_ax(fig, pos):
    c = carto()
    ax = fig.add_subplot(*pos, projection=c["proj"]) if isinstance(pos, tuple) else fig.add_axes(pos, projection=c["proj"])
    ax.set_extent([CASE["W"], CASE["E"], CASE["S"], CASE["N"]], c["pc"])
    ax.add_feature(c["cfeature"].STATES.with_scale("50m"), edgecolor="#444444", linewidth=0.55, facecolor="none",
                   zorder=5)
    ax.add_feature(c["cfeature"].COASTLINE.with_scale("50m"), edgecolor="#444444", linewidth=0.6, zorder=5)
    ax.add_feature(c["cfeature"].BORDERS.with_scale("50m"), edgecolor="#444444", linewidth=0.6, zorder=5)
    return ax


def overlays(ax, valid=None, low=True, legend=False, light=False):
    c = carto()
    pc = c["pc"]
    ink = "white" if light else "black"
    for lab, ps in CASE["spc"].items():
        if lab == "MRGL":
            continue
        for p in ps:
            p = np.array(p)
            ax.plot(p[:, 0], p[:, 1], color=ink, lw=1.6, ls=(0, (5, 3)), transform=pc, zorder=8)
    for r in CASE["reports"]:
        if r["kind"] == "tornado":
            ax.plot(r["lon"], r["lat"], marker="v", ms=9, mfc="#d00000", mec=ink, mew=0.9, transform=pc, zorder=10)
        else:
            ax.plot(r["lon"], r["lat"], marker="s", ms=5, mfc="#1f5fd6" if r["kind"] == "wind" else "#18a018",
                    mec=ink, mew=0.6, transform=pc, zorder=10)
    cl, co = CASE["points"]["AL_CORE"]
    ax.plot(co, cl, marker="*", ms=15, mfc="#ffd400", mec=ink, mew=1.0, transform=pc, zorder=10)
    if low and CASE["low_track"]:
        tr = CASE["low_track"]
        ax.plot([x[2] for x in tr], [x[1] for x in tr], color=ink, lw=0.9, ls=":", transform=pc, zorder=9)
        if valid is not None:
            for t, la, lo, pr in tr:
                if t == valid:
                    ax.text(lo, la, "L", color="#d00000", fontsize=18, fontweight="bold", ha="center", va="center",
                            transform=pc, zorder=11)
    if legend:
        from matplotlib.lines import Line2D
        h = [Line2D([], [], marker="v", ls="", mfc="#d00000", mec="k", ms=9, label="Tornado report"),
             Line2D([], [], marker="s", ls="", mfc="#1f5fd6", mec="k", ms=6, label="Wind report"),
             Line2D([], [], marker="*", ls="", mfc="#ffd400", mec="k", ms=13, label="HHwx Day 1 core"),
             Line2D([], [], color="k", ls=(0, (5, 3)), lw=1.6, label="SPC 1300Z Slight"),
             Line2D([], [], color="k", ls=":", lw=1, label="Surface low track (RAP)")]
        ax.legend(handles=h, loc="lower left", fontsize=7.5, framealpha=0.85).set_zorder(20)


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log("  wrote", name, f"{os.path.getsize(path) / 1024:.0f} KB")
    SUMMARY.setdefault("pngs", []).append(name)


def subset_box():
    return CASE["pad"]


# ----------------------------------------------------------------------------------------------- GRIB
_ECC = {}


def ecc():
    if not _ECC:
        import eccodes
        eccodes.codes_grib_multi_support_on()
        _ECC["m"] = eccodes
    return _ECC["m"]


def read_idx(url):
    txt = http(url + ".idx", ok404=True)
    if txt is None:
        return None
    ents = []
    for line in txt.decode().strip().splitlines():
        f = line.split(":")
        if len(f) < 5:
            continue
        ents.append(dict(num=f[0], off=int(f[1]), var=f[3], lev=f[4], fc=f[5] if len(f) > 5 else ""))
    offs = sorted(set(e["off"] for e in ents))
    nxt = {o: (offs[i + 1] - 1 if i + 1 < len(offs) else None) for i, o in enumerate(offs)}
    for e in ents:
        e["end"] = nxt[e["off"]]
    return ents


_GEOM = {}


def _geom(h):
    E = ecc()
    g = E.codes_get
    gt = g(h, "gridType")
    try:
        ni, nj = g(h, "Ni"), g(h, "Nj")
    except Exception:
        ni, nj = g(h, "Nx"), g(h, "Ny")
    key = (gt, ni, nj, round(g(h, "latitudeOfFirstGridPointInDegrees"), 3),
           round(g(h, "longitudeOfFirstGridPointInDegrees"), 3))
    if key not in _GEOM:
        lat = E.codes_get_array(h, "latitudes").reshape(nj, ni)
        lon = E.codes_get_array(h, "longitudes").reshape(nj, ni)
        lon = np.where(lon > 180, lon - 360, lon)
        meta = dict(gridType=gt, jpos=g(h, "jScansPositively"))
        if gt == "lambert":
            meta.update(lov=g(h, "LoVInDegrees"), latin1=g(h, "Latin1InDegrees"), dx=g(h, "DxInMetres"),
                        dy=g(h, "DyInMetres"))
        W, E_, S_, N = subset_box()
        m = (lat >= S_) & (lat <= N) & (lon >= W) & (lon <= E_)
        rows, cols = np.where(m.any(axis=1))[0], np.where(m.any(axis=0))[0]
        sl = (slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1))
        meta["shape"] = (nj, ni)
        _GEOM[key] = dict(lat=lat[sl].astype(np.float32), lon=lon[sl].astype(np.float32), meta=meta, sl=sl)
    return key


def grib_fields(url, want, gap=400_000):
    """want(entry) -> field name or None. Returns {'_g': geom dict, name: subset array} or None if missing."""
    E = ecc()
    ents = read_idx(url)
    if ents is None:
        return None
    groups = {}
    for e in ents:
        groups.setdefault(e["off"], []).append(e)
    sel = sorted((o, g) for o, g in groups.items() if any(want(e) for e in g))
    if not sel:
        return {}
    spans = []  # [start, end, [(o, g)]]
    for o, g in sel:
        end = g[0]["end"]
        if spans and spans[-1][1] is not None and o <= spans[-1][1] + 1 + gap:
            spans[-1][1] = end
            spans[-1][2].append((o, g))
        else:
            spans.append([o, end, [(o, g)]])
    out = {}
    for start, end, items in spans:
        blob = http(url, rng=(start, end))
        for o, g in items:
            e_end = g[0]["end"]
            chunk = blob[o - start:(e_end - start + 1) if e_end is not None else None]
            with tempfile.NamedTemporaryFile(suffix=".grb2", delete=False) as tf:
                tf.write(chunk)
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
                            name = want(e) if e else None
                            if name and name not in out:
                                key = _geom(h)
                                G = _GEOM[key]
                                v = E.codes_get_values(h).astype(np.float32)
                                if E.codes_get(h, "bitmapPresent"):
                                    v[v == E.codes_get(h, "missingValue")] = np.nan
                                out[name] = v.reshape(G["meta"]["shape"])[G["sl"]]
                                out["_g"] = G
                                try:
                                    G["meta"]["uvgrid"] = E.codes_get(h, "uvRelativeToGrid")
                                except Exception:
                                    pass
                        finally:
                            E.codes_release(h)
                        k += 1
            finally:
                os.unlink(tmp)
    return out


def to_earth(u, v, lon, meta):
    if meta.get("gridType") != "lambert" or not meta.get("uvgrid", 1):
        return u, v
    n = math.sin(math.radians(meta["latin1"]))
    lov = meta["lov"] - 360 if meta["lov"] > 180 else meta["lov"]
    a = n * np.deg2rad(lon - lov)
    return np.cos(a) * u + np.sin(a) * v, -np.sin(a) * u + np.cos(a) * v


def k2f(k):
    return (k - 273.15) * 9 / 5 + 32


def thetae(p_hpa, t_k, td_k):
    """Bolton (1980) equivalent potential temperature (K)."""
    e = 6.112 * np.exp(17.67 * (td_k - 273.15) / (td_k - 29.65))
    r = 0.622 * e / (p_hpa - e)
    tl = 1.0 / (1.0 / (td_k - 56.0) + np.log(t_k / td_k) / 800.0) + 56.0
    return t_k * (1000.0 / p_hpa) ** (0.2854 * (1 - 0.28 * r)) * np.exp((3.376 / tl - 0.00254) * r * 1000 * (1 + 0.81 * r))


def interp_h(zagl, var, h, v0, z0):
    """Value at height h (m AGL) from a surface value v0 at z0 and level stacks (K, ny, nx), level 0 lowest."""
    if h <= z0:
        return v0.astype(np.float32).copy()
    out = np.full(v0.shape, np.nan, np.float32)
    zprev = np.full(v0.shape, z0, np.float32)
    vprev = v0.astype(np.float32).copy()
    done = np.zeros(v0.shape, bool)
    for k in range(zagl.shape[0]):
        zk, vk = zagl[k], var[k]
        valid = np.isfinite(zk) & np.isfinite(vk) & (zk > zprev)
        hit = valid & ~done & (zk >= h)
        w = (h - zprev) / np.where(valid, zk - zprev, 1.0)
        val = vprev + w * (vk - vprev)
        out[hit] = val[hit]
        done |= hit
        zprev = np.where(valid, zk, zprev)
        vprev = np.where(valid, vk, vprev)
    return out


def srh_from(us, vs, hs, cx, cy, depth):
    """SRH (m2/s2) from wind lists on heights hs (ascending), storm motion cx, cy, through depth."""
    tot = 0.0
    for i in range(len(hs) - 1):
        if hs[i + 1] > depth + 1e-6:
            break
        tot = tot + (us[i + 1] - cx) * (vs[i] - cy) - (us[i] - cx) * (vs[i + 1] - cy)
    return tot


# ----------------------------------------------------------------------------------------------- RAOB
RAOB_TABLE = {  # IEM id: (WMO, lat, lon)
    "KILX": ("74560", 40.15, -89.34), "KSGF": ("72440", 37.23, -93.40), "KLZK": ("72340", 34.83, -92.26),
    "KOHX": ("72327", 36.25, -86.56), "KBMX": ("72230", 33.17, -86.77), "KJAN": ("72235", 32.32, -90.08),
    "KSHV": ("72248", 32.45, -93.84), "KLCH": ("72240", 30.13, -93.22), "KLIX": ("72233", 30.34, -89.83),
    "KFFC": ("72215", 33.36, -84.57), "KILN": ("72426", 39.42, -83.82), "KTOP": ("72456", 39.07, -95.63),
    "KDVN": ("74455", 41.61, -90.58), "KTLH": ("72214", 30.45, -84.30), "KOUN": ("72357", 35.18, -97.44),
    "KFWD": ("72249", 32.83, -97.30), "KRNK": ("72318", 37.20, -80.41), "KGSO": ("72317", 36.10, -79.94),
    "KDTX": ("72632", 42.70, -83.47), "KPIT": ("72520", 40.53, -80.22), "KCHS": ("72208", 32.90, -80.03),
    "KMAF": ("72265", 31.95, -102.19), "KAMA": ("72363", 35.23, -101.71),
    # Plains / High Plains (19 Dec 2026, Probability of Convective Initiation: Wellfleet NE case)
    "KLBF": ("72562", 41.13, -100.68), "KDNR": ("72469", 39.77, -104.87), "KOAX": ("72558", 41.32, -96.37),
    "KDDC": ("72451", 37.76, -99.97), "KUNR": ("72662", 44.07, -103.21), "KABR": ("72659", 45.45, -98.41),
    "KRIW": ("72672", 43.06, -108.48), "KBIS": ("72764", 46.77, -100.76), "KGJT": ("72476", 39.12, -108.53),
}
ALIAS = {"KBNA": "KOHX"}
KEY_SITES = ["KILX", "KSGF", "KLZK", "KOHX", "KBMX", "KJAN"]


def iem_raob(ts, station=None):
    url = f"https://mesonet.agron.iastate.edu/json/raob.py?ts={ts:%Y%m%d%H%M}"
    if station:
        url += f"&station={station}"
    try:
        j = json.loads(http(url, tries=3, timeout=90))
    except Exception as e:
        log("  IEM raob failed", url, e)
        return []
    out = []
    for prof in j.get("profiles", []):
        rows = []
        for r in prof.get("profile", []):
            rows.append([r.get(k) for k in ("pres", "hght", "tmpc", "dwpc", "drct", "sknt")])
        if len(rows) > 10:
            out.append((ALIAS.get(prof.get("station"), prof.get("station")), rows))
    return out


def uwyo_raob(ts, wmo):
    for src in ("BUFR", "UNKNOWN", "TEMP"):
        url = (f"https://weather.uwyo.edu/wsgi/sounding?datetime={ts:%Y-%m-%d}%20{ts:%H}:00:00&id={wmo}"
               f"&src={src}&type=TEXT:CSV")
        try:
            txt = http(url, tries=2, timeout=60).decode("utf-8", "replace")
        except Exception:
            continue
        lines = [l for l in txt.splitlines() if l.strip()]
        if len(lines) < 10 or "," not in lines[0]:
            continue
        hdr = [h.strip().lower() for h in lines[0].split(",")]

        def col(*keys):
            for i, h in enumerate(hdr):
                if all(k in h for k in keys):
                    return i
            return None
        ip, iz, it, idp = col("pressure"), col("geopotential"), col("temperature"), col("dew point")
        iwd, iws = col("wind direction"), col("wind speed")
        rows = []
        for l in lines[1:]:
            f = l.split(",")

            def fv(i):
                try:
                    return float(f[i]) if i is not None and f[i].strip() != "" else None
                except ValueError:
                    return None
            ws = fv(iws)
            rows.append([fv(ip), fv(iz), fv(it), fv(idp), fv(iwd), ws * KT if ws is not None else None])
        if len(rows) > 10:
            return rows
    return None


def snd_params(rows):
    import metpy.calc as mpcalc
    from metpy.units import units
    a = np.array([[np.nan if x is None else float(x) for x in r] for r in rows], dtype=float)
    a = a[np.isfinite(a[:, 0]) & np.isfinite(a[:, 1])]
    a = a[np.argsort(-a[:, 0])]
    _, ui = np.unique(-a[:, 0], return_index=True)
    a = a[np.sort(ui)]
    th = a[np.isfinite(a[:, 2]) & np.isfinite(a[:, 3])]
    out = {}
    p, z, T, Td = th[:, 0], th[:, 1], th[:, 2], th[:, 3]
    z0 = a[0, 1]
    out["sfc_p"], out["sfc_t_f"], out["sfc_td_f"] = p[0], T[0] * 9 / 5 + 32, Td[0] * 9 / 5 + 32
    P, TT, DD = p * units.hPa, T * units.degC, Td * units.degC
    for nm, fn in (("sb", lambda: mpcalc.surface_based_cape_cin(P, TT, DD)),
                   ("ml", lambda: mpcalc.mixed_layer_cape_cin(P, TT, DD, depth=100 * units.hPa)),
                   ("mu", lambda: mpcalc.most_unstable_cape_cin(P, TT, DD))):
        try:
            cape, cin = fn()
            out[f"{nm}cape"], out[f"{nm}cin"] = float(cape.m), float(cin.m)
        except Exception as e:
            out[f"{nm}cape"] = out[f"{nm}cin"] = None
            log("   cape fail", nm, e)
    try:
        lp, _ = mpcalc.lcl(P[0], TT[0], DD[0])
        out["lcl_m"] = float(np.interp(np.log(lp.m), np.log(p[::-1]), z[::-1]) - z[0])
    except Exception:
        out["lcl_m"] = None
    try:
        out["pwat_in"] = float(mpcalc.precipitable_water(P, DD).to("inch").m)
    except Exception:
        out["pwat_in"] = None
    zagl = z - z0
    t3 = np.interp(3000, zagl, T)
    out["lr03"] = (T[0] - t3) / 3.0
    if p.min() < 500 and p.max() > 700:
        t7, t5 = np.interp(np.log(700), np.log(p[::-1]), T[::-1]), np.interp(np.log(500), np.log(p[::-1]), T[::-1])
        z7, z5 = np.interp(np.log(700), np.log(p[::-1]), z[::-1]), np.interp(np.log(500), np.log(p[::-1]), z[::-1])
        out["lr75"] = (t7 - t5) / ((z5 - z7) / 1000)
    # winds
    w = a[np.isfinite(a[:, 4]) & np.isfinite(a[:, 5])]
    if len(w) > 5:
        wz = w[:, 1] - z0
        spd = w[:, 5] / KT
        u = -spd * np.sin(np.deg2rad(w[:, 4]))
        v = -spd * np.cos(np.deg2rad(w[:, 4]))
        hs = np.arange(0, 6001, 50.0)
        uh, vh = np.interp(hs, wz, u), np.interp(hs, wz, v)
        for d in (1000, 3000, 6000):
            k = int(d / 50)
            out[f"shear0{d // 1000}_kt"] = float(np.hypot(uh[k] - uh[0], vh[k] - vh[0]) * KT)
        um, vm = uh.mean(), vh.mean()
        su = uh[(hs >= 5500)].mean() - uh[hs <= 500].mean()
        sv = vh[(hs >= 5500)].mean() - vh[hs <= 500].mean()
        sm = math.hypot(su, sv) or 1.0
        cx, cy = um + 7.5 * sv / sm, vm - 7.5 * su / sm
        out["bunkers_rm"] = [float(cx), float(cy)]
        out["srh0500"] = float(srh_from(uh, vh, hs, cx, cy, 500))
        out["srh01"] = float(srh_from(uh, vh, hs, cx, cy, 1000))
        out["srh03"] = float(srh_from(uh, vh, hs, cx, cy, 3000))
        out["_wind"] = (wz, u, v)
    out["_th"] = (p, z, T, Td)
    return out


def plot_skewt(stn, ts, prm, fname):
    import metpy.calc as mpcalc
    from metpy.plots import SkewT, Hodograph
    from metpy.units import units
    p, z, T, Td = prm["_th"]
    fig = plt.figure(figsize=(10, 7.2))
    skew = SkewT(fig, rotation=45, rect=(0.06, 0.08, 0.55, 0.85))
    skew.plot(p, T, "r", lw=2)
    skew.plot(p, Td, "g", lw=2)
    try:
        prof = mpcalc.parcel_profile(p * units.hPa, T[0] * units.degC, Td[0] * units.degC).to("degC")
        skew.plot(p, prof, "k", lw=1.2, ls="--")
        skew.shade_cape(p * units.hPa, T * units.degC, prof)
        skew.shade_cin(p * units.hPa, T * units.degC, prof, Td * units.degC)
    except Exception:
        pass
    if "_wind" in prm:
        wz, u, v = prm["_wind"]
        a_p = np.interp(wz, z - z[0], p) if len(z) > 2 else None
        if a_p is not None:
            keep = np.arange(0, len(wz), max(1, len(wz) // 40))
            skew.plot_barbs(a_p[keep], (u * KT)[keep], (v * KT)[keep], length=6)
    skew.ax.set_ylim(1050, 150)
    skew.ax.set_xlim(-30, 40)
    skew.plot_dry_adiabats(alpha=0.2)
    skew.plot_moist_adiabats(alpha=0.2)
    skew.plot_mixing_lines(alpha=0.2)
    skew.ax.set_title(f"{stn}  {ts:%d %b %Y %HZ}  (observed RAOB)", fontsize=11, loc="left")
    if "_wind" in prm:
        axh = fig.add_axes((0.64, 0.50, 0.33, 0.42))
        h = Hodograph(axh, component_range=50)
        h.add_grid(increment=10)
        wz, u, v = prm["_wind"]
        m = wz <= 9000
        h.plot_colormapped(u[m] * KT, v[m] * KT, wz[m], cmap="viridis")
        if "bunkers_rm" in prm:
            axh.plot(prm["bunkers_rm"][0] * KT, prm["bunkers_rm"][1] * KT, "ko", ms=5)
        axh.set_title("Hodograph 0-9 km (kt), dot = Bunkers RM", fontsize=8)
    f = lambda k, fmt="{:.0f}": "-" if prm.get(k) is None else fmt.format(prm[k])  # noqa: E731
    txt = (f"SBCAPE {f('sbcape')}  CIN {f('sbcin')}\nMLCAPE {f('mlcape')}  CIN {f('mlcin')}\nMUCAPE {f('mucape')}\n"
           f"LCL {f('lcl_m')} m   PWAT {f('pwat_in', '{:.2f}')} in\nLR 0-3 km {f('lr03', '{:.1f}')}  700-500 "
           f"{f('lr75', '{:.1f}')} C/km\nShear 0-1/0-3/0-6 {f('shear01_kt')}/{f('shear03_kt')}/{f('shear06_kt')} kt\n"
           f"SRH 0-500 m {f('srh0500')}  0-1 km {f('srh01')}  0-3 km {f('srh03')}\n"
           f"Sfc T/Td {f('sfc_t_f')}/{f('sfc_td_f')} F")
    fig.text(0.64, 0.08, txt, fontsize=9, family="monospace", va="bottom")
    save(fig, fname)


def part_raob():
    d = CASE["day"]
    W, E, S_, N = subset_box()
    times = [d + timedelta(hours=12), d + timedelta(hours=24)]
    specials = [d + timedelta(hours=18), d + timedelta(hours=21), d + timedelta(hours=30)]
    near = [s for s, (_, la, lo) in RAOB_TABLE.items() if W - 2 <= lo <= E + 2 and S_ - 1 <= la <= N + 2]
    got = {}
    for ts in times + specials:
        profs = iem_raob(ts)
        for stn, rows in profs:
            if stn in RAOB_TABLE and stn in near:
                got[(stn, ts)] = rows
        if ts in times:
            for stn in near:
                if (stn, ts) in got:
                    continue
                pr = iem_raob(ts, stn)
                if pr:
                    got[(stn, ts)] = pr[0][1]
                else:
                    rows = uwyo_raob(ts, RAOB_TABLE[stn][0])
                    if rows:
                        got[(stn, ts)] = rows
                        SUMMARY["notes"].append(f"RAOB {stn} {ts:%d/%HZ} from UWyo")
        log(f"  RAOB {ts:%d/%HZ}: {sum(1 for k in got if k[1] == ts)} profiles")
    table = []
    for (stn, ts), rows in sorted(got.items(), key=lambda x: (x[0][1], x[0][0])):
        try:
            prm = snd_params(rows)
        except Exception as e:
            log("  params fail", stn, ts, e)
            continue
        rec = {"station": stn, "valid": f"{ts:%Y-%m-%dT%HZ}", "lat": RAOB_TABLE[stn][1], "lon": RAOB_TABLE[stn][2],
               "special": ts.hour not in (0, 12)}
        rec.update({k: (round(v, 2) if isinstance(v, float) else v) for k, v in prm.items() if not k.startswith("_")})
        table.append(rec)
        if stn in KEY_SITES or rec["special"]:
            try:
                plot_skewt(stn[1:], ts, prm, f"raob_{stn[1:].lower()}_{ts:%d%H}z.png")
            except Exception as e:
                log("  skewt fail", stn, e)
    with open(os.path.join(OUT, "raob_params.json"), "w") as f:
        json.dump(table, f, indent=1)
    import csv
    keys = ["station", "valid", "lat", "lon", "special", "sbcape", "sbcin", "mlcape", "mlcin", "mucape", "lcl_m",
            "lr03", "lr75", "shear01_kt", "shear03_kt", "shear06_kt", "srh0500", "srh01", "srh03", "pwat_in",
            "sfc_t_f", "sfc_td_f"]
    with open(os.path.join(OUT, "raob_params.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(keys)
        for r in table:
            wr.writerow([r.get(k) for k in keys])
    SUMMARY["parts"]["raob"]["n_profiles"] = len(table)
    SUMMARY["parts"]["raob"]["specials"] = [f"{r['station']} {r['valid']}" for r in table if r["special"]]
    # RAOB map of key parameters at 12Z and 00Z
    for ts in times:
        recs = [r for r in table if r["valid"] == f"{ts:%Y-%m-%dT%HZ}"]
        if not recs:
            continue
        fig = plt.figure(figsize=(10, 7.6))
        ax = base_ax(fig, (1, 1, 1))
        pc = carto()["pc"]
        for r in recs:
            f = lambda k: "-" if r.get(k) is None else f"{r[k]:.0f}"  # noqa: E731
            ax.plot(r["lon"], r["lat"], "ko", ms=4, transform=pc, zorder=12)
            ax.text(r["lon"] + 0.15, r["lat"] + 0.1,
                    f"{r['station'][1:]}\nMU {f('mucape')} SB {f('sbcape')}\nSRH1 {f('srh01')} LR03 "
                    f"{'-' if r.get('lr03') is None else round(r['lr03'], 1)}\nLR75 "
                    f"{'-' if r.get('lr75') is None else round(r['lr75'], 1)} S06 {f('shear06_kt')}",
                    fontsize=7, transform=pc, zorder=12,
                    bbox=dict(fc="white", ec="0.6", alpha=0.85, pad=1.5))
        overlays(ax, legend=True, low=False)
        ax.set_title(f"Observed soundings {ts:%d %b %HZ}: MUCAPE/SBCAPE (J/kg), 0-1 km SRH (m2/s2), "
                     f"0-3 km and 700-500 lapse rates (C/km), 0-6 km shear (kt)", fontsize=9, loc="left")
        save(fig, f"raob_map_{ts:%d%H}z.png")


# ----------------------------------------------------------------------------------------------- RTMA
RT = {}


def rtma_url(t):
    return f"https://noaa-rtma-pds.s3.amazonaws.com/rtma2p5.{t:%Y%m%d}/rtma2p5.t{t:%H}z.2dvaranl_ndfd.grb2_wexp"


RTMA_WANT = {("TMP", "2 m above ground"): "t2", ("DPT", "2 m above ground"): "td2", ("UGRD", "10 m above ground"): "u10",
             ("VGRD", "10 m above ground"): "v10", ("PRES", "surface"): "ps", ("SPFH", "2 m above ground"): "q2",
             ("TCDC", "entire atmosphere (considered as a single layer)"): "tcdc"}


def part_rtma():
    from scipy.ndimage import gaussian_filter

    def one(t):
        f = grib_fields(rtma_url(t), lambda e: RTMA_WANT.get((e["var"], e["lev"])))
        return t, f

    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(one, CASE["hourly"]))
    n = 0
    for t, f in res:
        if not f or "td2" not in f:
            log("  RTMA missing", t)
            continue
        n += 1
        G = f["_g"]
        meta = G["meta"]
        q = f["q2"]
        w = q / (1 - q) * 1000.0
        te = thetae(f["ps"] / 100.0, f["t2"], f["td2"])
        dx, dy = meta.get("dx", 2539.703), meta.get("dy", 2539.703)
        qs = gaussian_filter(np.nan_to_num(w), 4)
        us, vs = gaussian_filter(np.nan_to_num(f["u10"]), 4), gaussian_filter(np.nan_to_num(f["v10"]), 4)
        sgn = 1.0 if meta.get("jpos", 1) == 1 else -1.0
        div = np.gradient(qs * us, dx, axis=1) + sgn * np.gradient(qs * vs, dy, axis=0)
        mc = -div * 3600.0  # g/kg per hour
        ue, ve = to_earth(f["u10"], f["v10"], G["lon"], meta)
        D = dict(t_f=k2f(f["t2"]), td_f=k2f(f["td2"]), w=w, thetae=te, mc=mc, tcdc=f.get("tcdc"),
                 u=ue, v=ve, ps=f["ps"] / 100.0, lat=G["lat"], lon=G["lon"])
        RT[t] = D
        sm = RT.get("_sampler") or Sampler(G["lat"], G["lon"])
        RT["_sampler"] = sm
        add_rows("RTMA", t, {k: D[k] for k in ("t_f", "td_f", "w", "thetae", "mc", "tcdc", "ps") if D[k] is not None}
                 | {"wspd_kt": np.hypot(ue, ve) * KT,
                    "wdir": (np.degrees(np.arctan2(-ue, -ve)) + 360) % 360}, sm)
    SUMMARY["parts"]["rtma"]["hours"] = n
    # warm-front / moisture-boundary proxy along the tornado-cluster longitude
    if "TOR_MEAN" in CASE["points"]:
        la0, lo0 = CASE["points"]["TOR_MEAN"]
        wf = {}
        for t in CASE["hourly"]:
            if t not in RT:
                continue
            D = RT[t]
            col = np.abs(D["lon"] - lo0) < 0.03
            rec = {}
            for thr in (55, 60, 62):
                m = col & (D["td_f"] >= thr)
                rec[f"td{thr}_north_lat"] = round(float(D["lat"][m].max()), 2) if m.any() else None
            wf[f"{t:%d/%HZ}"] = rec
        SUMMARY["moisture_boundary_at_tor_lon"] = {"lon": round(lo0, 2), "by_hour": wf}
    for t in CASE["map_times"]:
        if t in RT:
            try:
                map_rtma(t)
            except Exception as e:
                log("  rtma map fail", t, e)
                traceback.print_exc()


def thin_idx(shape, step):
    return (slice(step // 2, None, step), slice(step // 2, None, step))


def map_rtma(t):
    c = carto()
    pc = c["pc"]
    D = RT[t]
    fig = plt.figure(figsize=(17, 6.8))
    ax1 = base_ax(fig, (1, 2, 1))
    lv = np.arange(30, 74, 2)
    cf = ax1.contourf(D["lon"], D["lat"], D["td_f"], lv, cmap="BrBG", extend="both", transform=pc)
    plt.colorbar(cf, ax=ax1, shrink=0.75, pad=0.01, label="2 m dewpoint (F)")
    cs = ax1.contour(D["lon"], D["lat"], D["thetae"], np.arange(290, 350, 4), colors="0.15", linewidths=0.5,
                     transform=pc)
    ax1.clabel(cs, fontsize=6, fmt="%d")
    ax1.contour(D["lon"], D["lat"], D["td_f"], [60], colors="#7a0177", linewidths=2.0, transform=pc)
    sl = thin_idx(D["u"].shape, 22)
    ax1.barbs(D["lon"][sl], D["lat"][sl], (D["u"] * KT)[sl], (D["v"] * KT)[sl], length=5, linewidth=0.5,
              transform=pc, zorder=7)
    overlays(ax1, t, legend=True)
    ax1.set_title(f"RTMA {t:%d %b %HZ} (observed analysis): 2 m Td (fill), 60F Td (purple), theta-e (K), 10 m wind (kt)",
                  fontsize=9, loc="left")
    ax2 = base_ax(fig, (1, 2, 2))
    lv2 = [-6, -4, -2, -1, -0.5, 0.5, 1, 2, 4, 6]
    cf2 = ax2.contourf(D["lon"], D["lat"], D["mc"], lv2, cmap="RdBu_r", extend="both", transform=pc)
    plt.colorbar(cf2, ax=ax2, shrink=0.75, pad=0.01, label="moisture flux convergence (g/kg per h), red = convergence")
    cs2 = ax2.contour(D["lon"], D["lat"], D["w"], np.arange(4, 18, 2), colors="#1b7837", linewidths=0.6, transform=pc)
    ax2.clabel(cs2, fontsize=6, fmt="%d")
    overlays(ax2, t)
    ax2.set_title(f"RTMA {t:%HZ}: surface moisture flux convergence, mixing ratio (g/kg, green)", fontsize=9,
                  loc="left")
    save(fig, f"rtma_{t:%d%H}z.png")


# ----------------------------------------------------------------------------------------------- RAP
RAPD = {}
COLS = {}
RAP_P = list(range(1000, 99, -25))
RAP_SINGLE = {("CAPE", "surface"): "sbcape", ("CIN", "surface"): "sbcin", ("CAPE", "90-0 mb above ground"): "mlcape",
              ("CIN", "90-0 mb above ground"): "mlcin", ("CAPE", "255-0 mb above ground"): "mucape",
              ("CAPE", "0-3000 m above ground"): "cape03", ("HLCY", "1000-0 m above ground"): "srh01",
              ("HLCY", "3000-0 m above ground"): "srh03", ("USTM", "0-6000 m above ground"): "ustm",
              ("VSTM", "0-6000 m above ground"): "vstm", ("VUCSH", "0-6000 m above ground"): "ushr6",
              ("VVCSH", "0-6000 m above ground"): "vshr6", ("HGT", "surface"): "hsfc", ("PRES", "surface"): "psfc",
              ("TMP", "2 m above ground"): "t2", ("DPT", "2 m above ground"): "td2",
              ("UGRD", "10 m above ground"): "u10", ("VGRD", "10 m above ground"): "v10",
              ("MSLMA", "mean sea level"): "mslp", ("PWAT", "entire atmosphere (considered as a single layer)"): "pwat",
              ("ABSV", "500 mb"): "absv500", ("LCDC", "low cloud layer"): "lcdc", ("TCDC", "entire atmosphere"): "tcdc",
              ("REFC", "entire atmosphere"): "refc", ("HPBL", "surface"): "hpbl"}
for _p in RAP_P:
    for _v, _k in (("HGT", "z"), ("TMP", "t"), ("RH", "rh"), ("UGRD", "u"), ("VGRD", "v")):
        RAP_SINGLE[(_v, f"{_p} mb")] = f"{_k}{_p}"


def rap_url(t, fh=0):
    return f"https://noaa-rap-pds.s3.amazonaws.com/rap.{t:%Y%m%d}/rap.t{t:%H}z.awp130pgrbf{fh:02d}.grib2"


def rap_derive(f):
    G = f["_g"]
    lev = [p for p in RAP_P if f"z{p}" in f and f"t{p}" in f]
    Z = np.stack([f[f"z{p}"] for p in lev])
    T = np.stack([f[f"t{p}"] for p in lev])
    U = np.stack([f[f"u{p}"] for p in lev])
    V = np.stack([f[f"v{p}"] for p in lev])
    zagl = Z - f["hsfc"][None]
    below = (np.array(lev)[:, None, None] * 100.0 > f["psfc"][None] - 100.0)
    zagl = np.where(below, np.nan, zagl)
    t3 = interp_h(zagl, T, 3000, f["t2"], 2)
    D = {}
    D["sbcape"], D["sbcin"], D["mlcape"], D["mlcin"] = f["sbcape"], f["sbcin"], f["mlcape"], f["mlcin"]
    D["mucape"], D["cape03"] = f.get("mucape"), f.get("cape03")
    D["srh01"], D["srh03"] = f["srh01"], f["srh03"]
    D["lr03"] = (f["t2"] - t3) / 3.0
    D["lr75"] = (f["t700"] - f["t500"]) / ((f["z500"] - f["z700"]) / 1000.0)
    D["lcl_m"] = 125.0 * (f["t2"] - f["td2"])
    D["t_f"], D["td_f"] = k2f(f["t2"]), k2f(f["td2"])
    hs = list(np.arange(0, 1001, 50.0)) + list(np.arange(1100, 3001, 100.0))
    uh = [interp_h(zagl, U, h, f["u10"], 10) for h in hs]
    vh = [interp_h(zagl, V, h, f["v10"], 10) for h in hs]
    cx, cy = f["ustm"], f["vstm"]
    D["srh0500c"] = srh_from(uh, vh, hs, cx, cy, 500)
    D["srh01c"] = srh_from(uh, vh, hs, cx, cy, 1000)
    i1 = hs.index(1000.0)
    D["shear01"] = np.hypot(uh[i1] - uh[0], vh[i1] - vh[0]) * KT
    D["shear06"] = np.hypot(f["ushr6"], f["vshr6"]) * KT
    D["pwat_in"] = f["pwat"] / 25.4
    D["mslp"] = f["mslp"] / 100.0
    D["lcdc"], D["tcdc"], D["hpbl"] = f.get("lcdc"), f.get("tcdc"), f.get("hpbl")
    D["absv500"] = f["absv500"] * 1e5
    D["z500"] = f["z500"] / 10.0
    meta, lon = G["meta"], G["lon"]
    for k in ("850", "500"):
        D[f"u{k}"], D[f"v{k}"] = to_earth(f[f"u{k}"], f[f"v{k}"], lon, meta)
    D["u10"], D["v10"] = to_earth(f["u10"], f["v10"], lon, meta)
    D["ushr6e"], D["vshr6e"] = to_earth(f["ushr6"], f["vshr6"], lon, meta)
    D["lat"], D["lon"] = G["lat"], lon
    D["_lev"], D["_Z"], D["_T"], D["_RH"] = lev, Z, T, np.stack([f.get(f"rh{p}", np.full_like(T[0], np.nan)) for p in lev])
    D["_hsfc"], D["_psfc"] = f["hsfc"], f["psfc"]
    return D


def find_low(lat, lon, mslp):
    from scipy.ndimage import gaussian_filter
    W, E, S_, N = subset_box()
    sm = gaussian_filter(np.where(np.isfinite(mslp), mslp, np.nanmean(mslp)), 2)
    m = (lat > S_ + 0.5) & (lat < N - 0.5) & (lon > W + 0.5) & (lon < E - 0.5)
    sm = np.where(m, sm, np.inf)
    i = np.unravel_index(np.argmin(sm), sm.shape)
    return float(lat[i]), float(lon[i]), float(mslp[i])


def part_rap():
    def one(t):
        try:
            return t, grib_fields(rap_url(t), lambda e: RAP_SINGLE.get((e["var"], e["lev"])) if e["fc"] == "anl" else None)
        except Exception as e:
            log("  RAP fetch fail", t, e)
            return t, None

    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(one, CASE["hourly"]))
    n = 0
    corr = []
    for t, f in res:
        if not f or "sbcape" not in f:
            log("  RAP missing", t)
            continue
        try:
            D = rap_derive(f)
        except Exception as e:
            log("  RAP derive fail", t, e)
            traceback.print_exc()
            continue
        n += 1
        RAPD[t] = D
        sm = Sampler(D["lat"], D["lon"])
        RAPD["_sampler"] = sm
        flds = {k: D[k] for k in ("sbcape", "sbcin", "mlcape", "mlcin", "mucape", "cape03", "srh01", "srh03",
                                  "srh0500c", "srh01c", "shear01", "shear06", "lr03", "lr75", "lcl_m", "t_f", "td_f",
                                  "pwat_in", "mslp", "lcdc", "tcdc", "hpbl", "absv500") if D.get(k) is not None}
        add_rows("RAP", t, flds, sm)
        la, lo, pr = find_low(D["lat"], D["lon"], D["mslp"])
        CASE["low_track"].append((t, la, lo, pr))
        ok = np.isfinite(D["srh01"]) & np.isfinite(D["srh01c"])
        if ok.sum() > 100:
            corr.append(float(np.corrcoef(D["srh01"][ok], D["srh01c"][ok])[0, 1]))
        # columns at points for the combo part
        COLS[t] = {}
        for name in CASE["points"]:
            ij = sm.nearest_index(name)
            if ij is None:
                continue
            COLS[t][name] = dict(p=np.array(D["_lev"], float), z=D["_Z"][(slice(None),) + ij],
                                 t=D["_T"][(slice(None),) + ij], rh=D["_RH"][(slice(None),) + ij],
                                 hsfc=float(D["_hsfc"][ij]), psfc=float(D["_psfc"][ij]) / 100.0)
    SUMMARY["parts"]["rap"]["hours"] = n
    SUMMARY["parts"]["rap"]["own_srh01_vs_rap_hlcy_corr"] = corr
    SUMMARY["low_track_rap"] = [dict(valid=f"{t:%d/%HZ}", lat=round(a, 2), lon=round(b, 2), mslp=round(c, 1))
                                for t, a, b, c in CASE["low_track"]]
    if "TOR_MEAN" in CASE["points"]:
        la0, lo0 = CASE["points"]["TOR_MEAN"]
        for rec in SUMMARY["low_track_rap"]:
            rec["dist_to_tor_mean_km"] = round(math.hypot((rec["lat"] - la0) * 111.2,
                                                          (rec["lon"] - lo0) * 111.2 * math.cos(math.radians(la0))))
    for t in CASE["map_times"]:
        if t in RAPD:
            try:
                map_rap(t)
            except Exception as e:
                log("  rap map fail", t, e)
                traceback.print_exc()


def map_rap(t):
    c = carto()
    pc = c["pc"]
    D = RAPD[t]
    la, lo = D["lat"], D["lon"]
    fig = plt.figure(figsize=(17, 13))
    # a) SBCAPE + MLCIN + MSLP
    ax = base_ax(fig, (2, 2, 1))
    cf = ax.contourf(lo, la, D["sbcape"], [25, 50, 100, 250, 500, 750, 1000, 1500, 2000, 3000], cmap="YlOrRd",
                     extend="max", transform=pc)
    plt.colorbar(cf, ax=ax, shrink=0.75, pad=0.01, label="SBCAPE (J/kg)")
    cs = ax.contour(lo, la, D["mlcin"], [-100, -50, -25], colors=["#08306b", "#2171b5", "#6baed6"], linewidths=1.0,
                    linestyles="--", transform=pc)
    ax.clabel(cs, fontsize=6, fmt="%d")
    cs = ax.contour(lo, la, D["mslp"], np.arange(960, 1040, 2), colors="0.35", linewidths=0.6, transform=pc)
    ax.clabel(cs, fontsize=6, fmt="%d")
    overlays(ax, t, legend=True)
    ax.set_title(f"RAP 00 h {t:%d %b %HZ}: SBCAPE, MLCIN (blue dashed -25/-50/-100), MSLP (hPa)", fontsize=9, loc="left")
    # b) SRH 0-1 km + 0-6 km shear + 0-500 m SRH
    ax = base_ax(fig, (2, 2, 2))
    cf = ax.contourf(lo, la, D["srh01"], [50, 100, 150, 200, 250, 300, 400, 500, 600], cmap="PuRd", extend="max",
                     transform=pc)
    plt.colorbar(cf, ax=ax, shrink=0.75, pad=0.01, label="0-1 km SRH (m2/s2, RAP)")
    cs = ax.contour(lo, la, D["srh0500c"], [100, 200, 300], colors="k", linewidths=0.8, transform=pc)
    ax.clabel(cs, fontsize=6, fmt="%d")
    sl = thin_idx(la.shape, 5)
    ax.barbs(lo[sl], la[sl], (D["ushr6e"] * KT)[sl], (D["vshr6e"] * KT)[sl], length=5, linewidth=0.5, transform=pc,
             color="#333333", zorder=7)
    overlays(ax, t)
    ax.set_title(f"0-1 km SRH (fill), 0-500 m SRH (black, computed), 0-6 km shear (kt)", fontsize=9, loc="left")
    # c) lapse rates + LCL
    ax = base_ax(fig, (2, 2, 3))
    cf = ax.contourf(lo, la, D["lr03"], np.arange(4.0, 9.6, 0.5), cmap="OrRd", extend="both", transform=pc)
    plt.colorbar(cf, ax=ax, shrink=0.75, pad=0.01, label="0-3 km lapse rate (C/km)")
    cs = ax.contour(lo, la, D["lcl_m"], [500, 1000, 1500], colors=["#006d2c", "#41ab5d", "#a1d99b"], linewidths=1.0,
                    transform=pc)
    ax.clabel(cs, fontsize=6, fmt="%d")
    cs = ax.contour(lo, la, D["lr75"], [6.5, 7.0, 7.5], colors="#54278f", linewidths=0.8, linestyles="-.", transform=pc)
    ax.clabel(cs, fontsize=6, fmt="%.1f")
    overlays(ax, t)
    ax.set_title("0-3 km lapse rate (fill), LCL (m, green), 700-500 lapse rate (purple)", fontsize=9, loc="left")
    # d) 500 hPa
    ax = base_ax(fig, (2, 2, 4))
    cf = ax.contourf(lo, la, D["absv500"], [12, 16, 20, 24, 28, 32, 40], cmap="YlOrBr", extend="max", transform=pc)
    plt.colorbar(cf, ax=ax, shrink=0.75, pad=0.01, label="500 hPa abs. vorticity (1e-5 /s)")
    cs = ax.contour(lo, la, D["z500"], np.arange(480, 600, 6), colors="k", linewidths=0.9, transform=pc)
    ax.clabel(cs, fontsize=6, fmt="%d")
    ax.barbs(lo[sl], la[sl], (D["u850"] * KT)[sl], (D["v850"] * KT)[sl], length=5, linewidth=0.5, transform=pc,
             color="#1f5fd6", zorder=7)
    overlays(ax, t)
    ax.set_title("500 hPa height (dam) and vorticity; 850 hPa wind (kt, blue)", fontsize=9, loc="left")
    save(fig, f"rap_meso_{t:%d%H}z.png")


# ----------------------------------------------------------------------------------------------- surface
SFC_STATES = ["AL", "AR", "FL", "GA", "IL", "IN", "KS", "KY", "LA", "MO", "MS", "NC", "OH", "OK", "SC", "TN", "TX",
              "WV", "IA", "MI", "VA"]


def part_sfc():
    import pandas as pd
    W, E, S_, N = subset_box()
    stations = {}
    for st in SFC_STATES:
        try:
            g = json.loads(http(f"https://mesonet.agron.iastate.edu/geojson/network/{st}_ASOS.geojson", tries=3))
        except Exception as e:
            log("  network fail", st, e)
            continue
        for ft in g.get("features", []):
            lo, la = ft["geometry"]["coordinates"][:2]
            if W <= lo <= E and S_ <= la <= N:
                stations[ft.get("id") or ft["properties"].get("sid")] = (la, lo)
    ids = [s for s in stations if s]
    log(f"  {len(ids)} ASOS stations in box")
    d = CASE["day"]
    t0, t1 = d + timedelta(hours=9), d + timedelta(hours=28)
    frames = []
    failed = 0
    for i in range(0, len(ids), 120):
        chunk = ids[i:i + 120]
        time.sleep(3)
        got = False
        params = [("station", s) for s in chunk] + [("data", x) for x in ("tmpf", "dwpf", "drct", "sknt", "gust",
                                                                            "mslp", "alti", "wxcodes")]
        params += [("year1", t0.year), ("month1", t0.month), ("day1", t0.day), ("hour1", t0.hour), ("minute1", 0),
                   ("year2", t1.year), ("month2", t1.month), ("day2", t1.day), ("hour2", t1.hour), ("minute2", 0),
                   ("tz", "Etc/UTC"), ("format", "onlycomma"), ("latlon", "yes"), ("missing", "empty"),
                   ("trace", "empty"), ("report_type", 3), ("report_type", 4)]
        for k in range(4):
            try:
                r = S.get("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py", params=params, timeout=300)
                if r.status_code == 200 and r.text.startswith("station"):
                    from io import StringIO
                    frames.append(pd.read_csv(StringIO(r.text)))
                    got = True
                    break
                log("  asos status", r.status_code, r.text[:200])
            except Exception as e:
                log("  asos fail", e)
            time.sleep(15 + 20 * k)
        failed += 0 if got else 1
    if not frames:
        raise RuntimeError("no ASOS data")
    df = pd.concat(frames, ignore_index=True)
    df["valid"] = pd.to_datetime(df["valid"], utc=True)
    for c in ("tmpf", "dwpf", "drct", "sknt", "gust", "mslp", "alti", "lat", "lon"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.to_csv(os.path.join(OUT, "sfc_metars.csv.gz"), index=False, compression="gzip")
    SUMMARY["parts"]["sfc"]["n_obs"] = int(len(df))
    SUMMARY["parts"]["sfc"]["n_stations"] = int(df["station"].nunique())
    SUMMARY["parts"]["sfc"]["failed_chunks"] = failed

    def at(t):
        lo_, hi_ = pd.Timestamp(t - timedelta(minutes=20)), pd.Timestamp(t + timedelta(minutes=10))
        s = df[(df["valid"] >= lo_) & (df["valid"] <= hi_)].copy()
        s["dt"] = (s["valid"] - pd.Timestamp(t - timedelta(minutes=7))).abs()
        s = s.sort_values("dt").groupby("station").first().reset_index()
        if t in RAPD and len(s):  # QC: drop SLP > 4 hPa from the RAP analysis (bad barometers)
            from scipy.spatial import cKDTree
            A = RAPD[t]
            tr = cKDTree(np.c_[A["lat"].ravel(), A["lon"].ravel()])
            _, ii = tr.query(np.c_[s["lat"].values, s["lon"].values])
            bad = np.abs(s["mslp"].values - A["mslp"].ravel()[ii]) > 4.0
            s.loc[bad, "mslp"] = np.nan
            SUMMARY.setdefault("sfc_slp_qc_dropped", {})[f"{t:%d/%HZ}"] = int(bad.sum())
        return s

    hourly = {}
    for t in sorted(set(CASE["hourly"] + CASE["plot_times"])):
        hourly[t] = at(t)
    # minimum SLP station by hour, max 3-h falls
    lows = []
    for t, s in hourly.items():
        ss = s[np.isfinite(s["mslp"])]
        if len(ss):
            r = ss.loc[ss["mslp"].idxmin()]
            rec = dict(valid=f"{t:%d/%HZ}", station=r["station"], lat=round(r["lat"], 2), lon=round(r["lon"], 2),
                       mslp=float(r["mslp"]))
            t3 = t - timedelta(hours=3)
            if t3 in hourly:
                m = ss.merge(hourly[t3][["station", "mslp"]], on="station", suffixes=("", "_3h"))
                m["dp"] = m["mslp"] - m["mslp_3h"]
                m = m[np.isfinite(m["dp"])]
                if len(m):
                    q = m.loc[m["dp"].idxmin()]
                    rec.update(max_3h_fall_station=q["station"], max_3h_fall=round(float(q["dp"]), 1),
                               fall_lat=round(q["lat"], 2), fall_lon=round(q["lon"], 2))
            lows.append(rec)
    SUMMARY["sfc_min_slp"] = lows
    for t in CASE["plot_times"]:
        try:
            plot_stations(t, hourly[t], hourly.get(t - timedelta(hours=3)))
        except Exception as e:
            log("  station plot fail", t, e)
            traceback.print_exc()


def plot_stations(t, s, s3):
    from metpy.calc import reduce_point_density
    c = carto()
    pc, proj = c["pc"], c["proj"]
    s = s[(s["lon"] >= CASE["W"] - 0.3) & (s["lon"] <= CASE["E"] + 0.3) & (s["lat"] >= CASE["S"] - 0.3) &
          (s["lat"] <= CASE["N"] + 0.3)].copy()
    xy = proj.transform_points(pc, s["lon"].values, s["lat"].values)[:, :2]
    s = s[reduce_point_density(xy, 55000.0)]
    fig = plt.figure(figsize=(12, 9.2))
    ax = base_ax(fig, (1, 1, 1))
    # analysis lines (RTMA Td, RAP MSLP) behind the plots
    if t in RT:
        D = RT[t]
        cs = ax.contour(D["lon"], D["lat"], D["td_f"], [50, 55, 60, 65], colors=["#a1d99b", "#41ab5d", "#006d2c", "#00441b"],
                        linewidths=[0.8, 1.0, 1.8, 1.0], transform=pc, zorder=3)
        ax.clabel(cs, fontsize=7, fmt="%dF")
    if t in RAPD:
        D = RAPD[t]
        cs = ax.contour(D["lon"], D["lat"], D["mslp"], np.arange(960, 1040, 2), colors="0.45", linewidths=0.6,
                        transform=pc, zorder=3)
        ax.clabel(cs, fontsize=6, fmt="%d")
    if s3 is not None:
        m = s.merge(s3[["station", "mslp"]], on="station", suffixes=("", "_3h"))
        m = m[np.isfinite(m["mslp"]) & np.isfinite(m["mslp_3h"])]
        if len(m) > 20:
            from scipy.interpolate import griddata
            gx, gy = np.meshgrid(np.linspace(CASE["W"], CASE["E"], 120), np.linspace(CASE["S"], CASE["N"], 100))
            gz = griddata((m["lon"], m["lat"]), m["mslp"] - m["mslp_3h"], (gx, gy), method="linear")
            cs = ax.contour(gx, gy, gz, [-5, -4, -3, -2], colors="#6a00a8", linewidths=0.9, linestyles="--",
                            transform=pc, zorder=4)
            ax.clabel(cs, fontsize=6, fmt="%d")
    tr = pc._as_mpl_transform(ax)  # metpy StationPlot text is broken with this matplotlib; plain annotations
    for _, r in s.iterrows():
        for val, off, ha, va, col, fmt in ((r["tmpf"], (-4, 2), "right", "bottom", "#c00000", "{:.0f}"),
                                           (r["dwpf"], (-4, -2), "right", "top", "#007000", "{:.0f}"),
                                           (r["mslp"], (4, 2), "left", "bottom", "#333333", None)):
            if not np.isfinite(val):
                continue
            txt = format(10 * val, ".0f")[-3:] if fmt is None else fmt.format(val)
            ax.annotate(txt, (r["lon"], r["lat"]), xycoords=tr, xytext=off, textcoords="offset points", ha=ha,
                        va=va, fontsize=6.5, color=col, zorder=9, annotation_clip=True)
    ax.plot(s["lon"].values, s["lat"].values, "o", ms=1.8, color="k", transform=pc, zorder=9)
    spd = s["sknt"].values
    dr = np.deg2rad(s["drct"].values)
    ax.barbs(s["lon"].values, s["lat"].values, -spd * np.sin(dr), -spd * np.cos(dr), length=5.5, linewidth=0.6,
             transform=pc, zorder=9)
    overlays(ax, t, legend=True)
    ax.set_title(f"METARs {t:%d %b %Y %H%MZ} (observed): T/Td (F), SLP, wind (kt); RTMA Td 50-65F (green), "
                 f"RAP MSLP (gray), 3-h pressure change (purple dashed, hPa)", fontsize=9, loc="left")
    save(fig, f"sfc_{t:%d%H}z.png")


# ----------------------------------------------------------------------------------------------- HRRR
HRRR = {}
HRRR_WANT = {("CAPE", "surface"): "sbcape", ("CIN", "surface"): "sbcin", ("CAPE", "90-0 mb above ground"): "mlcape",
             ("CIN", "90-0 mb above ground"): "mlcin", ("HLCY", "1000-0 m above ground"): "srh01",
             ("HLCY", "3000-0 m above ground"): "srh03", ("TMP", "2 m above ground"): "t2",
             ("DPT", "2 m above ground"): "td2", ("MSLMA", "mean sea level"): "mslp",
             ("VUCSH", "0-6000 m above ground"): "ushr6", ("VVCSH", "0-6000 m above ground"): "vshr6",
             ("REFC", "entire atmosphere"): "refc"}


def part_hrrr():
    d = CASE["day"]
    jobs = []
    for init_h in (6, 12):
        init = d + timedelta(hours=init_h)
        for t in CASE["hourly"]:
            fh = int((t - init).total_seconds() // 3600)
            if 1 <= fh <= 48:
                jobs.append((init, fh, t))

    def one(j):
        init, fh, t = j
        url = f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{init:%Y%m%d}/conus/hrrr.t{init:%H}z.wrfsfcf{fh:02d}.grib2"
        try:
            f = grib_fields(url, lambda e: HRRR_WANT.get((e["var"], e["lev"])) if re.fullmatch(r"\d+ hour fcst", e["fc"]) else None)
        except Exception as e:
            log("  HRRR fail", url, e)
            f = None
        return j, f

    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(one, jobs))
    n = 0
    for (init, fh, t), f in res:
        if not f or "sbcape" not in f:
            continue
        n += 1
        G = f["_g"]
        D = dict(sbcape=f["sbcape"], sbcin=f["sbcin"], mlcape=f.get("mlcape"), mlcin=f.get("mlcin"), srh01=f["srh01"],
                 srh03=f["srh03"], t_f=k2f(f["t2"]), td_f=k2f(f["td2"]), mslp=f["mslp"] / 100.0,
                 shear06=np.hypot(f["ushr6"], f["vshr6"]) * KT, refc=f.get("refc"), lat=G["lat"], lon=G["lon"])
        HRRR[(init.hour, t)] = D
        sm = HRRR.get(("_s", init.hour)) or Sampler(G["lat"], G["lon"])
        HRRR[("_s", init.hour)] = sm
        add_rows(f"HRRR{init:%H}z", t, {k: v for k, v in D.items() if k not in ("lat", "lon") and v is not None}, sm)
    SUMMARY["parts"]["hrrr"]["fields"] = n
    for t in CASE["map_times"]:
        if (12, t) in HRRR and t in RT and t in RAPD:
            try:
                map_hrrr_vs_obs(t)
            except Exception as e:
                log("  hrrr map fail", t, e)
                traceback.print_exc()


def _nn(src_lat, src_lon, dst_lat, dst_lon, vals):
    from scipy.spatial import cKDTree
    k = math.cos(math.radians((CASE["S"] + CASE["N"]) / 2))
    tr = cKDTree(np.c_[src_lat.ravel(), src_lon.ravel() * k])
    _, i = tr.query(np.c_[dst_lat.ravel(), dst_lon.ravel() * k])
    return vals.ravel()[i].reshape(dst_lat.shape)


def map_hrrr_vs_obs(t):
    c = carto()
    pc = c["pc"]
    H, R, A = HRRR[(12, t)], RT[t], RAPD[t]
    st = 3  # thin RTMA for speed
    rl, ro = R["lat"][::st, ::st], R["lon"][::st, ::st]
    dtd = _nn(H["lat"], H["lon"], rl, ro, H["td_f"]) - R["td_f"][::st, ::st]
    dt = _nn(H["lat"], H["lon"], rl, ro, H["t_f"]) - R["t_f"][::st, ::st]
    dcape = _nn(H["lat"], H["lon"], A["lat"], A["lon"], H["sbcape"]) - A["sbcape"]
    fh = int((t - (CASE["day"] + timedelta(hours=12))).total_seconds() // 3600)
    fig = plt.figure(figsize=(20, 6.6))
    for k, (lo, la, val, lv, lab) in enumerate((
            (ro, rl, dtd, [-10, -8, -6, -4, -2, -1, 1, 2, 4, 6, 8, 10], "HRRR - RTMA 2 m Td (F)"),
            (ro, rl, dt, [-10, -8, -6, -4, -2, -1, 1, 2, 4, 6, 8, 10], "HRRR - RTMA 2 m T (F)"),
            (A["lon"], A["lat"], dcape, [-1500, -1000, -500, -250, -100, 100, 250, 500, 1000, 1500],
             "HRRR - RAP analysis SBCAPE (J/kg)"))):
        ax = base_ax(fig, (1, 3, k + 1))
        cf = ax.contourf(lo, la, val, lv, cmap="BrBG" if k == 0 else "RdBu_r", extend="both", transform=pc)
        plt.colorbar(cf, ax=ax, shrink=0.7, pad=0.01, orientation="horizontal", label=lab)
        overlays(ax, t, legend=(k == 0))
        ax.set_title(f"HRRR 12Z f{fh:02d} vs observed/analysed, valid {t:%d %HZ}", fontsize=9, loc="left")
    save(fig, f"hrrr12z_vs_obs_{t:%d%H}z.png")


# ----------------------------------------------------------------------------------------------- combo (obs parcel)
def part_combo():
    import metpy.calc as mpcalc
    from metpy.units import units
    n = 0
    for t in CASE["hourly"]:
        if t not in RT or t not in COLS:
            continue
        R = RT[t]
        sm = RT["_sampler"]
        for name, col in COLS[t].items():
            ij = sm.nearest_index(name)
            if ij is None:
                continue
            ps, tf, tdf = float(R["ps"][ij]), float(R["t_f"][ij]), float(R["td_f"][ij])
            tc, tdc = (tf - 32) * 5 / 9, (tdf - 32) * 5 / 9
            keep = col["p"] < ps - 5
            p = np.r_[ps, col["p"][keep]]
            T = np.r_[tc, col["t"][keep] - 273.15]
            rh = np.clip(np.r_[np.nan, col["rh"][keep]], 1, 100)
            Td = np.r_[tdc, mpcalc.dewpoint_from_relative_humidity(T[1:] * units.degC, rh[1:] * units.percent).m]
            ok = np.isfinite(T) & np.isfinite(Td)
            try:
                cape, cin = mpcalc.surface_based_cape_cin(p[ok] * units.hPa, T[ok] * units.degC, Td[ok] * units.degC)
                cape, cin = float(cape.m), float(cin.m)
            except Exception:
                cape = cin = np.nan
            ROWS.append(["RTMA+RAPcol", f"{t:%Y-%m-%dT%H:%MZ}", "sbcape_obs", name, round(cape, 1), None, None, None])
            ROWS.append(["RTMA+RAPcol", f"{t:%Y-%m-%dT%H:%MZ}", "sbcin_obs", name, round(cin, 1), None, None, None])
            n += 1
    SUMMARY["parts"]["combo"]["n"] = n


# ----------------------------------------------------------------------------------------------- GOES
def goes_key(t, band):
    doy = t.timetuple().tm_yday
    pre = f"ABI-L2-CMIPC/{t:%Y}/{doy:03d}/{t:%H}/OR_ABI-L2-CMIPC-M6C{band:02d}_G19_s{t:%Y}{doy:03d}{t:%H%M}"[:-1]
    keys = s3_list("noaa-goes19", pre)
    return keys[0] if keys else None


def part_goes():
    import xarray as xr
    c = carto()
    pc = c["pc"]
    ccrs = c["ccrs"]
    d = CASE["day"]
    jobs = [(d + timedelta(hours=h), 2) for h in (16, 18, 20, 22)] + [(d + timedelta(hours=h), 13) for h in (22, 24)]
    stats = []
    for t, band in jobs:
        key = goes_key(t, band)
        if not key:
            log("  GOES missing", t, band)
            continue
        with tempfile.NamedTemporaryFile(suffix=".nc", delete=False) as tf:
            tf.write(http(f"https://noaa-goes19.s3.amazonaws.com/{key}", timeout=300))
            tmp = tf.name
        try:
            ds = xr.open_dataset(tmp, engine="h5netcdf")
            pr = ds["goes_imager_projection"].attrs
            H = float(pr["perspective_point_height"])
            lon0 = float(pr["longitude_of_projection_origin"])
            crs = ccrs.Geostationary(central_longitude=lon0, satellite_height=H, sweep_axis=str(pr["sweep_angle_axis"]),
                                     globe=ccrs.Globe(semimajor_axis=float(pr["semi_major_axis"]),
                                                      semiminor_axis=float(pr["semi_minor_axis"])))
            W, E, S_, N = CASE["W"] - 1, CASE["E"] + 1, CASE["S"] - 1, CASE["N"] + 1
            bl = np.r_[np.linspace(W, E, 40), np.full(40, E), np.linspace(E, W, 40), np.full(40, W)]
            bt = np.r_[np.full(40, S_), np.linspace(S_, N, 40), np.full(40, N), np.linspace(N, S_, 40)]
            xy = crs.transform_points(pc, bl, bt)
            x = ds["x"].values * H
            y = ds["y"].values * H
            ix = np.where((x >= xy[:, 0].min()) & (x <= xy[:, 0].max()))[0]
            iy = np.where((y >= xy[:, 1].min()) & (y <= xy[:, 1].max()))[0]
            step = 2 if band == 2 else 1
            sub = ds["CMI"].isel(x=slice(ix.min(), ix.max() + 1, step), y=slice(iy.min(), iy.max() + 1, step)).values
            xs, ys = x[ix.min():ix.max() + 1:step], y[iy.min():iy.max() + 1:step]
            ds.close()
        finally:
            os.unlink(tmp)
        scan = re.search(r"_s(\d{13})", key).group(1)
        st = datetime.strptime(scan[:11], "%Y%j%H%M").replace(tzinfo=timezone.utc)
        fig = plt.figure(figsize=(11, 8.4))
        ax = base_ax(fig, (1, 1, 1))
        ext = (xs.min(), xs.max(), ys.min(), ys.max())
        if band == 2:
            img = np.sqrt(np.clip(sub, 0, 1))
            ax.imshow(img, origin="upper", extent=ext, transform=crs, cmap="gray", vmin=0, vmax=1, regrid_shape=1400,
                      interpolation="nearest")
            lab = "visible 0.64 um (sqrt reflectance)"
        else:
            im = ax.imshow(sub, origin="upper", extent=ext, transform=crs, cmap="gray_r", vmin=200, vmax=300,
                           regrid_shape=1200, interpolation="nearest")
            plt.colorbar(im, ax=ax, shrink=0.7, pad=0.01, label="10.3 um brightness temperature (K)")
            lab = "IR 10.3 um"
        overlays(ax, t, legend=True, light=True)
        ax.set_title(f"GOES-19 ABI {lab}, scan {st:%d %b %H%MZ} (observed)", fontsize=9, loc="left")
        save(fig, f"goes_c{band:02d}_{t:%d%H}z.png")
        # cloudiness metrics at points (+/- 20 km)
        XX, YY = np.meshgrid(xs, ys)
        for name, (pl, po) in CASE["points"].items():
            px, py = crs.transform_point(po, pl, pc)
            m = (np.abs(XX - px) <= 20000) & (np.abs(YY - py) <= 20000)
            if not m.any():
                continue
            v = sub[m]
            rec = dict(valid=f"{t:%d/%HZ}", band=band, point=name, mean=round(float(np.nanmean(v)), 3))
            if band == 2:
                rec["frac_refl_lt_0.25"] = round(float(np.mean(v < 0.25)), 3)
            else:
                rec["frac_bt_lt_250K"] = round(float(np.mean(v < 250)), 3)
            stats.append(rec)
    with open(os.path.join(OUT, "goes_point_stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    SUMMARY["parts"]["goes"]["images"] = len([s for s in SUMMARY.get("pngs", []) if s.startswith("goes")])


# ----------------------------------------------------------------------------------------------- MRMS
def mrms_file(product, t):
    pre = f"CONUS/{product}/{t:%Y%m%d}/MRMS_{product}_{t:%Y%m%d}-{t:%H}"
    keys = s3_list("noaa-mrms-pds", pre)
    if not keys:
        return None
    target = t.strftime("%Y%m%d-%H%M%S")

    def dist(k):
        m = re.search(r"(\d{8}-\d{6})", k)
        return abs((datetime.strptime(m.group(1), "%Y%m%d-%H%M%S") - t.replace(tzinfo=None)).total_seconds())
    return min(keys, key=dist) if target else keys[0]


def mrms_grid(key, step=1):
    E = ecc()
    raw = gzip.decompress(http(f"https://noaa-mrms-pds.s3.amazonaws.com/{key}"))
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
    W, E_, S_, N = CASE["W"] - 0.5, CASE["E"] + 0.5, CASE["S"] - 0.5, CASE["N"] + 0.5
    r = np.where((lats >= S_) & (lats <= N))[0]
    cidx = np.where((lons >= W) & (lons <= E_))[0]
    v = v[r.min():r.max() + 1:step, cidx.min():cidx.max() + 1:step]
    return lats[r.min():r.max() + 1:step], lons[cidx.min():cidx.max() + 1:step], v


def part_mrms():
    c = carto()
    pc = c["pc"]
    d = CASE["day"]
    hours = [d + timedelta(hours=h) for h in range(19, 28)]  # each file = max over the previous 60 min
    stats = {}
    panels = []
    msamp = {}
    for prod, lab in (("RotationTrack60min_00.50", "low-level (0-2 km) rotation track"),
                      ("RotationTrackML60min_00.50", "mid-level (3-6 km) rotation track")):
        comp, la, lo, used = None, None, None, []
        for t in hours:
            try:
                key = mrms_file(prod, t)
                if not key:
                    continue
                la, lo, v = mrms_grid(key)
            except Exception as e:
                log("  MRMS fail", prod, t, e)
                continue
            v = np.where(v > 0, v, np.nan)
            if np.nanmax(v) < 1:  # s-1 -> 1e-3 s-1
                v = v * 1000.0
            used.append(f"{t:%d/%HZ}")
            comp = v if comp is None else np.fmax(comp, v)
            if v.shape not in msamp:
                LA, LO = np.meshgrid(la, lo, indexing="ij")
                msamp[v.shape] = Sampler(LA.astype(np.float32), LO.astype(np.float32))
            sm = msamp[v.shape]
            for name in CASE["points"]:
                stats.setdefault(prod, {}).setdefault(name, {})[f"{t:%d/%HZ}"] = sm.sample(v, name)[3]
        if comp is None:
            continue
        panels.append((lab, la, lo, comp, used))
        LA, LO = np.meshgrid(la, lo, indexing="ij")
        boxes = {"W_KY_S_IL_S_IN (36.5-38.5N, 89.5-86W)": (36.5, 38.5, -89.5, -86.0),
                 "TN_Valley_N_AL (34-36N, 89-85W)": (34.0, 36.0, -89.0, -85.0),
                 "C_AL_MS (31-34N, 90-85W)": (31.0, 34.0, -90.0, -85.0)}
        bs = {}
        for bn, (a, b, w, e) in boxes.items():
            m = (LA >= a) & (LA <= b) & (LO >= w) & (LO <= e)
            vv = comp[m]
            bs[bn] = dict(max=round(float(np.nanmax(vv)), 1) if np.isfinite(vv).any() else None,
                          n_px_ge_10=int(np.nansum(vv >= 10)), n_px_ge_15=int(np.nansum(vv >= 15)))
        SUMMARY.setdefault("mrms_boxes", {})[prod] = bs
    if panels:
        fig = plt.figure(figsize=(17, 6.8))
        for k, (lab, la, lo, comp, used) in enumerate(panels):
            ax = base_ax(fig, (1, len(panels), k + 1))
            lv = [4, 6, 8, 10, 12, 15, 20, 25]
            cf = ax.contourf(lo, la, comp, lv, cmap="inferno_r", extend="max", transform=pc)
            plt.colorbar(cf, ax=ax, shrink=0.75, pad=0.01, label="max azimuthal shear (1e-3 /s)")
            overlays(ax, None, legend=(k == 0))
            ax.set_title(f"MRMS {lab}, max {used[0]}-{used[-1]} (hourly 60-min files; observed)", fontsize=9, loc="left")
        save(fig, "mrms_rotation_tracks.png")
    with open(os.path.join(OUT, "mrms_point_stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    # composite reflectivity panels
    rt = [d + timedelta(hours=h) for h in (18, 19, 20, 21, 22, 24)]
    fig = plt.figure(figsize=(18, 10))
    n = 0
    for k, t in enumerate(rt):
        try:
            key = mrms_file("MergedReflectivityQCComposite_00.50", t) or mrms_file("ReflectivityAtLowestAltitude_00.50", t)
            if not key:
                continue
            la, lo, v = mrms_grid(key, step=2)
        except Exception as e:
            log("  MRMS refl fail", t, e)
            continue
        n += 1
        ax = base_ax(fig, (2, 3, k + 1))
        v = np.where(v >= 15, v, np.nan)
        cf = ax.pcolormesh(lo, la, v, cmap="turbo", vmin=15, vmax=65, transform=pc, shading="auto")
        overlays(ax, t)
        ax.set_title(f"MRMS composite reflectivity {t:%d %H%MZ}", fontsize=9, loc="left")
    if n:
        plt.colorbar(cf, ax=fig.axes, shrink=0.6, pad=0.01, label="dBZ")
        save(fig, "mrms_reflectivity.png")
    else:
        plt.close(fig)
    SUMMARY["parts"]["mrms"]["refl_panels"] = n


# ----------------------------------------------------------------------------------------------- outputs
def write_tables():
    import csv
    with open(os.path.join(OUT, "point_values.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["source", "valid", "field", "point", "nearest", "mean40km", "max40km", "max100km"])
        wr.writerows(ROWS)
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(SUMMARY, f, indent=1, default=str)


def timeseries_png():
    """Small multiples: RAP / RTMA / obs-parcel values at the tornado cluster vs SPC centroid vs our core."""
    panels = [("RAP", "sbcape", 6, "RAP SBCAPE, max within 40 km (J/kg)"),
              ("RTMA+RAPcol", "sbcape_obs", 4, "Obs-surface parcel SBCAPE (RTMA sfc + RAP column)"),
              ("RAP", "mlcin", 5, "RAP MLCIN, 40 km mean (J/kg)"),
              ("RAP", "srh01", 5, "RAP 0-1 km SRH, 40 km mean (m2/s2)"),
              ("RAP", "srh0500c", 5, "0-500 m SRH (computed from RAP), 40 km mean"),
              ("RAP", "lr03", 5, "RAP 0-3 km lapse rate, 40 km mean (C/km)"),
              ("RTMA", "td_f", 5, "RTMA 2 m dewpoint, 40 km mean (F)"),
              ("RTMA", "thetae", 5, "RTMA theta-e, 40 km mean (K)"),
              ("RAP", "lcl_m", 5, "RAP LCL height, 40 km mean (m)"),
              ("RAP", "shear06", 5, "RAP 0-6 km shear, 40 km mean (kt)"),
              ("RTMA", "mc", 6, "RTMA moisture convergence, max 40 km (g/kg/h)"),
              ("RTMA", "tcdc", 5, "RTMA total cloud cover, 40 km mean (%)"),
              ("RAP", "mucape", 6, "RAP MUCAPE, max within 40 km (J/kg)"),
              ("RAP", "absv500", 5, "RAP 500 hPa abs. vorticity, 40 km mean (1e-5/s)"),
              ("RAP", "lr75", 5, "RAP 700-500 hPa lapse rate, 40 km mean (C/km)"),
              ("HRRR12z", "sbcape", 6, "HRRR 12Z forecast SBCAPE, max 40 km (J/kg)")]
    refs = ref_points()
    fig, axs = plt.subplots(4, 4, figsize=(18, 14), sharex=True)
    hrs = CASE["hourly"]
    x = [(t - CASE["day"]).total_seconds() / 3600 for t in hrs]
    tor_times = [(r["time"] - CASE["day"]).total_seconds() / 3600 for r in CASE["reports"] if r["kind"] == "tornado"]
    for ax, (src, fld, col, title) in zip(axs.ravel(), panels):
        for name, lab, colr in refs:
            ser = rows_get(src, fld, name, col)
            y = [ser.get(f"{t:%Y-%m-%dT%H:%MZ}") for t in hrs]
            y = [np.nan if v is None else v for v in y]
            ax.plot(x, y, color=colr, lw=2, marker="o", ms=4, label=lab)
        if tor_times:
            ax.axvspan(min(tor_times), max(tor_times) + 0.1, color="0.85", zorder=0)
        ax.set_title(title, fontsize=9, loc="left")
        ax.grid(color="0.9", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for ax in axs[-1]:
        ax.set_xticks(x[::2])
        ax.set_xticklabels([f"{t:%H}Z" for t in hrs[::2]])
    axs[0, 0].legend(fontsize=8, loc="upper left")
    fig.suptitle(f"{CASE['day']:%d %b %Y}: tornado cluster vs SPC risk centroid vs HHwx core (gray band = tornado "
                 f"report times)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "timeseries_points.png")


def low_track_png():
    c = carto()
    pc = c["pc"]
    fig = plt.figure(figsize=(11, 8.4))
    ax = base_ax(fig, (1, 1, 1))
    cols = plt.cm.viridis(np.linspace(0, 0.9, 4))
    from matplotlib.lines import Line2D
    hand = []
    for k, h in enumerate((15, 18, 21, 24)):
        t = CASE["day"] + timedelta(hours=h)
        if t in RT:
            ax.contour(RT[t]["lon"], RT[t]["lat"], RT[t]["td_f"], [60], colors=[cols[k]], linewidths=2, transform=pc)
            hand.append(Line2D([], [], color=cols[k], lw=2, label=f"RTMA 60F Td {t:%HZ}"))
    for t, la, lo, pr in CASE["low_track"]:
        ax.plot(lo, la, "o", color="#d00000", ms=5, transform=pc, zorder=11)
        ax.text(lo + 0.12, la + 0.1, f"{t:%H}Z {pr:.0f}", fontsize=7, transform=pc, zorder=11)
    for rec in SUMMARY.get("sfc_min_slp", []):
        ax.plot(rec["lon"], rec["lat"], "x", color="#6a00a8", ms=6, transform=pc, zorder=11)
    hand.append(Line2D([], [], marker="o", ls="", color="#d00000", label="RAP 00 h MSLP minimum (hPa)"))
    hand.append(Line2D([], [], marker="x", ls="", color="#6a00a8", label="Lowest-SLP METAR each hour"))
    overlays(ax, None, legend=False)
    ax.legend(handles=hand, loc="lower left", fontsize=8)
    ax.set_title(f"Surface low track and 60F dewpoint line, {CASE['day']:%d %b %Y} (red triangles = tornado reports)",
                 fontsize=9, loc="left")
    save(fig, "low_track_td60.png")


PARTS = ["raob", "rtma", "rap", "sfc", "hrrr", "combo", "goes", "mrms"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--region", default="-95,-82,30,40")
    ap.add_argument("--hours", default="12 15 18 21 00")
    ap.add_argument("--core", default="32.0,-87.0", help="our Day 1 core lat,lon")
    ap.add_argument("--parts", default="all")
    ap.add_argument("--key-sites", default="", help="RAOB sites to draw skew-Ts for, e.g. KLBF,KDNR,KOAX (default: the SE list)")
    ap.add_argument("--local-reports", action="store_true", help="keep only storm reports inside the case box")
    a = ap.parse_args()
    if a.key_sites:
        KEY_SITES[:] = [x.strip() for x in a.key_sites.split(",") if x.strip()]
    os.makedirs(OUT, exist_ok=True)
    setup_case(a)
    log("case", a.date, "points", CASE["points"])
    parts = PARTS if a.parts == "all" else [p.strip() for p in a.parts.split(",")]
    for p in PARTS:
        if p not in parts:
            continue
        t0 = time.time()
        SUMMARY["parts"][p] = {"ok": False}
        log("== part", p)
        try:
            globals()[f"part_{p}"]()
            SUMMARY["parts"][p]["ok"] = True
        except Exception as e:
            SUMMARY["parts"][p]["error"] = repr(e)
            traceback.print_exc()
        SUMMARY["parts"][p]["seconds"] = round(time.time() - t0)
        log("== part", p, "done", SUMMARY["parts"][p])
        write_tables()
    for fn in (timeseries_png, low_track_png):
        try:
            fn()
        except Exception as e:
            log("plot fail", fn.__name__, e)
            traceback.print_exc()
    write_tables()
    log("done; outputs:", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
