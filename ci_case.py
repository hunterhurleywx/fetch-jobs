#!/usr/bin/env python
"""ci_case.py: convective-initiation (CI) case diagnosis. CLOUD ONLY (GitHub Actions: obs_case.yml with ci_args).
Project "Probability of Convective Initiation" (Desktop/Probability of Convective Initiation; 19 Dec 2026).
Goal: where storms fire 6-3 h (2 h acceptable) before CI. This pass pins the observed CI of one storm and scores what
the observations and every HRRR / RAP run showed at leads of 6..1 h.

Parts (each independent; failures go to ci_summary.json and the rest still runs):
  mrms_ci   2-min MRMS MergedReflectivityQCComposite: back-track the storm at the event (tornado) point to its first
            >= 35 dBZ echo = observed CI time / place; first 40 / 50 dBZ (intensification); every other new >= 35 dBZ
            storm in the box (CI events); maps + track CSV.
  goes_ci   GOES-19 CMIP (1-min meso sector if it covers CI, else 5-min CONUS): C13 10.3 um minimum brightness
            temperature and C02 0.64 um reflectance within 8 km of CI from CI-120 min to CI+30 min; frame strip.
  model_ci  every HRRR (wrfsfc MAXREF 1 km hourly max / REFC, MXUPHL 2-5 km) and RAP (REFC) run in --hrrr-runs /
            --rap-runs: hourly fields over the box, model CI events (new >= 40 dBZ objects), first time >= 40 dBZ
            within 25 / 50 / 100 km of observed CI, nearest model storm to CI at CI hour; lead = CI - init.
  rtmaru    RTMA-RU 15-min from CI-6 h to CI+30 min: 10 m convergence, moisture-flux convergence, 2 m Td and its
            gradient, theta-e; hourly panels; time series at CI; distance from CI to the nearest strong convergence.
  acars     MADIS ACARS profiles (public archive) within 450 km of CI from CI-6 h to CI+1 h: table + T/Td plots.
Writes ONLY small outputs (PNG / CSV / JSON) to $POGS_OBS_OUT (default ci_out).

  python ci_case.py --date 2025-06-16 --event 40.80,-100.94,20250617_0012 --box -103.5,-98,39,43 \
      --hrrr-runs 2025061600-2025061623 --rap-runs 2025061521-2025061623 --parts all
"""
import argparse
import csv
import gzip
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
from scipy import ndimage  # noqa: E402

import obs_case as oc  # noqa: E402

OUT = os.environ.get("POGS_OBS_OUT", os.path.abspath("ci_out"))
SUM = {"parts": {}, "notes": []}
C = {}  # case config
UTC = timezone.utc


def log(*a):
    print(f"[{datetime.now(UTC):%H:%M:%S}]", *a, flush=True)


def save(fig, name, dpi=95):
    fig.savefig(os.path.join(OUT, name), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def km(lat1, lon1, lat2, lon2):
    """Equirectangular distance (km); arrays allowed."""
    la = np.deg2rad((np.asarray(lat1) + np.asarray(lat2)) / 2)
    return 111.2 * np.hypot(np.asarray(lat2) - np.asarray(lat1), (np.asarray(lon2) - np.asarray(lon1)) * np.cos(la))


def parse_t(s):
    return datetime.strptime(s, "%Y%m%d_%H%M").replace(tzinfo=UTC)


def runs_list(spec):
    """'2025061600-2025061623' (hourly) or comma list of YYYYMMDDHH."""
    out = []
    for part in [p for p in spec.split(",") if p.strip()]:
        if "-" in part:
            a, b = [datetime.strptime(x.strip(), "%Y%m%d%H").replace(tzinfo=UTC) for x in part.split("-")]
            t = a
            while t <= b:
                out.append(t)
                t += timedelta(hours=1)
        else:
            out.append(datetime.strptime(part.strip(), "%Y%m%d%H").replace(tzinfo=UTC))
    return out


def objects(field, thr, min_px):
    lab, n = ndimage.label(field >= thr, structure=np.ones((3, 3)))
    if n == 0:
        return lab, []
    idx = np.arange(1, n + 1)
    sizes = ndimage.sum(np.ones_like(field), lab, idx)
    return lab, [i for i, s in zip(idx, sizes) if s >= min_px]


def edt_km(mask, dy_km, dx_km):
    """Distance (km) from every pixel to the nearest True pixel of mask (inf if none)."""
    if not mask.any():
        return np.full(mask.shape, np.inf)
    return ndimage.distance_transform_edt(~mask, sampling=(dy_km, dx_km))


def ax_box(fig, rect, ext):
    import cartopy.crs as ccrs
    import cartopy.feature as cf
    ax = fig.add_axes(rect, projection=ccrs.LambertConformal(central_longitude=(ext[0] + ext[1]) / 2,
                                                            central_latitude=(ext[2] + ext[3]) / 2))
    ax.set_extent(ext, ccrs.PlateCarree())
    ax.add_feature(cf.STATES.with_scale("50m"), linewidth=0.6, edgecolor="0.3")
    try:
        import cartopy.io.shapereader as shp
        roads = shp.natural_earth("10m", "cultural", "roads")
        ax.add_geometries(shp.Reader(roads).geometries(), ccrs.PlateCarree(), facecolor="none", edgecolor="0.75", lw=0.3)
    except Exception:
        pass
    return ax


def mark(ax, ci=True, event=True):
    import cartopy.crs as ccrs
    pc = ccrs.PlateCarree()
    if event:
        ax.plot(C["ev_lon"], C["ev_lat"], marker="v", color="red", mec="k", ms=10, transform=pc, zorder=9)
    if ci and C.get("ci"):
        ax.plot(C["ci"]["lon"], C["ci"]["lat"], marker="*", color="yellow", mec="k", ms=15, transform=pc, zorder=10)


# ------------------------------------------------------------------------------------------- MRMS CI
def mrms_keys(product, t0, t1):
    out = []
    t = t0.replace(minute=0, second=0)
    while t <= t1:
        pre = f"CONUS/{product}/{t:%Y%m%d}/MRMS_{product}_{t:%Y%m%d}-{t:%H}"
        for k in oc.s3_list("noaa-mrms-pds", pre):
            m = re.search(r"(\d{8}-\d{6})", k)
            if m:
                st = datetime.strptime(m.group(1), "%Y%m%d-%H%M%S").replace(tzinfo=UTC)
                if t0 <= st <= t1:
                    out.append((st, k))
        t += timedelta(hours=1)
    return sorted(out)


def mrms_read(key, box, step=1):
    E = oc.ecc()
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
    sub = v[r.min():r.max() + 1:step, c.min():c.max() + 1:step]
    la, lo = lats[r.min():r.max() + 1:step], lons[c.min():c.max() + 1:step]
    if la[0] > la[-1]:
        la, sub = la[::-1], sub[::-1]
    sub = np.where(sub < -50, np.nan, sub)
    return la, lo, sub


def part_mrms_ci():
    box = C["box"]
    t0, t1 = C["event"] - timedelta(hours=5), C["event"] + timedelta(minutes=30)
    keys = mrms_keys("MergedReflectivityQCComposite_00.50", t0, t1)
    log(f"  MRMS frames {len(keys)}")
    with ThreadPoolExecutor(8) as ex:
        frames = list(ex.map(lambda tk: (tk[0], mrms_read(tk[1], box)), keys))
    frames = [(t, f) for t, f in frames if f is not None]
    la, lo, _ = frames[0][1]
    LO, LA = np.meshgrid(lo, la)
    dy, dx = 111.2 * abs(la[1] - la[0]), 111.2 * abs(lo[1] - lo[0]) * math.cos(math.radians(la.mean()))
    Z = [np.nan_to_num(f[2], nan=-99) for _, f in frames]
    T = [t for t, _ in frames]
    SUM["mrms"] = dict(frames=len(T), first=f"{T[0]:%H%M}", last=f"{T[-1]:%H%M}", dx_km=round(dx, 2), dy_km=round(dy, 2))

    def objs(k, thr=35, min_px=6):
        lab, ids = objects(Z[k], thr, min_px)
        res = []
        for i in ids:
            m = lab == i
            w = Z[k][m]
            res.append(dict(mask=m, lat=float(LA[m].mean()), lon=float(LO[m].mean()), area=int(m.sum()), zmax=float(w.max()),
                            a50=int((w >= 50).sum())))
        return res

    # storm at the event: object with a pixel within 20 km of the event point, near the event time
    ke = int(np.argmin([abs((t - C["event"]).total_seconds()) for t in T]))
    d_ev = km(C["ev_lat"], C["ev_lon"], LA, LO)
    cur = None
    for k in [ke, ke - 1, ke + 1, ke - 2, ke + 2]:
        if 0 <= k < len(T):
            cand = [o for o in objs(k) if d_ev[o["mask"]].min() <= 20]
            if cand:
                cur, ke = max(cand, key=lambda o: o["zmax"]), k
                break
    if cur is None:
        raise RuntimeError("no >= 35 dBZ storm within 20 km of the event point")
    track = [(T[ke], cur)]
    miss = 0
    k = ke - 1
    while k >= 0 and miss <= 1:
        dt_min = (track[-1][0] - T[k]).total_seconds() / 60
        R = 8 + 1.0 * dt_min
        dprev = edt_km(track[-1][1]["mask"], dy, dx)
        cand = [o for o in objs(k, min_px=3) if dprev[o["mask"]].min() <= R]
        if cand:
            best = min(cand, key=lambda o: dprev[o["mask"]].min() - 0.01 * o["area"])
            track.append((T[k], best))
            miss = 0
        else:
            miss += 1
        k -= 1
    track = track[::-1]
    ci_t, ci_o = track[0]
    C["ci"] = dict(time=ci_t, lat=ci_o["lat"], lon=ci_o["lon"])
    first = {}
    for thr in (40, 45, 50, 55, 60):
        for t, o in track:
            if o["zmax"] >= thr:
                first[thr] = t
                break
    # forward from the event frame (intensity after the event)
    k = ke + 1
    while k < len(T):
        dprev = edt_km(track[-1][1]["mask"], dy, dx)
        cand = [o for o in objs(k) if dprev[o["mask"]].min() <= 12]
        if not cand:
            break
        track.append((T[k], max(cand, key=lambda o: o["zmax"])))
        k += 1
    with open(os.path.join(OUT, "mrms_track.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "lat", "lon", "area_px_ge35", "zmax", "px_ge50", "min_from_ci"])
        for t, o in track:
            w.writerow([f"{t:%Y-%m-%d %H:%M}", round(o["lat"], 3), round(o["lon"], 3), o["area"], round(o["zmax"], 1), o["a50"],
                        round((t - ci_t).total_seconds() / 60, 1)])
    SUM["ci"] = dict(time=f"{ci_t:%Y-%m-%d %H:%MZ}", lat=round(ci_o["lat"], 3), lon=round(ci_o["lon"], 3),
                     dist_to_event_km=round(float(km(ci_o["lat"], ci_o["lon"], C["ev_lat"], C["ev_lon"])), 1),
                     min_to_event=round((C["event"] - ci_t).total_seconds() / 60, 1),
                     first_dbz={str(k): f"{v:%H:%MZ}" for k, v in first.items()}, track_frames=len(track))
    log("  observed CI", SUM["ci"])
    # all CI events in the box: new >= 35 dBZ objects (none within 15 km in the previous 3 frames), persisting 2 frames
    events = []
    masks35 = [Z[k] >= 35 for k in range(len(T))]
    for k in range(3, len(T) - 2):
        recent = edt_km(masks35[k - 1] | masks35[k - 2] | masks35[k - 3], dy, dx)
        for o in objs(k, min_px=8):
            if recent[o["mask"]].min() <= 15:
                continue
            nxt = edt_km(o["mask"], dy, dx)
            if not ((masks35[k + 1] & (nxt <= 10)).any() and (masks35[k + 2] & (nxt <= 15)).any()):
                continue
            events.append(dict(time=T[k], lat=o["lat"], lon=o["lon"], zmax=o["zmax"]))
    SUM["mrms"]["ci_events_in_box"] = len(events)
    with open(os.path.join(OUT, "mrms_ci_events.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "lat", "lon", "zmax", "km_from_obs_ci", "min_from_obs_ci"])
        for e in events:
            w.writerow([f"{e['time']:%Y-%m-%d %H:%M}", round(e["lat"], 3), round(e["lon"], 3), round(e["zmax"], 1),
                        round(float(km(e["lat"], e["lon"], ci_o["lat"], ci_o["lon"])), 1),
                        round((e["time"] - ci_t).total_seconds() / 60, 1)])
    C["ci_events"] = events
    # figures: (1) CI events coloured by time + storm track; (2) frames around CI; (3) intensity ramp
    import cartopy.crs as ccrs
    pc = ccrs.PlateCarree()
    fig = plt.figure(figsize=(9, 7))
    ax = ax_box(fig, [0.02, 0.08, 0.96, 0.86], box)
    if events:
        hrs = np.array([(e["time"] - ci_t).total_seconds() / 3600 for e in events])
        sc = ax.scatter([e["lon"] for e in events], [e["lat"] for e in events], c=hrs, cmap="coolwarm", vmin=-4, vmax=1, s=28,
                        edgecolor="k", lw=0.4, transform=pc, zorder=6)
        fig.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.04, pad=0.02).set_label("hours relative to the observed CI")
    ax.plot([o["lon"] for _, o in track], [o["lat"] for _, o in track], "k-", lw=1.5, transform=pc, zorder=7)
    mark(ax)
    ax.set_title(f"MRMS CI events (new >= 35 dBZ storms), {t0:%d %H%MZ}-{t1:%d %H%MZ}\n"
                 f"star = observed CI of the event storm {ci_t:%H:%MZ}; red = event (tornado) {C['event']:%H:%MZ}; line = storm track",
                 fontsize=10)
    save(fig, "mrms_ci_events.png")
    offs = [-30, -10, 0, 10, 20, 40, 60]
    fig = plt.figure(figsize=(18, 3.2))
    zb = (ci_o["lon"] - 1.0, ci_o["lon"] + 1.0, ci_o["lat"] - 0.7, ci_o["lat"] + 0.7)
    for n, off in enumerate(offs):
        tt = ci_t + timedelta(minutes=off)
        k = int(np.argmin([abs((t - tt).total_seconds()) for t in T]))
        ax = ax_box(fig, [n / len(offs), 0, 1 / len(offs) - 0.005, 0.85], zb)
        ax.pcolormesh(LO, LA, np.where(Z[k] >= 10, Z[k], np.nan), cmap="turbo", vmin=10, vmax=70, transform=pc)
        mark(ax)
        ax.set_title(f"{T[k]:%H:%MZ} (CI{off:+d} min)", fontsize=9)
    save(fig, "mrms_ci_frames.png")
    fig, ax = plt.subplots(figsize=(8, 3.5))
    mins = [(t - ci_t).total_seconds() / 60 for t, _ in track]
    ax.plot(mins, [o["zmax"] for _, o in track], "r-", label="max dBZ")
    ax2 = ax.twinx()
    ax2.plot(mins, [o["area"] for _, o in track], "b--", label="area >= 35 dBZ (px ~1 km2)")
    ax.axvline((C["event"] - ci_t).total_seconds() / 60, color="k", lw=0.8)
    ax.set_xlabel("minutes after observed CI"); ax.set_ylabel("max composite dBZ"); ax2.set_ylabel("area >= 35 dBZ (px)")
    ax.set_title(f"Event storm intensity (MRMS); CI {ci_t:%H:%MZ}; vertical line = event {C['event']:%H:%MZ}", fontsize=10)
    save(fig, "mrms_intensity.png")


# ------------------------------------------------------------------------------------------- GOES CI
def part_goes_ci():
    import obs_case2 as o2
    ci = C["ci"]
    t0, t1 = ci["time"] - timedelta(minutes=120), ci["time"] + timedelta(minutes=30)
    ext = (ci["lon"] - 1.2, ci["lon"] + 1.2, ci["lat"] - 0.9, ci["lat"] + 0.9)
    chosen = None
    for prod, sec in (("ABI-L2-CMIPM", "1"), ("ABI-L2-CMIPM", "2")):
        ks = o2.abi_keys(prod, sec, 13, ci["time"] - timedelta(minutes=5), ci["time"])
        if ks:
            img = o2.abi_read(ks[-1][1], ext)
            if img is not None and img["full"]:
                chosen = (prod, sec)
                break
    if chosen is None:
        chosen = ("ABI-L2-CMIPC", "")
        SUM["notes"].append("GOES: no meso sector over CI; CONUS 5-min used")
    SUM["goes"] = dict(product=chosen[0] + chosen[1])
    k13 = o2.abi_keys(chosen[0], chosen[1], 13, t0, t1)
    k02 = o2.abi_keys(chosen[0], chosen[1], 2, t0, t1)
    if chosen[1]:  # 1-min meso: thin to every 2 min for C13, every 5 for C02
        k13 = [k for i, k in enumerate(k13) if i % 2 == 0]
        k02 = [k for k in k02 if k[0].minute % 5 == 0]
    log(f"  GOES {chosen}: C13 {len(k13)} C02 {len(k02)} files")

    def stat(tk, band):
        img = o2.abi_read(tk[1], ext, step=1)
        if img is None:
            return tk[0], None, None
        lat, lon = o2.lonlat_of(img)
        d = km(ci["lat"], ci["lon"], lat, lon)
        v = np.where(np.isfinite(img["v"]), img["v"], np.nan)
        near = v[d <= 8]
        val = (np.nanmin(near) - 273.15) if band == 13 else np.nanmax(near)
        return tk[0], float(val), (img if band == 2 else None)
    with ThreadPoolExecutor(6) as ex:
        s13 = list(ex.map(lambda tk: stat(tk, 13), k13))
        s02 = list(ex.map(lambda tk: stat(tk, 2), k02))
    s13 = [(t, v) for t, v, _ in s13 if v is not None]
    rows = [(t, v) for t, v, _ in s02 if v is not None]
    first_cold = {}
    for thr in (0, -20, -40):
        for t, v in s13:
            if v <= thr:
                first_cold[str(thr)] = f"{t:%H:%MZ}"
                break
    SUM["goes"].update(first_bt_le_C=first_cold, n13=len(s13), n02=len(rows))
    with open(os.path.join(OUT, "goes_ci_series.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "band", "value", "min_from_ci"])
        for t, v in s13:
            w.writerow([f"{t:%H:%M}", "C13_minBT_C", round(v, 2), round((t - ci["time"]).total_seconds() / 60, 1)])
        for t, v in rows:
            w.writerow([f"{t:%H:%M}", "C02_maxRefl", round(v, 3), round((t - ci["time"]).total_seconds() / 60, 1)])
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot([(t - ci["time"]).total_seconds() / 60 for t, _ in s13], [v for _, v in s13], "b-", label="C13 min BT (C)")
    ax2 = ax.twinx()
    ax2.plot([(t - ci["time"]).total_seconds() / 60 for t, _ in rows], [v for _, v in rows], "k.-", label="C02 max reflectance")
    ax.axvline(0, color="r")
    ax.set_xlabel("minutes from observed CI (MRMS >= 35 dBZ)"); ax.set_ylabel("C13 min BT within 8 km (C)")
    ax2.set_ylabel("C02 max reflectance")
    ax.set_title(f"GOES-19 {SUM['goes']['product']} at the CI point", fontsize=10)
    save(fig, "goes_ci_series.png")
    import cartopy.crs as ccrs
    pc = ccrs.PlateCarree()
    imgs = {t: img for t, v, img in s02 if img is not None}
    want = [-90, -60, -40, -20, -10, 0, 15]
    fig = plt.figure(figsize=(18, 3.3))
    for n, off in enumerate(want):
        if not imgs:
            break
        tt = min(imgs, key=lambda t: abs((t - (ci["time"] + timedelta(minutes=off))).total_seconds()))
        img = imgs[tt]
        ax = ax_box(fig, [n / len(want), 0, 1 / len(want) - 0.005, 0.85], ext)
        ax.imshow(np.sqrt(np.clip(img["v"], 0, 1)), extent=(img["xs"].min(), img["xs"].max(), img["ys"].min(), img["ys"].max()),
                  origin="upper" if img["ys"][0] > img["ys"][-1] else "lower", transform=img["crs"], cmap="gray", vmin=0, vmax=1)
        mark(ax)
        ax.set_title(f"{tt:%H:%MZ} (CI{(tt - ci['time']).total_seconds() / 60:+.0f} min)", fontsize=9)
    save(fig, "goes_ci_frames.png")


# ------------------------------------------------------------------------------------------- model CI
def model_fields(model, init, fh):
    if model == "HRRR":
        url = f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{init:%Y%m%d}/conus/hrrr.t{init:%H}z.wrfsfcf{fh:02d}.grib2"
        want = lambda e: ("maxref" if e["var"] == "MAXREF" and e["lev"] == "1000 m above ground" else
                          "refc" if e["var"] == "REFC" and e["lev"] == "entire atmosphere" and "fcst" in e["fc"] and "max" not in e["fc"] else
                          "uh" if e["var"] == "MXUPHL" and e["lev"] == "5000-2000 m above ground" else None)
    else:
        url = oc.rap_url(init, fh)
        want = lambda e: "refc" if e["var"] == "REFC" and e["lev"] == "entire atmosphere" else None
    try:
        return oc.grib_fields(url, want)
    except Exception as e:
        log("   fail", model, f"{init:%d%H}", fh, e)
        return None


def part_model_ci():
    ci = C["ci"]
    oc.CASE["pad"] = (C["box"][0] - 0.5, C["box"][1] + 0.5, C["box"][2] - 0.5, C["box"][3] + 0.5)
    v0, v1 = ci["time"] - timedelta(hours=6), ci["time"] + timedelta(hours=3)
    valids = []
    t = v0.replace(minute=0)
    while t <= v1:
        valids.append(t)
        t += timedelta(hours=1)
    jobs = []
    for model, runs in (("HRRR", C["hrrr_runs"]), ("RAP", C["rap_runs"])):
        for init in runs:
            maxfh = 48 if model == "HRRR" and init.hour % 6 == 0 else 18 if model == "HRRR" else \
                51 if init.hour in (3, 9, 15, 21) else 21
            for v in valids:
                fh = int((v - init).total_seconds() // 3600)
                if 1 <= fh <= maxfh:
                    jobs.append((model, init, fh, v))
    log(f"  model jobs {len(jobs)}")
    with ThreadPoolExecutor(16) as ex:  # network-bound (byte-range reads); 8 threads took 21 min for 396 reads
        res = list(ex.map(lambda j: (j, model_fields(*j[:3])), jobs))
    by_run = {}
    for (model, init, fh, v), f in res:
        if not f or "_g" not in f:
            continue
        fld = f.get("maxref", f.get("refc"))
        if fld is None:
            continue
        by_run.setdefault((model, init), {})[v] = dict(z=np.nan_to_num(fld, nan=-99), uh=f.get("uh"), g=f["_g"])
    rows, maps = [], []
    for (model, init), F in sorted(by_run.items(), key=lambda x: (x[0][0], x[0][1])):
        vs = sorted(F)
        G = F[vs[0]]["g"]
        LA, LO = G["lat"], G["lon"]
        dkm = km(ci["lat"], ci["lon"], LA, LO)
        dy = dx = 3.0 if model == "HRRR" else 13.545
        first_t = np.full(LA.shape, np.nan)
        for v in vs:
            hit = (F[v]["z"] >= 40) & np.isnan(first_t)
            first_t[hit] = (v - ci["time"]).total_seconds() / 3600
        r = dict(model=model, init=f"{init:%Y-%m-%d %HZ}", lead_h=round((ci["time"] - init).total_seconds() / 3600, 2),
                 valids=f"{vs[0]:%d%H}-{vs[-1]:%d%H}Z", n_valid=len(vs))
        for R in (25, 50, 100):
            near = (dkm <= R) & np.isfinite(first_t)
            r[f"first40_within{R}km_h"] = round(float(first_t[near].min()), 1) if near.any() else None
        # nearest model storm (>= 40) to CI at the first valid hour at or after CI
        vci = [v for v in vs if v >= ci["time"]]
        if vci:
            zc = F[vci[0]]["z"]
            r["nearest40_km_at_ci_hour"] = round(float(dkm[zc >= 40].min()), 1) if (zc >= 40).any() else None
            r["ci_hour_valid"] = f"{vci[0]:%H}Z"
        # model CI events: new >= 40 dBZ objects (no >= 40 within 30 km the hour before)
        evs = []
        for a, b in zip(vs[:-1], vs[1:]):
            prev = edt_km(F[a]["z"] >= 40, dy, dx)
            lab, ids = objects(F[b]["z"], 40, 2)
            for i in ids:
                m = lab == i
                if prev[m].min() > 30:
                    evs.append((b, float(LA[m].mean()), float(LO[m].mean())))
        near_ev = [(abs((b - ci["time"]).total_seconds()) / 3600, float(km(la, lo, ci["lat"], ci["lon"])), b) for b, la, lo in evs]
        close = [x for x in near_ev if x[1] <= 100]
        if close:
            best = min(close, key=lambda x: x[1] + 50 * x[0])
            r["model_ci_event_km"] = round(best[1], 1)
            r["model_ci_event_dt_h"] = round((best[2] - ci["time"]).total_seconds() / 3600, 1)
        r["model_ci_events_in_box"] = len(evs)
        rows.append(r)
        maps.append((model, init, LA, LO, first_t, evs))
    keys = sorted({k for r in rows for k in r})
    order = ["model", "init", "lead_h", "first40_within25km_h", "first40_within50km_h", "first40_within100km_h",
             "nearest40_km_at_ci_hour", "ci_hour_valid", "model_ci_event_km", "model_ci_event_dt_h", "model_ci_events_in_box",
             "valids", "n_valid"]
    keys = order + [k for k in keys if k not in order]
    with open(os.path.join(OUT, "model_ci_runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    SUM["model_ci"] = dict(runs=len(rows), jobs=len(jobs), fields=sum(len(F) for F in by_run.values()))
    # first-time maps, one small panel per run
    import cartopy.crs as ccrs
    pc = ccrs.PlateCarree()
    for model in ("HRRR", "RAP"):
        mm = [m for m in maps if m[0] == model]
        if not mm:
            continue
        nc = 6
        nr = math.ceil(len(mm) / nc)
        fig = plt.figure(figsize=(3.2 * nc, 2.9 * nr + 0.6))
        for n, (_, init, LA, LO, ft, evs) in enumerate(mm):
            ax = ax_box(fig, [(n % nc) / nc, 1 - (n // nc + 1) / (nr + 0.2), 1 / nc - 0.004, 1 / (nr + 0.2) - 0.03], C["box"])
            cs = ax.pcolormesh(LO, LA, ft, cmap="turbo", vmin=-6, vmax=3, transform=pc, shading="auto")
            if C.get("ci_events"):
                obs = [e for e in C["ci_events"] if abs((e["time"] - ci["time"]).total_seconds()) <= 3 * 3600]
                ax.scatter([e["lon"] for e in obs], [e["lat"] for e in obs], s=6, c="k", transform=pc, zorder=7)
            mark(ax)
            ax.set_title(f"{model} {init:%d/%HZ} (CI-{(ci['time'] - init).total_seconds() / 3600:.1f} h)", fontsize=8)
        cax = fig.add_axes([0.3, 0.01, 0.4, 0.012])
        fig.colorbar(cs, cax=cax, orientation="horizontal").set_label(
            "first hour with >= 40 dBZ (hours relative to observed CI; star = observed CI, dots = observed MRMS CI events +/- 3 h)",
            fontsize=8)
        save(fig, f"model_ci_firsttime_{model.lower()}.png", dpi=80)
    # summary chart: timing and distance error vs lead
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    for model, col in (("HRRR", "tab:blue"), ("RAP", "tab:orange")):
        rr = [r for r in rows if r["model"] == model]
        L = [r["lead_h"] for r in rr]
        axs[0].plot(L, [r["first40_within50km_h"] if r["first40_within50km_h"] is not None else np.nan for r in rr], "o-",
                    color=col, label=model)
        axs[1].plot(L, [r.get("nearest40_km_at_ci_hour") if r.get("nearest40_km_at_ci_hour") is not None else np.nan for r in rr],
                    "o-", color=col, label=model)
    for a in axs:
        a.axvspan(2, 6, color="0.9", zorder=0)
        a.invert_xaxis()
        a.set_xlabel("lead: hours from run start to observed CI")
        a.legend()
    axs[0].axhline(0, color="k", lw=0.8)
    axs[0].set_ylabel("first >= 40 dBZ within 50 km of CI\n(hours relative to observed CI; + = late)")
    axs[1].set_ylabel("distance from CI to nearest model >= 40 dBZ\nat the first hour after CI (km)")
    fig.suptitle(f"Model CI timing / placement vs observed CI {ci['time']:%d %H:%MZ} (shaded = 6-2 h target leads)", fontsize=11)
    save(fig, "model_ci_vs_lead.png")


# ------------------------------------------------------------------------------------------- RTMA-RU boundaries
def part_rtmaru():
    ci = C["ci"]
    oc.CASE["pad"] = (C["box"][0] - 0.3, C["box"][1] + 0.3, C["box"][2] - 0.3, C["box"][3] + 0.3)
    times = []
    t = (ci["time"] - timedelta(hours=6)).replace(second=0)
    t = t.replace(minute=(t.minute // 15) * 15)
    while t <= ci["time"] + timedelta(minutes=30):
        times.append(t)
        t += timedelta(minutes=15)
    want = {("TMP", "2 m above ground"): "t2", ("DPT", "2 m above ground"): "td2", ("UGRD", "10 m above ground"): "u",
            ("VGRD", "10 m above ground"): "v", ("PRES", "surface"): "ps"}

    def one(t):
        url = f"https://noaa-rtma-pds.s3.amazonaws.com/rtma2p5_ru.{t:%Y%m%d}/rtma2p5_ru.t{t:%H%M}z.2dvaranl_ndfd.grb2"
        try:
            return t, oc.grib_fields(url, lambda e: want.get((e["var"], e["lev"])))
        except Exception as e:
            log("   RU fail", t, e)
            return t, None
    with ThreadPoolExecutor(6) as ex:
        res = dict(ex.map(one, times))
    D = {}
    for t, f in res.items():
        if not f or "t2" not in f or "u" not in f:
            continue
        G = f["_g"]
        dxm = G["meta"].get("dx", 2539.703)
        sg = 1.0 if G["meta"].get("jpos", 1) == 1 else -1.0
        ue, ve = oc.to_earth(f["u"], f["v"], G["lon"], G["meta"])
        us, vs_ = ndimage.gaussian_filter(f["u"], 3), ndimage.gaussian_filter(f["v"], 3)
        conv = -(np.gradient(us, dxm, axis=1) + sg * np.gradient(vs_, dxm, axis=0)) * 1e4
        e = 6.112 * np.exp(17.67 * (f["td2"] - 273.15) / (f["td2"] - 29.65))
        q = 622.0 * e / (f["ps"] / 100.0 - 0.378 * e)
        qs = ndimage.gaussian_filter(q, 3)
        mfc = -(np.gradient(qs * us, dxm, axis=1) + sg * np.gradient(qs * vs_, dxm, axis=0)) * 3600  # g/kg per h
        tdf = oc.k2f(f["td2"])
        tdg = np.hypot(np.gradient(ndimage.gaussian_filter(tdf, 3), dxm, axis=1),
                       np.gradient(ndimage.gaussian_filter(tdf, 3), dxm, axis=0)) * 1e5  # F per 100 km
        D[t] = dict(lat=G["lat"], lon=G["lon"], conv=conv, mfc=mfc, td=tdf, tf=oc.k2f(f["t2"]), tdg=tdg, u=ue, v=ve,
                    te=oc.thetae(f["ps"] / 100.0, f["t2"], f["td2"]))
    SUM["rtmaru"] = dict(frames=len(D), of=len(times))
    if not D:
        raise RuntimeError("no RTMA-RU frames")
    rows = []
    for t in sorted(D):
        d = D[t]
        dk = km(ci["lat"], ci["lon"], d["lat"], d["lon"])
        n25 = dk <= 25
        strong = d["conv"] >= 1.0  # 1e-4 s-1
        dstrong = float(dk[strong].min()) if strong.any() else None
        within = dk <= 150
        k = np.argmax(np.where(within, d["conv"], -9e9))
        rows.append(dict(time=f"{t:%H:%M}", min_from_ci=round((t - ci["time"]).total_seconds() / 60),
                         conv_max25=round(float(d["conv"][n25].max()), 2), mfc_max25=round(float(d["mfc"][n25].max()), 2),
                         td_f=round(float(d["td"][dk.argmin() // d["td"].shape[1], dk.argmin() % d["td"].shape[1]]), 1),
                         t_f=round(float(d["tf"].ravel()[dk.argmin()]), 1), te_k=round(float(d["te"].ravel()[dk.argmin()]), 1),
                         tdgrad_max25=round(float(d["tdg"][n25].max()), 1),
                         km_to_conv_ge1=round(dstrong, 1) if dstrong is not None else None,
                         conv_max150=round(float(d["conv"].ravel()[k]), 2),
                         conv_max150_lat=round(float(d["lat"].ravel()[k]), 3), conv_max150_lon=round(float(d["lon"].ravel()[k]), 3),
                         km_ci_to_conv_max150=round(float(dk.ravel()[k]), 1)))
    with open(os.path.join(OUT, "rtmaru_ci_series.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fig, axs = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    m = [r["min_from_ci"] / 60 for r in rows]
    axs[0].plot(m, [r["conv_max25"] for r in rows], "r-", label="max convergence within 25 km (1e-4/s)")
    axs[0].plot(m, [r["mfc_max25"] for r in rows], "g-", label="max moisture-flux conv. within 25 km (g/kg/h)")
    axs[1].plot(m, [r["td_f"] for r in rows], "g-", label="Td (F)")
    axs[1].plot(m, [r["t_f"] for r in rows], "r-", label="T (F)")
    axs[2].plot(m, [r["km_to_conv_ge1"] if r["km_to_conv_ge1"] is not None else np.nan for r in rows], "k-",
                label="distance CI -> nearest convergence >= 1e-4/s (km)")
    axs[2].plot(m, [r["km_ci_to_conv_max150"] for r in rows], "b--", label="distance CI -> strongest convergence within 150 km")
    for a in axs:
        a.axvline(0, color="k", lw=0.8)
        a.axvspan(-6, -2, color="0.92", zorder=0)
        a.legend(fontsize=8)
    axs[2].set_xlabel("hours relative to observed CI")
    fig.suptitle(f"RTMA-RU 15-min at the CI point ({ci['lat']:.2f}N {-ci['lon']:.2f}W, CI {ci['time']:%H:%MZ})", fontsize=11)
    save(fig, "rtmaru_ci_series.png")
    import cartopy.crs as ccrs
    pc = ccrs.PlateCarree()
    offs = [-6, -5, -4, -3, -2, -1, 0]
    fig = plt.figure(figsize=(21, 6.4))
    for n, off in enumerate(offs):
        tt = min(D, key=lambda t: abs((t - (ci["time"] + timedelta(hours=off))).total_seconds()))
        d = D[tt]
        for row, (fld, cm, lv, lab) in enumerate((("conv", "RdBu_r", np.linspace(-3, 3, 13), "conv 1e-4/s"),
                                                  ("mfc", "BrBG", np.linspace(-6, 6, 13), "MFC g/kg/h"))):
            ax = ax_box(fig, [n / len(offs), 0.5 - row * 0.5, 1 / len(offs) - 0.004, 0.44], C["box"])
            cs = ax.contourf(d["lon"], d["lat"], np.clip(d[fld], lv[0], lv[-1]), levels=lv, cmap=cm, transform=pc, extend="both")
            ax.contour(d["lon"], d["lat"], ndimage.gaussian_filter(d["td"], 2), levels=[50, 55, 60, 65], colors=["0.5", "g", "darkgreen", "k"],
                       linewidths=0.8, transform=pc)
            sk = max(1, d["lat"].shape[0] // 14)
            ax.barbs(d["lon"][::sk, ::sk], d["lat"][::sk, ::sk], d["u"][::sk, ::sk] * 1.944, d["v"][::sk, ::sk] * 1.944,
                     length=4.2, linewidth=0.4, transform=pc)
            if C.get("ci_events"):
                obs = [e for e in C["ci_events"] if 0 <= (e["time"] - tt).total_seconds() <= 3 * 3600]
                ax.scatter([e["lon"] for e in obs], [e["lat"] for e in obs], s=8, c="m", transform=pc, zorder=8)
            mark(ax)
            ax.set_title(f"{tt:%H:%MZ} CI{off:+d} h: {lab}", fontsize=8)
    fig.text(0.5, -0.01, "Td contours 50 (grey) 55 (green) 60 (dark green) 65 F (black); star = observed CI; magenta = observed "
             "CI events in the next 3 h; barbs kt", ha="center", fontsize=9)
    save(fig, "rtmaru_ci_panels.png", dpi=80)


# ------------------------------------------------------------------------------------------- ACARS
def part_acars():
    import netCDF4
    ci = C["ci"]
    hours = []
    t = (ci["time"] - timedelta(hours=6)).replace(minute=0)
    while t <= ci["time"] + timedelta(hours=1):
        hours.append(t)
        t += timedelta(hours=1)
    profs = []
    for h in hours:
        url = (f"https://madis-data.ncep.noaa.gov/madisPublic1/data/archive/{h:%Y}/{h:%m}/{h:%d}/point/acarsProfiles/netcdf/"
               f"{h:%Y%m%d}_{h:%H}00.gz")
        try:
            raw = gzip.decompress(oc.http(url, tries=3))
        except Exception as e:
            log("   ACARS fail", h, e)
            continue
        with tempfile.NamedTemporaryFile(suffix=".nc", delete=False) as tf:
            tf.write(raw)
            tmp = tf.name
        try:
            ds = netCDF4.Dataset(tmp)
            v = ds.variables
            codes = netCDF4.chartostring(v["profileAirport"][:])
            times = v["profileTime"][:]
            nl = v["nLevels"][:]
            for i in range(len(codes)):
                n = int(nl[i])
                if n < 5:
                    continue
                vl = v["latitude"]  # per level (recNum, levels) or one value per profile (recNum)
                lat = np.ma.filled((vl[i, :n] if vl.ndim == 2 else np.repeat(vl[i], n)).astype(float), np.nan)
                vo = v["longitude"]
                lon = np.ma.filled((vo[i, :n] if vo.ndim == 2 else np.repeat(vo[i], n)).astype(float), np.nan)
                if not np.isfinite(lat).any():
                    continue
                alt0 = np.ma.filled(v["altitude"][i, :n].astype(float), np.nan)
                if not np.isfinite(alt0).any():
                    continue
                k0 = int(np.nanargmin(alt0))
                d = float(km(lat[k0], lon[k0], ci["lat"], ci["lon"]))
                if d > 450:
                    continue
                alt = np.ma.filled(v["altitude"][i, :n].astype(float), np.nan)
                tk = np.ma.filled(v["temperature"][i, :n].astype(float), np.nan)
                dk = np.ma.filled(v["dewpoint"][i, :n].astype(float), np.nan)
                ws = np.ma.filled(v["windSpeed"][i, :n].astype(float), np.nan)
                wd = np.ma.filled(v["windDir"][i, :n].astype(float), np.nan)
                pt = datetime.fromtimestamp(float(times[i]), UTC)
                o = np.argsort(alt)
                profs.append(dict(airport=str(codes[i]).strip(), time=pt, km=d, alt=alt[o], t=tk[o] - 273.15, td=dk[o] - 273.15,
                                  ws=ws[o], wd=wd[o]))
            ds.close()
        finally:
            os.unlink(tmp)
    SUM["acars"] = dict(profiles=len(profs), airports=sorted({p["airport"] for p in profs}))
    if not profs:
        raise RuntimeError("no ACARS profiles within 450 km")

    def p_of(z):  # standard atmosphere pressure (hPa) from altitude (m MSL)
        return 1013.25 * (1 - 2.25577e-5 * z) ** 5.25588
    with open(os.path.join(OUT, "acars_profiles.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["airport", "time", "km_from_ci", "min_from_ci", "levels", "lowest_alt_m", "lowest_t_c", "lowest_td_c",
                    "t700_c", "td700_c", "t850_c"])
        for p in sorted(profs, key=lambda p: (p["airport"], p["time"])):
            pr = p_of(p["alt"])
            iv = lambda arr, lev: float(np.interp(lev, pr[::-1], arr[::-1])) if pr.min() <= lev <= pr.max() else None
            r = lambda x: round(x, 1) if x is not None and np.isfinite(x) else None
            w.writerow([p["airport"], f"{p['time']:%Y-%m-%d %H:%M}", round(p["km"]), round((p["time"] - ci["time"]).total_seconds() / 60),
                        len(p["alt"]), round(float(p["alt"][0])), r(p["t"][0]), r(p["td"][0]), r(iv(p["t"], 700)), r(iv(p["td"], 700)),
                        r(iv(p["t"], 850))])
    # plot: nearest 4 airports, profiles closest to CI-3 h, CI-1 h, CI (lowest 6 km)
    near_ap = sorted({p["airport"]: p["km"] for p in profs}.items(), key=lambda x: x[1])[:4]
    fig, axs = plt.subplots(1, len(near_ap), figsize=(4.2 * len(near_ap), 5), sharey=True)
    axs = np.atleast_1d(axs)
    for ax, (ap, dist) in zip(axs, near_ap):
        pp = [p for p in profs if p["airport"] == ap]
        for off, col in ((-3, "tab:blue"), (-1, "tab:orange"), (0, "tab:red")):
            tt = ci["time"] + timedelta(hours=off)
            p = min(pp, key=lambda p: abs((p["time"] - tt).total_seconds()))
            if abs((p["time"] - tt).total_seconds()) > 5400:
                continue
            m = p["alt"] <= p["alt"][0] + 6000
            ax.plot(p["t"][m], p["alt"][m] / 1000, "-", color=col, label=f"T {p['time']:%H:%MZ}")
            ax.plot(p["td"][m], p["alt"][m] / 1000, "--", color=col)
        ax.set_title(f"{ap} ({dist:.0f} km from CI)", fontsize=10)
        ax.set_xlabel("T (solid) / Td (dashed) C")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("altitude MSL (km)")
    fig.suptitle(f"MADIS ACARS profiles nearest CI-3 h / CI-1 h / CI (CI {ci['time']:%H:%MZ})", fontsize=11)
    save(fig, "acars_profiles.png")


PARTS = ["mrms_ci", "goes_ci", "model_ci", "rtmaru", "acars"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--event", required=True, help="lat,lon,YYYYMMDD_HHMM of the event (e.g. tornado) to back-track")
    ap.add_argument("--box", required=True, help="W,E,S,N analysis box")
    ap.add_argument("--hrrr-runs", default="")
    ap.add_argument("--rap-runs", default="")
    ap.add_argument("--ci", default="", help="override observed CI lat,lon,YYYYMMDD_HHMM (skip mrms_ci)")
    ap.add_argument("--parts", default="all")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    la, lo, ts = a.event.split(",")
    C.update(ev_lat=float(la), ev_lon=float(lo), event=parse_t(ts), box=tuple(float(x) for x in a.box.split(",")),
             hrrr_runs=runs_list(a.hrrr_runs), rap_runs=runs_list(a.rap_runs))
    oc.CASE.update(W=C["box"][0], E=C["box"][1], S=C["box"][2], N=C["box"][3],
                   pad=(C["box"][0] - 0.5, C["box"][1] + 0.5, C["box"][2] - 0.5, C["box"][3] + 0.5))
    if a.ci:
        cl, co, ct = a.ci.split(",")
        C["ci"] = dict(lat=float(cl), lon=float(co), time=parse_t(ct))
    parts = PARTS if a.parts == "all" else [p.strip() for p in a.parts.split(",")]
    SUM.update(date=a.date, event=a.event, box=a.box, hrrr_runs=len(C["hrrr_runs"]), rap_runs=len(C["rap_runs"]))
    for p in PARTS:
        if p not in parts or (p == "mrms_ci" and a.ci):
            continue
        if p != "mrms_ci" and "ci" not in C:
            SUM["parts"][p] = {"ok": False, "error": "no observed CI (mrms_ci failed and no --ci)"}
            continue
        t0 = time.time()
        log("== part", p)
        try:
            globals()[f"part_{p}"]()
            SUM["parts"][p] = {"ok": True}
        except Exception as e:
            SUM["parts"][p] = {"ok": False, "error": repr(e)}
            traceback.print_exc()
        SUM["parts"][p]["seconds"] = round(time.time() - t0)
        log("== part", p, "done", SUM["parts"][p])
        json.dump(SUM, open(os.path.join(OUT, "ci_summary.json"), "w"), indent=1, default=str)
    log("done; outputs:", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
