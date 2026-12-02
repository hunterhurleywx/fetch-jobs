"""Next-day verification of the archived daily guidance, on every day (quiet days included), head to head with SPC.

    python verify_daily.py run [--archive r2|<dir>] [--now 2026-12-05T14:30] [--dry-run] [--no-fetch]
    python verify_daily.py summary [--archive r2|<dir>]
    python verify_daily.py build-clim --out clim_v1.npz [--years 2005 2024] [--tor-url ... --hail-url ... --wind-url ...]

Standard (research/52 step 1; research/28 harness): event = a filtered SPC report within 40 km (25 mi) of a 0.5 deg grid
point during the convective day 12Z-12Z; domain = the 0.5 deg grid points over the contiguous US (DOM box and the US mask
saved with each forecast); points area-weighted (cos lat). A forecast (run, date, lead) is verified once its convective
day ended >= 24 h ago (now >= date+2 days 12Z). Zero-report days are verified (all points y = 0). Days whose report
files SPC has not posted are retried; after 10 days they get a terminal 'no_reports' row.

Per run, date, lead, hazard (any / tor / wind / hail), window (1212 = full day; 2103 = 21-03Z, HHwx only) and product
(hhwx; spc = SPC's outlook at the same lead and issue cycle):
  bs           area-weighted Brier score (probabilities as fractions)
  bs_clim      Brier score of the climatology reference; bss_clim = 1 - bs / bs_clim
               Reference (clim_ref column): 'clim_v1' = smoothed SPC-report climatology (build-clim: day-of-year
               frequency of a report within 40 km, 2005-2024, Gaussian smoothing 15 days and ~120 km; CSU-style per
               research/28). If no climatology file is in the archive, clim_ref = 'none' and only the sample reference
               is available: monthly summaries then report bss_sample = 1 - BS / (ybar (1 - ybar)) with ybar the pooled
               area-weighted base rate of the verified days (flagged 'sample base rate').
  auc, aupr    area-weighted ROC area and average precision (NaN on zero-report days)
  hit_T        share of reports whose grid cell has P >= T% (T = 2, 5, 15, 30), the report-weighted hit rate
  area_T_km2   size of the P >= T% area; rep10k_15 = reports inside 15% per 10,000 km2 of it
  pmax         highest probability (%)
Reliability bins (SPC levels 0-2-5-10-15-30-45-60-100%) go to reliability.csv as sums, so any grouping can be pooled
exactly. SPC rasters are stepwise: each point takes the highest contour it is inside (lower bound), 0 outside. Days 1-2
any-severe for SPC comes from the categorical outlook (MRGL 5, SLGT 15, ENH 30, MDT 45, HIGH 60; flagged in 'note').
Archive layout (prefix daily/): <run>/<date>/probs.npz, <run>/summary.json, reports/reports_YYYYMMDD.csv (frozen at
first verification), spc/<date>/*.geojson, verification/{verification.csv, reliability.csv, monthly_summary.csv,
monthly_summary.md, checkin.txt}, climatology/clim_v1.npz.
"""
import argparse
import io
import json
import os
import shutil
import sys
import tempfile
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import verify_case as vc  # noqa: E402  (grid, DOM, area weights, 40 km report mask)
from config import CASES_DIR, GRID_LATS, GRID_LONS  # noqa: E402

LA, LO, DOM, W = vc.LA, vc.LO, vc.DOM, vc.W
CELL_KM2 = (0.5 * 111.195) ** 2 * np.cos(np.deg2rad(LA))
HAZARDS = ("any", "tor", "wind", "hail")
REPORT_TYPE = {"any": None, "tor": "tornado", "wind": "wind", "hail": "hail"}
PKEY = {"any": "sev", "tor": "tor", "wind": "wind", "hail": "hail"}
BINS = [0, 2, 5, 10, 15, 30, 45, 60, 100.0001]
THRESH = (2, 5, 15, 30)
CAT_PCT = {"TSTM": 0, "MRGL": 5, "SLGT": 15, "ENH": 30, "MDT": 45, "HIGH": 60}
GIVE_UP_DAYS = 10
COLS = ["run", "cycle", "date", "lead", "product", "spc_issue", "hazard", "window", "status", "clim_ref", "note",
        "n_reports", "n_pts", "sum_w", "sum_wy", "bs", "bs_clim", "bss_clim", "auc", "aupr", "pmax",
        *[f"hit_{t}" for t in THRESH], *[f"area_{t}_km2" for t in THRESH], "rep10k_15", "verified_utc"]


def utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


# ---------------------------------------------------------------------------------------------------------------
# metrics (1-D arrays over the domain; p as fractions 0-1, y in {0,1}, w > 0)
# ---------------------------------------------------------------------------------------------------------------
def brier(p, y, w):
    return float((w * (p - y) ** 2).sum() / w.sum())


def auc_w(s, y, w):
    """Area-weighted ROC AUC (rank-sum, ties half credit). NaN without both classes."""
    y = y.astype(bool)
    wp, wn = (w * y).sum(), (w * ~y).sum()
    if wp == 0 or wn == 0:
        return float("nan")
    u, inv = np.unique(s, return_inverse=True)
    pos = np.bincount(inv, weights=w * y, minlength=len(u))
    neg = np.bincount(inv, weights=w * ~y, minlength=len(u))
    below = np.cumsum(neg) - neg
    return float((pos * (below + 0.5 * neg)).sum() / (wp * wn))


def aupr_w(s, y, w):
    """Area-weighted average precision (precision-recall area; tied scores form one step)."""
    y = y.astype(bool)
    wp = (w * y).sum()
    if wp == 0:
        return float("nan")
    u, inv = np.unique(-s, return_inverse=True)  # descending score
    pos = np.bincount(inv, weights=w * y, minlength=len(u))
    tot = np.bincount(inv, weights=w, minlength=len(u))
    tp, fp_tp = np.cumsum(pos), np.cumsum(tot)
    return float((pos / wp * (tp / fp_tp)).sum())


def reliability(p, y, w):
    """Per SPC-level bin: weight, weighted forecast sum, weighted event sum (p in %)."""
    b = np.digitize(p, BINS) - 1
    out = []
    for k in range(len(BINS) - 1):
        m = b == k
        out.append((BINS[k], min(BINS[k + 1], 100), float(w[m].sum()), float((w[m] * p[m] / 100).sum()), float((w[m] * y[m]).sum())))
    return out


def report_cells(rep):
    """Nearest grid cell of each report inside the DOM box."""
    i = np.rint((rep.lat.values - GRID_LATS[0]) / 0.5).astype(int)
    j = np.rint((rep.lon.values - GRID_LONS[0]) / 0.5).astype(int)
    ok = (i >= 0) & (i < LA.shape[0]) & (j >= 0) & (j < LA.shape[1])
    i, j = i[ok], j[ok]
    keep = DOM[i, j]
    return i[keep], j[keep]


def score_grid(pct, rep, dom, clim=None):
    """Metrics for one probability grid (%) against one set of reports. Returns (metrics dict, reliability rows)."""
    lab = vc.report_mask(rep) if len(rep) else np.zeros(LA.shape, bool)
    p, y, w = pct[dom] / 100.0, lab[dom].astype(float), W[dom]
    ri, rj = report_cells(rep) if len(rep) else (np.array([], int), np.array([], int))
    m = dict(n_reports=int(len(ri)), n_pts=int(dom.sum()), sum_w=float(w.sum()), sum_wy=float((w * y).sum()),
             bs=brier(p, y, w), auc=auc_w(p, y, w), aupr=aupr_w(p, y, w), pmax=float(pct[dom].max()))
    if clim is not None:
        m["bs_clim"] = brier(clim[dom], y, w)
        m["bss_clim"] = 1 - m["bs"] / m["bs_clim"] if m["bs_clim"] > 0 else float("nan")
    else:
        m["bs_clim"] = m["bss_clim"] = float("nan")
    for t in THRESH:
        m[f"hit_{t}"] = float((pct[ri, rj] >= t).mean()) if len(ri) else float("nan")
        m[f"area_{t}_km2"] = float(CELL_KM2[dom & (pct >= t)].sum())
    a15 = m["area_15_km2"]
    m["rep10k_15"] = float((pct[ri, rj] >= 15).sum() / (a15 / 1e4)) if a15 > 0 and len(ri) else float("nan")
    return m, reliability(pct[dom], y, w)


# ---------------------------------------------------------------------------------------------------------------
# SPC outlooks as grids
# ---------------------------------------------------------------------------------------------------------------
def load_features(path):
    if not path or not os.path.exists(path):
        return None
    from shapely.geometry import shape
    with open(path) as f:
        feats = json.load(f).get("features", [])
    out = []
    for ft in feats:
        if not ft.get("geometry"):
            continue
        g = shape(ft["geometry"])
        if not g.is_empty:
            out.append((g, str(ft["properties"].get("level", ft["properties"].get("LABEL", ""))).strip()))
    return out


def spc_grid(feats, categorical):
    """Stepwise SPC probability grid (%): highest contour containing each point, 0 outside; SIGN / CIG hatches skipped."""
    import shapely
    g = np.zeros(LA.shape)
    for geom, lab in feats or []:
        if categorical:
            v = CAT_PCT.get(lab.upper())
        else:
            try:
                v = 100 * float(lab)
            except ValueError:
                v = None  # SIGN, CIG1-3
        if not v:
            continue
        inside = shapely.contains_xy(geom, LO, LA)
        g = np.where(inside, np.maximum(g, v), g)
    return g


def spc_sources(conv, lead, cycle_hour, spc_dir):
    """SPC outlook at the same lead and issue cycle as our run: {hazard: (path, categorical)} plus an issue label.
    00Z run (published ~09-10Z): D1 0600Z ('_1200' file), D2 0600Z, D3 0730Z, D4-8. 12Z run (~21Z): D2 1730Z, D3 1930Z,
    D1 2000Z, D4-8 (issued once a day, ~09-10Z: SPC then has older data than our run; the issue label says so)."""
    issue = conv - timedelta(days=lead - 1)
    j = lambda n: os.path.join(spc_dir, n)
    late = cycle_hour >= 12
    if lead == 1:
        st = "day1_2000z" if late else "day1_0600z"
        return {"any": (j(f"{st}_cat.geojson"), True), "tor": (j(f"{st}_torn.geojson"), False),
                "wind": (j(f"{st}_wind.geojson"), False), "hail": (j(f"{st}_hail.geojson"), False)}, \
            ("D1 2000Z" if late else "D1 0600Z")
    if lead == 2:
        st = f"day2_{'1730' if late else '0600'}z_issued_{issue:%Y%m%d}"
        return {"any": (j(f"{st}_cat.geojson"), True), "tor": (j(f"{st}_torn.geojson"), False),
                "wind": (j(f"{st}_wind.geojson"), False), "hail": (j(f"{st}_hail.geojson"), False)}, \
            ("D2 1730Z" if late else "D2 0600Z")
    if lead == 3:
        st = f"day3_{'1930' if late else '0730'}z_issued_{issue:%Y%m%d}"
        return {"any": (j(f"{st}_prob.geojson"), False)}, ("D3 1930Z" if late else "D3 0730Z")
    return {"any": (j(f"day{lead}_issued_{issue:%Y%m%d}.geojson"), False)}, f"D{lead} (issued {issue:%m/%d})"


# ---------------------------------------------------------------------------------------------------------------
# reports and climatology
# ---------------------------------------------------------------------------------------------------------------
def read_reports(text):
    rep = pd.read_csv(io.StringIO(text)) if text.strip() else pd.DataFrame(columns=["type", "lat", "lon"])
    if len(rep):
        rep = rep[(rep.lat > 24) & (rep.lat < 50) & (rep.lon > -126) & (rep.lon < -66)].copy()
        rep["type"] = rep["type"].str.lower()
    return rep


def subset(rep, hazard, window, conv):
    r = rep if REPORT_TYPE[hazard] is None or not len(rep) else rep[rep.type == REPORT_TYPE[hazard]]
    if window == "2103" and len(r):
        t = r.time_utc.astype(int)
        d = pd.to_datetime(r.date_utc).dt.date
        r = r[((d == conv) & (t >= 2100)) | ((d == conv + timedelta(days=1)) & (t < 300))]
    return r


def doy_index(d):
    """0..365 on a leap-year calendar (Feb 29 = 59)."""
    return (date(2000, d.month, d.day) - date(2000, 1, 1)).days


def clim_grid(clim, d, hazard):
    return None if clim is None else clim[hazard][doy_index(d)].astype(float)


def build_clim(a):
    """SPC report climatology (cloud, one-off): P(report within 40 km on a convective day) per grid point and day of
    year, from SPC's WCM tornado / hail / wind databases; Gaussian smoothing sigma 15 days (circular) and 120 km."""
    from scipy.ndimage import gaussian_filter, gaussian_filter1d
    y0, y1 = a.years
    per_day = {}
    for hz, url in (("tor", a.tor_url), ("hail", a.hail_url), ("wind", a.wind_url)):
        print("reading", url, flush=True)
        df = pd.read_csv(url, low_memory=False)
        df = df[(df.yr >= y0) & (df.yr <= y1) & (df.slat > 24) & (df.slat < 50) & (df.slon < -66) & (df.slon > -126)]
        t = pd.to_datetime(df["date"] + " " + df["time"].astype(str), errors="coerce")
        utc_off = np.where(df.tz.astype(str) == "9", 0, 6)  # tz 3 = CST (UTC-6), 9 = GMT; anything else taken as CST
        t_utc = t + pd.to_timedelta(utc_off, unit="h")
        conv = (t_utc - pd.Timedelta(hours=12)).dt.date  # convective day 12Z-12Z
        for d, g in pd.DataFrame(dict(conv=conv, lat=df.slat.values, lon=df.slon.values)).dropna().groupby("conv"):
            per_day.setdefault(d, {})[hz] = g
    cnt = {h: np.zeros((366,) + LA.shape) for h in HAZARDS}
    for d, hz in per_day.items():
        k = doy_index(d)
        masks = {h: vc.report_mask(g) for h, g in hz.items()}
        for h, m in masks.items():
            cnt[h][k] += m
        cnt["any"][k] += np.any(np.stack(list(masks.values())), axis=0)
    years = np.arange(y0, y1 + 1)
    n_years = np.full(366, len(years), float)
    n_years[59] = sum(1 for y in years if y % 4 == 0 and (y % 100 != 0 or y % 400 == 0))
    out = {}
    sig_lat = 120 / 55.6
    sig_lon = sig_lat / np.cos(np.deg2rad(38))
    for h in HAZARDS:
        f = cnt[h] / n_years[:, None, None]
        f = gaussian_filter1d(f, 15, axis=0, mode="wrap")
        f = gaussian_filter(f, (0, sig_lat, sig_lon), mode="nearest")
        out[h] = np.clip(f, 1e-5, 1).astype(np.float32)
    np.savez_compressed(a.out, **out, years=np.array([y0, y1]),
                        note=np.array("P(report within 40 km), convective day, smoothed 15 d / 120 km; build_clim"))
    print(f"climatology {y0}-{y1}: {len(per_day)} report days -> {a.out}")


# ---------------------------------------------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------------------------------------------
def fetch_day(conv, spc_dir, arch, no_fetch=False):
    """Reports (frozen in the archive after the first good fetch) and SPC outlooks for one convective day.
    Returns (reports text or None if SPC has not posted them, status note)."""
    key = f"reports/reports_{conv:%Y%m%d}.csv"
    os.makedirs(spc_dir, exist_ok=True)
    have = arch.get_bytes(key)
    for k in arch.list(f"spc/{conv.isoformat()}/"):  # outlooks saved by an earlier run
        arch.get(k, os.path.join(spc_dir, k.split("/")[-1]))
    if have is not None and any(f.endswith(".geojson") for f in os.listdir(spc_dir)):
        return have.decode(), "archived"
    if no_fetch:
        return (have.decode() if have is not None else None), "no-fetch"
    import fetch_spc
    os.environ["POGS_CASES"] = os.path.dirname(os.path.dirname(spc_dir))
    fetch_spc.CASES_DIR = os.environ["POGS_CASES"]
    fetch_spc.fetch_case(conv)
    issue2, issue3 = conv - timedelta(days=1), conv - timedelta(days=2)
    src = []
    fetch_spc.otlk(spc_dir, src, 2, issue2, "1730", f"day2_1730z_issued_{issue2:%Y%m%d}", fetch_spc.HAZ,
                   f"{fetch_spc.SPC}/products/outlook/archive/{issue2:%Y}/day2otlk_{issue2:%Y%m%d}_1730.html")
    fetch_spc.otlk(spc_dir, src, 3, issue3, "1930", f"day3_1930z_issued_{issue3:%Y%m%d}", ("cat", "prob"),
                   f"{fetch_spc.SPC}/products/outlook/archive/{issue3:%Y}/day3otlk_{issue3:%Y%m%d}_1930.html")
    st = {}
    text, _, n = fetch_spc.reports(conv, status=st)
    for f in os.listdir(spc_dir):
        if f.endswith(".geojson"):
            arch.put(os.path.join(spc_dir, f), f"spc/{conv.isoformat()}/{f}")
    if st.get("files", 0) == 0:
        return None, "SPC report files not posted"
    if have is not None:
        return have.decode(), "archived"
    arch.put_bytes(text.encode(), key)
    return text, f"{n} reports ({st['files']}/3 files)"


def load_table(arch, name, cols=None):
    b = arch.get_bytes(f"verification/{name}")
    if b is None:
        return pd.DataFrame(columns=cols or [])
    return pd.read_csv(io.BytesIO(b), dtype={"run": str, "date": str})


def eligible(arch, now, done):
    """(run, date, lead, cycle_hour, run summary day) for forecasts whose convective day ended >= 24 h ago."""
    out = []
    for run in arch.dirs(""):
        if not (len(run) == 10 and run.isdigit()):
            continue
        b = arch.get_bytes(f"{run}/summary.json")
        if b is None:
            continue
        s = json.loads(b)
        for d in s.get("days", []):
            conv = date.fromisoformat(d["date"])
            if now < datetime(conv.year, conv.month, conv.day, 12) + timedelta(days=2):
                continue
            if (run, d["date"], int(d["lead"])) in done:
                continue
            out.append((run, d["date"], int(d["lead"]), int(run[-2:]), d))
    return out


def verify_forecast(run, conv, lead, cyc, probs, rep, spc_dir, clim, now_s):
    rows, rel = [], []
    us = probs["us"].astype(bool) if "us" in probs else np.ones(LA.shape, bool)
    dom = DOM & us
    base = dict(run=run, cycle=f"{cyc:02d}", date=conv.isoformat(), lead=lead, verified_utc=now_s)
    for window, prefix in (("1212", ""), ("2103", "b_")):
        for hz in HAZARDS:
            k = prefix + PKEY[hz]
            if k not in probs:
                continue
            r = subset(rep, hz, window, conv)
            m, rl = score_grid(probs[k], r, dom, clim_grid(clim, conv, hz) if window == "1212" else None)
            rows.append(dict(base, product="hhwx", spc_issue="", hazard=hz, window=window, status="ok",
                             clim_ref="clim_v1" if clim is not None and window == "1212" else "none", note="", **m))
            rel += [dict(base, product="hhwx", hazard=hz, window=window, bin_lo=b0, bin_hi=b1, w=ww, wp=wp, wy=wy)
                    for b0, b1, ww, wp, wy in rl]
    srcs, issue = spc_sources(conv, lead, cyc, spc_dir)
    for hz, (path, cat) in srcs.items():
        feats = load_features(path)
        if feats is None:
            rows.append(dict(base, product="spc", spc_issue=issue, hazard=hz, window="1212", status="spc_missing",
                             clim_ref="", note=os.path.basename(path)))
            continue
        r = subset(rep, hz, "1212", conv)
        m, rl = score_grid(spc_grid(feats, cat), r, dom, clim_grid(clim, conv, hz))
        rows.append(dict(base, product="spc", spc_issue=issue, hazard=hz, window="1212", status="ok",
                         clim_ref="clim_v1" if clim is not None else "none",
                         note="spc_any_from_categorical" if cat and hz == "any" else "", **m))
        rel += [dict(base, product="spc", hazard=hz, window="1212", bin_lo=b0, bin_hi=b1, w=ww, wp=wp, wy=wy)
                for b0, b1, ww, wp, wy in rl]
    return rows, rel


def checkin_text(new, pending, run_failures, now):
    L = [f"HHwx daily verification check-in ({now:%Y-%m-%d %H:%M} UTC)"]
    ok = new[(new.status == "ok") & (new.window == "1212")] if len(new) else new
    if len(ok):
        L.append("Newly verified (full day 12-12Z; BSS vs climatology, else Brier; hit15 = reports inside 15%):")
        for (d, ld), g in ok.groupby(["date", "lead"]):
            parts = []
            for hz in HAZARDS:
                h = g[(g.hazard == hz) & (g["product"] == "hhwx")]
                s = g[(g.hazard == hz) & (g["product"] == "spc")]
                if not len(h):
                    continue
                v = lambda x: (f"BSS {x.bss_clim.iloc[0]:+.3f}" if pd.notna(x.bss_clim.iloc[0]) else f"BS {x.bs.iloc[0]:.4f}") \
                    + (f" hit15 {x.hit_15.iloc[0]:.0%}" if pd.notna(x.hit_15.iloc[0]) else "")
                parts.append(f"{hz}: HHwx {v(h)}" + (f" | SPC {v(s)}" if len(s) else ""))
            n = int(g[(g.hazard == "any") & (g["product"] == "hhwx")].n_reports.max()) if len(g) else 0
            L.append(f"  {d} Day {ld} ({n} reports): " + "; ".join(parts))
    else:
        L.append("Nothing newly verified this run.")
    if pending:
        L.append("Waiting (SPC reports not posted yet): " + ", ".join(sorted(set(pending))))
    if run_failures:
        L.append("Daily-run failures in the last 48 h:")
        L += [f"  {x}" for x in run_failures]
    return "\n".join(L) + "\n"


def cmd_run(a):
    from daily_run import open_archive
    now = datetime.strptime(a.now, "%Y-%m-%dT%H:%M") if a.now else utcnow()
    now_s = now.strftime("%Y-%m-%d %H:%M")
    arch = open_archive(a.archive)
    table = load_table(arch, "verification.csv", COLS)
    done = {(str(r.run), str(r.date), int(r.lead)) for r in table.itertuples()} if len(table) else set()
    todo = eligible(arch, now, done)
    print(f"{arch}: {len(table)} rows so far; {len(todo)} forecasts eligible at {now_s} UTC")
    if a.dry_run:
        for run, d, lead, cyc, _ in todo:
            print(f"  would verify run {run} Day {lead} for {d} (vs SPC {spc_sources(date.fromisoformat(d), lead, cyc, '.')[1]})")
        return 0
    clim = None
    cb = arch.get_bytes("climatology/clim_v1.npz")
    if cb is not None:
        with np.load(io.BytesIO(cb)) as z:
            clim = {h: z[h] for h in HAZARDS}
    else:
        print("no climatology in the archive: bss_clim = NaN, clim_ref = none (summaries use the sample base rate)")
    rows, rel, pending = [], [], []
    tmp = tempfile.mkdtemp(prefix="vday_")
    try:
        for d in sorted({t[1] for t in todo}):
            conv = date.fromisoformat(d)
            spc_dir = os.path.join(tmp, "cases", d, "spc")
            text, note = fetch_day(conv, spc_dir, arch, a.no_fetch)
            print(f"{d}: {note}")
            if text is None:
                if now > datetime(conv.year, conv.month, conv.day) + timedelta(days=GIVE_UP_DAYS):
                    for run, dd, lead, cyc, _ in [t for t in todo if t[1] == d]:
                        rows.append(dict(run=run, cycle=f"{cyc:02d}", date=d, lead=lead, product="hhwx", hazard="any",
                                         window="1212", status="no_reports", note=note, verified_utc=now_s))
                else:
                    pending.append(d)
                continue
            rep = read_reports(text)
            for run, dd, lead, cyc, _ in [t for t in todo if t[1] == d]:
                pb = arch.get_bytes(f"{run}/{d}/probs.npz")
                if pb is None:
                    rows.append(dict(run=run, cycle=f"{cyc:02d}", date=d, lead=lead, product="hhwx", hazard="any",
                                     window="1212", status="no_forecast", note="probs.npz missing", verified_utc=now_s))
                    continue
                with np.load(io.BytesIO(pb)) as z:
                    probs = {k: z[k] for k in z.files}
                r, rl = verify_forecast(run, conv, lead, cyc, probs, rep, spc_dir, clim, now_s)
                rows += r
                rel += rl
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    new = pd.DataFrame(rows, columns=COLS)
    table = pd.concat([table, new], ignore_index=True) if len(table) else new
    rtab = load_table(arch, "reliability.csv")
    rnew = pd.DataFrame(rel)
    rtab = pd.concat([rtab, rnew], ignore_index=True) if len(rtab) else rnew
    run_failures = []
    for run in arch.dirs("")[-4:]:
        b = arch.get_bytes(f"{run}/summary.json") if len(run) == 10 and run.isdigit() else None
        if b:
            s = json.loads(b)
            if datetime.strptime(s["published_utc"], "%Y-%m-%d %H:%M") > now - timedelta(hours=48):
                run_failures += [f"run {run}: {x}" for x in s.get("failures", [])]
    txt = checkin_text(new, pending, run_failures, now)
    print(txt)
    arch.put_bytes(table.to_csv(index=False).encode(), "verification/verification.csv")
    if len(rtab):
        arch.put_bytes(rtab.to_csv(index=False).encode(), "verification/reliability.csv")
    arch.put_bytes(txt.encode(), "verification/checkin.txt")
    msum, md = monthly_summary(table)
    arch.put_bytes(msum.to_csv(index=False).encode(), "verification/monthly_summary.csv")
    arch.put_bytes(md.encode(), "verification/monthly_summary.md")
    if a.report_dir:
        os.makedirs(a.report_dir, exist_ok=True)
        for n, body in (("checkin.txt", txt), ("monthly_summary.md", md), ("new_rows.csv", new.to_csv(index=False))):
            with open(os.path.join(a.report_dir, n), "w", encoding="utf-8") as f:
                f.write(body)
    return 0


# ---------------------------------------------------------------------------------------------------------------
# monthly summary
# ---------------------------------------------------------------------------------------------------------------
def pooled(g):
    """Pooled Brier, BSS vs climatology (if every row has one) and vs the pooled sample base rate."""
    sw = g.sum_w.sum()
    bs = (g.bs * g.sum_w).sum() / sw
    ybar = g.sum_wy.sum() / sw
    ref_s = ybar * (1 - ybar)
    bss_s = 1 - bs / ref_s if ref_s > 0 else np.nan
    if g.bs_clim.notna().all() and len(g):
        bss_c = 1 - bs / ((g.bs_clim * g.sum_w).sum() / sw)
    else:
        bss_c = np.nan
    return bs, bss_c, bss_s


def boot_ci(g, n=500, seed=0):
    """90% interval of the pooled BSS (climatology if available, else sample), resampling days."""
    days = g.date.unique()
    if len(days) < 5:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    by = {d: x for d, x in g.groupby("date")}
    use_c = g.bs_clim.notna().all()
    vals = []
    for _ in range(n):
        s = pd.concat([by[d] for d in rng.choice(days, len(days))])
        bs, c, sm = pooled(s)
        vals.append(c if use_c else sm)
    return float(np.nanpercentile(vals, 5)), float(np.nanpercentile(vals, 95))


def monthly_summary(table):
    t = table[(table.status == "ok")].copy() if len(table) else table
    if not len(t):
        return pd.DataFrame(), "# Monthly verification summary\n\nNo verified days yet.\n"
    t["month"] = t.date.str[:7]
    rows = []
    for (mo, prod, lead, hz, win), g in t.groupby(["month", "product", "lead", "hazard", "window"]):
        if prod == "spc":  # the same SPC outlook is paired with every run of that day; count it once
            g = g.drop_duplicates(["date", "lead", "spc_issue", "hazard", "window"])
        bs, bss_c, bss_s = pooled(g)
        lo, hi = boot_ci(g)
        rep = g.n_reports.sum()
        rows.append(dict(month=mo, product=prod, lead=int(lead), hazard=hz, window=win, n_fcst=len(g), n_days=g.date.nunique(),
                         n_event_days=int((g.n_reports > 0).sum()), n_reports=int(rep), bs=bs, bss_clim=bss_c,
                         bss_sample=bss_s, bss_ci90_lo=lo, bss_ci90_hi=hi, auc_mean=g.auc.mean(),
                         hit_15=float((g.hit_15 * g.n_reports).sum() / rep) if rep else np.nan,
                         area_15_km2_mean=g.area_15_km2.mean()))
    s = pd.DataFrame(rows)
    # head to head: same run, date, lead, hazard, full day
    h = t[t.window == "1212"].pivot_table(index=["month", "run", "date", "lead", "hazard"], columns="product", values="bs")
    if "spc" in h and "hhwx" in h:
        h = h.dropna(subset=["spc", "hhwx"]).reset_index()
        w = h.groupby(["month", "lead", "hazard"]).apply(lambda x: (x.hhwx < x.spc).mean(), include_groups=False).rename("hhwx_wins")
        s = s.merge(w.reset_index(), on=["month", "lead", "hazard"], how="left")
    ref_note = "climatology clim_v1" if t.bs_clim.notna().any() else "sample base rate (no climatology file yet)"
    md = ["# Monthly verification summary", "",
          f"Full day 12-12Z, report within 40 km, CONUS 0.5 deg points, all days incl. quiet ones. BSS reference: {ref_note}. "
          "CI = 90% day-bootstrap. hit15 = share of reports inside P >= 15%. Wins = share of days HHwx Brier < SPC Brier.", ""]
    for mo, g in s[s.window == "1212"].groupby("month"):
        md += [f"## {mo}", "", "| Lead | Hazard | Days (event) | HHwx BSS [90% CI] | SPC BSS | HHwx wins | hit15 HHwx / SPC | 15% area km2 HHwx / SPC | AUC HHwx / SPC |",
               "|---|---|---|---|---|---|---|---|---|"]
        for (ld, hz), x in g.groupby(["lead", "hazard"]):
            hh = x[x["product"] == "hhwx"]
            sp = x[x["product"] == "spc"]
            if not len(hh):
                continue
            hh = hh.iloc[0]
            col = "bss_clim" if pd.notna(hh.bss_clim) else "bss_sample"
            spv = f"{sp.iloc[0][col]:+.3f}" if len(sp) else "-"
            wins = f"{hh.hhwx_wins:.0%}" if "hhwx_wins" in hh and pd.notna(hh.get("hhwx_wins")) else "-"
            f = lambda v, fmt: format(v, fmt) if pd.notna(v) else "-"
            md.append(f"| D{ld} | {hz} | {hh.n_days} ({hh.n_event_days}) | {hh[col]:+.3f} [{f(hh.bss_ci90_lo, '+.3f')}, "
                      f"{f(hh.bss_ci90_hi, '+.3f')}] | {spv} | {wins} | {f(hh.hit_15, '.0%')} / "
                      f"{f(sp.iloc[0].hit_15, '.0%') if len(sp) else '-'} | {f(hh.area_15_km2_mean, ',.0f')} / "
                      f"{f(sp.iloc[0].area_15_km2_mean, ',.0f') if len(sp) else '-'} | {f(hh.auc_mean, '.2f')} / "
                      f"{f(sp.iloc[0].auc_mean, '.2f') if len(sp) else '-'} |")
        md.append("")
    return s, "\n".join(md) + "\n"


def cmd_summary(a):
    from daily_run import open_archive
    arch = open_archive(a.archive)
    s, md = monthly_summary(load_table(arch, "verification.csv", COLS))
    print(md)
    if not a.dry_run:
        arch.put_bytes(s.to_csv(index=False).encode(), "verification/monthly_summary.csv")
        arch.put_bytes(md.encode(), "verification/monthly_summary.md")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("run")
    p.add_argument("--archive", default="r2")
    p.add_argument("--now", default="")
    p.add_argument("--dry-run", action="store_true", help="list eligible forecasts; no fetches, no writes")
    p.add_argument("--no-fetch", action="store_true", help="use only reports / outlooks already in the archive")
    p.add_argument("--report-dir", default="", help="also write checkin.txt, monthly_summary.md, new_rows.csv here")
    p = sp.add_parser("summary")
    p.add_argument("--archive", default="r2")
    p.add_argument("--dry-run", action="store_true")
    p = sp.add_parser("build-clim")
    p.add_argument("--out", default="clim_v1.npz")
    p.add_argument("--years", type=int, nargs=2, default=[2005, 2024])
    wcm = "https://www.spc.noaa.gov/wcm/data/"
    p.add_argument("--tor-url", default=wcm + "1950-2024_actual_tornadoes.csv")
    p.add_argument("--hail-url", default=wcm + "1955-2024_hail.csv")
    p.add_argument("--wind-url", default=wcm + "1955-2024_wind.csv")
    a = ap.parse_args(argv)
    return {"run": cmd_run, "summary": cmd_summary, "build-clim": build_clim}[a.cmd](a) or 0


if __name__ == "__main__":
    sys.exit(main())
