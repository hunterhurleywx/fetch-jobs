#!/usr/bin/env python
"""obs_points.py: point soundings for ANY date + named points (CLOUD ONLY: GitHub Actions obs_points.yml).

Generalises the sounding half of obs_case2.py (which is hard-wired to 29 Nov 2026). Reuses its GRIB point
extraction (byte-range reads of only the needed messages), profile builder, parameter maths and skew-T helper.

Subcommands (each one GitHub job; outputs are small PNG/CSV/JSON, no grids):
  profiles --src rap|rapHH|hrrrHH   RAP 00 h analyses (src=rap), RAP HHZ run forecasts (rapHH) or HRRR HHZ run
                                    forecasts (hrrrHH, wrfprs) at the points, at --valids (hours after 00Z of --date;
                                    24 = 00Z next day)
  raob --times 12,24,36             observed RAOBs (IEM JSON; all sites at that time, so specials are included)
  final --prof DIR                  parameters (SB/ML/MU CAPE, CIN, LCL, LFC, lapse rates, SRH, shear, PWAT,
                                    effective layer), skew-T + hodograph PNGs per point, RAOB PNGs, tables, CSV

Points: --points "NAME:lat:lon,NAME:lat:lon,..." (lon negative west).
"""
import argparse
import csv
import glob
import json
import os
import time
import traceback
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
        "sfc_td_f", "sfc_wind_kt", "sfc_wdir", "sfc_p", "m_sbcape", "m_mlcape", "m_mucape", "m_srh01", "m_srh03",
        "mslp", "refc"]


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
    for item in s.split(","):
        item = item.strip()
        if not item:
            continue
        n, la, lo = item.split(":")
        P[n.strip()] = (float(la), float(lo))
    return P


def jobs_for(src, valids):
    J = []
    if src == "rap":
        for v in valids:
            J.append(("RAP", "anl", v, 0, [oc.rap_url(v, 0)]))
        return J
    model, run = ("RAP", int(src[3:])) if src.startswith("rap") else ("HRRR", int(src[4:]))
    init = DAY + timedelta(hours=run)
    for v in valids:
        fh = int((v - init).total_seconds() // 3600)
        if fh < 0 or fh > (51 if model == "RAP" else 48):
            continue
        url = oc.rap_url(init, fh) if model == "RAP" else o2.hrrr_prs(init, fh)
        J.append((model, f"{run:02d}Z", v, fh, [url]))
    return J


def cmd_profiles(a):
    o2.POINTS2 = parse_points(a.points)
    valids = [DAY + timedelta(hours=int(h)) for h in a.valids.split(",")]
    recs = []
    for model, run, v, fh, urls in jobs_for(a.src, valids):
        t0 = time.time()
        F, err = {}, None
        try:
            for u in urls:
                f = o2.extract(u)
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


def cmd_final(a):
    PTS = parse_points(a.points)
    o2.POINTS2 = PTS
    o2.DAY = DAY
    recs = []
    for f in sorted(glob.glob(os.path.join(a.prof, "**", "prof_*.json"), recursive=True)):
        recs += json.load(open(f))
    log("profile records", len(recs))
    errs = [f"{r['model']} {r['run']} f{r['fh']} {r['valid']}: {r['error']}" for r in recs if r["error"]]
    PROF, PAR = {}, {}
    for r in recs:
        if r["error"]:
            continue
        for pt in PTS:
            P = o2.build_profile(r["fields"], pt)
            if P is None or len(P["p"]) < 10:
                continue
            key = (r["model"], r["run"], r["valid"], pt)
            try:
                prm = o2.params2(P, eff=True)
            except Exception as e:
                log("params fail", key, e)
                continue
            prm["fh"] = r["fh"]
            for mk in ("m_sbcape", "m_mlcape", "m_mucape", "m_srh01", "m_srh03", "mslp", "refc"):
                v = r["fields"].get(mk, {}).get(pt)
                if v is not None:
                    prm[mk] = round(v / (100.0 if mk == "mslp" else 1.0), 1)
            PROF[key], PAR[key] = P, prm
    log("model profiles", len(PROF))
    # observed RAOBs
    RPROF, RPAR = {}, {}
    rf = os.path.join(a.prof, "raob_profiles.json")
    hits = glob.glob(os.path.join(a.prof, "**", "raob_profiles.json"), recursive=True)
    if hits:
        rf = hits[0]
    if os.path.exists(rf):
        for r in json.load(open(rf)):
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
    with open(os.path.join(OUT, "sounding_params.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["source", "run", "fh", "valid", "point", "lat", "lon"] + KEYS)
        for (m, run, v, pt), prm in sorted(PAR.items(), key=lambda x: (x[0][3], x[0][2], x[0][0], x[0][1])):
            wr.writerow([m, run, prm.get("fh"), v, pt, *PTS[pt]] + [prm.get(k) for k in KEYS])
        for (s, v), prm in sorted(RPAR.items(), key=lambda x: (x[0][1], x[0][0])):
            la, lo = oc.RAOB_TABLE.get(s, (None, None, None))[1:] if s in oc.RAOB_TABLE else (None, None)
            wr.writerow(["RAOB", "obs", 0, v, s, la, lo] + [prm.get(k) for k in KEYS])
    valids = sorted({k[2] for k in PAR})
    # per-point skew-T: RAP analysis at each valid (fallback: first available run), HRRR 12Z overlay (thin)
    for pt, (la, lo) in PTS.items():
        vs = [v for v in valids if any(k[2] == v and k[3] == pt for k in PAR)]
        if not vs:
            continue
        n = len(vs)
        fig = plt.figure(figsize=(6.2 * n, 7.4))
        for i, v in enumerate(vs):
            cand = [k for k in PAR if k[2] == v and k[3] == pt]
            main = ("RAP", "anl", v, pt) if ("RAP", "anl", v, pt) in PAR else sorted(cand)[0]
            m, run = main[0], main[1]
            lab = f"{m} {'00 h analysis' if run == 'anl' else run + ' f%02d' % PAR[main]['fh']}"
            skew = o2._skew(fig, (1, n, i + 1), PROF[main], f"{pt} {la:.2f}N {abs(lo):.2f}W  {lab}  valid {v[-3:]}",
                            PAR[main])
            ov = [k for k in cand if k[0] == "HRRR" and k != main]
            if ov:
                k2 = sorted(ov)[-1]
                P2 = PROF[k2]
                skew.plot(P2["p"], P2["T"], color="tab:orange", lw=0.9)
                skew.plot(P2["p"], P2["Td"], color="tab:orange", lw=0.9, ls="--")
                skew.ax.text(0.01, 0.99, f"orange = HRRR {k2[1]} f{PAR[k2]['fh']:02d}", transform=skew.ax.transAxes,
                             fontsize=7, va="top", color="tab:orange")
        fig.suptitle(f"{pt}: model point soundings, {DAY:%d %b %Y} convective day (ANL = RAP 00 h; FCST = HRRR). "
                     f"Dotted = surface parcel; hodograph 0-9 km (kt), dot = Bunkers RM", fontsize=10, x=0.01,
                     ha="left")
        save(fig, f"snd_{pt.lower()}.png")
    # comparison overlay per valid: all points, RAP analysis, lowest 300 hPa + hodographs
    from metpy.plots import Hodograph
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for v in valids:
        keys = [("RAP", "anl", v, pt) for pt in PTS if ("RAP", "anl", v, pt) in PAR]
        if not keys:
            continue
        fig = plt.figure(figsize=(15, 7.5))
        skew = o2._new_skew(fig, (0.04, 0.08, 0.45, 0.84), f"RAP 00 h analysis, valid {v}: all points")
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
    # parameter tables
    rows, labels = [], []
    for pt in PTS:
        for v in valids:
            k = ("RAP", "anl", v, pt)
            if k in PAR:
                labels.append(f"{pt} {v[8:10]}/{v[-3:]}")
                rows.append([_fmt(PAR[k], c) for c in TAB_COLS])
    table_png(rows, labels, f"RAP 00 h analysis parameters at the points ({DAY:%d %b %Y}); m AGL, J/kg, C/km, m2/s2",
              "table_rap_anl.png")
    rows, labels = [], []
    for (m, run, v, pt), prm in sorted(PAR.items(), key=lambda x: (x[0][3], x[0][2], x[0][0], x[0][1])):
        if m == "RAP" and run == "anl":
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
    dump("summary_points.json", dict(points=PTS, valids=valids, errors=errs, n_model=len(PAR), n_raob=len(RPAR),
                                     raob=sorted(f"{s} {v}" for s, v in RPAR)))


def main():
    global DAY, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["profiles", "raob", "final"])
    ap.add_argument("--date", required=True)
    ap.add_argument("--src", default="rap")
    ap.add_argument("--points", default="")
    ap.add_argument("--valids", default="18,21,24,27")
    ap.add_argument("--times", default="12,24,36")
    ap.add_argument("--sites", default="KSGF,KLZK,KILX,KDVN,KTOP,KOAX,KOHX,KJAN,KLCH,KSHV")
    ap.add_argument("--prof", default="prof")
    ap.add_argument("--out", default="pts_out")
    a = ap.parse_args()
    OUT = a.out
    os.makedirs(OUT, exist_ok=True)
    DAY = datetime.strptime(a.date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    oc.CASE.update(day=DAY)
    t0 = time.time()
    try:
        {"profiles": cmd_profiles, "raob": cmd_raob, "final": cmd_final}[a.cmd](a)
    except Exception as e:
        traceback.print_exc()
        dump(f"error_{a.cmd}.json", {"error": repr(e)})
    log(f"{a.cmd} done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
