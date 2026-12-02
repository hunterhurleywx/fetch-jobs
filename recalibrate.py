"""Monthly recalibration of the live any-severe and per-hazard calibrations on every verified day (+ the 14 seed cases).

    python recalibrate.py export-seed [--dry-run]                      # local, once: small seed file from the 14 cases
    python recalibrate.py refit [--archive r2|<dir>] [--out-dir recal_out] [--promote] [--dry-run]

Functional form (unchanged from calibrate.py / calibrate_hazards.py): logistic regression on logit(raw index), x clipped
to [0.001, 0.999], area-weighted (cos lat), sklearn C = 1.0, stored as a 101-point table index -> prob, plus the base-rate
logit shift  shift = logit(p_clim) - logit(p_train)  with p_clim the 2025 climatological area fraction
(calib/base_rate_2025-01-01_2025-12-31.csv; frac / frac_tornado / frac_wind / frac_hail) and p_train the mean per-day
event area fraction of the training days. Applied exactly as calibrate_hazards.calibrated(). Products: any (applied to
the blend's raw 'sev'; file calibration_anysevere_14case.json), tor / wind / hail (calibration_hazards.json entries).
The fit is done on binned logit(x) (2,000 bins; sums of weights per bin and class), which gives the same optimum as the
per-point fit to within the bin width (0.007 in logit).

Training rows: the US grid points (verify_case.DOM and the US mask) of
  * the seed: those of the 14 calibration cases (calibration_anysevere_14case.json 'trained_on') that have the
    track-record blend saved (consistency_raw_d<L>_track.npz, the live blend method; 9 of 14 on 2 Dec 2026, 69 case-
    leads), every such lead, labels = reports of that hazard within 40 km (calib/seed_14case.npz, export-seed);
  * every verified daily forecast (verification.csv rows product=hhwx, hazard=any, window=1212, status=ok): raw index
    raw_<hazard> from <run>/<date>/probs.npz, labels from the frozen reports/reports_<date>.csv.

PRE-REGISTERED PROMOTION RULE (fixed 2 Dec 2026, before any daily data exist; do not change after seeing results):
 1. Decided separately for each product (any, tor, wind, hail). Hazards stay capped at any-severe when used.
 2. Minimum sample: >= 30 distinct verified convective days, and >= 5 of them with >= 1 report of that product's
    hazard. Otherwise: KEEP (reason 'insufficient').
 3. Out-of-sample test = leave-one-day-out over the verified days only (the seed cases are hand-picked active days and
    are never scored): for each verified convective day d, the candidate is refit on the seed + all other verified days
    (shift recomputed from those training days) and predicts every forecast (all runs and leads) for d. The incumbent
    is the calibration file in use, applied unchanged (if its own fit included d it is in-sample there, which favours
    keeping it: deliberately conservative).
 4. Score = area-weighted Brier score over all US points of all held-out forecasts, pooled.
 5. PROMOTE iff BS(candidate) < BS(incumbent) AND, in 2,000 bootstrap resamples of the verified days (seed 12345),
    BS(candidate) < BS(incumbent) in >= 90% of resamples. Otherwise KEEP.
 6. A promoted product's new table is the fit on the seed + ALL verified days. It is written with a version stamp
    (vYYYYMMDD) and its test numbers; products that are kept are copied unchanged. The block (21-03Z) calibration is
    not refit by this script (v1).
Nothing goes live from here unless daily.yml runs with calibration=promoted (Hunter's decision; default 'repo').
"""
import argparse
import io
import json
import os
import sys
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import verify_case as vc  # noqa: E402
from config import CASES_DIR  # noqa: E402

PRODUCTS = ("any", "tor", "wind", "hail")
REPORT_TYPE = {"any": None, "tor": "tornado", "wind": "wind", "hail": "hail"}
CLIM_COL = {"any": "frac", "tor": "frac_tornado", "wind": "frac_wind", "hail": "frac_hail"}
SEED_KEY = {"any": "sev", "tor": "tor", "wind": "wind", "hail": "hail"}
MIN_DAYS, MIN_EVENT_DAYS = 30, 5
N_BOOT, BOOT_LEVEL, BOOT_SEED = 2000, 0.90, 12345
NB = 2000
EDGES = np.linspace(np.log(1e-3 / (1 - 1e-3)), np.log((1 - 1e-3) / 1e-3), NB + 1)
CENTRES = 0.5 * (EDGES[:-1] + EDGES[1:])
XS = np.linspace(0, 1, 101)


def logit(x):
    x = np.clip(np.asarray(x, float), 1e-3, 1 - 1e-3)
    return np.log(x / (1 - x))


def calibrated(field, cal):
    """Identical to calibrate_hazards.calibrated (kept here so the cloud job needs no plotting stack; a unit test
    checks they agree): calibrated, base-rate-shifted probability in %."""
    p = np.clip(np.interp(field, cal["index"], cal["prob"]), 1e-6, 1 - 1e-6)
    return 100 / (1 + np.exp(-(np.log(p / (1 - p)) + cal["shift"])))


# ---------------------------------------------------------------------------------------------------------------
# data: one "group" per convective day (seed case or verified day), each with per-bin weight sums
# ---------------------------------------------------------------------------------------------------------------
class Group:
    """Rows of one convective day for one product: binned weights (for fitting) and the raw rows (for scoring)."""

    def __init__(self, x, y, w):
        self.x, self.y, self.w = np.asarray(x, float), np.asarray(y, float), np.asarray(w, float)
        b = np.clip(np.digitize(logit(self.x), EDGES) - 1, 0, NB - 1)
        self.pos = np.bincount(b, weights=self.w * self.y, minlength=NB)
        self.neg = np.bincount(b, weights=self.w * (1 - self.y), minlength=NB)
        self.frac = float((self.w * self.y).sum() / self.w.sum()) if self.w.sum() else 0.0
        self.n_fcst = 1

    def add(self, other):  # more forecasts (runs / leads) of the same day
        g = Group.__new__(Group)
        g.x, g.y, g.w = (np.concatenate([a, b]) for a, b in ((self.x, other.x), (self.y, other.y), (self.w, other.w)))
        g.pos, g.neg = self.pos + other.pos, self.neg + other.neg
        g.n_fcst = self.n_fcst + other.n_fcst
        g.frac = float((g.w * g.y).sum() / g.w.sum())
        return g


def fit_table(groups, p_clim):
    """Logistic on binned logit(x) over the given groups -> calibration dict in the live format."""
    from sklearn.linear_model import LogisticRegression
    pos = np.sum([g.pos for g in groups], axis=0)
    neg = np.sum([g.neg for g in groups], axis=0)
    k = (pos > 0) | (neg > 0)
    X = np.concatenate([CENTRES[k], CENTRES[k]]).reshape(-1, 1)
    yy = np.concatenate([np.ones(k.sum()), np.zeros(k.sum())])
    ww = np.concatenate([pos[k], neg[k]])
    keep = ww > 0
    lr = LogisticRegression(C=1.0).fit(X[keep], yy[keep], sample_weight=ww[keep])
    prob = lr.predict_proba(logit(XS).reshape(-1, 1))[:, 1]
    p_train = float(np.mean([g.frac for g in groups]))  # mean per-day event area fraction (as calibrate_hazards.py)
    shift = float(np.log(p_clim / (1 - p_clim)) - np.log(p_train / (1 - p_train)))
    return dict(index=XS.round(2).tolist(), prob=prob.round(5).tolist(), p_clim=round(p_clim, 5),
                p_train=round(p_train, 5), shift=round(shift, 3))


def brier_sums(cal, g):
    p = calibrated(g.x, cal) / 100
    return float((g.w * (p - g.y) ** 2).sum()), float(g.w.sum())


def decide(seed, verified, incumbent, p_clim, n_boot=N_BOOT, seed_rng=BOOT_SEED):
    """Apply the pre-registered rule to one product. seed / verified: {day: Group}. Returns (decision dict, final table)."""
    n_days = len(verified)
    n_event = sum(1 for g in verified.values() if g.y.sum() > 0)
    info = dict(n_verified_days=n_days, n_event_days=n_event, n_seed_days=len(seed))
    if n_days < MIN_DAYS or n_event < MIN_EVENT_DAYS:
        return dict(info, decision="KEEP", reason=f"insufficient (need >= {MIN_DAYS} days and >= {MIN_EVENT_DAYS} event days)"), None
    days = sorted(verified)
    cand, inc = np.zeros((n_days, 2)), np.zeros((n_days, 2))
    for i, d in enumerate(days):
        tr = list(seed.values()) + [verified[e] for e in days if e != d]
        cand[i] = brier_sums(fit_table(tr, p_clim), verified[d])
        inc[i] = brier_sums(incumbent, verified[d])
    bs_c, bs_i = cand[:, 0].sum() / cand[:, 1].sum(), inc[:, 0].sum() / inc[:, 1].sum()
    rng = np.random.default_rng(seed_rng)
    idx = rng.integers(0, n_days, (n_boot, n_days))
    better = (cand[idx, 0].sum(1) / cand[idx, 1].sum(1)) < (inc[idx, 0].sum(1) / inc[idx, 1].sum(1))
    frac = float(better.mean())
    info.update(bs_incumbent=bs_i, bs_candidate_lodo=bs_c, bss_vs_incumbent=1 - bs_c / bs_i if bs_i > 0 else np.nan,
                boot_frac_better=frac)
    if bs_c < bs_i and frac >= BOOT_LEVEL:
        return dict(info, decision="PROMOTE", reason=f"LODO Brier {bs_i:.5f} -> {bs_c:.5f}; better in {frac:.0%} of resamples"), \
            fit_table(list(seed.values()) + list(verified.values()), p_clim)
    return dict(info, decision="KEEP", reason=f"LODO Brier {bs_i:.5f} -> {bs_c:.5f}; better in {frac:.0%} of resamples "
                                             f"(needs lower and >= {BOOT_LEVEL:.0%})"), None


# ---------------------------------------------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------------------------------------------
def p_clim_for(prod):
    clim = pd.read_csv(os.path.join(HERE, "calib", "base_rate_2025-01-01_2025-12-31.csv"))
    return float(clim[CLIM_COL[prod]].mean())


def labels(rep, prod):
    r = rep if REPORT_TYPE[prod] is None or not len(rep) else rep[rep.type == REPORT_TYPE[prod]]
    return vc.report_mask(r) if len(r) else np.zeros(vc.LA.shape, bool)


def load_seed(path):
    """{prod: {case: Group}} from calib/seed_14case.npz (export-seed)."""
    out = {p: {} for p in PRODUCTS}
    if not os.path.exists(path):
        return out
    z = np.load(path)
    cases, grp, w = [str(c) for c in z["cases"]], z["group"], z["w"].astype(float)
    for p in PRODUCTS:
        x, y = z[f"x_{p}"].astype(float), z[f"y_{p}"].astype(float)
        for k, c in enumerate(cases):
            m = grp == k
            if m.any():
                out[p][c] = Group(x[m], y[m], w[m])
    return out


def load_verified(arch, table):
    """{prod: {date: Group}} from the archive's verified forecasts."""
    from verify_daily import read_reports
    out = {p: {} for p in PRODUCTS}
    ok = table[(table["product"] == "hhwx") & (table.hazard == "any") & (table.window.astype(str) == "1212")
               & (table.status == "ok")]
    reps = {}
    for r in ok.itertuples():
        d = str(r.date)
        pb = arch.get_bytes(f"{r.run}/{d}/probs.npz")
        if pb is None:
            continue
        if d not in reps:
            t = arch.get_bytes(f"reports/reports_{d.replace('-', '')}.csv")
            if t is None:
                continue
            reps[d] = read_reports(t.decode())
        with np.load(io.BytesIO(pb)) as z:
            us = z["us"].astype(bool) if "us" in z.files else np.ones(vc.LA.shape, bool)
            dom = vc.DOM & us
            for p in PRODUCTS:
                k = f"raw_{SEED_KEY[p]}"
                if k not in z.files:
                    continue
                g = Group(z[k][dom], labels(reps[d], p)[dom], vc.W[dom])
                out[p][d] = out[p][d].add(g) if d in out[p] else g
    return out


def incumbent_tables(arch):
    """The calibration in use: archive calibration/current/ if a version was promoted, else repo calib/."""
    tabs, src = {}, "repo calib/"
    blobs = {}
    for name in ("calibration_anysevere_14case.json", "calibration_hazards.json"):
        b = arch.get_bytes(f"calibration/current/{name}") if arch is not None else None
        if b is not None:
            src = "archive calibration/current/"
        blobs[name] = json.loads(b) if b is not None else json.load(open(os.path.join(HERE, "calib", name)))
    tabs["any"] = blobs["calibration_anysevere_14case.json"]
    for p in ("tor", "wind", "hail"):
        tabs[p] = blobs["calibration_hazards.json"][p]
    return tabs, blobs, src


# ---------------------------------------------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------------------------------------------
def cmd_export_seed(a):
    """Local, light: reads the 14 seed cases' small track-blend files (consistency_raw_d<L>_track.npz, ~100 KB each)
    and report CSVs from CASES_DIR; writes calib/seed_14case.npz (US points only, float16 x)."""
    cal = json.load(open(os.path.join(HERE, "calib", "calibration_anysevere_14case.json")))
    cases = cal["trained_on"]
    us = None
    xs = {p: [] for p in PRODUCTS}
    ys = {p: [] for p in PRODUCTS}
    ws, grp, found = [], [], []
    for k, c in enumerate(cases):
        rp = os.path.join(CASES_DIR, c, "spc", f"reports_{c.replace('-', '')}.csv")
        files = sorted(f for f in os.listdir(os.path.join(CASES_DIR, c, "output")) if f.startswith("consistency_raw_d")
                       and f.endswith("_track.npz")) if os.path.isdir(os.path.join(CASES_DIR, c, "output")) else []
        print(f"{c}: {len(files)} track-blend leads, reports {'yes' if os.path.exists(rp) else 'MISSING'}")
        found.append((c, len(files)))
        if a.dry_run or not files or not os.path.exists(rp):
            continue
        if us is None:
            import plot_hhwx
            us = plot_hhwx.us_mask()
        dom = vc.DOM & us
        from verify_daily import read_reports
        rep = read_reports(open(rp, encoding="utf-8").read())
        lab = {p: labels(rep, p)[dom] for p in PRODUCTS}
        for f in files:
            z = np.load(os.path.join(CASES_DIR, c, "output", f))
            if not all(SEED_KEY[p] in z.files for p in PRODUCTS):
                continue
            for p in PRODUCTS:
                xs[p].append(z[SEED_KEY[p]][dom].astype(np.float16))
                ys[p].append(lab[p])
            ws.append(vc.W[dom].astype(np.float32))
            grp.append(np.full(dom.sum(), k, np.int16))
    if a.dry_run:
        print(f"[dry-run] {sum(1 for _, n in found if n)} of {len(cases)} seed cases have track-blend files; nothing written")
        return 0
    out = os.path.join(HERE, "calib", "seed_14case.npz")
    np.savez_compressed(out, cases=np.array(cases), group=np.concatenate(grp), w=np.concatenate(ws),
                        **{f"x_{p}": np.concatenate(xs[p]) for p in PRODUCTS},
                        **{f"y_{p}": np.concatenate(ys[p]) for p in PRODUCTS},
                        note=np.array("14 seed cases, track-blend raw index (consistency_raw_d<L>_track.npz), US points"))
    print(f"-> {out} ({os.path.getsize(out) / 1e6:.1f} MB)")
    return 0


def cmd_refit(a):
    from daily_run import open_archive
    from verify_daily import COLS, load_table
    arch = open_archive(a.archive) if a.archive else None
    table = load_table(arch, "verification.csv", COLS) if arch is not None else pd.DataFrame(columns=COLS)
    seed = load_seed(a.seed)
    tabs, blobs, src = incumbent_tables(arch)
    print(f"incumbent: {src}; seed days: {len(seed['any'])}; verification rows: {len(table)}")
    if a.dry_run:
        ok = table[(table["product"] == "hhwx") & (table.hazard == "any") & (table.status == "ok")] if len(table) else table
        print(f"[dry-run] {ok.date.nunique() if len(ok) else 0} verified days available (rule needs >= {MIN_DAYS});"
              " nothing fitted or written")
        return 0
    verified = load_verified(arch, table) if arch is not None else {p: {} for p in PRODUCTS}
    version = "v" + datetime.now(timezone.utc).strftime("%Y%m%d")
    report = dict(version=version, run_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%MZ"), incumbent=src,
                  rule="recalibrate.py docstring (pre-registered 2 Dec 2026)", products={})
    new_any, new_haz = dict(blobs["calibration_anysevere_14case.json"]), json.loads(json.dumps(blobs["calibration_hazards.json"]))
    promoted = []
    for p in PRODUCTS:
        dec, tab = decide(seed[p], verified[p], tabs[p], p_clim_for(p))
        report["products"][p] = dec
        print(f"{p:5s} {dec['decision']:8s} {dec['reason']}")
        if tab is not None:
            promoted.append(p)
            stamp = dict(version=version, trained_on_days=len(seed[p]) + len(verified[p]), test=dec,
                         note=f"recalibrate.py {version}: seed 14 cases + {len(verified[p])} verified days; same form as calibrate_hazards.py")
            if p == "any":
                new_any.update(tab, **stamp)
            else:
                new_haz[p] = dict(tab, **stamp)
    os.makedirs(a.out_dir, exist_ok=True)
    files = {"recal_report.json": report}
    if promoted:
        new_any.setdefault("version", blobs["calibration_anysevere_14case.json"].get("version", "14-case"))
        new_haz["version"] = version
        files["calibration_anysevere_14case.json"] = new_any
        files["calibration_hazards.json"] = new_haz
    for n, body in files.items():
        with open(os.path.join(a.out_dir, n), "w") as f:
            json.dump(body, f, indent=1, default=float)
    print(f"-> {a.out_dir}: {', '.join(files)}" + (f"; promoted: {', '.join(promoted)}" if promoted else "; nothing promoted"))
    if arch is not None and a.promote:
        arch.put_bytes(json.dumps(report, indent=1, default=float).encode(), f"calibration/{version}/recal_report.json")
        if promoted:
            for n in ("calibration_anysevere_14case.json", "calibration_hazards.json"):
                body = json.dumps(files[n], indent=1, default=float).encode()
                arch.put_bytes(body, f"calibration/{version}/{n}")
                arch.put_bytes(body, f"calibration/current/{n}")
            print(f"promoted to {arch}calibration/current/ (used only when daily.yml runs with calibration=promoted)")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("export-seed")
    p.add_argument("--dry-run", action="store_true")
    p = sp.add_parser("refit")
    p.add_argument("--archive", default="r2", help="r2 or a local folder; empty = seed only (no verified days)")
    p.add_argument("--seed", default=os.path.join(HERE, "calib", "seed_14case.npz"))
    p.add_argument("--out-dir", default="recal_out")
    p.add_argument("--promote", action="store_true", help="write promoted tables to the archive's calibration/current/")
    p.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    return {"export-seed": cmd_export_seed, "refit": cmd_refit}[a.cmd](a) or 0


if __name__ == "__main__":
    sys.exit(main())
