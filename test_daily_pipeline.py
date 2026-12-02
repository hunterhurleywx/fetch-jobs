"""Offline tests for the daily pipeline (no network, no model data): metrics, SPC rasters, the planner, publish to a
local archive, end-to-end verification on a synthetic archive (incl. a zero-report day) and the recalibration rule.

    python test_daily_pipeline.py          (or: python -m pytest test_daily_pipeline.py -q)
"""
import io
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import daily_run as dr  # noqa: E402
import recalibrate as rc  # noqa: E402
import verify_daily as vd  # noqa: E402
import verify_case as vc  # noqa: E402

LA, LO = vc.LA, vc.LO


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(b))


# ---------------------------------------------------------------------------------------------------------------- metrics
def test_brier_and_auc():
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.1).astype(float)
    w = rng.uniform(0.5, 1.0, 5000)
    assert vd.brier(y, y, w) == 0.0
    ybar = (w * y).sum() / w.sum()
    assert close(vd.brier(np.full_like(y, ybar), y, w), ybar * (1 - ybar))  # climatology forecast: BS = ybar(1-ybar)
    assert close(vd.auc_w(y, y, w), 1.0)
    assert close(vd.auc_w(1 - y, y, w), 0.0)
    assert close(vd.auc_w(np.zeros_like(y), y, w), 0.5)  # all tied: half credit
    assert abs(vd.auc_w(rng.random(5000), y, w) - 0.5) < 0.05
    assert np.isnan(vd.auc_w(rng.random(10), np.zeros(10), np.ones(10)))
    assert close(vd.aupr_w(y, y, w), 1.0)
    assert abs(vd.aupr_w(np.zeros_like(y), y, w) - ybar) < 1e-9  # no ranking: precision = base rate
    # unweighted AUC agrees with the rank formula of verify_case.auc on a grid
    s = rng.random(LA.shape)
    lab = rng.random(LA.shape) < 0.05
    assert close(vd.auc_w(s[vc.DOM], lab[vc.DOM], vc.W[vc.DOM]), vc.auc(s, lab, vc.W), 1e-6)


def test_reliability_sums():
    rng = np.random.default_rng(1)
    p = rng.uniform(0, 80, 2000)
    y = (rng.random(2000) < p / 100).astype(float)
    w = np.ones(2000)
    rel = vd.reliability(p, y, w)
    assert len(rel) == 8
    assert close(sum(r[2] for r in rel), 2000)
    assert close(sum(r[3] for r in rel), (p / 100).sum(), 1e-9)
    assert close(sum(r[4] for r in rel), y.sum())


def report_df(points, typ="wind", date="2026-11-02", time=2200):
    return pd.DataFrame(dict(type=typ, date_utc=date, time_utc=time, lat=[p[0] for p in points], lon=[p[1] for p in points]))


def test_score_grid_hits_and_quiet_day():
    us = np.ones(LA.shape, bool)
    dom = vc.DOM & us
    pct = np.zeros(LA.shape)
    box = (LA >= 34) & (LA <= 37) & (LO >= -99) & (LO <= -95)
    pct[box] = 20.0
    rep = report_df([(35.5, -97.5), (35.0, -96.0), (40.0, -90.0)])
    m, rel = vd.score_grid(pct, rep, dom)
    assert m["n_reports"] == 3
    assert close(m["hit_15"], 2 / 3) and close(m["hit_30"], 0.0)
    assert m["area_15_km2"] > 0 and close(m["area_15_km2"], m["area_5_km2"])
    assert 0.5 < m["auc"] <= 1.0
    # quiet day: no reports -> Brier = weighted mean p^2, AUC / hit rates undefined, still a row
    q, _ = vd.score_grid(pct, report_df([]), dom)
    w = vc.W[dom]
    assert q["n_reports"] == 0 and q["sum_wy"] == 0
    assert close(q["bs"], float((w * (pct[dom] / 100) ** 2).sum() / w.sum()))
    assert np.isnan(q["auc"]) and np.isnan(q["hit_15"])
    # climatology reference
    c, _ = vd.score_grid(pct, rep, dom, clim=np.full(LA.shape, 0.01))
    assert np.isfinite(c["bss_clim"]) and close(c["bss_clim"], 1 - c["bs"] / c["bs_clim"])


# ---------------------------------------------------------------------------------------------------------------- SPC
def write_geojson(path, feats):
    fc = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"level": lab},
         "geometry": {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]}}
        for lab, (w, e, s, n) in feats]}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(fc, f)


def test_spc_raster():
    with tempfile.TemporaryDirectory() as t:
        p = os.path.join(t, "prob.geojson")
        write_geojson(p, [("0.05", (-100, -90, 30, 40)), ("0.15", (-98, -94, 33, 37)), ("SIGN", (-97, -95, 34, 36))])
        g = vd.spc_grid(vd.load_features(p), categorical=False)
        assert g[int((35 - 20) / .5), int((-96 + 130) / .5)] == 15  # inside 15 (SIGN ignored)
        assert g[int((31 - 20) / .5), int((-99 + 130) / .5)] == 5
        assert g[int((45 - 20) / .5), int((-80 + 130) / .5)] == 0
        c = os.path.join(t, "cat.geojson")
        write_geojson(c, [("TSTM", (-110, -80, 25, 45)), ("MRGL", (-100, -90, 30, 40)), ("SLGT", (-98, -94, 33, 37))])
        gc = vd.spc_grid(vd.load_features(c), categorical=True)
        assert gc[int((35 - 20) / .5), int((-96 + 130) / .5)] == 15
        assert gc[int((31 - 20) / .5), int((-99 + 130) / .5)] == 5
        assert gc[int((26 - 20) / .5), int((-108 + 130) / .5)] == 0  # TSTM is not severe
        empty = os.path.join(t, "none.geojson")
        with open(empty, "w") as f:
            json.dump({"type": "FeatureCollection", "features": []}, f)
        assert vd.load_features(empty) == [] and vd.spc_grid([], False).max() == 0  # "no areas" = a valid 0 forecast
        assert vd.load_features(os.path.join(t, "missing.geojson")) is None


def test_spc_sources_mapping():
    d = datetime(2026, 12, 5).date()
    assert vd.spc_sources(d, 1, 0, "x")[1] == "D1 0600Z"
    s2, l2 = vd.spc_sources(d, 2, 12, "x")
    assert l2 == "D2 1730Z" and s2["tor"][0].endswith("day2_1730z_issued_20261204_torn.geojson")
    s3, _ = vd.spc_sources(d, 3, 0, "x")
    assert list(s3) == ["any"] and s3["any"][0].endswith("day3_0730z_issued_20261203_prob.geojson")
    s6, _ = vd.spc_sources(d, 6, 0, "x")
    assert s6["any"][0].endswith("day6_issued_20261130.geojson")


# ---------------------------------------------------------------------------------------------------------------- plan
def test_plan_morning():
    p = dr.make_plan(datetime(2026, 12, 2, 9, 40), offline=True)
    assert p["run"] == "2026120200" and p["skip"] == ""
    assert [r["day"] for r in p["days"]] == list(range(1, 9))
    d1, d2, d3 = p["days"][0], p["days"][1], p["days"][2]
    assert d1["date"] == "2026-12-02" and d2["date"] == "2026-12-03" and p["days"][-1]["date"] == "2026-12-09"
    assert "hrrr:2026120112,2026120118,2026120200,2026120206" in d1["cam_runs"]
    assert "rap:2026120109,2026120115,2026120121,2026120203" in d1["cam_runs"]  # RAP from 03Z the day before
    assert "hrrr:2026120200,2026120206" in d2["cam_runs"] and "rap:2026120203" in d2["cam_runs"]
    assert "refs:2026120112,2026120118,2026120200" in d2["cam_runs"] and "rrfs:" in d2["cam_runs"]
    assert d3["cam_runs"] == "" and all(r["pool_end"] == "2026120200" for r in p["days"])


def test_plan_evening_and_early():
    p = dr.make_plan(datetime(2026, 12, 2, 21, 10), offline=True)
    assert p["run"] == "2026120212" and [r["day"] for r in p["days"]] == list(range(2, 9))
    e = dr.make_plan(datetime(2026, 12, 2, 7, 30), offline=True)
    assert e["run"] == "2026120200" and e["skip"] == "eps:2026120200"  # EPS 00Z not complete yet: left out as by hand
    f = dr.make_plan(datetime(2026, 12, 2, 9, 40), cycle="2026120118", days=[3, 4], offline=True)
    assert f["run"] == "2026120118" and [r["day"] for r in f["days"]] == [3, 4]


# ---------------------------------------------------------------------------------------------------------------- publish
def fake_probs(level=20.0, box=((34, 37), (-99, -95))):
    g = np.zeros(LA.shape, np.float32)
    m = (LA >= box[0][0]) & (LA <= box[0][1]) & (LO >= box[1][0]) & (LO <= box[1][1])
    g[m] = level
    rng = np.random.default_rng(3)
    raw = np.clip(g / 100 + rng.uniform(0, 0.02, LA.shape), 0, 1).astype(np.float32)
    return dict(sev=g, tor=g / 4, wind=g * 0.8, hail=g / 3, b_sev=g / 2, b_tor=g / 8, b_wind=g / 2.5, b_hail=g / 6,
                raw_sev=raw, raw_tor=raw / 4, raw_wind=raw * 0.8, raw_hail=raw / 3, us=np.ones(LA.shape, bool))


def make_day_outputs(root, days):
    for d in days:
        o = os.path.join(root, d["date"])
        os.makedirs(o, exist_ok=True)
        np.savez_compressed(os.path.join(o, "probs.npz"), **fake_probs())
        open(os.path.join(o, "panel_blend.png"), "wb").write(b"\x89PNG fake")
        open(os.path.join(o, "panel_2103_blend.png"), "wb").write(b"\x89PNG fake")
        json.dump(dict(date=d["date"], day=d["day"], lead=int(d["lead"]), weekday=d["weekday"], failures=[],
                       maxima={"full_day": {"sev": {"max": 20.0, "lat": 35.0, "lon": -97.0}}}),
                  open(os.path.join(o, "summary.json"), "w"))


def test_publish_local_archive_and_site():
    with tempfile.TemporaryDirectory() as t:
        p = dr.make_plan(datetime(2026, 11, 1, 9, 40), days=[2, 3], offline=True)
        json.dump(p, open(os.path.join(t, "plan.json"), "w"))
        make_day_outputs(os.path.join(t, "in"), p["days"][:1])  # Day 3 "failed": no outputs
        dr.main(["publish", "--in", os.path.join(t, "in"), "--plan", os.path.join(t, "plan.json"),
                 "--archive", os.path.join(t, "arch"), "--pages-dir", os.path.join(t, "site")])
        arch = dr.LocalArchive(os.path.join(t, "arch"))
        keys = arch.list()
        assert f"{p['run']}/2026-11-02/probs.npz" in keys and f"{p['run']}/summary.json" in keys and "index.json" in keys
        s = json.loads(arch.get_bytes(f"{p['run']}/summary.json"))
        assert len(s["days"]) == 1 and any("no products" in x for x in s["failures"])
        assert os.path.exists(os.path.join(t, "site", "index.html"))
        assert arch.dirs("") == [p["run"]]


# ---------------------------------------------------------------------------------------------------------------- verify
def build_archive(root, with_clim):
    arch = dr.LocalArchive(root)
    run = "2026110100"
    days = [dict(day=2, date="2026-11-02", lead="2", weekday="Mon 02 Nov"),
            dict(day=3, date="2026-11-03", lead="3", weekday="Tue 03 Nov")]
    arch.put_bytes(json.dumps(dict(run=run, published_utc="2026-11-01 10:05", days=days, failures=["Day 4: test"])).encode(),
                   f"{run}/summary.json")
    for d in days:
        b = io.BytesIO()
        np.savez_compressed(b, **fake_probs())
        arch.put_bytes(b.getvalue(), f"{run}/{d['date']}/probs.npz")
    rep = pd.concat([report_df([(35.5, -97.5), (35.2, -96.5)], "wind"),
                     report_df([(36.0, -97.0)], "tornado", time=100, date="2026-11-03"),
                     report_df([(41.0, -88.0)], "hail", time=1500)], ignore_index=True)
    arch.put_bytes(rep.to_csv(index=False).encode(), "reports/reports_20261102.csv")
    arch.put_bytes(b"type,date_utc,time_utc,magnitude,location,county,state,lat,lon,comments\n", "reports/reports_20261103.csv")
    tmp = tempfile.mkdtemp()
    for n, cat in (("cat", True), ("torn", False), ("wind", False), ("hail", False)):
        p = os.path.join(tmp, f"day2_0600z_issued_20261101_{n}.geojson")
        write_geojson(p, [("SLGT" if cat else "0.15", (-99, -95, 34, 37))] if n != "hail" else [])
        arch.put(p, f"spc/2026-11-02/{os.path.basename(p)}")
    p = os.path.join(tmp, "day3_0730z_issued_20261101_prob.geojson")
    write_geojson(p, [("0.05", (-100, -94, 33, 38))])
    arch.put(p, "spc/2026-11-03/day3_0730z_issued_20261101_prob.geojson")
    shutil.rmtree(tmp)
    if with_clim:
        b = io.BytesIO()
        np.savez_compressed(b, **{h: np.full((366,) + LA.shape, 0.01, np.float32) for h in vd.HAZARDS})
        arch.put_bytes(b.getvalue(), "climatology/clim_v1.npz")
    return arch


def test_verify_end_to_end():
    for with_clim in (False, True):
        with tempfile.TemporaryDirectory() as t:
            arch = build_archive(os.path.join(t, "a"), with_clim)
            # too early: nothing eligible
            vd.main(["run", "--archive", arch.root, "--now", "2026-11-03T14:30", "--no-fetch", "--dry-run"])
            vd.main(["run", "--archive", arch.root, "--now", "2026-11-06T14:30", "--no-fetch", "--report-dir", os.path.join(t, "rep")])
            tab = pd.read_csv(io.BytesIO(arch.get_bytes("verification/verification.csv")), dtype={"run": str})
            ok = tab[tab.status == "ok"]
            assert set(ok["product"]) == {"hhwx", "spc"}
            h2 = ok[(ok["product"] == "hhwx") & (ok.date == "2026-11-02") & (ok.window == 1212)]
            assert set(h2.hazard) == set(vd.HAZARDS)
            assert int(h2[h2.hazard == "any"].n_reports.iloc[0]) == 4 and int(h2[h2.hazard == "tor"].n_reports.iloc[0]) == 1
            # 21-03Z: the 01Z tornado (next UTC day) and 22Z winds count, the 15Z hail does not
            assert int(ok[(ok.date == "2026-11-02") & (ok.window == 2103) & (ok.hazard == "any")].n_reports.iloc[0]) == 3
            quiet = ok[(ok.date == "2026-11-03") & (ok["product"] == "hhwx") & (ok.window == 1212)]
            assert len(quiet) == 4 and (quiet.n_reports == 0).all() and quiet.auc.isna().all() and (quiet.bs > 0).all()
            spc2 = ok[(ok["product"] == "spc") & (ok.date == "2026-11-02")]
            assert set(spc2.hazard) == set(vd.HAZARDS) and spc2[spc2.hazard == "any"].note.iloc[0] == "spc_any_from_categorical"
            assert spc2[spc2.hazard == "hail"].pmax.iloc[0] == 0  # "no areas" file = 0 everywhere
            spc3 = ok[(ok["product"] == "spc") & (ok.date == "2026-11-03")]
            assert list(spc3.hazard) == ["any"]
            if with_clim:
                assert (h2.clim_ref == "clim_v1").all() and h2.bss_clim.notna().all()
            else:
                assert h2.bss_clim.isna().all() and (h2.clim_ref == "none").all()
            txt = arch.get_bytes("verification/checkin.txt").decode()
            assert "2026-11-02 Day 2" in txt and "Day 4: test" not in txt  # run published > 48 h before 'now'
            assert os.path.exists(os.path.join(t, "rep", "monthly_summary.md"))
            md = arch.get_bytes("verification/monthly_summary.md").decode()
            assert "## 2026-11" in md and ("climatology" in md if with_clim else "sample base rate" in md)
            # second run: nothing new, nothing duplicated
            n = len(tab)
            vd.main(["run", "--archive", arch.root, "--now", "2026-11-07T14:30", "--no-fetch"])
            assert len(pd.read_csv(io.BytesIO(arch.get_bytes("verification/verification.csv")))) == n
            # recalibration reads the verified days back from the archive (2 days: the rule says insufficient)
            out = os.path.join(t, "recal")
            rc.main(["refit", "--archive", arch.root, "--out-dir", out, "--promote"])
            rep = json.load(open(os.path.join(out, "recal_report.json")))
            assert rep["products"]["any"]["n_verified_days"] == 2 and rep["products"]["any"]["decision"] == "KEEP"
            assert rep["products"]["tor"]["n_event_days"] == 1
            assert not any(k.startswith("calibration/current/") for k in arch.list())  # nothing promoted


# ---------------------------------------------------------------------------------------------------------------- recalibration
def synth_groups(n_days, n_pts, rng, a=-1.0, b=1.0):
    out = {}
    for k in range(n_days):
        x = rng.beta(0.6, 8, n_pts)
        pt = 1 / (1 + np.exp(-(a + b * rc.logit(x))))
        y = (rng.random(n_pts) < pt).astype(float)
        out[f"d{k:03d}"] = rc.Group(x, y, rng.uniform(0.6, 1.0, n_pts))
    return out


def truth_table(a=-1.0, b=1.0, scale=1.0):
    pt = 1 / (1 + np.exp(-(a + b * rc.logit(rc.XS))))
    return dict(index=rc.XS.round(2).tolist(), prob=np.clip(scale * pt, 1e-5, 0.99).tolist(), shift=0.0)


def test_recalibration_rule():
    rng = np.random.default_rng(42)
    seed = synth_groups(14, 1500, rng)
    ver = synth_groups(40, 1500, rng)
    p_clim = float(np.mean([g.frac for g in list(seed.values()) + list(ver.values())]))  # shift ~ 0
    hot = truth_table(scale=3.0)
    dec, tab = rc.decide(seed, ver, hot, p_clim, n_boot=500)
    assert dec["decision"] == "PROMOTE" and tab is not None, dec
    assert dec["bs_candidate_lodo"] < dec["bs_incumbent"] and dec["boot_frac_better"] >= 0.9
    assert set(tab) >= {"index", "prob", "shift", "p_train", "p_clim"} and len(tab["prob"]) == 101
    # the true calibration in use: the refit cannot beat it convincingly -> KEEP
    dec2, tab2 = rc.decide(seed, ver, truth_table(), p_clim, n_boot=500)
    assert dec2["decision"] == "KEEP" and tab2 is None, dec2
    # too few verified days -> KEEP, untested
    dec3, _ = rc.decide(seed, dict(list(ver.items())[:10]), hot, p_clim)
    assert dec3["decision"] == "KEEP" and dec3["reason"].startswith("insufficient")
    # no event days -> KEEP
    quiet = {k: rc.Group(g.x, np.zeros_like(g.y), g.w) for k, g in ver.items()}
    assert rc.decide(seed, quiet, hot, p_clim)[0]["reason"].startswith("insufficient")


def test_binned_fit_matches_pointwise():
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(7)
    g = synth_groups(1, 20000, rng)["d000"]
    tab = rc.fit_table([g], p_clim=g.frac)
    lr = LogisticRegression(C=1.0).fit(rc.logit(g.x).reshape(-1, 1), g.y, sample_weight=g.w)
    ref = lr.predict_proba(rc.logit(rc.XS).reshape(-1, 1))[:, 1]
    assert np.max(np.abs(np.array(tab["prob"]) - ref)) < 2e-3
    assert abs(tab["shift"]) < 1e-3


def test_calibrated_matches_live():
    try:
        import calibrate_hazards as ch
    except Exception as e:  # plotting stack missing: skip
        print("  (skipped: calibrate_hazards not importable:", e, ")")
        return
    cal = json.load(open(os.path.join(HERE, "calib", "calibration_hazards.json")))["tor"]
    x = np.linspace(0, 1, 501)
    assert np.allclose(rc.calibrated(x, cal), ch.calibrated(x, cal))


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    bad = 0
    for k, f in tests:
        try:
            f()
            print("PASS", k)
        except Exception as e:  # noqa: BLE001
            bad += 1
            import traceback
            traceback.print_exc()
            print("FAIL", k, e)
    print(f"{len(tests) - bad}/{len(tests)} passed")
    sys.exit(1 if bad else 0)
