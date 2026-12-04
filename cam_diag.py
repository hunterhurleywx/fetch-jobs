"""CAM ingredient diagnostics for a case (display only): per CAM, run and valid time, the ingredient fields on the
0.5 deg grid, member means for REFS (and, since 4 Dec 2026, every REFS member as "refs_<member>|..."). The CAM twin of diag_upper.py (globals) + cape_diag.py.

    python cam_diag.py 2026-12-03 --leads 1

Runs in the cloud AFTER scoring (case.yml / aws/pipeline.sh, non-fatal). Runs = each lead's cam_pools (POGS_CAM_RUNS
override honoured); valid times = case_setup (12Z-12Z every 3 h). It reads only cached sets:
- main CAM set (<model>): CAPE/CIN, winds 10 m / 850 / 500 hPa, T and Z at 700 / 500 hPa, q2, PWAT, omega 500 / 700,
  RH 700 / 500 (REFS members: surface-based CAPE/CIN, no omega of their own);
- <model>_cd (config.CAM_CD_FIELDS, fetched by the same step just before this script): 2 m T / Td, MUCAPE;
- <model>_ci (hourly REFC / UH 2-5 km), <model>_srh (native 0-1 / 0-3 km SRH) when cached;
- <model>_lr (config.CAM_LR_FIELDS, same step): 850 hPa T and Z for the layer lapse rates (3 Dec 2026, research/74).

It writes cases/<date>/output/cam_diag.npz (float16; readers must cast to float64 before averaging), keyed
"<model>|<init YYYYMMDDHH>|<valid YYYYMMDDHH>|<field>" exactly like upper_diag.npz, plus "|n" (members averaged):
  u10 v10 u850 v850 u500 v500            m/s, earth-relative
  t700 t500 (K)  z700 z500 (m)  t2m td2m (C)  q2 (kg/kg)  pwat (kg/m2)  rh700 rh500 (%)
  w700 w500 (Pa/s; not for REFS: its members have no omega)
  ml mlcin (90-0 hPa mixed layer: HRRR, RAP, RRFS, NAM)  sb sbcin (surface-based: REFS)  mu (255-0 hPa MUCAPE)
  cape180 cin180 (180-0 hPa: HRRR, RAP, RRFS, NAM, NAM 12 km)
  srh1 srh3 (m2/s2, native, when the _srh set is cached)
  refc (dBZ) uh25 (m2/s2): max over the hourly fields of the 3 h ending at the valid time (REFS: member mean of that)
  derived: lcl (m, 125 m per C of 2 m dewpoint depression), shr850 / shr500 (|V850 - V10|, |V500 - V10|, m/s),
           lr75 (700-500 hPa lapse rate, C/km), lr_sfc700 (2 m to 700 hPa over the true depth z700 - terrain, C/km)
  t850 (K) z850 (m) and, from them (scoring.lapse_layers, C/km over the true depth; Hunter 3 Dec 2026):
           lr_sfc850 (2 m to 850 hPa; NaN where 850 hPa is < 200 m above the terrain, i.e. surface pressure below
           ~870 hPa), lr_850700 (NaN where 850 hPa is below ground), lr_700500 (= lr75 without its 0.5 km depth floor)
"""
import argparse
import os
from datetime import datetime, timedelta

import numpy as np

import run_case as rc
import scoring
from config import CAM_MODELS, CASES_DIR, cam_pools, case_setup, fh_available

MAIN = ("u10", "v10", "u850", "v850", "u500", "v500", "t700", "t500", "z700", "z500", "q2", "pwat", "rh700", "rh500",
        "w500", "w700")
RENAME = {"cape90": "ml", "cin90": "mlcin", "cape180": "cape180", "cin180": "cin180"}
RENAME_REFS = {"cape180": "sb", "cin180": "sbcin"}  # REFS members carry surface-based CAPE / CIN under these keys


def member_fields(model, init, fh, mem, ci_hours):
    """Ingredient fields of one member at one valid time, or None when the main set is not cached."""
    f = rc.load(model, init, fh, mem)
    if f is None:
        return None
    out = {k: f[k] for k in MAIN if k in f}
    if model == "refs":  # read_cached borrows the RRFS control's omega (or zeros): not a member field, leave it out
        out.pop("w500", None), out.pop("w700", None)
    for k, n in (RENAME_REFS if model == "refs" else RENAME).items():
        if k in f:
            out[n] = f[k]
    x = rc.load(f"{model}_cd", init, fh, mem)
    if x is not None:
        if "t2m" in x:
            out["t2m"] = x["t2m"] - 273.15
        if "d2m" in x:
            out["td2m"] = x["d2m"] - 273.15
        if "mucape" in x:
            out["mu"] = x["mucape"]
    lr = rc.load(f"{model}_lr", init, fh, mem)  # 850 hPa T / Z (lapse-rate layers)
    if lr is not None:
        out.update({k: lr[k] for k in ("t850", "z850") if k in lr})
    s = rc.load(f"{model}_srh", init, fh, mem)
    if s is not None:
        out.update({k: s[k] for k in ("srh1", "srh3") if k in s})
    for key in ("refc", "uh25"):  # 3-h max ending at the valid time, from the hourly CI set
        vals = []
        for h in ci_hours:
            c = rc.load(f"{model}_ci", init, h, mem) if fh_available(model, init, h) else None
            if c is not None and key in c:
                vals.append(c[key])
        if vals:
            out[key] = np.nanmax(np.stack(vals), axis=0)
    # derived
    if "t2m" in out and "td2m" in out:
        out["lcl"] = 125.0 * np.clip(out["t2m"] - out["td2m"], 0, None)
    if all(k in out for k in ("u10", "v10", "u850", "v850")):
        out["shr850"] = np.hypot(out["u850"] - out["u10"], out["v850"] - out["v10"])
    if all(k in out for k in ("u10", "v10", "u500", "v500")):
        out["shr500"] = np.hypot(out["u500"] - out["u10"], out["v500"] - out["v10"])
    if all(k in out for k in ("t700", "t500", "z700", "z500")):
        out["lr75"] = (out["t700"] - out["t500"]) / np.maximum((out["z500"] - out["z700"]) / 1000.0, 0.5)
    if "t2m" in out and "t700" in out and "z700" in out:
        depth = (out["z700"] - scoring.orography()) / 1000.0  # km; under ~0.5 km (high terrain) is meaningless
        out["lr_sfc700"] = np.where(depth > 0.5, (out["t2m"] + 273.15 - out["t700"]) / np.maximum(depth, 0.5), np.nan)
    if all(k in out for k in ("t2m", "t850", "t700", "t500")):  # CAM sets carry no surface pressure: static terrain
        out.update(scoring.lapse_layers(out["t2m"] + 273.15, out["t850"], out["t700"], out["t500"],
                                        out.get("z850"), out.get("z700"), out.get("z500")))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("date")
    ap.add_argument("--leads", type=int, nargs="+", default=[1])
    a = ap.parse_args()
    conv_day = datetime.strptime(a.date, "%Y-%m-%d")
    valid, _ = case_setup(conv_day, a.leads)
    runs = {}
    for L in a.leads:
        for m, inits in cam_pools(conv_day, L).items():
            runs.setdefault(m, set()).update(inits)
    save, missing = {}, {}
    for model in [m for m in CAM_MODELS if m in runs]:
        for init in sorted(runs[model]):
            for v in valid:
                fh = int((v - init).total_seconds() // 3600)
                if not fh_available(model, init, fh):
                    continue
                ci_hours = [fh - k for k in range(3) if v - timedelta(hours=k) >= valid[0]]
                acc, cnt, n = {}, {}, 0
                for mem in rc.members_of(model):
                    f = member_fields(model, init, fh, mem, ci_hours)
                    if f is None:
                        continue
                    for k, x in f.items():
                        x = np.asarray(x, dtype=np.float64)
                        if model == "refs":  # each member kept too (4 Dec 2026, Hunter: the mean smears supercell UH tracks)
                            save[f"refs_{mem}|{init:%Y%m%d%H}|{v:%Y%m%d%H}|{k}"] = x.astype(np.float16)
                        ok = np.isfinite(x)
                        acc[k] = acc.get(k, 0) + np.where(ok, x, 0.0)
                        cnt[k] = cnt.get(k, 0) + ok
                    n += 1
                if not n:
                    missing.setdefault(model, []).append(f"{init:%Y%m%d%H} f{fh:03d}")
                    continue
                for k, x in acc.items():
                    mean = np.where(cnt[k] > 0, x / np.maximum(cnt[k], 1), np.nan)
                    save[f"{model}|{init:%Y%m%d%H}|{v:%Y%m%d%H}|{k}"] = mean.astype(np.float16)
                save[f"{model}|{init:%Y%m%d%H}|{v:%Y%m%d%H}|n"] = np.array(n)
        keys = [k for k in save if k.startswith(model + "|")]
        fields = sorted({k.split("|")[3] for k in keys} - {"n"})
        print(f"{model}: {sum(k.endswith('|n') for k in keys)} run-times, fields {' '.join(fields)}"
              + (f"; main set missing at {len(missing[model])}: {', '.join(missing[model][:6])}" if model in missing else ""),
              flush=True)
    if not save:
        print("no CAM runs cached for these leads: nothing written")
        return
    out = os.path.join(CASES_DIR, a.date, "output", "cam_diag.npz")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, **save)
    print(f"-> {out} ({os.path.getsize(out) / 1e6:.1f} MB, {len(save)} arrays)")


if __name__ == "__main__":
    main()
