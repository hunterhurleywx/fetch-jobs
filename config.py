"""Case configuration: models, fields, run pools and the common analysis grid."""
import os
import re
from datetime import datetime, timedelta

import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Field cache lives on D: (outside OneDrive, 240 GB free). Raw GRIB is never kept:
# each message is decoded, mapped to the 0.5 deg grid and saved as compressed npz.
CACHE_DIR = os.environ.get("POGS_CACHE", r"D:\pogs_cache")
# Case results moved off C: to D: on 1 Nov 2026 (Hunter: C: nearly full; also stops 30+ GB syncing to OneDrive).
# Cloud runners set POGS_CASES themselves.
CASES_DIR = os.environ.get("POGS_CASES", (r"D:\pogs_cases" if os.path.isdir(r"D:\pogs_cases") else os.path.join(PROJECT_DIR, "cases")))

# Common analysis grid (0.5 deg) that every model is mapped onto
GRID_LATS = np.arange(20.0, 55.0 + 0.01, 0.5)
GRID_LONS = np.arange(-130.0, -60.0 + 0.01, 0.5)

VIEWS = {
    "conus": [-125, -66, 23, 50],
    "central": [-104, -78, 29, 46],  # Plains to Ohio Valley
}

# Valid-time offsets (h) from 12Z of the convective day: 18Z, 21Z, 00Z, 03Z, 06Z
# POGS_WINDOW=full: the whole convective day 12Z-12Z every 3 h (Hunter 2 Dec 2026: 23% of reports in 61 cases fall
# outside 18-06Z, 17% after 06Z; morning/overnight cool-season events). Full mode also keeps the classic 18-06Z
# window as side products ('day0618' env keys, 'w0618' storm-start layers) for a like-for-like comparison.
# LIVE DEFAULT since 3 Dec 2026 (Hunter): the full day. POGS_WINDOW=classic restores 18Z-06Z. Calibration was fitted on
# 18Z-06Z maps, so full-day percentages read high until it is refit on the full-day reruns (research/63).
WINDOW = os.environ.get("POGS_WINDOW", "").strip() or "full"
VALID_OFFSETS = (6, 9, 12, 15, 18) if WINDOW == "classic" else tuple(range(0, 25, 3))
POOL_CYCLES = 6  # ~36 h of 6-hourly cycles per lead day

# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------
GFS_FIELDS = {
    "cape180": ("CAPE", "180-0 mb above ground"), "cin180": ("CIN", "180-0 mb above ground"),
    "cape90": ("CAPE", "90-0 mb above ground"), "cin90": ("CIN", "90-0 mb above ground"),
    "z500": ("HGT", "500 mb"), "t500": ("TMP", "500 mb"), "w500": ("VVEL", "500 mb"),
    "u500": ("UGRD", "500 mb"), "v500": ("VGRD", "500 mb"),
    "z700": ("HGT", "700 mb"), "t700": ("TMP", "700 mb"), "w700": ("VVEL", "700 mb"),
    "u10": ("UGRD", "10 m above ground"), "v10": ("VGRD", "10 m above ground"),
    "pwat": ("PWAT", "entire atmosphere (considered as a single layer)"),
    "q2": ("SPFH", "2 m above ground"),
}
GEFS_FIELDS_A = {
    "cape180": ("CAPE", "180-0 mb above ground"), "cin180": ("CIN", "180-0 mb above ground"),
    "z500": ("HGT", "500 mb"), "t500": ("TMP", "500 mb"),
    "u500": ("UGRD", "500 mb"), "v500": ("VGRD", "500 mb"),
    "z700": ("HGT", "700 mb"), "t700": ("TMP", "700 mb"),
    "u10": ("UGRD", "10 m above ground"), "v10": ("VGRD", "10 m above ground"),
    "pwat": ("PWAT", "entire atmosphere (considered as a single layer)"),
}
GEFS_FIELDS_B = {
    "w500": ("VVEL", "500 mb"), "w700": ("VVEL", "700 mb"), "q2": ("SPFH", "2 m above ground"),
}
# ECMWF open data: key -> (param, levtype, levelist)
EC_FIELDS = {
    "capemu": ("mucape", "sfc", None), "d2m": ("2d", "sfc", None), "sp": ("sp", "sfc", None),
    "u10": ("10u", "sfc", None), "v10": ("10v", "sfc", None), "pwat": ("tcwv", "sfc", None),
    "z500": ("gh", "pl", "500"), "t500": ("t", "pl", "500"), "w500": ("w", "pl", "500"),
    "u500": ("u", "pl", "500"), "v500": ("v", "pl", "500"),
    "z700": ("gh", "pl", "700"), "t700": ("t", "pl", "700"), "w700": ("w", "pl", "700"),
}

# ---------------------------------------------------------------------------
# Full-column "sounding" variants of the deterministic models (0.25 deg grid)
# ---------------------------------------------------------------------------
SND_LATS = np.arange(20.0, 55.0 + 0.01, 0.25)
SND_LONS = np.arange(-130.0, -60.0 + 0.01, 0.25)
GFS_SND_LEVELS = [1000, 975, 950, 925, 900, 850, 800, 750, 700, 650, 600, 550, 500,
                  450, 400, 350, 300, 250, 200, 150, 100]
EC_SND_LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100]
GFS_SND_FIELDS = {f"{k}{lev}": (v, f"{lev} mb") for lev in GFS_SND_LEVELS
                  for k, v in (("z", "HGT"), ("t", "TMP"), ("q", "SPFH"), ("u", "UGRD"), ("v", "VGRD"), ("w", "VVEL"))}
GFS_SND_FIELDS.update({
    "sp": ("PRES", "surface"), "zs": ("HGT", "surface"), "t2m": ("TMP", "2 m above ground"),
    "q2": ("SPFH", "2 m above ground"), "u10": ("UGRD", "10 m above ground"), "v10": ("VGRD", "10 m above ground"),
})
EC_SND_FIELDS = {f"{k}{lev}": (p, "pl", str(lev)) for lev in EC_SND_LEVELS
                 for k, p in (("z", "gh"), ("t", "t"), ("q", "q"), ("u", "u"), ("v", "v"), ("w", "w"))}
EC_SND_FIELDS.update({
    "sp": ("sp", "sfc", None), "t2m": ("2t", "sfc", None), "d2m": ("2d", "sfc", None),
    "u10": ("10u", "sfc", None), "v10": ("10v", "sfc", None),
})

# ---------------------------------------------------------------------------
# "Extras" for the convective-initiation layer (separate cache: <model>_x)
#   NCEP accumulations: "acc0" = run total (0-fh), "accb" = shortest bucket ending at fh
# ---------------------------------------------------------------------------
GFS_X_FIELDS = {"apcp": ("APCP", "surface", "acc0"), "acpcp": ("ACPCP", "surface", "acc0"),
                "u850": ("UGRD", "850 mb"), "v850": ("VGRD", "850 mb"),
                "rh700": ("RH", "700 mb"), "rh500": ("RH", "500 mb")}
GEFS_X_FIELDS_A = {"apcpb": ("APCP", "surface", "accb"), "u850": ("UGRD", "850 mb"), "v850": ("VGRD", "850 mb"),
                   "rh700": ("RH", "700 mb"), "rh500": ("RH", "500 mb")}
GEFS_X_FIELDS_B = {"acpcpb": ("ACPCP", "surface", "accb")}
EC_X_FIELDS = {"tp": ("tp", "sfc", None), "cp": ("cp", "sfc", None), "u850": ("u", "pl", "850"), "v850": ("v", "pl", "850"),
               "rh700": ("r", "pl", "700"), "rh500": ("r", "pl", "500")}
# EPS 500/700 hPa geopotential, fetched separately ("eps_z") when height maps are needed
EC_Z_FIELDS = {"z500": ("gh", "pl", "500"), "z700": ("gh", "pl", "700")}
# Upper-air winds (separate cache "<model>_ua", so already-cached cycles backfill cleanly):
# 300 hPa jet / diffluence and 700 hPa steering and mid-level flow
NCEP_UA_FIELDS = {"u300": ("UGRD", "300 mb"), "v300": ("VGRD", "300 mb"), "u700": ("UGRD", "700 mb"), "v700": ("VGRD", "700 mb")}
EC_UA_FIELDS = {"u300": ("u", "pl", "300"), "v300": ("v", "pl", "300"), "u700": ("u", "pl", "700"), "v700": ("v", "pl", "700")}
# Ensemble upper air (separate cache "<model>_pl"): height, temperature, RH and wind at 7 key levels, plus
# 2 m temperature / moisture for cloud base. GFS and HRES carry the full column instead ("gfs_snd", "hres_snd").
ENS_PL_LEVELS = [1000, 925, 850, 700, 500, 300, 250]
GEFS_PL_FIELDS_A = {f"{k}{lev}": (v, f"{lev} mb") for lev in ENS_PL_LEVELS
                    for k, v in (("z", "HGT"), ("t", "TMP"), ("rh", "RH"), ("u", "UGRD"), ("v", "VGRD"))
                    if not (lev == 300 and k in ("t", "rh"))}  # 300 mb T and RH live in the b file
GEFS_PL_FIELDS_A.update({"t2m": ("TMP", "2 m above ground"), "rh2m": ("RH", "2 m above ground")})
GEFS_PL_FIELDS_B = {"t300": ("TMP", "300 mb"), "rh300": ("RH", "300 mb")}
EC_PL_FIELDS = {f"{k}{lev}": (p, "pl", str(lev)) for lev in ENS_PL_LEVELS
                for k, p in (("z", "gh"), ("t", "t"), ("rh", "r"), ("u", "u"), ("v", "v"))}
EC_PL_FIELDS.update({"t2m": ("2t", "sfc", None), "d2m": ("2d", "sfc", None)})
OPTIONAL_X = {"apcp", "acpcp", "apcpb", "acpcpb", "tp", "cp"}  # cp: ECMWF open data from 20 Oct 2026  # absent at some steps (e.g. f000)

MODELS = ["gfs", "gefs", "hres", "eps"]
# ECMWF CIN / surface-based share from derive_parcel.py (hres_pcl / eps_pcl); POGS_EC_CIN=0 scores without (backtests)
EC_CIN = os.environ.get("POGS_EC_CIN", "1") != "0"
# Tornado helicity proxy (scorecard test LM2, research/21_upper_air/02 section 7; Hunter, 31 Oct 2026). "2pt" (default,
# live): 10 m-850 hPa. "4a": 10 m-925-850 hPa where 925 hPa is >= 150 m above ground, else 10 m-850. "4b": 4a plus a
# 0-3 km term (10 m-925-850-700 hPa). Wind levels come from the upper-air sets (gfs_snd, hres_snd, gefs_pl, eps_pl).
SRH_MODE = os.environ.get("POGS_SRH", "2pt")
UA_SET = {"gfs": "gfs_snd", "hres": "hres_snd", "gefs": "gefs_pl", "eps": "eps_pl"}
MODEL_LABELS = {"gfs": "GFS", "gefs": "GEFS", "hres": "ECMWF HRES", "eps": "ECMWF EPS", "blend": "Blend"}
GEFS_MEMBERS = ["c00"] + [f"p{i:02d}" for i in range(1, 31)]
# Perturbed members only (the control is the HRES configuration). Full 50 by default now
# that downloads run in the cloud (remote_fetch.py); POGS_EPS_N=25 halves a home download.
EPS_MEMBERS = [str(i) for i in range(1, int(os.environ.get("POGS_EPS_N", 50)) + 1)]
# EPS members skip geopotential: the 700-500 hPa thickness is computed hypsometrically
EC_FIELDS_EPS = {k: v for k, v in EC_FIELDS.items() if k not in ("z500", "z700")}


# ---------------------------------------------------------------------------
# Convection-allowing / rapid-refresh models (Day 2-1). Native Lambert grids are aggregated onto
# the 0.5 deg grid: mean for environment fields, max for REFC / UH (a storm anywhere in the cell).
# key -> (VAR, level prefix, kind); kind "inst" = "<fh> hour fcst", "max" = "<fh-1>-<fh> hour max fcst"
# ---------------------------------------------------------------------------
CAM_MODELS = ["hrrr", "nam", "rap", "nam12", "rrfs", "refs"]  # nam = NAM 3 km nest; nam12 = NAM 12 km (awphys, to 84 h)
# refs = REFS (RRFS ensemble) perturbed members m001-m005 (AWS rrfsens.*; 00/06/12/18Z to 60 h; Hunter 1 Nov 2026: "REFS
# should be in now"). Members carry surface-based CAPE/CIN only and no vertical velocity (research/23_cam_sources).
REFS_MEMBERS = [f"m{i:03d}" for i in range(1, 6)]
# rrfs = RRFS v1 deterministic, 3 km CONUS Lambert (same projection as the HRRR), to 84 h at 00/06/12/18Z.
# Two files per hour: these keys come from the 2dfld file, the rest from prslev. It has no VVEL: w500/w700
# come from DZDT (m/s) converted to omega (Pa/s) in fetch.get_cam.
RRFS_2D_KEYS = {"cape90", "cin90", "cape180", "cin180", "u10", "v10", "pwat", "q2"}
CAM_FIELDS = {
    "cape90": ("CAPE", "90-0 mb above ground", "inst"), "cin90": ("CIN", "90-0 mb above ground", "inst"),
    "cape180": ("CAPE", "180-0 mb above ground", "inst"), "cin180": ("CIN", "180-0 mb above ground", "inst"),
    "z500": ("HGT", "500 mb", "inst"), "z700": ("HGT", "700 mb", "inst"),
    "t500": ("TMP", "500 mb", "inst"), "t700": ("TMP", "700 mb", "inst"),
    "w500": ("VVEL", "500 mb", "inst"), "w700": ("VVEL", "700 mb", "inst"),
    "u500": ("UGRD", "500 mb", "inst"), "v500": ("VGRD", "500 mb", "inst"),
    "u10": ("UGRD", "10 m above ground", "inst"), "v10": ("VGRD", "10 m above ground", "inst"),
    "u850": ("UGRD", "850 mb", "inst"), "v850": ("VGRD", "850 mb", "inst"),
    "pwat": ("PWAT", "entire atmosphere", "inst"), "q2": ("SPFH", "2 m above ground", "inst"),
    "rh700": ("RH", "700 mb", "inst"), "rh500": ("RH", "500 mb", "inst"),
}
# hourly storm signal, 18Z-06Z
CAM_CI_FIELDS = {"refc": ("REFC", "entire atmosphere", "inst"), "uh25": ("MXUPHL", "5000-2000 m above ground", "max")}
CAM_OPTIONAL = {"uh25"}  # RAP has no UH
# Native storm-relative helicity (model Bunkers motion), cached as <model>_srh; scored only with POGS_SRH=native
# (tornado placement test, 1 Nov 2026). .idx checked 1 Nov: HRRR wrfprs, NAM nest, RAP awp130, RRFS 2dfld and REFS
# 2dfldnomads carry both layers; NAM 12 km awphys has 0-3 km only.
CAM_SRH_FIELDS = {"srh1": ("HLCY", "1000-0 m above ground", "inst"), "srh3": ("HLCY", "3000-0 m above ground", "inst")}
CAM_MAX_KEYS = {"refc", "uh25"}
# CAM ingredient-diagnostic extras for cam_diag.py (display only; nothing scores on them), cached as <model>_cd after
# scoring. Everything else cam_diag stores (winds 10 m/850/500, T/Z 700/500, q2, PWAT, omega, CAPE/CIN) is already in
# the main CAM set. Sizes from the .idx, 3 Dec 2026: HRRR 2.8 MB, RAP 0.17 MB, RRFS 4.1 MB (2dfld), REFS 3.4 MB per
# member, per forecast hour (~15% of the main CAM set). REFS members have no MUCAPE (optional). research/72_cam_diag.
CAM_CD_FIELDS = {"t2m": ("TMP", "2 m above ground", "inst"), "d2m": ("DPT", "2 m above ground", "inst"),
                 "mucape": ("CAPE", "255-0 mb above ground", "inst")}
CAM_CD_OPTIONAL = {"mucape"}
# CAM lapse-rate extras (Hunter 3 Dec 2026: sfc-850 / 850-700 / 700-500 mb layers; research/74_bugfix_cam_coverage_weights),
# cached as <model>_lr after scoring and read by cam_diag.py only. Own set (not _cd) so cases whose _cd set is already
# in R2 still get them. Sizes from the 2 Dec 12Z f024 .idx, per forecast hour: HRRR wrfprs 1.32 MB, RAP awp130 0.09 MB,
# RRFS prslev 2.59 MB, REFS prslev 2.54 MB per member (12.7 MB for 5) = about 8 / 7 / 11 / 11 % of the main CAM set.
CAM_LR_FIELDS = {"t850": ("TMP", "850 mb", "inst"), "z850": ("HGT", "850 mb", "inst")}
# NAM 12 km is a global-type model (parameterized convection; Hunter 30 Oct 2026): its storm signal is convective
# precip (3-h ACPCP buckets) plus mid-level RH, cached as "nam12_x", not simulated reflectivity
NAM12_X_FIELDS = {"acpcpb": ("ACPCP", "surface", "acc3"), "rh700": ("RH", "700 mb", "inst"), "rh500": ("RH", "500 mb", "inst")}
# Day 2-1 blend: globals keep their relative weights, scaled down; CAM weights added.
# Hunter, 30 Oct 2026: Days 2 and 1 drop the global models; only the CAMs and the NAM 12 km.
# Day 3 pool (the newest runs before SPC's Day 3): globals plus a small NAM 12 km share (Hunter, 30 Oct: the 12Z NAM
# runs bullish; raise its weight only once the 18Z / 00Z runs show it is any good).
# Hunter, 31 Oct: RRFS (and the NAM) only barely weighted at Day 3: near the end of their range and jumpy.
# NAM 3 km joins Day 3 only through a POGS_CAM_RUNS override (its 60 h runs reach the window from the issue-day 12Z on).
# NAM 3 km ("nam") and NAM 12 km ("nam12") retired 3 Nov 2026 12Z (with HREF/SREF). Hunter, 10 Nov 2026: drop them
# from every list; keep them only for archived-data studies, opt-in with POGS_USE_RETIRED=1. Their old shares are
# re-normalised over the remaining models (base-mode weights; the live track blend weights by consistency anyway).
RETIRED = set() if os.environ.get("POGS_USE_RETIRED") == "1" else {"nam", "nam12"}
CAM_BLEND = {3: (0.96, {"rrfs": 0.04}),
             2: (0.0, {"hrrr": 0.625, "rap": 0.375}),
             1: (0.0, {"hrrr": 0.667, "rap": 0.333})}
if not RETIRED:  # archived studies: the pre-retirement weights
    CAM_BLEND = {3: (0.92, {"nam12": 0.04, "rrfs": 0.04, "nam": 0.04}),
                 2: (0.0, {"nam": 0.35, "hrrr": 0.25, "nam12": 0.25, "rap": 0.15}),
                 1: (0.0, {"hrrr": 0.40, "nam": 0.25, "rap": 0.20, "nam12": 0.15})}


RRFS_OPS_START = datetime(2026, 8, 13)   # first day with operational RRFS on AWS (noaa-rrfs-ops-pds)
REFS_START = datetime(2026, 9, 10)        # first day with REFS members (rrfsens) on AWS


def cam_pools(conv_day, lead):
    """CAM runs available by SPC's ~06Z issuance (cutoff 00Z of the issue day) that reach the window."""
    cut = datetime(conv_day.year, conv_day.month, conv_day.day) - timedelta(days=lead - 1)
    h = lambda k: cut - timedelta(hours=k)
    if lead == 1:
        pools = {"hrrr": [h(18), h(12), h(6), h(0)], "nam": [h(18), h(12), h(6), h(0)],
                 "rap": [h(21), h(15), h(9), h(3)], "nam12": [h(18), h(12), h(6), h(0)]}
    elif lead == 2:
        pools = {"hrrr": [h(6), h(0)], "nam": [h(12), h(6), h(0)], "rap": [h(9), h(3)], "nam12": [h(12), h(6), h(0)]}
    if lead in (1, 2):
        # RRFS (ops archive from 12 Aug 2026, 84 h at 00/06/12/18Z) and REFS (members from 9 Sep 2026, 60 h) for past days
        # too, so training days carry them (Hunter 4 Dec 2026). Before, only the real-time POGS_CAM_RUNS override added them.
        syn = [h(18), h(12), h(6), h(0)] if lead == 1 else [h(12), h(6), h(0)]
        if cut >= RRFS_OPS_START:
            pools["rrfs"] = list(syn)
        if cut >= REFS_START:
            pools["refs"] = list(syn)
    elif lead == 3:  # NAM 12 km and RRFS run to 84 h, so their 12Z / 18Z / 00Z runs before Day 3 issuance reach the window
        pools = {"nam12": [h(12), h(6), h(0)], "rrfs": [h(12), h(6), h(0)]}
    else:  # Days 4+: no CAM by default; a real-time override can add the 84 h RRFS runs that reach the window
        pools = {}  # (Hunter 2 Dec 2026: "lets add rrfs first"; display-only, track blend gives CAMs no share at Day 3+)
    # Real-time override, e.g. POGS_CAM_RUNS="nam12:2026103012,2026103018,2026103100,2026103106;rrfs:..."
    # replaces those models' runs with the newest ones, for whichever lead is being run (nowcast-style)
    for part in filter(None, os.environ.get("POGS_CAM_RUNS", "").split(";")):
        m, runs = part.split(":")
        pools[m.strip()] = [datetime.strptime(r.strip(), "%Y%m%d%H") for r in runs.split(",")]
    return {m: v for m, v in pools.items() if m not in RETIRED}  # NAM 3 km / NAM 12 km retired (see RETIRED)


def fh_available(model, init, fh):
    """Whether a model run has output at forecast hour fh."""
    if fh <= 0:
        return False
    model = model.replace("_snd", "").replace("_x", "").replace("_z", "").replace("_ci", "").replace("_ua", "").replace("_pl", "").replace("_add", "").replace("_sfc", "").replace("_pcl", "").replace("_srh", "").replace("_cd", "").replace("_lr", "")
    if model == "hrrr":
        return fh <= 18 or (init.hour % 6 == 0 and fh <= 48)
    if model == "nam":
        return fh <= 60
    if model == "nam12":  # awphys: hourly to 36 h, then 3-hourly to 84 h
        return fh <= 84 and (fh <= 36 or fh % 3 == 0)
    if model == "refs":  # members: hourly to 60 h at 00/06/12/18Z
        return init.hour % 6 == 0 and fh <= 60
    if model == "rrfs":  # hourly; 84 h at 00/06/12/18Z, 18 h otherwise
        return fh <= (84 if init.hour % 6 == 0 else 18)
    if model == "rap":
        return fh <= 21 or (init.hour % 6 == 3 and fh <= 51)
    if model == "gfs":
        return fh <= 384 and (fh <= 120 or fh % 3 == 0)
    if model == "gefs":
        return fh <= 384 and fh % 3 == 0 and (fh <= 240 or fh % 6 == 0)
    if model in ("hres", "eps"):
        max_fh = 360 if init.hour in (0, 12) else 144
        return fh <= max_fh and fh % 3 == 0 and (fh <= 144 or fh % 6 == 0)
    raise ValueError(model)


# Days 2-1 blend is regional only, so the EPS / GEFS members (by far the biggest download: their upper air is ~2/3
# of a case's bytes) are not fetched or scored there (Hunter 2 Dec 2026). POGS_D21_ENS=1 brings them back (tests).
ENS_BASES = ("gefs", "eps")


def ens_skipped(model, lead):
    """True when this model (or one of its sets, e.g. eps_pl / gefs_x) is an ensemble skipped at this lead."""
    base = model.split("_")[0]
    # Days 1-3 since 3 Dec 2026 (Hunter; research/65_globals_ens_d12/01_ensembles_d3to8.md: GEFS/EPS add nothing at Day 3,
    # steadiness check research/67_day3_vs_spc/steadiness.txt passed). POGS_D21_ENS=1 (vanilla reruns) keeps them.
    return base in ENS_BASES and lead <= 3 and os.environ.get("POGS_D21_ENS", "") != "1"


def case_setup(conv_day, leads=(7, 6, 5)):
    """Valid times and SPC-numbered run pools for a convective day.

    SPC Day N for conv_day is issued N-1 days earlier (~08Z). The newest cycle
    available then is 00Z of the issue day; the pool is the POOL_CYCLES cycles
    ending there.
    Real-time override: POGS_POOL_END=YYYYMMDDHH makes every lead's pool end at that cycle instead (e.g. the Day 3
    run refreshed with today's 06Z / 12Z globals before SPC's next outlook; Hunter, 31 Oct 2026).
    """
    day12 = datetime(conv_day.year, conv_day.month, conv_day.day, 12)
    valid = [day12 + timedelta(hours=h) for h in VALID_OFFSETS]
    pools = {}
    end = os.environ.get("POGS_POOL_END", "").strip()
    for d in leads:
        issue = datetime(conv_day.year, conv_day.month, conv_day.day) - timedelta(days=d - 1)
        if end:
            issue = datetime.strptime(end, "%Y%m%d%H")
        pools[d] = [issue - timedelta(hours=6 * k) for k in range(POOL_CYCLES)][::-1]
    return valid, pools


# ---------------------------------------------------------------------------
# Add-on sets (Hunter adopted the full parameter review, 31 Oct 2026; research/15_data_inventory/_recs_*.csv).
# Cached as their own models (<model>_add, hrrr_sfc) next to the existing sets, so cached cases only fetch these.
# NCEP/CAM entries: (VAR, level); the forecast-time label is matched flexibly (instant, 1-h max/min, acc, ave).
# All add-on fields are optional: a field a model doesn't carry is skipped and logged, never fatal.
# Nothing scores on these yet; they feed the sounding-parameter module and future tests.
# ---------------------------------------------------------------------------
LEAN_LEVELS = [1000, 975, 950, 925, 900, 850, 800, 750, 700, 600, 500, 400, 300, 250, 200]
_COL = [(v, f"{p} mb") for v in ("TMP", "RH", "UGRD", "VGRD", "HGT") for p in LEAN_LEVELS]
_CAM_COMMON = _COL + [("TMP", "2 m above ground"), ("UGRD", "80 m above ground"), ("VGRD", "80 m above ground"),
                      ("PRES", "surface"), ("HGT", "surface"), ("VVEL", "850 mb"), ("VVEL", "700 mb"), ("VVEL", "500 mb"),
                      ("CAPE", "surface"), ("CAPE", "255-0 mb above ground"), ("CIN", "surface"), ("CIN", "255-0 mb above ground"),
                      ("PLPL", "255-0 mb above ground"), ("HPBL", "surface"), ("DSWRF", "surface"), ("LAND", "surface")]
ADD_FIELDS = {
    "hrrr_add": _CAM_COMMON + [("CAPE", "0-3000 m above ground"), ("MAXUVV", "100-1000 mb above ground"),
                               ("MAXDVV", "100-1000 mb above ground"), ("MAXREF", "1000 m above ground"),
                               ("MXUPHL", "3000-0 m above ground"), ("MXUPHL", "2000-0 m above ground"),
                               ("MNUPHL", "5000-2000 m above ground"), ("RELV", "1000-0 m above ground"),
                               ("HAIL", "entire atmosphere"), ("LTNG", "entire atmosphere"), ("RETOP", "cloud top"),
                               ("REFD", "263 K level"), ("WIND", "10 m above ground"), ("MSLMA", "mean sea level"),
                               ("SBT113", "top of atmosphere"), ("AOTK", "entire atmosphere"), ("MSTAV", "0 m underground")],
    "nam_add": _CAM_COMMON + [("MAXUVV", "100-1000 mb"), ("MAXDVV", "100-1000 mb"), ("MAXREF", "1000 m above ground"),
                              ("MXUPHL", "3000-0 m above ground"), ("MNUPHL", "5000-2000 m above ground"), ("LTNG", "surface"),
                              ("RETOP", "entire atmosphere"), ("REFD", "263 K level"), ("MAXUW", "10 m above ground"),
                              ("MAXVW", "10 m above ground"), ("MSLET", "mean sea level"), ("MSTAV", "0-1 m below ground")],
    "rap_add": _CAM_COMMON + [("CAPE", "0-3000 m above ground"), ("MSLMA", "mean sea level"), ("TCDC", "entire atmosphere"),
                              ("LCDC", "low cloud layer"), ("APCP", "surface"), ("ACPCP", "surface"), ("SBT113", "top of atmosphere"),
                              ("AOTK", "entire atmosphere"), ("MSTAV", "0 m underground")],
    "nam12_add": _CAM_COMMON + [("MSLET", "mean sea level"), ("MAXUW", "10 m above ground"), ("MAXVW", "10 m above ground"),
                                ("APCP", "surface"), ("MSTAV", "0-1 m below ground")],
    "hrrr_sfc": [("HAIL", "surface"), ("HAIL", "0.1 sigma level")],  # HAILCAST lives in the wrfsfc file
    "gfs_add": [("CAPE", "surface"), ("CAPE", "255-0 mb above ground"), ("CIN", "surface"), ("CIN", "255-0 mb above ground"),
                ("PLPL", "255-0 mb above ground"), ("PRMSL", "mean sea level"), ("UGRD", "100 m above ground"),
                ("VGRD", "100 m above ground"), ("GUST", "surface"), ("HGT", "0C isotherm"), ("LHTFL", "surface"),
                ("SHTFL", "surface"), ("DSWRF", "surface"), ("ULWRF", "top of atmosphere"),
                ("SOILW", "0-0.1 m below ground"), ("SOILW", "0.1-0.4 m below ground"), ("LAND", "surface")],
    "gefs_add": {"a": [("VVEL", "850 mb"), ("PRMSL", "mean sea level"), ("UGRD", "400 mb"), ("VGRD", "400 mb"),
                       ("PRES", "surface"), ("DSWRF", "surface"), ("ULWRF", "top of atmosphere")],
                 "b": [("CAPE", "surface"), ("CAPE", "255-0 mb above ground"), ("CIN", "surface"), ("PLPL", "255-0 mb above ground"),
                       ("UGRD", "100 m above ground"), ("VGRD", "100 m above ground"), ("UGRD", "600 mb"), ("VGRD", "600 mb"),
                       ("TMP", "600 mb"), ("TMP", "400 mb"), ("RH", "600 mb"), ("RH", "400 mb"), ("LAND", "surface")]},
    # ECMWF open data: (param, levtype, levelist)
    "hres_add": [("msl", "sfc", None), ("100u", "sfc", None), ("100v", "sfc", None), ("10fg", "sfc", None), ("ttr", "sfc", None),
                 ("ssrd", "sfc", None), ("vsw", "sol", "1"), ("vsw", "sol", "2"), ("lsm", "sfc", None), ("skt", "sfc", None)],
    "eps_add": [("w", "pl", "850"), ("msl", "sfc", None), ("100u", "sfc", None), ("100v", "sfc", None), ("10fg", "sfc", None),
                ("ttr", "sfc", None), ("ssrd", "sfc", None)]
               + [(p, "pl", lv) for p in ("t", "r", "u", "v") for lv in ("600", "400")],
}
ADD_MAX_VARS = {"MAXUVV", "MAXDVV", "MAXREF", "MXUPHL", "MNUPHL", "RELV", "HAIL", "LTNG", "RETOP", "WIND", "MAXUW", "MAXVW"}


def add_key(var, lev):
    """Cache key for an add-on field, e.g. ('CAPE', '255-0 mb above ground') -> 'cape_255_0mb'."""
    lev = re.sub(r"(above ground|below ground|underground|entire atmosphere.*|mean sea level|top of atmosphere)", "", str(lev or "")).strip()
    return re.sub(r"[^a-z0-9]+", "_", f"{var}_{lev}".lower()).strip("_")
