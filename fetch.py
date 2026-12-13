"""Byte-range download of GFS / GEFS / ECMWF fields, cropped to the common grid and cached."""
import json
from datetime import datetime
import os
import zipfile
import tempfile
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed

import eccodes
import numpy as np
import requests

from config import (CACHE_DIR, EC_FIELDS, EC_FIELDS_EPS, EC_SND_FIELDS, EPS_MEMBERS, GEFS_FIELDS_A,
                    GEFS_FIELDS_B, GEFS_MEMBERS, GFS_FIELDS, GFS_SND_FIELDS, GRID_LATS, GRID_LONS,
                    SND_LATS, SND_LONS, GFS_X_FIELDS, GEFS_X_FIELDS_A, GEFS_X_FIELDS_B, EC_X_FIELDS, EC_Z_FIELDS,
                    NCEP_UA_FIELDS, EC_UA_FIELDS, NAM12_X_FIELDS, GEFS_PL_FIELDS_A, GEFS_PL_FIELDS_B, EC_PL_FIELDS,
                    OPTIONAL_X, CAM_FIELDS, CAM_CI_FIELDS, CAM_SRH_FIELDS, CAM_OPTIONAL, CAM_MAX_KEYS, RRFS_2D_KEYS, REFS_MEMBERS,
                    CAM_CD_FIELDS, CAM_CD_OPTIONAL, CAM_LR_FIELDS,
                    ADD_FIELDS, ADD_MAX_VARS, add_key)

GRIDS = {"main": (GRID_LATS, GRID_LONS), "snd": (SND_LATS, SND_LONS)}

GFS_BUCKET = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
GEFS_BUCKET = "https://noaa-gefs-pds.s3.amazonaws.com"
# Google Cloud mirror of ECMWF open data (same paths). The AWS eu-central-1 bucket
# throttles hard (503 SlowDown) under parallel byte-range load.
EC_BUCKET = "https://storage.googleapis.com/ecmwf-open-data"
EC_DIRECT = "https://data.ecmwf.int/forecasts"  # fallback when the mirror has not copied a run yet

_local = threading.local()
STATS = {"bytes": 0, "requests": 0, "retries": 0, "ec_msgs": 0, "ec_groups": 0, "ec_msg_bytes": 0, "ec_group_bytes": 0}
_stats_lock = threading.Lock()

# ECMWF range planning (research/49_download_efficiency, bench2 T2: 2.2-2.9x faster, decodes bit-identical).
# All wanted messages of one (set, init, step) file, across every member, are sorted by offset and coalesced into
# requests that bridge holes of <= EC_MERGE_GAP bytes and stay <= EC_MERGE_MAX bytes; the bytes in the holes are thrown
# away. POGS_EC_MERGE=0 restores the old path (one request per member's touching run of messages) for comparison.
EC_MERGE = os.environ.get("POGS_EC_MERGE", "1") != "0"
EC_MERGE_GAP = int(float(os.environ.get("POGS_EC_MERGE_GAP", 1_000_000)))
EC_MERGE_MAX = int(float(os.environ.get("POGS_EC_MERGE_MAX", 32_000_000)))
# Merged path only: a fetching thread hands its messages to the decode pool and moves on to its next request; it waits
# only when this many messages (~0.5-1 MB each) are already queued for decoding (memory bound, network/CPU overlap).
EC_DECODE_BACKLOG = int(os.environ.get("POGS_EC_DECODE_BACKLOG", 256))
_decode_slots = threading.BoundedSemaphore(EC_DECODE_BACKLOG)


class Missing(Exception):
    """The requested file or field does not exist in the archive."""


class PartialFetch(Exception):
    """Some members of an ECMWF step failed (network, bad body). .done = {member: fields} of the complete members
    (safe to save), .failed = members not fetched (left uncached; a rerun fetches only those)."""

    def __init__(self, done, failed, why):
        super().__init__(f"members {','.join(failed)} failed: {why}")
        self.done, self.failed = done, failed


# ---------------------------------------------------------------------------
# Rust engine (research/87): POGS_RUST=1 and an importable `pogsrs` -> byte ranges are downloaded and decoded in Rust
# (ECMWF / GFS / GEFS: merged or prefix-only ranges + early-stop CCSDS decode; CAMs: decode + 0.5 deg binning).
# Selection, assembly, missing-data rules and the cache stay in Python; any Rust error falls back to the Python path.
# ---------------------------------------------------------------------------
RS = None
RS_PREFIX = float(os.environ.get("POGS_RS_PREFIX", 0.55))  # fraction of each ECMWF message fetched first (bench p99 0.47)
_rs_logged = set()
_lam_lock = threading.Lock()


def _rs_init():
    global RS
    if os.environ.get("POGS_RUST", "0") != "1":
        return
    try:
        import pogsrs
        for g, (la, lo) in GRIDS.items():
            pogsrs.set_grid(g, np.asarray(la, np.float64), np.asarray(lo, np.float64))
        RS = pogsrs
    except Exception as e:  # noqa: BLE001
        print(f"pogsrs unavailable ({e!r}); using the Python download path", flush=True)


def _rs_fallback(where, e):
    if where not in _rs_logged:
        _rs_logged.add(where)
        print(f"pogsrs {where} failed, Python path used instead: {e!r:.300}", flush=True)


def _session():
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
    return _local.s


_rs_init()


def http_get(url, rng=None, max_tries=8):
    headers = {"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else {}
    for attempt in range(max_tries):
        try:
            r = _session().get(url, headers=headers, timeout=60)
            if r.status_code in (403, 404):
                raise Missing(url)
            if r.status_code in (200, 206):
                with _stats_lock:
                    STATS["bytes"] += len(r.content)
                    STATS["requests"] += 1
                return r.content
            # 503 SlowDown / 5xx: back off and retry
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError):
            pass  # ChunkedEncodingError = connection dropped mid-body (more likely on 32 MB merged ECMWF requests)
        with _stats_lock:
            STATS["retries"] += 1
        time.sleep(min(30, 1.5 * 2 ** attempt))
    raise RuntimeError(f"gave up after {max_tries} tries: {url}")


# ---------------------------------------------------------------------------
# Decoding and regridding
# ---------------------------------------------------------------------------
_grid_cache = {}


def _grid_index(lat1, lon1, dlat, dlon, nj, ni, south_to_north, grid="main"):
    """Row/col indices into the source grid for every target-grid point."""
    key = (lat1, lon1, dlat, dlon, nj, ni, south_to_north, grid)
    if key not in _grid_cache:
        lats, lons = GRIDS[grid]
        sgn = 1 if south_to_north else -1
        rows = np.rint((lats - lat1) / (sgn * dlat)).astype(int)
        cols = np.rint(((lons - lon1) % 360) / dlon).astype(int) % ni
        assert rows.min() >= 0 and rows.max() < nj, "domain outside source grid"
        _grid_cache[key] = (rows, cols)
    return _grid_cache[key]


_decode_lock = threading.Lock()  # eccodes' definition parser is not thread-safe
DECODE_POOL = None  # optional ProcessPoolExecutor: one eccodes instance per process


def init_decode_pool(n):
    global DECODE_POOL
    from concurrent.futures import ProcessPoolExecutor
    DECODE_POOL = ProcessPoolExecutor(n)


def decode_to_grid(buf, grid="main"):
    """Decode one GRIB2 message (regular lat/lon) onto a target grid ('main' 0.5, 'snd' 0.25 deg)."""
    if DECODE_POOL is not None:
        return DECODE_POOL.submit(_decode, buf, grid).result(timeout=DECODE_WAIT_S)
    with _decode_lock:
        return _decode(buf, grid)


def _decode(buf, grid="main"):
    h = eccodes.codes_new_from_message(buf)
    try:
        ni, nj = eccodes.codes_get(h, "Ni"), eccodes.codes_get(h, "Nj")
        lat1 = eccodes.codes_get(h, "latitudeOfFirstGridPointInDegrees")
        lon1 = eccodes.codes_get(h, "longitudeOfFirstGridPointInDegrees")
        dlat = eccodes.codes_get(h, "jDirectionIncrementInDegrees")
        dlon = eccodes.codes_get(h, "iDirectionIncrementInDegrees")
        s2n = eccodes.codes_get(h, "jScansPositively") == 1
        vals = eccodes.codes_get_values(h).astype(np.float32)
        if eccodes.codes_get(h, "bitmapPresent"):
            vals[vals == eccodes.codes_get(h, "missingValue")] = np.nan
    finally:
        eccodes.codes_release(h)
    rows, cols = _grid_index(lat1, lon1, dlat, dlon, nj, ni, s2n, grid)
    return vals.reshape(nj, ni)[np.ix_(rows, cols)]


def _merge(ranges):
    """Merge byte ranges that touch so contiguous messages come in one request."""
    ranges = sorted(ranges)
    out = []
    for start, end, key in ranges:
        if out and start == out[-1][1] + 1:
            out[-1][1] = end
            out[-1][2].append((start, end, key))
        else:
            out.append([start, end, [(start, end, key)]])
    return out


def fetch_ranges(url, wanted, grid="main"):
    """wanted: list of (start, end, key). Returns {key: grid array}."""
    if RS is not None:
        try:
            order = sorted(wanted)  # same order as _merge: a repeated key keeps the later message
            arrs = RS.fetch_decode_ll(url, [(s, e) for s, e, _ in order], grid, 0.0, 0, 64_000_000)
            return {key: a for (_, _, key), a in zip(order, arrs)}
        except RS.NotFound as e:
            raise Missing(str(e))
        except Exception as e:  # noqa: BLE001
            _rs_fallback("fetch_ranges", e)
    fields = {}
    for start, end, parts in _merge(wanted):
        blob = http_get(url, (start, end))
        for s, e, key in parts:
            fields[key] = decode_to_grid(blob[s - start:e - start + 1], grid)
    return fields


def coalesce(msgs, gap=None, max_bytes=None):
    """msgs: [(start, end, tag)] (inclusive byte ranges). Sorted by offset; a message joins the open request when the
    hole before it is <= gap bytes and the request stays <= max_bytes (a single message larger than that is a request
    of its own). Overlapping / repeated ranges join too. Returns [[start, end, [(s, e, tag), ...]], ...]."""
    gap = EC_MERGE_GAP if gap is None else gap
    max_bytes = EC_MERGE_MAX if max_bytes is None else max_bytes
    out = []
    for s, e, tag in sorted(msgs, key=lambda m: (m[0], m[1])):
        if out and s - out[-1][1] - 1 <= gap and max(e, out[-1][1]) - out[-1][0] + 1 <= max_bytes:
            out[-1][1] = max(out[-1][1], e)
            out[-1][2].append((s, e, tag))
        else:
            out.append([s, e, [(s, e, tag)]])
    return out


def slice_group(blob, group):
    """Cut one merged request's body back into its messages: [(tag, bytes)]. Raises ValueError unless the body has
    exactly the requested length and every piece is one whole GRIB message ("GRIB" ... "7777"), so a short, long or
    shifted body can never be decoded as some other field."""
    start, end, parts = group
    if len(blob) != end - start + 1:
        raise ValueError(f"bytes {start}-{end}: got {len(blob)}, expected {end - start + 1}")
    out = []
    for s, e, tag in parts:
        b = blob[s - start:e - start + 1]
        if b[:4] != b"GRIB" or b[-4:] != b"7777":
            raise ValueError(f"bytes {s}-{e} are not one whole GRIB message")
        out.append((tag, b))
    return out


def _decode_async(buf, grid):
    """Future for one decoded message. With DECODE_POOL: queued there and the caller returns at once, unless
    EC_DECODE_BACKLOG messages are already waiting (then it blocks until one finishes). Without a pool: decoded now."""
    if DECODE_POOL is None:
        f = Future()
        try:
            f.set_result(decode_to_grid(buf, grid))
        except Exception as e:  # noqa: BLE001  surfaces at .result(), like a pool error
            f.set_exception(e)
        return f
    _decode_slots.acquire()
    try:
        f = DECODE_POOL.submit(_decode, buf, grid)
    except BaseException:
        _decode_slots.release()
        raise
    f.add_done_callback(lambda _: _decode_slots.release())
    return f


def fetch_group(url, group, grid="main"):
    """One merged ECMWF request -> [(tag, decode future)]. http_get retries (8 tries, backoff) as for any request. A body
    that fails slice_group is fetched again one message at a time (each checked the same way); anything still failing
    raises, which costs only the members that have messages in this request."""
    start, end, parts = group
    try:
        msgs = slice_group(http_get(url, (start, end)), group)
    except ValueError:
        with _stats_lock:
            STATS["retries"] += 1
        msgs = []
        for s, e, tag in parts:
            msgs += slice_group(http_get(url, (s, e)), [s, e, [(s, e, tag)]])
    return [(tag, _decode_async(b, grid)) for tag, b in msgs]


# ---------------------------------------------------------------------------
# NCEP (GFS / GEFS) text .idx
# ---------------------------------------------------------------------------
def ncep_ranges(idx_text, spec, fh):
    lines = [l.split(":") for l in idx_text.strip().split("\n")]
    offsets = [int(p[1]) for p in lines]
    fcst = "anl" if fh == 0 else f"{fh} hour fcst"
    lookup, acc0, accb = {}, {}, {}
    for i, p in enumerate(lines):
        end = offsets[i + 1] - 1 if i + 1 < len(lines) else None
        if p[5] == fcst:
            lookup.setdefault((p[3], p[4]), (offsets[i], end))
        elif p[5].endswith("acc fcst") and "-" in p[5]:
            start = p[5].split("-")[0]
            if start == "0":
                acc0.setdefault((p[3], p[4]), (offsets[i], end))
            if p[5].endswith(f"-{fh} hour acc fcst") and start.isdigit():
                prev = accb.get((p[3], p[4]))
                if prev is None or int(start) > prev[0]:  # shortest bucket ending at fh
                    accb[(p[3], p[4])] = (int(start), offsets[i], end)
    wanted = []
    for key, sv in spec.items():
        var, lev, kind = (sv + ("inst",))[:3]
        if kind == "acc0":
            hit = acc0.get((var, lev))
        elif kind == "accb":
            hit = accb.get((var, lev))
            hit = hit[1:] if hit else None
        else:
            hit = lookup.get((var, lev))
        if hit is None or hit[1] is None:
            if key in OPTIONAL_X:
                continue
            raise Missing(f"{var} {lev} f{fh}")
        wanted.append((*hit, key))
    return wanted


def gfs_url(init, fh):
    return (f"{GFS_BUCKET}/gfs.{init:%Y%m%d}/{init:%H}/atmos/"
            f"gfs.t{init:%H}z.pgrb2.0p25.f{fh:03d}")


def gefs_url(init, fh, mem, ab):
    return (f"{GEFS_BUCKET}/gefs.{init:%Y%m%d}/{init:%H}/atmos/pgrb2{ab}p5/"
            f"ge{mem}.t{init:%H}z.pgrb2{ab}.0p50.f{fh:03d}")


def get_gfs(init, fh):
    url = gfs_url(init, fh)
    spec = dict(GFS_FIELDS)
    idx = http_get(url + ".idx").decode()
    if ":CAPE:90-0 mb above ground:" not in idx:  # pre-v16 (before 22 Mar 2021)
        spec.pop("cape90"), spec.pop("cin90")
    return {"det": fetch_ranges(url, ncep_ranges(idx, spec, fh))}


def get_gfs_snd(init, fh):
    """Full GFS column (21 levels + surface) on the 0.25 deg sounding grid."""
    url = gfs_url(init, fh)
    idx = http_get(url + ".idx").decode()
    return {"det": fetch_ranges(url, ncep_ranges(idx, GFS_SND_FIELDS, fh), grid="snd")}


def get_gfs_x(init, fh):
    url = gfs_url(init, fh)
    idx = http_get(url + ".idx").decode()
    return {"det": fetch_ranges(url, ncep_ranges(idx, GFS_X_FIELDS, fh))}


def get_gfs_ua(init, fh):
    url = gfs_url(init, fh)
    idx = http_get(url + ".idx").decode()
    return {"det": fetch_ranges(url, ncep_ranges(idx, NCEP_UA_FIELDS, fh))}


def get_gefs_member(init, fh, mem, specs=None):
    out = {}
    for ab, spec in specs or (("a", GEFS_FIELDS_A), ("b", GEFS_FIELDS_B)):
        url = gefs_url(init, fh, mem, ab)
        idx = http_get(url + ".idx").decode()
        out.update(fetch_ranges(url, ncep_ranges(idx, spec, fh)))
    return out


# ---------------------------------------------------------------------------
# ECMWF open data (JSON-lines .index)
# ---------------------------------------------------------------------------
# Open-data parameters that only exist from some date, and what to use before then.
# "mucape" arrived with Cy49r1 (~12 Nov 2024); earlier files carry "cape" (param 59), which
# ECMWF computes from the most unstable parcel departing below 350 hPa, so it's MU-type too.
EC_ALIASES = {"mucape": "cape"}


def ec_base(init, fh, model):
    if model in ("hres", "hres_snd", "hres_x", "hres_ua"):
        # Cy50r1 (12 May 2026 06Z) moved the 06/18Z runs from "scda" into "oper"
        post50r1 = init >= datetime(2026, 5, 12, 6)
        stream, typ = ("oper", "fc") if (init.hour in (0, 12) or post50r1) else ("scda", "fc")
    else:
        stream, typ = "enfo", "ef"
    return (f"{EC_BUCKET}/{init:%Y%m%d}/{init:%H}z/ifs/0p25/{stream}/"
            f"{init:%Y%m%d%H}0000-{fh}h-{stream}-{typ}")


def get_ecmwf(init, fh, model, pool):
    """Returns {member: fields}. HRES -> {'det': ...}; EPS -> {'1'..'50': ...}."""
    base = ec_base(init, fh, model)
    try:
        idx = http_get(base + ".index")
    except Missing:  # the Google mirror lags ECMWF's own server by up to ~1 h for new runs
        base = base.replace(EC_BUCKET, EC_DIRECT)
        idx = http_get(base + ".index")
    rows = [json.loads(l) for l in idx.decode().splitlines() if l.strip()]
    spec = {"eps": EC_FIELDS_EPS, "hres_snd": EC_SND_FIELDS, "hres_x": EC_X_FIELDS,
            "eps_x": EC_X_FIELDS, "eps_z": EC_Z_FIELDS, "hres_ua": EC_UA_FIELDS, "eps_ua": EC_UA_FIELDS, "eps_pl": EC_PL_FIELDS,
            "hres_add": {f"{p}{lv or ''}": (p, lt, lv) for p, lt, lv in ADD_FIELDS["hres_add"]},
            "eps_add": {f"{p}{lv or ''}": (p, lt, lv) for p, lt, lv in ADD_FIELDS["eps_add"]}}.get(model, EC_FIELDS)
    have = {r["param"] for r in rows}
    spec = {k: ((EC_ALIASES[p] if p not in have and p in EC_ALIASES else p), lt, lv)
            for k, (p, lt, lv) in spec.items()}
    grid = "snd" if model.endswith("_snd") else "main"
    ens = model.startswith("eps")
    members = EPS_MEMBERS if ens else ["det"]
    want = {}
    for r in rows:
        if ens and r.get("type") != "pf":
            continue
        mem = r.get("number", "det") if ens else "det"
        if mem not in members:
            continue
        for key, (param, levtype, lev) in spec.items():
            if r["param"] == param and r["levtype"] == levtype and r.get("levelist") == lev:
                o = r["_offset"]
                want.setdefault(mem, []).append((o, o + r["_length"] - 1, key))
    need = 1 if model.endswith("_add") else len([k for k in spec if k not in OPTIONAL_X])
    for m in members:
        if len(want.get(m, [])) < need:
            raise Missing(f"{model} {init} f{fh} member {m} incomplete")
    if EC_MERGE:  # members already cached (a partial earlier run) are not fetched again
        todo = [m for m in members if not os.path.exists(cache_path(model, init, fh, m))]
        return get_ecmwf_merged(base + ".grib2", {m: want[m] for m in todo}, grid, pool)
    futs = {m: pool.submit(fetch_ranges, base + ".grib2", want[m], grid) for m in members}
    return {m: f.result() for m, f in futs.items()}


def get_ecmwf_merged(url, want, grid, pool):
    """want: {member: [(start, end, key)]} in one ECMWF file. Plans merged requests across all members (coalesce), runs
    them on `pool`, and returns {member: {key: field}} exactly as fetch_ranges would per member (same bytes per message,
    same decode, same key order). A 403/404 on any request raises Missing (the step is missing, as before). Any other
    failed request: the complete members are returned inside PartialFetch and the rest stay uncached."""
    if RS is not None:
        try:
            ranges, slots = [], []
            for m, wanted in want.items():
                for s, e, key in sorted(wanted):  # same order as below: a repeated key keeps the later message
                    ranges.append((s, e))
                    slots.append((m, key))
            prefix = RS_PREFIX if 0 < RS_PREFIX < 1 else 0.0
            arrs = RS.fetch_decode_ll(url, ranges, grid, prefix, 0 if prefix else EC_MERGE_GAP, EC_MERGE_MAX)
            out = {m: {} for m in want}
            for (m, key), a in zip(slots, arrs):
                out[m][key] = a
            return out
        except RS.NotFound as e:
            raise Missing(str(e))
        except Exception as e:  # noqa: BLE001
            _rs_fallback("ecmwf", e)
    msgs, order = [], {}
    for m, wanted in want.items():
        order[m] = sorted(wanted)  # fetch_ranges' order: by offset; a repeated key keeps the later message
        msgs += [(s, e, (m, i)) for i, (s, e, _) in enumerate(order[m])]
    groups = coalesce(msgs)
    with _stats_lock:
        STATS["ec_msgs"] += len(msgs)
        STATS["ec_groups"] += len(groups)
        STATS["ec_msg_bytes"] += sum(e - s + 1 for s, e, _ in msgs)
        STATS["ec_group_bytes"] += sum(g[1] - g[0] + 1 for g in groups)
    futs = {pool.submit(fetch_group, url, g, grid): g for g in groups}
    decoded, failed, why = {}, set(), None
    for f in as_completed(futs):
        g = futs[f]
        try:
            decoded.update(f.result())
        except Missing:
            for other in futs:
                other.cancel()  # not started yet: drop; running ones finish and are discarded
            raise
        except Exception as e:  # noqa: BLE001  only this request's members are lost
            failed.update(tag[0] for _, _, tag in g[2])
            why = why or f"{type(e).__name__}: {e}"
    out = {}
    for m, wanted in order.items():
        if m in failed:
            continue
        fields = {}
        try:
            for i, (_, _, key) in enumerate(wanted):
                fields[key] = decoded[(m, i)].result()
        except Exception as e:  # noqa: BLE001  a message that will not decode fails its member only
            failed.add(m)
            why = why or f"decode: {type(e).__name__}: {e}"
            continue
        out[m] = fields
    if failed:
        raise PartialFetch(out, sorted(failed, key=lambda x: (len(x), x)), why)
    return out


# ---------------------------------------------------------------------------
# Convection-allowing / rapid-refresh models on Lambert grids (HRRR, NAM 3 km nest, RAP)
# ---------------------------------------------------------------------------
CAM_URL = {
    "hrrr": lambda i, fh: f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{i:%Y%m%d}/conus/hrrr.t{i:%H}z.wrfprsf{fh:02d}.grib2",
    "nam": lambda i, fh: f"https://noaa-nam-pds.s3.amazonaws.com/nam.{i:%Y%m%d}/nam.t{i:%H}z.conusnest.hiresf{fh:02d}.tm00.grib2",
    "rap": lambda i, fh: f"https://noaa-rap-pds.s3.amazonaws.com/rap.{i:%Y%m%d}/rap.t{i:%H}z.awp130pgrbf{fh:02d}.grib2",
    "nam12": lambda i, fh: f"https://noaa-nam-pds.s3.amazonaws.com/nam.{i:%Y%m%d}/nam.t{i:%H}z.awphys{fh:02d}.tm00.grib2",
    "rrfs": lambda i, fh: f"https://noaa-rrfs-ops-pds.s3.amazonaws.com/rrfs.{i:%Y%m%d}/{i:%H}/rrfs.t{i:%H}z.prslev.3km.f{fh:03d}.conus.grib2",
}
RRFS_2D_URL = lambda i, fh: f"https://noaa-rrfs-ops-pds.s3.amazonaws.com/rrfs.{i:%Y%m%d}/{i:%H}/rrfs.t{i:%H}z.2dfld.3km.f{fh:03d}.conus.grib2"
REFS_URL = lambda kind, i, fh, mem: (f"https://noaa-rrfs-ops-pds.s3.amazonaws.com/rrfsens.{i:%Y%m%d}/{i:%H}/{mem}/"
                                     f"rrfs.t{i:%H}z.{mem}.{kind}nomads.3km.f{fh:03d}.conus.grib2")
# REFS members: surface-based CAPE/CIN stand in for the mixed-layer pair (the members have nothing else); 2 m humidity
# from 2 m dewpoint and surface pressure; 500/700 hPa omega borrowed from the RRFS control run in read_cached().
REFS_2D = {"cape180": ("CAPE", "surface", "inst"), "cin180": ("CIN", "surface", "inst"),
           "u10": ("UGRD", "10 m above ground", "inst"), "v10": ("VGRD", "10 m above ground", "inst"),
           "pwat": ("PWAT", "entire atmosphere", "inst"), "td2": ("DPT", "2 m above ground", "inst"),
           "psfc": ("PRES", "surface", "inst")}
REFS_PRS = {k: v for k, v in CAM_FIELDS.items()
            if k in ("z500", "z700", "t500", "t700", "u500", "v500", "u850", "v850", "rh700", "rh500")}
_lam_map = {}  # per process: grid key -> flat target-cell index of every source point (-1 = outside)


def _cam_handle(buf, sub):
    """Handle on field `sub` (1-based) of a GRIB message; NAM packs u/v pairs into one message."""
    if sub == 1:
        return eccodes.codes_new_from_message(buf)
    eccodes.codes_grib_multi_support_on()
    fd, name = tempfile.mkstemp(suffix=".grib2")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(buf)
        with open(name, "rb") as f:
            h = None
            for _ in range(sub):
                if h is not None:
                    eccodes.codes_release(h)
                h = eccodes.codes_grib_new_from_file(f)
            eccodes.codes_grib_multi_support_reset_file(f)
        return h
    finally:
        try:
            os.remove(name)
        except OSError:  # Windows may still hold it; it is in the temp dir
            pass


DECODE_WAIT_S = 600  # a decode that takes longer than this is stuck: fail the job (rerun fetches it) instead of hanging


def _lam_cells(buf):
    """Point -> 0.5 deg cell index of a Lambert CAM grid (-1 = outside), exactly as _decode_cam builds _lam_map."""
    h = _cam_handle(buf, 1)
    try:
        lat = eccodes.codes_get_array(h, "latitudes")
        lon = eccodes.codes_get_array(h, "longitudes")
    finally:
        eccodes.codes_release(h)
    lon = np.where(lon > 180, lon - 360, lon)
    ti = np.rint((lat - GRID_LATS[0]) / 0.5).astype(int)
    tj = np.rint((lon - GRID_LONS[0]) / 0.5).astype(int)
    ok = (ti >= 0) & (ti < len(GRID_LATS)) & (tj >= 0) & (tj < len(GRID_LONS))
    return np.where(ok, ti * len(GRID_LONS) + tj, -1).astype(np.int64)


def decode_cam_safe(buf, use_max, sub=1):
    """_decode_cam through the decode process pool, else under the eccodes lock. Download threads must never call
    eccodes directly: it is not thread-safe, and REFS member jobs (up to 48 threads) did, which froze download passes
    (5 Dec 2026: case 2026-11-02 and the Sat 5 Dec 12Z-REFS runs hung with 22 jobs never finishing)."""
    if RS is not None and sub == 1:  # Rust: thread-safe decode + binning; the grid's cell map comes from eccodes once
        try:
            k = RS.lam_key(buf)
            if not RS.has_lam(k):
                with _lam_lock:
                    if not RS.has_lam(k):
                        if DECODE_POOL is not None:
                            cell = DECODE_POOL.submit(_lam_cells, buf).result(timeout=DECODE_WAIT_S)
                        else:
                            with _decode_lock:
                                cell = _lam_cells(buf)
                        RS.register_lam(k, cell, len(GRID_LATS), len(GRID_LONS))
            return RS.decode_lam(buf, k, use_max)
        except Exception as e:  # noqa: BLE001
            _rs_fallback("cam", e)
    if DECODE_POOL is not None:
        return DECODE_POOL.submit(_decode_cam, buf, use_max, sub).result(timeout=DECODE_WAIT_S)
    with _decode_lock:
        return _decode_cam(buf, use_max, sub)


def _decode_cam(buf, use_max, sub=1):
    """Lambert field -> 0.5 deg grid: mean of the points in each cell, or max (REFC / UH)."""
    h = _cam_handle(buf, sub)
    try:
        nx, ny = eccodes.codes_get(h, "Nx"), eccodes.codes_get(h, "Ny")
        key = (nx, ny, eccodes.codes_get(h, "latitudeOfFirstGridPointInDegrees"),
               eccodes.codes_get(h, "longitudeOfFirstGridPointInDegrees"))
        vals = eccodes.codes_get_values(h).astype(np.float64)
        if eccodes.codes_get(h, "bitmapPresent"):
            vals[vals == eccodes.codes_get(h, "missingValue")] = np.nan
        if key not in _lam_map:
            lat = eccodes.codes_get_array(h, "latitudes")
            lon = eccodes.codes_get_array(h, "longitudes")
            lon = np.where(lon > 180, lon - 360, lon)
            ti = np.rint((lat - GRID_LATS[0]) / 0.5).astype(int)
            tj = np.rint((lon - GRID_LONS[0]) / 0.5).astype(int)
            ok = (ti >= 0) & (ti < len(GRID_LATS)) & (tj >= 0) & (tj < len(GRID_LONS))
            _lam_map[key] = np.where(ok, ti * len(GRID_LONS) + tj, -1)
    finally:
        eccodes.codes_release(h)
    t = _lam_map[key]
    ncell = len(GRID_LATS) * len(GRID_LONS)
    ok = (t >= 0) & np.isfinite(vals)
    if use_max:
        out = np.full(ncell, -np.inf)
        np.maximum.at(out, t[ok], vals[ok])
        out[np.isinf(out)] = np.nan
    else:
        n = np.bincount(t[ok], minlength=ncell)
        out = np.bincount(t[ok], vals[ok], minlength=ncell) / np.where(n > 0, n, np.nan)
    return out.reshape(len(GRID_LATS), len(GRID_LONS)).astype(np.float32)


def cam_ranges(idx_text, spec, fh, optional=()):
    lines = [l.split(":") for l in idx_text.strip().split("\n")]
    offs = [int(p[1]) for p in lines]
    want = {"inst": f"{fh} hour fcst", "max": f"{fh - 1}-{fh} hour max fcst", "acc3": f"{fh - 3}-{fh} hour acc fcst"}
    found = {}
    for i, p in enumerate(lines):
        # sub-fields ("303.1", "303.2") share one message: it ends where the next offset differs
        nxt = next((o for o in offs[i + 1:] if o != offs[i]), None)
        end = nxt - 1 if nxt is not None else offs[i] + 20_000_000  # last record: read to end of file
        sub = int(p[0].split(".")[1]) if "." in p[0] else 1
        for key, (var, lev, kind) in spec.items():
            if key not in found and p[3] == var and p[4].startswith(lev) and p[5] == want[kind] and end is not None:
                found[key] = (offs[i], end, (key, sub))
    missing = [k for k in spec if k not in found and k not in optional]
    if missing:
        raise Missing(f"fields {missing} f{fh}")
    # one request per distinct byte range (u and v of a packed pair share it)
    return sorted(found.values(), key=lambda r: (r[0], r[2][1]))


def get_refs_member(model, init, fh, mem):
    """One REFS member at one hour: refs (environment) or refs_ci (hourly REFC / UH)."""
    if model == "refs_ci":
        groups = [(REFS_URL("2dfld", init, fh, mem), CAM_CI_FIELDS)]
    elif model == "refs_srh":
        groups = [(REFS_URL("2dfld", init, fh, mem), CAM_SRH_FIELDS)]
    elif model == "refs_cd":  # cam_diag extras: 2 m T / Td (members carry no MUCAPE)
        groups = [(REFS_URL("2dfld", init, fh, mem), CAM_CD_FIELDS)]
    elif model == "refs_lr":  # cam_diag lapse-rate extras: 850 mb T / Z (prslev)
        groups = [(REFS_URL("prslev", init, fh, mem), CAM_LR_FIELDS)]
    else:
        groups = [(REFS_URL("2dfld", init, fh, mem), REFS_2D), (REFS_URL("prslev", init, fh, mem), REFS_PRS)]
    fields = {}
    for url, sp in groups:
        wanted = cam_ranges(http_get(url + ".idx").decode(), sp, fh, CAM_OPTIONAL | CAM_CD_OPTIONAL)
        for s, e, (key, sub) in wanted:
            fields[key] = decode_cam_safe(http_get(url, (s, e)), key in CAM_MAX_KEYS, sub)
    if model == "refs":
        td = fields.pop("td2") - 273.15
        e = 6.112 * np.exp(17.67 * td / (td + 243.5))  # hPa
        p = fields.pop("psfc") / 100.0
        fields["q2"] = (0.622 * e / (p - 0.378 * e)).astype(np.float32)  # kg/kg, like SPFH 2 m
    return fields


def get_cam(model, init, fh):
    """model: hrrr | nam | rap | nam12 | rrfs (environment fields), nam12_x, <model>_ci (hourly REFC / UH) or
    <model>_srh (native 0-1 / 0-3 km helicity) or <model>_cd (cam_diag.py extras: 2 m T / Td, MUCAPE)."""
    if model.endswith("_srh"):
        base = model[:-4]
        url = RRFS_2D_URL(init, fh) if base == "rrfs" else CAM_URL[base](init, fh)
        wanted = cam_ranges(http_get(url + ".idx").decode(), CAM_SRH_FIELDS, fh, {"srh1"} if base == "nam12" else set())
        return {"det": {key: decode_cam_safe(http_get(url, (s, e)), False, sub) for s, e, (key, sub) in wanted}}
    base, ci = model.replace("_ci", "").replace("_x", "").replace("_cd", "").replace("_lr", ""), model.endswith("_ci")
    cd = model.endswith("_cd")
    lr = model.endswith("_lr")
    spec = CAM_CI_FIELDS if ci else (NAM12_X_FIELDS if model == "nam12_x" else CAM_CD_FIELDS if cd else
                                     CAM_LR_FIELDS if lr else CAM_FIELDS)
    optional = CAM_OPTIONAL | ({"cape90", "cin90"} if base == "nam12" else set())  # NAM 12 km: 180-0 mb CAPE/CIN only
    if lr:  # cam_diag lapse-rate extras: 850 mb T / Z, one file per hour (RRFS: prslev)
        groups = [(CAM_URL[base](init, fh), spec)]
    elif cd:  # one file per hour (RRFS: 2dfld)
        optional = optional | CAM_CD_OPTIONAL
        groups = [(RRFS_2D_URL(init, fh) if base == "rrfs" else CAM_URL[base](init, fh), spec)]
    elif base == "rrfs":  # REFC / UH and the surface-based fields live in the 2dfld file; no VVEL, DZDT instead
        spec = {k: (("DZDT",) + v[1:] if k in ("w500", "w700") else v) for k, v in spec.items()}
        groups = [(RRFS_2D_URL(init, fh), {k: v for k, v in spec.items() if ci or k in RRFS_2D_KEYS})]
        if not ci:
            groups.append((CAM_URL[base](init, fh), {k: v for k, v in spec.items() if k not in RRFS_2D_KEYS}))
    else:
        groups = [(CAM_URL[base](init, fh), spec)]
    fields = {}
    for url, sp in groups:
        wanted = cam_ranges(http_get(url + ".idx").decode(), sp, fh, optional)
        rngs = sorted({(s, e) for s, e, _ in wanted})
        with ThreadPoolExecutor(8) as ex:  # the ranges are independent; fetch them concurrently
            blobs = dict(zip(rngs, ex.map(lambda r: http_get(url, r), rngs)))
        for s, e, (key, sub) in wanted:
            b, use_max = blobs[(s, e)], key in CAM_MAX_KEYS
            fields[key] = decode_cam_safe(b, use_max, sub)
    if base == "rrfs" and not ci and not cd and not lr:  # omega = -rho g w, rho = p / (Rd T)
        for lev in (500, 700):
            fields[f"w{lev}"] = (-(lev * 100.0) / (287.04 * fields[f"t{lev}"]) * 9.81 * fields[f"w{lev}"]).astype(np.float32)
    return {"det": fields}


# ---------------------------------------------------------------------------
# Add-on sets (config.ADD_FIELDS): flexible label matching, every field optional
# ---------------------------------------------------------------------------
_ADD_MISSING_LOGGED = set()


def _add_ranges(idx_text, spec, fh):
    """[(start, end, key, sub)] for each (var, level) in spec: instant > 1-h max/min > accumulation > average."""
    lines = [l.split(":") for l in idx_text.strip().split(chr(10))]
    offs = [int(p[1]) for p in lines]
    pref = [f"{fh} hour fcst", f"{fh - 1}-{fh} hour max fcst", f"{fh - 1}-{fh} hour min fcst", f"0-{fh} hour acc fcst",
            f"{fh - 1}-{fh} hour acc fcst", f"{fh - 3}-{fh} hour acc fcst", f"{fh - 6}-{fh} hour ave fcst",
            f"{fh - 3}-{fh} hour ave fcst", f"{fh - 1}-{fh} hour ave fcst", f"0-{fh} hour ave fcst"]
    best = {}
    for i, p in enumerate(lines):
        if len(p) < 6 or p[5] not in pref:
            continue
        for var, lev in spec:
            if p[3] == var and (p[4] == lev or p[4].startswith(lev + " (") or p[4].startswith(lev + " level")):
                rank = pref.index(p[5])
                if (var, lev) not in best or rank < best[(var, lev)][0]:
                    nxt = next((o for o in offs[i + 1:] if o != offs[i]), None)
                    sub = int(p[0].split(".")[1]) if "." in p[0] else 1
                    best[(var, lev)] = (rank, offs[i], nxt - 1 if nxt else offs[i] + 20_000_000, sub)
    return [(s, e, (add_key(v, l), sub, v)) for (v, l), (_, s, e, sub) in best.items()], [x for x in spec if x not in best]


def get_add(model, init, fh, mem=None):
    """One add-on set step (NCEP global or CAM) -> fields dict on the 0.5 deg grid; missing fields are skipped."""
    if model == "gfs_add":
        jobs = [(gfs_url(init, fh), ADD_FIELDS[model])]
    elif model == "gefs_add":
        jobs = [(gefs_url(init, fh, mem, ab), ADD_FIELDS[model][ab]) for ab in ("a", "b")]
    elif model == "hrrr_sfc":
        jobs = [(f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{init:%Y%m%d}/conus/hrrr.t{init:%H}z.wrfsfcf{fh:02d}.grib2", ADD_FIELDS[model])]
    else:
        jobs = [(CAM_URL[model.replace("_add", "")](init, fh), ADD_FIELDS[model])]
    cam = model not in ("gfs_add", "gefs_add")
    fields = {}
    for url, spec in jobs:
        wanted, miss = _add_ranges(http_get(url + ".idx").decode(), spec, fh)
        if miss and (model, len(miss)) not in _ADD_MISSING_LOGGED:
            _ADD_MISSING_LOGGED.add((model, len(miss)))
            print(f"  note: {model} has no {', '.join(f'{v}:{l}' for v, l in miss[:12])}{' ...' if len(miss) > 12 else ''}", flush=True)
        if not wanted:
            continue
        if cam:
            rngs = sorted({(s, e) for s, e, _ in wanted})
            with ThreadPoolExecutor(8) as ex:
                blobs = dict(zip(rngs, ex.map(lambda r: http_get(url, r), rngs)))
            for s, e, (key, sub, var) in wanted:
                fields[key] = decode_cam_safe(blobs[(s, e)], var in ADD_MAX_VARS, sub)
        else:
            fields.update(fetch_ranges(url, [(s, e, key) for s, e, (key, _, _) in wanted]))
    if not fields:
        raise Missing(f"{model} f{fh}: no add-on fields")
    return fields


# ---------------------------------------------------------------------------
# Cache layer
# ---------------------------------------------------------------------------
def cache_path(model, init, fh, member):
    return os.path.join(CACHE_DIR, model, f"{init:%Y%m%d%H}", f"f{fh:03d}", f"{member}.npz")


# CAM winds are grid-relative on their Lambert grids (GRIB uvRelativeToGrid = 1, checked 30 Oct 2026).
# The cache keeps them as decoded; read_cached() rotates u/v pairs to earth-relative on the way out.
# model: (Latin1 = Latin2 [deg], LoV [deg E]) from the GRIB headers.
CAM_LAMBERT = {"hrrr": (38.5, 262.5), "nam": (38.5, 262.5), "rap": (25.0, 265.0), "nam12": (25.0, 265.0),
               "rrfs": (38.5, 262.5), "refs": (38.5, 262.5)}


def earth_relative(model, f):
    """Rotate grid-relative u*/v* pairs of a CAM field dict to earth-relative (in place; returns f)."""
    if model not in CAM_LAMBERT:
        return f
    lat1, lov = CAM_LAMBERT[model]
    lon = np.broadcast_to(GRID_LONS[None, :], (len(GRID_LATS), len(GRID_LONS)))
    a = np.sin(np.deg2rad(lat1)) * np.deg2rad(lon - (lov - 360.0))  # Lambert cone factor x (lon - LoV)
    ca, sa = np.cos(a), np.sin(a)
    for ku in [k for k in f if k.startswith("u") and "v" + k[1:] in f]:
        kv = "v" + ku[1:]
        u, v = f[ku], f[kv]
        if np.shape(u) != ca.shape:
            continue
        f[ku], f[kv] = ca * u + sa * v, -sa * u + ca * v
    return f


# Freeze a real-time case to the data already used (Hunter, 31 Oct 2026: "use what we have"): POGS_SKIP="hres:2026103112,
# eps:2026103112" makes those runs (and all their extra sets: _x, _snd, _pl, _pcl ...) count as missing: never
# downloaded, never scored.
SKIP = {tuple(x.split(":")) for x in filter(None, os.environ.get("POGS_SKIP", "").replace(" ", "").split(","))}


def skipped(model, init):
    return bool(SKIP) and (model.split("_")[0], f"{init:%Y%m%d%H}") in SKIP


_REFS_W_WARNED = set()


def read_cached(model, init, fh, member):
    """Cached field dict (earth-relative winds for CAMs), or None."""
    if skipped(model, init):
        return None
    p = cache_path(model, init, fh, member)
    if not os.path.exists(p):
        return None
    try:
        with np.load(p) as z:
            f = earth_relative(model, {k: z[k] for k in z.files})
    except (zipfile.BadZipFile, EOFError, ValueError, OSError):  # a truncated cache file (seen 31 Oct): treat as missing
        print(f"corrupt cache file, skipped: {p}", flush=True)
        return None
    if model == "refs" and "w500" not in f:  # members have no vertical velocity: use the RRFS control run's omega
        ctl = read_cached("rrfs", init, fh, "det")
        if ctl is not None and "w500" in ctl:
            f["w500"], f["w700"] = ctl["w500"], ctl["w700"]
        else:
            f["w500"] = f["w700"] = np.zeros_like(f["pwat"])  # neutral: no ascent signal
            if init not in _REFS_W_WARNED:
                _REFS_W_WARNED.add(init)
                print(f"REFS {init:%Y%m%d%H}: no RRFS control omega cached; lift term neutral", flush=True)
    return f


def missing_marker(model, init, fh):
    return os.path.join(CACHE_DIR, model, f"{init:%Y%m%d%H}", f"f{fh:03d}", "_MISSING")


def is_cached(model, init, fh):
    if skipped(model, init):
        return True
    members = {"gefs": GEFS_MEMBERS, "eps": EPS_MEMBERS, "gefs_x": GEFS_MEMBERS,
               "eps_x": EPS_MEMBERS, "eps_z": EPS_MEMBERS, "gefs_ua": GEFS_MEMBERS, "eps_ua": EPS_MEMBERS, "gefs_pl": GEFS_MEMBERS, "eps_pl": EPS_MEMBERS,
               "gefs_add": GEFS_MEMBERS, "eps_add": EPS_MEMBERS, "eps_pcl": EPS_MEMBERS,
               "refs": REFS_MEMBERS, "refs_ci": REFS_MEMBERS, "refs_srh": REFS_MEMBERS, "refs_cd": REFS_MEMBERS, "refs_lr": REFS_MEMBERS}.get(model, ["det"])
    if os.path.exists(missing_marker(model, init, fh)):
        return True
    return all(os.path.exists(cache_path(model, init, fh, m)) for m in members)


def _save(model, init, fh, member_fields):
    for m, fields in member_fields.items():
        p = cache_path(model, init, fh, m)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        np.savez_compressed(p + ".tmp.npz", **fields)
        os.replace(p + ".tmp.npz", p)


def _mark_missing(model, init, fh, why):
    p = missing_marker(model, init, fh)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        f.write(str(why))


def download_all(tasks, ncep_workers=24, ec_workers=8, log=print):
    """tasks: list of (model, init, fh). Downloads everything not already cached."""
    todo = [t for t in tasks if not is_cached(*t)]
    log(f"{len(tasks)} model-steps requested, {len(tasks) - len(todo)} cached, {len(todo)} to fetch")
    log(f"ECMWF: {ec_workers} request threads, " + (
        f"merged ranges (gap <= {EC_MERGE_GAP / 1e6:g} MB, <= {EC_MERGE_MAX / 1e6:g} MB per request, decode backlog "
        f"{EC_DECODE_BACKLOG})" if EC_MERGE else "one request per member's run of messages (POGS_EC_MERGE=0)"))
    t0 = time.time()
    ncep_pool = ThreadPoolExecutor(ncep_workers)
    ec_pool = ThreadPoolExecutor(ec_workers)  # one thread per (set, init, step) file: index read, plan, collect
    ec_member_pool = ThreadPoolExecutor(ec_workers)  # the byte-range requests (merged path) / member jobs (old path)
    futs = {}
    for model, init, fh in todo:
        if model == "gfs":
            futs[ncep_pool.submit(get_gfs, init, fh)] = (model, init, fh, None)
        elif model == "gfs_snd":
            futs[ncep_pool.submit(get_gfs_snd, init, fh)] = (model, init, fh, None)
        elif model == "gfs_x":
            futs[ncep_pool.submit(get_gfs_x, init, fh)] = (model, init, fh, None)
        elif model == "gfs_ua":
            futs[ncep_pool.submit(get_gfs_ua, init, fh)] = (model, init, fh, None)
        elif model == "gefs_ua":
            for m in GEFS_MEMBERS:
                if not os.path.exists(cache_path(model, init, fh, m)):
                    futs[ncep_pool.submit(get_gefs_member, init, fh, m, (("a", NCEP_UA_FIELDS),))] = (model, init, fh, m)
        elif model == "gefs_pl":
            for m in GEFS_MEMBERS:
                if not os.path.exists(cache_path(model, init, fh, m)):
                    futs[ncep_pool.submit(get_gefs_member, init, fh, m,
                                          (("a", GEFS_PL_FIELDS_A), ("b", GEFS_PL_FIELDS_B)))] = (model, init, fh, m)
        elif model == "gefs_x":
            for m in GEFS_MEMBERS:
                if not os.path.exists(cache_path(model, init, fh, m)):
                    futs[ncep_pool.submit(get_gefs_member, init, fh, m,
                                          (("a", GEFS_X_FIELDS_A), ("b", GEFS_X_FIELDS_B)))] = (model, init, fh, m)
        elif model == "gefs":
            for m in GEFS_MEMBERS:
                if not os.path.exists(cache_path(model, init, fh, m)):
                    futs[ncep_pool.submit(get_gefs_member, init, fh, m)] = (model, init, fh, m)
        elif model == "gefs_add":
            for m in GEFS_MEMBERS:
                if not os.path.exists(cache_path(model, init, fh, m)):
                    futs[ncep_pool.submit(get_add, model, init, fh, m)] = (model, init, fh, m)
        elif model in ("gfs_add", "hrrr_add", "nam_add", "rap_add", "nam12_add", "hrrr_sfc"):
            # deterministic: get_add returns a flat field dict, so it is saved as member "det" (31 Oct fix: these were
            # passed to _save ungrouped and every one failed, silently, since the add-on pass is continue-on-error)
            futs[ncep_pool.submit(get_add, model, init, fh)] = (model, init, fh, "det")
        elif model in ("refs", "refs_ci", "refs_srh", "refs_cd", "refs_lr"):
            for m in REFS_MEMBERS:
                if not os.path.exists(cache_path(model, init, fh, m)):
                    futs[ncep_pool.submit(get_refs_member, model, init, fh, m)] = (model, init, fh, m)
        elif model.replace("_ci", "").replace("_srh", "").replace("_cd", "").replace("_lr", "") in CAM_URL or model == "nam12_x":
            futs[ncep_pool.submit(get_cam, model, init, fh)] = (model, init, fh, None)
        else:
            futs[ec_pool.submit(get_ecmwf, init, fh, model, ec_member_pool)] = (model, init, fh, None)
    done = 0
    for fut in as_completed(futs):
        model, init, fh, mem = futs.pop(fut)  # pop: a finished future kept in futs holds its decoded fields (memory leak)
        done += 1
        try:
            res = fut.result()
            _save(model, init, fh, {mem: res} if mem else res)
            del res
        except Missing as e:
            _mark_missing(model, init, fh, e)
            log(f"  missing: {model} {init:%Y%m%d%H} f{fh:03d} ({e})")
        except PartialFetch as e:  # save the complete members; the failed ones stay uncached for a rerun
            _save(model, init, fh, e.done)
            log(f"  FAILED: {model} {init:%Y%m%d%H} f{fh:03d} ({len(e.done)} members saved): {e}")
        except Exception as e:  # keep going; a rerun retries anything not cached
            log(f"  FAILED: {model} {init:%Y%m%d%H} f{fh:03d} {mem or ''}: {e}")
        if done % 50 == 0 or done == len(futs):
            el = time.time() - t0
            nb = STATS["bytes"] + (RS.stats()["bytes"] if RS is not None else 0)
            log(f"  {done}/{len(futs)} jobs  {nb / 1e9:.2f} GB  "
                f"{nb / 1e6 / max(el, 1):.1f} MB/s  retries={STATS['retries']}  {el / 60:.1f} min")
    for p in (ncep_pool, ec_pool, ec_member_pool):
        p.shutdown()
    if RS is not None:
        log(f"  pogsrs (Rust engine): {RS.stats()}")
    if STATS["ec_msgs"]:
        log(f"  ECMWF merged ranges: {STATS['ec_msgs']} messages in {STATS['ec_groups']} requests, "
            f"{STATS['ec_group_bytes'] / 1e9:.2f} GB requested for {STATS['ec_msg_bytes'] / 1e9:.2f} GB of messages "
            f"(+{100 * (STATS['ec_group_bytes'] / max(STATS['ec_msg_bytes'], 1) - 1):.0f}% gap bytes)")
    return time.time() - t0
