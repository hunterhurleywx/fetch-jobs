"""Download-efficiency hypothesis bench (research/49): one ubuntu-latest runner, ~15-30 min, nothing cached or pushed.

    python bench_download2.py                      # auto init (newest 00Z on all EC mirrors), fh 72, all tests
    python bench_download2.py --tests 0 1 2 --init 2026120100 --fh 72 --members 20
    python bench_download2.py --dry-run            # plan only: URLs, steps, task counts; no network

Tests (each skippable with --tests):
  T0 machine     CPU model (lscpu), nproc, RAM; RTT probe to every host.
  T1 EC source x threads   eps_pl fields (config.EC_PL_FIELDS) of N members, download only (no decode), from the Google
                 mirror, the AWS ecmwf-forecasts bucket (eu-central-1) and data.ecmwf.int, at 16/32/64/128 threads.
                 Ranges are those the pipeline issues (per member, touching ranges merged as fetch._merge does).
  T2 merged ranges (H4)    .index layout: are a param/level's members contiguous? Then the same 50-member eps_pl step
                 fetched as (i) one request per message, (ii) touching ranges merged across members, (iii) ranges
                 merged across gaps <= --merge-gap-mb (capped at --merge-max-mb per request), at --t2-threads.
                 Fidelity: a sample of messages from (iii) is refetched one by one; bytes and decoded arrays must match.
  T3 decode      fetch._decode (eccodes + 0.5 deg CONUS crop, the pipeline path) of the ENS messages and of a GEFS
                 pgrb2a eps_pl-equivalent set (config.GEFS_PL_FIELDS_A, 31 members) at 2/4/6/8 processes.
  T4 GEFS threads          GEFS pl fields (a+b files, 31 members) download only at 24/48/96 threads.
  T5 end to end  the real fetch.download_all on eps_pl tasks (1 cycle, 2 steps, all 50 members) at ec_workers 16 vs 48.

Every timed sub-test uses its own forecast step, so no sub-test re-reads bytes an earlier one fetched (mirror / CDN
caches cannot flatter later runs). Results: compact table at the end and bench_results.json (rewritten after every test).
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

MIRRORS = {
    "google": "https://storage.googleapis.com/ecmwf-open-data",  # = fetch.EC_BUCKET (the pipeline's source)
    "aws": "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com",  # s3://ecmwf-forecasts, same path layout
    "ecmwf": "https://data.ecmwf.int/forecasts",  # = fetch.EC_DIRECT
}
ASSUMED_EC_MB = 0.75  # dry-run estimate only (research/49: mean UA request 0.74 MB)

fetch = config = np = requests = None  # imported in load_modules(), after POGS_CACHE is set
RESULTS = {"meta": {}, "checks": {}, "results": []}
OUT = "bench_results.json"


def load_modules(dry):
    global fetch, config, np, requests
    if dry:
        try:
            import eccodes  # noqa: F401
        except ImportError:  # the plan needs fetch's URL helpers only; nothing is decoded in a dry run
            import types
            sys.modules["eccodes"] = types.ModuleType("eccodes")
    import numpy as _np
    import requests as _rq
    import config as _cf
    import fetch as _f
    fetch, config, np, requests = _f, _cf, _np, _rq


def save():
    with open(OUT, "w") as f:
        json.dump(RESULTS, f, indent=1, default=str)


def log(s=""):
    print(s, flush=True)


# ---------------------------------------------------------------------------
# Machine-wide CPU and a counting byte-range GET (same session/timeout/backoff as fetch.http_get)
# ---------------------------------------------------------------------------
def cpu_jiffies():
    try:
        with open("/proc/stat") as f:
            v = [int(x) for x in f.readline().split()[1:]]
        return sum(v), v[3] + v[4]  # total, idle + iowait
    except OSError:
        return None


def cpu_pct(a, b):
    if not a or not b or b[0] == a[0]:
        return None
    return round(100.0 * (1 - (b[1] - a[1]) / (b[0] - a[0])), 1)


class Stats:
    def __init__(self):
        self.lock = threading.Lock()
        self.bytes = self.ok = self.retries = self.skipped = self.failed = 0
        self.codes = {}
        self.lat, self.ttfb = [], []

    def add(self, code, ttfb=None, lat=None, nbytes=0):
        with self.lock:
            self.codes[str(code)] = self.codes.get(str(code), 0) + 1
            if lat is not None:
                self.ok += 1
                self.bytes += nbytes
                self.lat.append(lat)
                self.ttfb.append(ttfb)


def counted_get(url, rng, st, max_tries=4):
    """fetch.http_get with every status, latency and retry recorded. Returns bytes or None. A 200 to a Range request
    (server ignored the range) is closed unread and counted as an error, so a whole GRIB file is never pulled."""
    headers = {"Range": f"bytes={rng[0]}-{rng[1]}"}
    want = rng[1] - rng[0] + 1
    for attempt in range(max_tries):
        t0 = time.time()
        try:
            r = fetch._session().get(url, headers=headers, timeout=60, stream=True)
            t1 = time.time()
            code = r.status_code
            if code == 206:
                body = r.content
                if len(body) != want:
                    st.add("short_body")
                else:
                    st.add(206, t1 - t0, time.time() - t0, len(body))
                    return body
            elif code == 200:
                r.close()
                st.add("200_range_ignored")
                with st.lock:
                    st.failed += 1
                return None
            else:
                _ = r.content  # small error body; keeps the connection reusable
                st.add(code)
                if code in (403, 404):
                    with st.lock:
                        st.failed += 1
                    return None
        except requests.Timeout:
            st.add("timeout")
        except requests.ConnectionError:
            st.add("conn_error")
        with st.lock:
            st.retries += 1
        time.sleep(min(30, 1.5 * 2 ** attempt))
    with st.lock:
        st.failed += 1
    return None


def pct(v, q):
    if not v:
        return None
    s = sorted(v)
    return s[min(len(s) - 1, int(q * len(s)))]


def run_fetch(jobs, threads, keep=False, deadline=None, max_tries=4):
    """jobs: [(url, start, end)]. Download-only timing. Returns (record, blobs or None)."""
    st = Stats()
    blobs = [None] * len(jobs) if keep else None
    stop = time.time() + deadline if deadline else None

    def work(i):
        if stop and time.time() > stop:
            with st.lock:
                st.skipped += 1
            return
        url, s, e = jobs[i]
        b = counted_get(url, (s, e), st, max_tries)
        if keep:
            blobs[i] = b

    c0, p0, t0 = cpu_jiffies(), os.times(), time.time()
    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(work, range(len(jobs))))
    wall = time.time() - t0
    c1, p1 = cpu_jiffies(), os.times()
    rec = {"threads": threads, "wall_s": round(wall, 2), "requests": len(jobs), "ok": st.ok,
           "bytes": st.bytes, "mb_s": round(st.bytes / 1e6 / wall, 1) if wall else None,
           "mb_s_per_thread": round(st.bytes / 1e6 / wall / threads, 2) if wall else None,
           "req_s": round(st.ok / wall, 1) if wall else None,
           "lat_mean_ms": round(1000 * sum(st.lat) / len(st.lat)) if st.lat else None,
           "lat_p50_ms": round(1000 * pct(st.lat, .5)) if st.lat else None,
           "lat_p95_ms": round(1000 * pct(st.lat, .95)) if st.lat else None,
           "ttfb_mean_ms": round(1000 * sum(st.ttfb) / len(st.ttfb)) if st.ttfb else None,
           "codes": st.codes, "retries": st.retries, "failed": st.failed, "skipped_deadline": st.skipped,
           "cpu_machine_pct": cpu_pct(c0, c1),
           "cpu_self_s": round((p1.user - p0.user) + (p1.system - p0.system), 1),
           "mb_per_request": round(st.bytes / 1e6 / max(st.ok, 1), 2)}
    return rec, blobs


def record(test, label, rec, **extra):
    rec = {"test": test, "label": label, **extra, **rec}
    RESULTS["results"].append(rec)
    save()
    err = sum(v for k, v in rec.get("codes", {}).items() if k not in ("206", "200"))
    log(f"  {label:<34} {rec.get('threads') or rec.get('procs') or '':>4}  {rec.get('wall_s', 0):7.1f} s  "
        f"{(rec.get('bytes') or 0) / 1e9:6.2f} GB  {rec.get('mb_s') or 0:7.1f} MB/s  "
        + (f"{rec['req_s']:7.1f} req/s  lat {rec['lat_mean_ms']} ms (p95 {rec['lat_p95_ms']})  ttfb {rec['ttfb_mean_ms']} ms  "
           f"err {err} retr {rec['retries']} skip {rec['skipped_deadline']}  " if rec.get("lat_mean_ms") is not None else "")
        + (f"{rec['fields_s']:7.1f} fields/s  " if rec.get("fields_s") else "")
        + (f"cpu {rec.get('cpu_machine_pct')}%" if rec.get("cpu_machine_pct") is not None else ""))
    return rec


# ---------------------------------------------------------------------------
# Field selection (the same matching as fetch.get_ecmwf / fetch.get_gefs_member)
# ---------------------------------------------------------------------------
def ec_url(mirror, init, fh):
    """Base path (no extension) of the EPS step on a mirror; fetch.ec_base with the host swapped."""
    return fetch.ec_base(init, fh, "eps_pl").replace(fetch.EC_BUCKET, MIRRORS[mirror])


def ec_index_rows(mirror, init, fh):
    url = ec_url(mirror, init, fh) + ".index"
    try:
        r = fetch._session().get(url, timeout=60)
    except requests.RequestException as e:
        raise RuntimeError(f"{url}: {e}")
    if r.status_code != 200:
        raise RuntimeError(f"{url}: HTTP {r.status_code}")
    return [json.loads(l) for l in r.text.splitlines() if l.strip()]


def ec_selected(rows, members):
    """{member: [(start, end, key)]} for eps_pl, as fetch.get_ecmwf selects it (aliases included)."""
    spec = config.EC_PL_FIELDS
    have = {r["param"] for r in rows}
    spec = {k: ((fetch.EC_ALIASES[p] if p not in have and p in fetch.EC_ALIASES else p), lt, lv)
            for k, (p, lt, lv) in spec.items()}
    want = {}
    for r in rows:
        if r.get("type") != "pf" or str(r.get("number")) not in members:
            continue
        for key, (param, levtype, lev) in spec.items():
            if r["param"] == param and r["levtype"] == levtype and r.get("levelist") == lev:
                o = r["_offset"]
                want.setdefault(str(r["number"]), []).append((o, o + r["_length"] - 1, key))
    return want


def pipeline_jobs(url, per_member):
    """What the pipeline requests: per member, touching ranges merged (fetch.fetch_ranges -> fetch._merge)."""
    return [(url, s, e) for m in sorted(per_member, key=int) for s, e, _ in fetch._merge(per_member[m])]


def coalesce(msgs, gap, max_bytes):
    """msgs: [(start, end, tag)]. Merge when the hole to the next message is <= gap bytes and the request stays
    <= max_bytes. Returns [(start, end, [(s, e, tag)])]."""
    out = []
    for s, e, tag in sorted(msgs):
        if out and s - out[-1][1] - 1 <= gap and e - out[-1][0] + 1 <= max_bytes:
            out[-1][1] = max(out[-1][1], e)
            out[-1][2].append((s, e, tag))
        else:
            out.append([s, e, [(s, e, tag)]])
    return out


def gefs_jobs(init, fh, merge=True):
    """GEFS eps_pl-equivalent (gefs_pl: a + b files), 31 members: [(url, start, end, parts)]."""
    jobs = []
    for m in config.GEFS_MEMBERS:
        for ab, spec in (("a", config.GEFS_PL_FIELDS_A), ("b", config.GEFS_PL_FIELDS_B)):
            url = fetch.gefs_url(init, fh, m, ab)
            idx = fetch.http_get(url + ".idx").decode()
            wanted = fetch.ncep_ranges(idx, spec, fh)
            for s, e, parts in (fetch._merge(wanted) if merge else [[s, e, [(s, e, k)]] for s, e, k in wanted]):
                jobs.append((url, s, e, parts))
    return jobs


def split_blobs(jobs_parts, blobs):
    """Cut merged blobs back into single GRIB messages (as fetch.fetch_ranges does)."""
    out = []
    for (s0, _, parts), b in zip(jobs_parts, blobs):
        if b is None:
            continue
        for s, e, _ in parts:
            out.append(b[s - s0:e - s0 + 1])
    return out


# ---------------------------------------------------------------------------
# Steps and init
# ---------------------------------------------------------------------------
def steps_from(model, init, fh0, n):
    out, h = [], fh0
    while len(out) < n:
        if h > 360:
            raise SystemExit(f"not enough {model} steps from f{fh0} for this plan; use a smaller --fh")
        if config.fh_available(model, init, h):
            out.append(h)
        h += 3
    return out


def plan_steps(a, init):
    n1 = len(a.t1_threads) * a.t1_steps
    n5 = len(a.t5_workers) * 2
    ec = steps_from("eps", init, a.fh, n1 + 3 + n5)
    gefs = steps_from("gefs", init, a.fh, 1 + len(a.t4_threads) * a.t4_steps)
    p = {"t1": [ec[i * a.t1_steps:(i + 1) * a.t1_steps] for i in range(len(a.t1_threads))],
         "t2": ec[n1:n1 + 3],
         "t5": [ec[n1 + 3 + 2 * i:n1 + 5 + 2 * i] for i in range(len(a.t5_workers))],
         "t3_gefs": gefs[0],
         "t4": [gefs[1 + i * a.t4_steps:1 + (i + 1) * a.t4_steps] for i in range(len(a.t4_threads))]}
    p["ec_max"] = max(ec)
    p["gefs_max"] = max(gefs)
    return p


def exists(url):
    try:
        r = fetch._session().get(url, headers={"Range": "bytes=0-99"}, timeout=30)
        return r.status_code in (200, 206)
    except requests.RequestException:
        return False


def pick_init(a):
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    day = datetime(now.year, now.month, now.day)
    cands = ([day] if now.hour >= 12 else []) + [day - timedelta(days=k) for k in (1, 2, 3)]
    for init in cands:
        p = plan_steps(a, init)
        ok = {m: exists(ec_url(m, init, p["ec_max"]) + ".index") for m in a.mirrors}
        g = exists(fetch.gefs_url(init, p["gefs_max"], "p30", "b") + ".idx")
        log(f"  init {init:%Y%m%d%H}: EC f{p['ec_max']} index on {ok}; GEFS f{p['gefs_max']} {g}")
        if all(ok.values()) and g:
            return init
    raise SystemExit("no 00Z run found on every mirror in the last 3 days; pass --init")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def t0_machine(a):
    log("\n== T0 machine")
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "nproc": os.cpu_count()}
    try:
        out = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=10).stdout
        for line in out.splitlines():
            k, _, v = line.partition(":")
            if k.strip() in ("Model name", "CPU MHz", "CPU max MHz", "L3 cache", "Thread(s) per core", "Hypervisor vendor"):
                info[k.strip()] = v.strip()
    except (OSError, subprocess.SubprocessError):
        info["lscpu"] = "unavailable"
    try:
        with open("/proc/meminfo") as f:
            info["MemTotal_GB"] = round(int(f.readline().split()[1]) / 1e6, 1)
    except OSError:
        pass
    try:
        import eccodes
        info["eccodes"] = eccodes.codes_get_api_version()
    except Exception as e:  # noqa: BLE001
        info["eccodes"] = str(e)
    for k, v in info.items():
        log(f"  {k}: {v}")
    # RTT probe: 6 tiny range GETs per host on one connection (first one includes TCP + TLS set-up)
    probes = {m: ec_url(m, a.init, a.fh) + ".index" for m in a.mirrors}
    probes["noaa-gefs"] = fetch.gefs_url(a.init, a.fh, "c00", "a") + ".idx"
    rtt = {}
    for name, url in probes.items():
        ts = []
        for _ in range(6):
            t0 = time.time()
            try:
                fetch._session().get(url, headers={"Range": "bytes=0-99"}, timeout=30).content
                ts.append(round(1000 * (time.time() - t0)))
            except requests.RequestException:
                ts.append(None)
        warm = sorted(x for x in ts[1:] if x is not None)
        rtt[name] = {"first_ms": ts[0], "warm_median_ms": warm[len(warm) // 2] if warm else None}
        log(f"  RTT {name:<10} first {ts[0]} ms, warm {ts[1:]} ms")
    info["rtt"] = rtt
    RESULTS["meta"]["machine"] = info
    save()


def t1_sources(a):
    log(f"\n== T1 ECMWF source x threads (eps_pl, {a.members} members, {a.t1_steps} step(s) per sub-test, download only)")
    members = [str(i) for i in range(1, a.members + 1)]
    idx_cmp = {}
    for th, steps in zip(a.t1_threads, a.plan["t1"]):
        for mirror in a.mirrors:
            jobs, nmsg = [], 0
            try:
                for fh in steps:
                    rows = ec_index_rows(mirror, a.init, fh)
                    sel = ec_selected(rows, members)
                    idx_cmp.setdefault(fh, {})[mirror] = sorted((m, s, e) for m, v in sel.items() for s, e, _ in v)
                    nmsg += sum(len(v) for v in sel.values())
                    jobs += pipeline_jobs(ec_url(mirror, a.init, fh) + ".grib2", sel)
            except RuntimeError as e:
                log(f"  {mirror} {th}: index failed: {e}")
                RESULTS["results"].append({"test": "T1", "label": f"{mirror} index failed", "threads": th, "error": str(e)})
                continue
            rec, _ = run_fetch(jobs, th, deadline=a.deadline)
            record("T1", f"{mirror} f{'/'.join(map(str, steps))}", rec, mirror=mirror, messages=nmsg, steps=steps)
    same = {fh: len({json.dumps(v) for v in d.values()}) == 1 for fh, d in idx_cmp.items() if len(d) > 1}
    RESULTS["checks"]["t1_index_offsets_identical_across_mirrors"] = same
    log(f"  eps_pl offsets identical on every mirror: {same}")
    save()


ENS_CACHE = {}  # T2 -> T3: decoded-able single messages of the merged step


def t2_merge(a):
    fhs = a.plan["t2"]
    members = [str(i) for i in range(1, 51)]
    log(f"\n== T2 merged ranges (H4): Google mirror, all 50 members, {a.t2_threads} threads, steps {fhs}")
    # layout of the .index (first T2 step)
    rows = ec_index_rows("google", a.init, fhs[0])
    sel = ec_selected(rows, members)
    by_field = {}
    for m, v in sel.items():
        for s, e, key in v:
            by_field.setdefault(key, []).append((s, e, int(m)))
    contiguous, pair_ok, pair_n, gaps = 0, 0, 0, []
    for key, v in by_field.items():
        v.sort()
        touch = [v[i + 1][0] == v[i][1] + 1 for i in range(len(v) - 1)]
        gaps += [v[i + 1][0] - v[i][1] - 1 for i in range(len(v) - 1)]
        pair_ok += sum(touch)
        pair_n += len(touch)
        contiguous += all(touch)
    allmsg = sorted((s, e) for v in sel.values() for s, e, _ in v)
    g_all = [allmsg[i + 1][0] - allmsg[i][1] - 1 for i in range(len(allmsg) - 1)]
    order = [m for _, _, m in sorted(by_field[next(iter(by_field))])][:12]
    cf_rows = [r for r in rows if r.get("type") == "cf"][:1]
    lay = {"fields": len(by_field), "fields_all_members_contiguous": contiguous,
           "frac_fields_contiguous": round(contiguous / max(len(by_field), 1), 3),
           "frac_member_pairs_touching": round(pair_ok / max(pair_n, 1), 3),
           "member_gap_bytes_p50": pct(gaps, .5), "member_gap_bytes_max": max(gaps) if gaps else None,
           "wanted_msgs": len(allmsg), "frac_wanted_neighbours_touching": round(sum(g == 0 for g in g_all) / max(len(g_all), 1), 3),
           "frac_wanted_neighbours_gap_le_1MB": round(sum(g <= a.merge_gap_mb * 1e6 for g in g_all) / max(len(g_all), 1), 3),
           "member_order_first_field": order, "index_rows": len(rows),
           "index_keys_example": sorted(rows[0].keys()) if rows else None,
           "cf_example": {k: cf_rows[0].get(k) for k in ("param", "levelist", "number", "_offset")} if cf_rows else None}
    RESULTS["checks"]["t2_layout"] = lay
    for k, v in lay.items():
        log(f"  {k}: {v}")
    save()

    variants = [("single (1 req/message)", 0, -1), ("merged touching, x-member", 0, 0),
                (f"merged gap<={a.merge_gap_mb:g}MB cap {a.merge_max_mb:g}MB", 1, int(a.merge_gap_mb * 1e6))]
    for (label, keep, gap), fh in zip(variants, fhs):
        url = ec_url("google", a.init, fh) + ".grib2"
        s = ec_selected(ec_index_rows("google", a.init, fh), members)
        msgs = [(st, en, (m, k)) for m, v in s.items() for st, en, k in v]
        if gap < 0:
            groups = [[st, en, [(st, en, t)]] for st, en, t in sorted(msgs)]
        else:
            groups = coalesce(msgs, gap, int(a.merge_max_mb * 1e6) if gap > 0 else 1 << 62)
        jobs = [(url, g[0], g[1]) for g in groups]
        msg_bytes = sum(en - st + 1 for st, en, _ in msgs)
        rec, blobs = run_fetch(jobs, a.t2_threads, keep=bool(keep), deadline=a.deadline)
        record("T2", f"{label} f{fh}", rec, messages=len(msgs), message_bytes=msg_bytes,
               waste_frac=round(sum(g[1] - g[0] + 1 for g in groups) / msg_bytes - 1, 4))
        if keep:
            singles = {}
            for g, b in zip(groups, blobs):
                if b is None:
                    continue
                for st, en, tag in g[2]:
                    singles[(st, en, tag)] = b[st - g[0]:en - g[0] + 1]
            del blobs
            ENS_CACHE.update(fh=fh, url=url, singles=singles)
    if "singles" in ENS_CACHE:
        fidelity(a)


def fidelity(a):
    """Refetch a sample of the merged step one message at a time; compare bytes and decoded arrays."""
    singles = ENS_CACHE["singles"]
    keys = sorted(singles)
    step = max(1, len(keys) // a.fidelity_n)
    sample = keys[::step][:a.fidelity_n]
    st = Stats()
    with ThreadPoolExecutor(16) as ex:
        ref = list(ex.map(lambda k: counted_get(ENS_CACHE["url"], (k[0], k[1]), st), sample))
    same_bytes = same_vals = n = 0
    maxdiff = 0.0
    for k, b in zip(sample, ref):
        if b is None:
            continue
        n += 1
        same_bytes += b == singles[k]
        x, y = fetch._decode(singles[k]), fetch._decode(b)
        eq = x.shape == y.shape and np.array_equal(x, y, equal_nan=True)
        same_vals += eq
        if not eq and x.shape == y.shape:
            maxdiff = max(maxdiff, float(np.nanmax(np.abs(x - y))))
    res = {"sampled": len(sample), "refetched": n, "bytes_identical": same_bytes, "decoded_identical": same_vals,
           "max_abs_diff": maxdiff, "pass": n > 0 and same_bytes == n and same_vals == n}
    RESULTS["checks"]["t2_fidelity"] = res
    log(f"  fidelity merged vs single: {res}")
    save()


def _warm(ex, n, buf):
    list(ex.map(fetch._decode, [buf] * n))


def t3_decode(a):
    log(f"\n== T3 decode throughput (fetch._decode: eccodes + 0.5 deg CONUS crop), procs {a.t3_procs}")
    if "singles" not in ENS_CACHE:  # T2 skipped: fetch one 50-member step the pipeline way
        fh = a.plan["t2"][2]
        url = ec_url("google", a.init, fh) + ".grib2"
        s = ec_selected(ec_index_rows("google", a.init, fh), [str(i) for i in range(1, 51)])
        groups = [[g[0], g[1], g[2]] for m in s for g in fetch._merge(s[m])]
        _, blobs = run_fetch([(url, g[0], g[1]) for g in groups], 32, keep=True)
        ENS_CACHE["singles"] = {i: b for i, b in enumerate(split_blobs(groups, blobs))}
    sets = {"ENS eps_pl 0.25": list(ENS_CACHE["singles"].values())}
    fh = a.plan["t3_gefs"]
    gj = gefs_jobs(a.init, fh, merge=True)
    gj = [j for j in gj if "pgrb2a" in j[0]]  # the a-file set (GEFS_PL_FIELDS_A)
    _, gb = run_fetch([(u, s, e) for u, s, e, _ in gj], 48, keep=True)
    sets["GEFS pgrb2a 0.5"] = split_blobs([(s, e, p) for _, s, e, p in gj], gb)
    for name, bufs in sets.items():
        mb = sum(len(b) for b in bufs) / 1e6
        log(f"  {name}: {len(bufs)} messages, {mb:.0f} MB")
        for n in a.t3_procs:
            with ProcessPoolExecutor(n) as ex:
                _warm(ex, n * 2, bufs[0])
                c0, t0 = cpu_jiffies(), time.time()
                list(ex.map(fetch._decode, bufs, chunksize=1))  # one message per task, as the pipeline submits
                dt = time.time() - t0
                c1 = cpu_jiffies()
            rec = {"procs": n, "wall_s": round(dt, 2), "bytes": int(mb * 1e6), "mb_s": round(mb / dt, 1),
                   "fields_s": round(len(bufs) / dt, 1), "ms_cpu_per_field": round(1000 * dt * min(n, os.cpu_count()) / len(bufs), 1),
                   "cpu_machine_pct": cpu_pct(c0, c1)}
            record("T3", f"decode {name}", rec, messages=len(bufs))
    ENS_CACHE.clear()


def t4_gefs(a):
    log(f"\n== T4 GEFS threads (gefs_pl a+b, 31 members, {a.t4_steps} step(s) per sub-test, download only, "
        f"touching ranges merged per file as the pipeline does)")
    for th, steps in zip(a.t4_threads, a.plan["t4"]):
        jobs = []
        for fh in steps:
            jobs += [(u, s, e) for u, s, e, _ in gefs_jobs(a.init, fh)]
        rec, _ = run_fetch(jobs, th, deadline=a.deadline)
        record("T4", f"GEFS f{'/'.join(map(str, steps))}", rec)


def t5_pipeline(a):
    import shutil
    log(f"\n== T5 end to end: fetch.download_all eps_pl, 50 members, decode procs {a.t5_procs}, "
        f"ec_workers {a.t5_workers}")
    fetch.init_decode_pool(a.t5_procs)
    list(fetch.DECODE_POOL.map(abs, range(a.t5_procs * 4)))  # start the workers before the clock runs
    for w, steps in zip(a.t5_workers, a.plan["t5"]):
        tasks = [("eps_pl", a.init, fh) for fh in steps]
        shutil.rmtree(os.environ["POGS_CACHE"], ignore_errors=True)
        os.makedirs(os.environ["POGS_CACHE"], exist_ok=True)
        fetch.STATS.update(bytes=0, requests=0, retries=0)
        c0 = cpu_jiffies()
        wall = fetch.download_all(tasks, ncep_workers=48, ec_workers=w, log=lambda s: log("    " + s))
        c1 = cpu_jiffies()
        n_saved = sum(len(fs) for _, _, fs in os.walk(os.environ["POGS_CACHE"]))
        b, r = fetch.STATS["bytes"], fetch.STATS["requests"]
        rec = {"threads": w, "wall_s": round(wall, 2), "bytes": b, "requests": r, "mb_s": round(b / 1e6 / wall, 1),
               "mb_s_per_thread": round(b / 1e6 / wall / w, 2), "req_s": round(r / wall, 1),
               "retries": fetch.STATS["retries"], "member_files_saved": n_saved, "cpu_machine_pct": cpu_pct(c0, c1)}
        record("T5", f"download_all eps_pl f{'/'.join(map(str, steps))} ec{w}", rec, steps=steps)
    fetch.DECODE_POOL.shutdown()
    fetch.DECODE_POOL = None


# ---------------------------------------------------------------------------
def summary():
    log("\n== SUMMARY")
    hdr = f"{'test':<4} {'label':<44} {'thr/pr':>6} {'wall s':>7} {'GB':>6} {'MB/s':>7} {'MB/s/t':>6} {'req':>6} " \
          f"{'req/s':>7} {'lat ms':>7} {'p95':>6} {'err':>5} {'cpu%':>5}"
    log(hdr)
    log("-" * len(hdr))
    for r in RESULTS["results"]:
        err = sum(v for k, v in (r.get("codes") or {}).items() if k not in ("206", "200"))
        f = lambda k, w, d=None: (f"{r[k]:>{w}}" if r.get(k) is not None else f"{'' if d is None else d:>{w}}")
        log(f"{r['test']:<4} {r['label'][:44]:<44} {(r.get('threads') or r.get('procs') or ''):>6} {f('wall_s', 7)} "
            f"{(r.get('bytes') or 0) / 1e9:6.2f} {f('mb_s', 7)} {f('mb_s_per_thread', 6)} "
            f"{(r.get('requests') or r.get('messages') or ''):>6} {f('req_s', 7, r.get('fields_s'))} "
            f"{f('lat_mean_ms', 7)} {f('lat_p95_ms', 6)} {err if r.get('codes') else (r.get('retries') or ''):>5} "
            f"{f('cpu_machine_pct', 5)}")
    for k, v in RESULTS["checks"].items():
        log(f"{k}: {v}")
    log("(T3 rows: the req/s column shows fields/s; MB/s = GRIB bytes decoded per second)")


def dry_run(a):
    log(f"DRY RUN (no network). init {a.init:%Y%m%d%H} ({'given' if a.init_given else 'assumed: yesterday 00Z; the cloud run checks every mirror'}), fh {a.fh}")
    p = a.plan
    n_ec = len(config.EC_PL_FIELDS)
    n_g = len(config.GEFS_PL_FIELDS_A) + len(config.GEFS_PL_FIELDS_B)
    log(f"eps_pl fields per member: {n_ec} ({', '.join(list(config.EC_PL_FIELDS)[:6])} ...); gefs_pl fields: "
        f"{len(config.GEFS_PL_FIELDS_A)} a + {len(config.GEFS_PL_FIELDS_B)} b")
    log(f"tests: {a.tests}; per-sub-test deadline {a.deadline} s")
    log("\nURLs (first T1 step):")
    for m in a.mirrors:
        log(f"  {m:<7} {ec_url(m, a.init, p['t1'][0][0])}.index / .grib2")
    log(f"  gefs    {fetch.gefs_url(a.init, p['t3_gefs'], 'c00', 'a')}(.idx)")
    est = lambda n: f"~{n * ASSUMED_EC_MB / 1e3:.2f} GB at {ASSUMED_EC_MB} MB/msg (assumed)"
    log("\nPlan:")
    if 0 in a.tests:
        log(f"  T0 lscpu/nproc/RAM; RTT probe x6 to {a.mirrors + ['noaa-gefs']}")
    if 1 in a.tests:
        for th, st in zip(a.t1_threads, p["t1"]):
            n = a.members * n_ec * len(st)
            log(f"  T1 threads {th:>3}: steps {st} on {a.mirrors}: {n} messages per mirror ({est(n)}); "
                f"{len(st) * len(a.mirrors)} .index reads")
    if 2 in a.tests:
        n = 50 * n_ec
        log(f"  T2 layout from f{p['t2'][0]} .index; single f{p['t2'][0]}, touching-merged f{p['t2'][1]}, "
            f"gap<={a.merge_gap_mb}MB f{p['t2'][2]}: {n} messages each ({est(n)}); {a.t2_threads} threads; "
            f"fidelity refetch {a.fidelity_n} messages")
    if 3 in a.tests:
        log(f"  T3 decode at procs {a.t3_procs}: ENS {50 * n_ec} messages (T2's merged step) + GEFS a-file "
            f"f{p['t3_gefs']} {31 * len(config.GEFS_PL_FIELDS_A)} messages (31 .idx reads)")
    if 4 in a.tests:
        for th, st in zip(a.t4_threads, p["t4"]):
            log(f"  T4 threads {th:>3}: GEFS steps {st}: {31 * n_g * len(st)} messages before merging, "
                f"{62 * len(st)} .idx reads")
    if 5 in a.tests:
        for w, st in zip(a.t5_workers, p["t5"]):
            log(f"  T5 ec_workers {w:>3}: download_all tasks {[('eps_pl', f'{a.init:%Y%m%d%H}', fh) for fh in st]} "
                f"= {len(st) * 50} member jobs, {len(st) * 50 * n_ec} messages ({est(len(st) * 50 * n_ec)}), "
                f"decode procs {a.t5_procs}")


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", default="", help="YYYYMMDDHH; default: newest 00Z run on every mirror (checked)")
    ap.add_argument("--fh", type=int, default=72, help="first step; later sub-tests use the following steps")
    ap.add_argument("--members", type=int, default=20, help="EPS members in T1")
    ap.add_argument("--tests", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    ap.add_argument("--mirrors", nargs="+", default=list(MIRRORS), choices=list(MIRRORS))
    ap.add_argument("--t1-threads", type=int, nargs="+", default=[16, 32, 64, 128])
    ap.add_argument("--t1-steps", type=int, default=2, help="EC steps per T1 sub-test (2 x 20 members ~1.1 GB)")
    ap.add_argument("--t2-threads", type=int, default=32)
    ap.add_argument("--merge-gap-mb", type=float, default=1.0)
    ap.add_argument("--merge-max-mb", type=float, default=32.0, help="largest merged request (keeps threads busy)")
    ap.add_argument("--fidelity-n", type=int, default=100)
    ap.add_argument("--t3-procs", type=int, nargs="+", default=[2, 4, 6, 8])
    ap.add_argument("--t4-threads", type=int, nargs="+", default=[24, 48, 96])
    ap.add_argument("--t4-steps", type=int, default=2)
    ap.add_argument("--t5-workers", type=int, nargs="+", default=[16, 48])
    ap.add_argument("--t5-procs", type=int, default=4, help="decode procs (GitHub UA pass uses 4)")
    ap.add_argument("--deadline", type=float, default=150, help="seconds per download sub-test before it stops issuing")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    OUT = a.out
    # T5 writes through the real cache layer: keep it in a throwaway dir (config reads POGS_CACHE at import)
    os.environ["POGS_CACHE"] = os.path.join(os.environ.get("RUNNER_TEMP") or os.path.join(os.getcwd(), "_bench_tmp"),
                                            "bench_cache")
    os.environ.pop("POGS_SKIP", None)
    os.environ.pop("POGS_EPS_N", None)  # all 50 members, as the pipeline runs
    load_modules(a.dry_run)
    a.tests = sorted(set(a.tests))
    a.init_given = bool(a.init)
    if a.init:
        a.init = datetime.strptime(a.init, "%Y%m%d%H")
    elif a.dry_run:
        now = datetime.now(timezone.utc)
        a.init = datetime(now.year, now.month, now.day) - timedelta(days=1)
    else:
        log("choosing init:")
        a.init = pick_init(a)
    a.plan = plan_steps(a, a.init)
    if a.dry_run:
        dry_run(a)
        return
    RESULTS["meta"].update(init=f"{a.init:%Y%m%d%H}", fh=a.fh, args={k: v for k, v in vars(a).items() if k != "plan"},
                           plan=a.plan, started_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    log(f"init {a.init:%Y%m%d%H}, steps {a.plan}")
    t_all = time.time()
    for n, fn in ((0, t0_machine), (1, t1_sources), (2, t2_merge), (3, t3_decode), (4, t4_gefs), (5, t5_pipeline)):
        if n in a.tests:
            t = time.time()
            try:
                fn(a)
            except Exception as e:  # noqa: BLE001  keep going: one failed test must not lose the others
                log(f"  T{n} FAILED: {type(e).__name__}: {e}")
                RESULTS["results"].append({"test": f"T{n}", "label": "FAILED", "error": f"{type(e).__name__}: {e}"})
            log(f"  (T{n} took {(time.time() - t) / 60:.1f} min)")
            save()
    RESULTS["meta"]["total_min"] = round((time.time() - t_all) / 60, 1)
    save()
    summary()
    log(f"\ntotal {RESULTS['meta']['total_min']} min; results in {OUT}")


if __name__ == "__main__":
    main()
