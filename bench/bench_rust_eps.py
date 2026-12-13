"""Bench (research/87): ECMWF ENS eps_pl download + decode, our production Python path vs a Rust program.

Run from prototype/ (imports fetch, config):
  python bench/bench_rust_eps.py plan --init 2026121300 --steps 72 96 --out plan.json [--verify-n 200]
  python bench/bench_rust_eps.py py_download|py_full|py_decode --plan plan.json [--threads 48 --decoders 4]
  python bench/bench_rust_eps.py compare --plan plan.json --py py_verify.npy --rust rust_verify.bin --results results.jsonl

The plan is built exactly like fetch.get_ecmwf('eps_pl') + get_ecmwf_merged (same fields, members, coalesce gap/cap),
and the Python passes use the production functions unchanged: fetch.fetch_group (http_get + slice_group) with
fetch._decode in a 4-process DECODE_POOL and the 256-message backlog. The Rust binary replays the same plan.
Nothing is cached or written except small result files.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from datetime import datetime

import numpy as np

sys.path.insert(0, ".")
import config  # noqa: E402
import fetch  # noqa: E402

GRID = {"eps_pl": "main", "gefs_pl": "main", "hres_snd": "snd", "gfs_snd": "snd"}


def build_plan_ncep(a):
    """GEFS pl (gefs_pl: a + b files, 31 members) exactly as fetch.get_gefs_member + fetch_ranges fetch them:
    per file, fetch.ncep_ranges picks the messages and fetch._merge joins only touching ranges."""
    init = datetime.strptime(a.init, "%Y%m%d%H")
    groups, files = [], []
    idx = 0
    if a.source == "gfs_snd":
        jobs = [(fh, "det", fetch.gfs_url(init, fh), config.GFS_SND_FIELDS) for fh in a.steps]
    else:
        jobs = [(fh, mem, fetch.gefs_url(init, fh, mem, ab), spec) for fh in a.steps for mem in config.GEFS_MEMBERS
                for ab, spec in (("a", config.GEFS_PL_FIELDS_A), ("b", config.GEFS_PL_FIELDS_B))]
    if True:
        for fh, mem, url, spec in jobs:
            if True:
                wanted = fetch.ncep_ranges(fetch.http_get(url + ".idx").decode(), spec, fh)
                fparts = []
                for gs, ge, parts in fetch._merge(wanted):
                    groups.append({"url": url, "start": gs, "end": ge, "parts": [[ps, pe] for ps, pe, _ in parts],
                                   "tags": [[fh, mem, k] for _, _, k in parts]})
                    for ps, pe, k in parts:
                        fparts.append([ps, pe, idx, k])
                        idx += 1
                files.append({"url": url, "parts": fparts})
    return init, groups, files


def build_plan(a):
    if a.source in ("gefs_pl", "gfs_snd"):
        init, groups, files = build_plan_ncep(a)
        return finish_plan(a, groups, files)
    init = datetime.strptime(a.init, "%Y%m%d%H")
    msgs, urls, first = [], {}, None
    for fh in a.steps:
        ens = a.source == "eps_pl"
        base = fetch.ec_base(init, fh, a.source)
        rows = [json.loads(l) for l in fetch.http_get(base + ".index").decode().splitlines() if l.strip()]
        spec = config.EC_PL_FIELDS if ens else config.EC_SND_FIELDS
        for r in rows:
            if ens and (r.get("type") != "pf" or r.get("number") not in config.EPS_MEMBERS):
                continue
            if not ens:
                r = dict(r, number="det")
            for key, (param, levtype, lev) in spec.items():
                if r["param"] == param and r["levtype"] == levtype and r.get("levelist") == lev:
                    o = r["_offset"]
                    msgs.append((o, o + r["_length"] - 1, (fh, r["number"], key)))
        urls[fh] = base + ".grib2"
    groups = []
    for fh in a.steps:
        sub = [m for m in msgs if m[2][0] == fh]
        for s, e, parts in fetch.coalesce(sub):
            groups.append({"url": urls[fh], "start": s, "end": e, "parts": [[ps, pe] for ps, pe, _ in parts],
                           "tags": [list(t) for _, _, t in parts]})
    return finish_plan(a, groups, None)


def finish_plan(a, groups, files):
    # grid metadata + crop indices from the first message (eccodes), exactly as fetch._decode computes them
    g0 = groups[0]
    s0, e0 = g0["parts"][0]
    buf = fetch.http_get(g0["url"], (s0, e0))
    import eccodes
    h = eccodes.codes_new_from_message(buf)
    meta = {k: eccodes.codes_get(h, k) for k in ("Ni", "Nj", "latitudeOfFirstGridPointInDegrees",
                                                  "longitudeOfFirstGridPointInDegrees", "jDirectionIncrementInDegrees",
                                                  "iDirectionIncrementInDegrees", "jScansPositively", "packingType")}
    eccodes.codes_release(h)
    rows_i, cols_i = fetch._grid_index(meta["latitudeOfFirstGridPointInDegrees"], meta["longitudeOfFirstGridPointInDegrees"],
                                       meta["jDirectionIncrementInDegrees"], meta["iDirectionIncrementInDegrees"],
                                       meta["Nj"], meta["Ni"], meta["jScansPositively"] == 1, GRID[a.source])
    plan = {"source": a.source, "grid": GRID[a.source], "files": files, "init": a.init, "steps": a.steps, "groups": groups, "rows": [int(x) for x in rows_i], "cols": [int(x) for x in cols_i],
            "ni": int(meta["Ni"]), "nj": int(meta["Nj"]), "verify_n": a.verify_n, "eccodes_packing": meta["packingType"],
            "n_messages": sum(len(g["parts"]) for g in groups),
            "msg_bytes": sum(e - s + 1 for g in groups for s, e in g["parts"]),
            "request_bytes": sum(g["end"] - g["start"] + 1 for g in groups)}
    json.dump(plan, open(a.out, "w"))
    print(f"plan: {plan['n_messages']} messages in {len(groups)} requests, {plan['request_bytes'] / 1e9:.2f} GB requested "
          f"({plan['msg_bytes'] / 1e9:.2f} GB of messages), packing {meta['packingType']}, grid {meta['Ni']}x{meta['Nj']}, "
          f"crop {len(rows_i)}x{len(cols_i)}", flush=True)


def load(path):
    p = json.load(open(path))
    p["_groups"] = [[g["start"], g["end"], [(s, e, i) for i, (s, e) in enumerate(g["parts"])]] for g in p["groups"]]
    return p


def emit(row):
    print("RESULT " + json.dumps(row), flush=True)


def py_full_ncep(p, threads, decoders, verify_path):
    fetch.init_decode_pool(decoders)
    list(fetch.DECODE_POOL.map(abs, range(decoders * 4)))
    t = time.time()
    verify, n_ok = {}, 0
    with ThreadPoolExecutor(threads) as ex:
        futs = {ex.submit(fetch.fetch_ranges, f["url"], [(s, e, k) for s, e, _, k in f["parts"]], p["grid"]): f for f in p["files"]}
        for fu in as_completed(futs):
            f = futs[fu]
            res = fu.result()
            for s, e, i, k in f["parts"]:
                n_ok += 1
                if i < p["verify_n"]:
                    verify[i] = res[k]
    dt = time.time() - t
    fetch.DECODE_POOL.shutdown()
    fetch.DECODE_POOL = None
    shape = (len(p["rows"]), len(p["cols"]))
    if verify_path:
        np.save(verify_path, np.stack([verify.get(i, np.full(shape, np.nan, np.float32)) for i in range(p["verify_n"])]))
    emit({"impl": "py_full", "source": p["source"], "threads": threads, "decoders": decoders, "seconds": dt,
          "bytes": p["request_bytes"], "mb_s": p["request_bytes"] / 1e6 / dt, "messages": p["n_messages"], "decoded": n_ok,
          "decode_errors": 0, "msgs_per_s": n_ok / dt, "retries": fetch.STATS.get("retries", 0)})


def py_download(p, threads):
    t = time.time()
    with ThreadPoolExecutor(threads) as ex:
        sizes = list(ex.map(lambda g: len(fetch.http_get(g["url"], (g["start"], g["end"]))), p["groups"]))
    dt = time.time() - t
    emit({"impl": "py_download", "threads": threads, "seconds": dt, "bytes": sum(sizes), "mb_s": sum(sizes) / 1e6 / dt,
          "messages": p["n_messages"]})


def py_full(p, threads, decoders, verify_path):
    """Production path: fetch.fetch_group per merged request on `threads` threads, fetch._decode on `decoders` processes.
    NCEP sources: fetch.fetch_ranges per file (touching ranges merged, each decode waited on), as get_gefs_member."""
    if p.get("source") in ("gefs_pl", "gfs_snd"):
        return py_full_ncep(p, threads, decoders, verify_path)
    fetch.init_decode_pool(decoders)
    fetch._decode(fetch.http_get(p["groups"][0]["url"], tuple(p["groups"][0]["parts"][0])), p["grid"])  # warm main process
    list(fetch.DECODE_POOL.map(abs, range(decoders * 4)))  # start the worker processes before timing
    offs = np.cumsum([0] + [len(g["parts"]) for g in p["groups"]])
    t = time.time()
    with ThreadPoolExecutor(threads) as ex:
        futs = {ex.submit(fetch.fetch_group, g["url"], gg, p["grid"]): gi for gi, (g, gg) in enumerate(zip(p["groups"], p["_groups"]))}
        verify, n_ok, n_err, first = {}, 0, 0, ""
        for f in as_completed(futs):
            gi = futs[f]
            for tag, dfut in f.result():
                idx = int(offs[gi]) + tag
                try:
                    arr = dfut.result()
                    n_ok += 1
                    if idx < p["verify_n"]:
                        verify[idx] = arr
                except Exception as e:  # noqa: BLE001
                    n_err += 1
                    first = first or repr(e)
    dt = time.time() - t
    fetch.DECODE_POOL.shutdown()
    fetch.DECODE_POOL = None
    shape = (len(p["rows"]), len(p["cols"]))
    if verify_path:
        np.save(verify_path, np.stack([verify.get(i, np.full(shape, np.nan, np.float32)) for i in range(p["verify_n"])]))
    emit({"impl": "py_full", "threads": threads, "decoders": decoders, "seconds": dt, "bytes": p["request_bytes"],
          "mb_s": p["request_bytes"] / 1e6 / dt, "messages": p["n_messages"], "decoded": n_ok, "decode_errors": n_err,
          "first_error": first, "msgs_per_s": n_ok / dt, "retries": fetch.STATS.get("retries", 0)})


def py_decode(p, threads, decoders):
    with ThreadPoolExecutor(threads) as ex:
        bodies = list(ex.map(lambda g: fetch.http_get(g["url"], (g["start"], g["end"])), p["groups"]))
    bufs = [b[s - g["start"]:e - g["start"] + 1] for g, b in zip(p["groups"], bodies) for s, e in g["parts"]]
    n1 = min(500, len(bufs))
    t = time.time()
    for b in bufs[:n1]:
        fetch._decode(b, p["grid"])
    s1 = time.time() - t
    with ProcessPoolExecutor(decoders) as pool:
        list(pool.map(abs, range(decoders * 4)))
        t = time.time()
        futs = [pool.submit(fetch._decode, b, p["grid"]) for b in bufs]  # as production: one submit per message
        for f in futs:
            f.result()
        s4 = time.time() - t
    mb = sum(len(b) for b in bufs) / 1e6
    emit({"impl": "py_decode", "packing": p["eccodes_packing"], "one_thread_ms_per_field": 1000 * s1 / n1,
          "pool_procs": decoders, "pool_seconds": s4, "pool_msgs_per_s": len(bufs) / s4, "pool_mb_s": mb / s4,
          "messages": len(bufs)})


def compare(p, py_path, rust_path, results_path):
    a = np.load(py_path).astype(np.float64)
    b = np.fromfile(rust_path, dtype="<f4").reshape(a.shape).astype(np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    d = np.abs(a - b)[ok]
    rel = d / np.maximum(np.abs(a[ok]), 1e-12)
    out = {"fields_compared": int(a.shape[0]), "values": int(ok.sum()), "nan_mismatch": int((np.isfinite(a) != np.isfinite(b)).sum()),
           "max_abs_diff": float(d.max()) if d.size else None, "max_rel_diff": float(rel.max()) if rel.size else None,
           "identical_fraction": float((d == 0).mean()) if d.size else None}
    print("VERIFY " + json.dumps(out), flush=True)
    rows = [json.loads(l.split("RESULT ", 1)[1]) for l in open(results_path) if "RESULT " in l]
    lines = ["| run | seconds | MB/s | msgs/s | decode errors | retries |", "|---|---|---|---|---|---|"]
    for r in rows:
        if "seconds" in r:
            lines.append(f"| {r['impl']} | {r['seconds']:.1f} | {r.get('mb_s', 0):.0f} | {r.get('msgs_per_s', 0):.0f} | "
                         f"{r.get('decode_errors', '-')} | {r.get('retries', '-')} |")
    lines += ["", "| decode only | packing | 1 thread ms/field | pool msgs/s | pool MB/s |", "|---|---|---|---|---|"]
    for r in rows:
        if "one_thread_ms_per_field" in r:
            lines.append(f"| {r['impl']} | {r.get('packing')} | {r['one_thread_ms_per_field']:.2f} | {r['pool_msgs_per_s']:.0f} | "
                         f"{r['pool_mb_s']:.0f} |")
    lines += ["", f"Plan: {p['n_messages']} messages, {p['request_bytes'] / 1e9:.2f} GB requested, init {p['init']} steps {p['steps']}, "
              f"eccodes packing {p['eccodes_packing']}", "", "Verify: " + json.dumps(out)]
    open("summary.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["plan", "py_download", "py_full", "py_decode", "compare"])
    ap.add_argument("--init")
    ap.add_argument("--source", default="eps_pl", choices=["eps_pl", "gefs_pl", "hres_snd", "gfs_snd"])
    ap.add_argument("--steps", nargs="+", type=int, default=[72, 96])
    ap.add_argument("--out", default="plan.json")
    ap.add_argument("--plan", default="plan.json")
    ap.add_argument("--verify-n", type=int, default=200)
    ap.add_argument("--threads", type=int, default=48)
    ap.add_argument("--decoders", type=int, default=4)
    ap.add_argument("--verify")
    ap.add_argument("--py")
    ap.add_argument("--rust")
    ap.add_argument("--results", default="results.jsonl")
    a = ap.parse_args()
    if a.mode == "plan":
        build_plan(a)
    else:
        p = load(a.plan)
        {"py_download": lambda: py_download(p, a.threads), "py_full": lambda: py_full(p, a.threads, a.decoders, a.verify),
         "py_decode": lambda: py_decode(p, a.threads, a.decoders),
         "compare": lambda: compare(p, a.py, a.rust, a.results)}[a.mode]()
