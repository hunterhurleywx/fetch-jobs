"""Decoded-field cache in Cloudflare R2, so reruns skip the raw-GRIB download.

    python r2_cache.py pull 2025-03-14 --leads 8 7 6 5 4 3 2 1 --models gfs gefs ... [--manifest m.json]
    python r2_cache.py push 2025-03-14 --leads ...            --models ...  [--manifest m.json] [--part 1/2]

One object per model and cycle: cache/<model>/<YYYYMMDDHH>.tar, holding that cycle's decoded 0.5 deg
npz files (already compressed, so the tar is not). `pull` fetches the bundles this case needs that exist;
`push` merges into the stored bundle (never overwrites another job's files; If-Match retry) for bundles that are new
or have gained files since the pull (a cycle first used for Day 4 can
later gain Day 2 hours). _MISSING markers are never uploaded, so an unpublished real-time cycle is
retried later instead of being remembered as missing.
--part K/N (split download, prefetch.yml): only the bundles of that part's cycles (download_case.part_filter).
Credentials: R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_ENDPOINT, R2_BUCKET (env). Without them it
does nothing, so runs without R2 still work.
"""
import argparse
import io
import json
import os
import sys
import shutil
import tarfile
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from config import CACHE_DIR
from download_case import case_tasks, part_filter

KEYS = ("R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_ENDPOINT")


def client():
    if not all(os.environ.get(k) for k in KEYS):
        return None
    import boto3
    from botocore.config import Config
    return boto3.client("s3", endpoint_url=os.environ["R2_ENDPOINT"], region_name="auto",
                        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
                        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
                        config=Config(max_pool_connections=32, retries={"max_attempts": 5}))


def cycles(date, leads, models, part=""):
    conv_day = datetime.strptime(date, "%Y-%m-%d")
    return sorted({(m, i) for m, i, _ in part_filter(case_tasks(conv_day, leads, models), part)})


def local_files(model, init):
    d = os.path.join(CACHE_DIR, model, f"{init:%Y%m%d%H}")
    out = []
    for root, _, files in os.walk(d):
        out += [os.path.join(root, f) for f in files if f.endswith(".npz") and not f.endswith(".tmp.npz")]
    return out


def key_of(model, init):
    return f"cache/{model}/{init:%Y%m%d%H}.tar"


def pull_one(s3, bucket, model, init, tries=5):
    for attempt in range(tries):  # a dropped stream (IncompleteRead) killed a whole case run on 31 Oct: retry it
        try:
            body = s3.get_object(Bucket=bucket, Key=key_of(model, init))["Body"].read()
            break
        except s3.exceptions.NoSuchKey:
            return 0
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(2 * (attempt + 1))
    with tarfile.open(fileobj=io.BytesIO(body)) as tf:
        members = [m for m in tf.getmembers() if m.isfile()
                   and not os.path.exists(os.path.join(CACHE_DIR, m.name))]
        tf.extractall(CACHE_DIR, members=members, filter="data")
    return len(tarfile.open(fileobj=io.BytesIO(body)).getmembers())


def push_one(s3, bucket, model, init, tries=6):
    """Merge this machine's files into the stored bundle and write it back only if nobody else wrote it meanwhile.

    Nearby dates share cycles (e.g. 2024-04-25/27/28 all use 2024-04-24 runs, with different forecast hours), and
    parallel jobs each pushed their own copy, so the last job to finish overwrote the others' hours (found 31 Oct:
    a "cached" case re-downloaded ~150 GB). Now: read the stored bundle, keep every file it has that this machine
    lacks, and write with If-Match (If-None-Match for a new bundle); a 412 means another job got there first, so retry.
    """
    files = local_files(model, init)
    if not files:
        return 0
    key = key_of(model, init)
    names = {os.path.relpath(p, CACHE_DIR).replace("\\", "/"): p for p in files}
    # Stream through temp files on disk, not memory: a 50-member upper-air bundle merged in memory (old bundle + new tar
    # + a copy for the upload) ran GitHub runners out of RAM and got them killed (2024-04-26 / 2024-05-02, 1 Nov 2026).
    tmpdir = tempfile.mkdtemp(prefix="r2push_")
    old_p, new_p = os.path.join(tmpdir, "old.tar"), os.path.join(tmpdir, "new.tar")
    try:
        for attempt in range(tries):
            try:
                obj = s3.get_object(Bucket=bucket, Key=key)
                with open(old_p, "wb") as f:
                    shutil.copyfileobj(obj["Body"], f, 16 << 20)
                have_old, cond = True, {"IfMatch": obj["ETag"]}
            except s3.exceptions.NoSuchKey:
                have_old, cond = False, {"IfNoneMatch": "*"}
            n = 0
            with tarfile.open(new_p, mode="w") as tf:
                for arc, p in names.items():
                    tf.add(p, arcname=arc)
                    n += 1
                if have_old:
                    with tarfile.open(old_p) as ot:
                        for m in ot:
                            if m.isfile() and m.name not in names:
                                tf.addfile(m, ot.extractfile(m))
                                n += 1
            if have_old:
                os.remove(old_p)
            try:
                with open(new_p, "rb") as body:
                    s3.put_object(Bucket=bucket, Key=key, Body=body, ContentLength=os.path.getsize(new_p), **cond)
                return n
            except Exception as e:  # 412 PreconditionFailed: another job wrote the bundle since we read it
                code = getattr(e, "response", {}).get("Error", {}).get("Code", "")
                if code in ("PreconditionFailed", "412", "ConditionalRequestConflict") and attempt < tries - 1:
                    time.sleep(1 + attempt)
                    continue
                if code in ("PreconditionFailed", "412", "ConditionalRequestConflict"):
                    raise
                # conditional writes unsupported (old boto3 / endpoint): the merge alone still keeps others' files
                with open(new_p, "rb") as body:
                    s3.put_object(Bucket=bucket, Key=key, Body=body, ContentLength=os.path.getsize(new_p))
                return n
        return 0
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["pull", "push"])
    ap.add_argument("date")
    ap.add_argument("--leads", type=int, nargs="+", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--manifest", default=os.path.join(CACHE_DIR, "r2_manifest.json"),
                    help="file counts per bundle at pull time (push uploads only what grew)")
    ap.add_argument("--part", default="", help="K/N: only part K of N of each model's cycles (split download)")
    a = ap.parse_args()
    s3 = client()
    if s3 is None:
        print("R2 credentials not set: skipping")
        return 0
    bucket = os.environ.get("R2_BUCKET", "hhwx-model-cache")
    todo = cycles(a.date, a.leads, a.models, a.part)
    if a.action == "pull":
        with ThreadPoolExecutor(16) as ex:
            counts = list(ex.map(lambda mi: pull_one(s3, bucket, *mi), todo))
        manifest = {key_of(m, i): n for (m, i), n in zip(todo, counts)}
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(a.manifest, "w") as f:
            json.dump(manifest, f)
        hit = sum(1 for n in counts if n)
        print(f"pulled {hit}/{len(todo)} bundles ({sum(counts)} files) from r2://{bucket}")
    else:
        manifest = json.load(open(a.manifest)) if os.path.exists(a.manifest) else {}
        grew = [(m, i) for m, i in todo if len(local_files(m, i)) > manifest.get(key_of(m, i), 0)]
        with ThreadPoolExecutor(16) as ex:
            counts = list(ex.map(lambda mi: push_one(s3, bucket, *mi), grew))
        print(f"pushed {len(grew)} new/grown bundles ({sum(counts)} files) to r2://{bucket}; "
              f"{len(todo) - len(grew)} unchanged")
    return 0


if __name__ == "__main__":
    sys.exit(main())
