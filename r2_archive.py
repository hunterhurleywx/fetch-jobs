"""Move finished case / training folders off the local disk into Cloudflare R2 (Hunter, 13 Dec 2026: D:\\ is full).

    python r2_archive.py upload  D:/pogs_cases/2026-12-13 [more folders ...] [--workers 8]
    python r2_archive.py verify  D:/pogs_cases/2026-12-13 ...
    python r2_archive.py delete-local D:/pogs_cases/2026-12-13 ... --confirm      (only files verified in R2)
    python r2_archive.py pull    2026-12-13 [--root D:/pogs_cases] [--prefix pogs_cases]
    python r2_archive.py list    [--prefix pogs_cases]

Objects: archive/<top folder name>/<path below it>, e.g. D:/pogs_cases/2026-12-13/output/results.npz ->
archive/pogs_cases/2026-12-13/output/results.npz. Each object carries its size and SHA-256 as metadata; upload skips
files already stored with the same size + hash (resumable), verify re-checks every file, and delete-local removes a
local file only when R2 holds exactly the same bytes. Every action is appended to archive_log.jsonl next to this script.
Credentials: R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_ENDPOINT (+ optional R2_BUCKET, default hhwx-model-cache),
read from the environment only.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

BUCKET = os.environ.get("R2_BUCKET", "hhwx-model-cache")
LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "archive_log.jsonl")


def client():
    keys = ("R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_ENDPOINT")
    if not all(os.environ.get(k) for k in keys):
        sys.exit("R2 credentials not set (R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_ENDPOINT)")
    import boto3
    from botocore.config import Config
    return boto3.client("s3", endpoint_url=os.environ["R2_ENDPOINT"], region_name="auto",
                        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
                        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
                        config=Config(retries={"max_attempts": 8, "mode": "adaptive"}, max_pool_connections=64))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def files_under(folder):
    folder = os.path.abspath(folder)
    top = os.path.basename(os.path.dirname(folder)) if os.path.basename(folder)[:2].isdigit() else os.path.basename(folder)
    base = os.path.dirname(os.path.dirname(folder)) if os.path.basename(folder)[:2].isdigit() else os.path.dirname(folder)
    for root, _, names in os.walk(folder):
        for n in names:
            p = os.path.join(root, n)
            rel = os.path.relpath(p, base).replace(os.sep, "/")
            yield p, "archive/" + rel, top


def remote_meta(s3, key):
    try:
        h = s3.head_object(Bucket=BUCKET, Key=key)
        return h["ContentLength"], h.get("Metadata", {}).get("sha256")
    except s3.exceptions.ClientError:
        return None, None


def log(row):
    row["t"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(LOG, "a") as f:
        f.write(json.dumps(row) + "\n")


def upload_one(s3, path, key):
    size = os.path.getsize(path)
    digest = sha256(path)
    rsize, rsha = remote_meta(s3, key)
    if rsize == size and rsha == digest:
        return "skipped", size
    from boto3.s3.transfer import TransferConfig
    s3.upload_file(path, BUCKET, key, ExtraArgs={"Metadata": {"sha256": digest}},
                   Config=TransferConfig(multipart_threshold=64 << 20, multipart_chunksize=64 << 20, max_concurrency=4))
    rsize, rsha = remote_meta(s3, key)
    if rsize != size or rsha != digest:
        raise RuntimeError(f"verify after upload failed: {key}")
    return "uploaded", size


def verify_one(s3, path, key):
    rsize, rsha = remote_meta(s3, key)
    return rsize == os.path.getsize(path) and rsha == sha256(path)


def run_many(fn, items, workers, label):
    done = bad = nbytes = 0
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fn, *it): it for it in items}
        for f in as_completed(futs):
            try:
                r = f.result()
                done += 1
                if isinstance(r, tuple):
                    nbytes += r[1]
                elif r is False:
                    bad += 1
                    print("MISMATCH", futs[f][1], flush=True)
            except Exception as e:  # noqa: BLE001
                bad += 1
                print("FAILED", futs[f][1], repr(e)[:200], flush=True)
            if done % 200 == 0:
                print(f"  {label}: {done}/{len(items)} files, {nbytes / 1e9:.1f} GB, {time.time() - t0:.0f} s", flush=True)
    return done, bad, nbytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["upload", "verify", "delete-local", "pull", "list"])
    ap.add_argument("targets", nargs="*")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--root", default="D:/pogs_cases")
    ap.add_argument("--prefix", default="pogs_cases")
    a = ap.parse_args()
    s3 = client()
    if a.cmd == "list":
        pages = s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=f"archive/{a.prefix}/", Delimiter="/")
        for page in pages:
            for p in page.get("CommonPrefixes", []):
                print(p["Prefix"])
        return
    if a.cmd == "pull":
        for t in a.targets:
            n = 0
            for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=f"archive/{a.prefix}/{t}/"):
                for o in page.get("Contents", []):
                    dest = os.path.join(a.root, o["Key"][len(f"archive/{a.prefix}/"):])
                    os.makedirs(os.path.dirname(dest), exist_ok=True)
                    s3.download_file(BUCKET, o["Key"], dest)
                    n += 1
            print(f"{t}: {n} files -> {a.root}")
            log({"cmd": "pull", "target": t, "files": n})
        return
    for folder in a.targets:
        items = [(s3, p, k) for p, k, _ in files_under(folder)]
        if a.cmd == "upload":
            done, bad, nbytes = run_many(upload_one, items, a.workers, "upload")
            print(f"{folder}: {done} files ({nbytes / 1e9:.2f} GB), {bad} failed")
            log({"cmd": "upload", "folder": folder, "files": done, "bytes": nbytes, "failed": bad})
        elif a.cmd == "verify":
            done, bad, _ = run_many(verify_one, items, a.workers, "verify")
            print(f"{folder}: {done} checked, {bad} not identical in R2")
            log({"cmd": "verify", "folder": folder, "files": done, "bad": bad})
        elif a.cmd == "delete-local":
            if not a.confirm:
                sys.exit("delete-local needs --confirm (and Hunter's OK)")
            removed = kept = 0
            for _, p, k in items:
                if verify_one(s3, p, k):
                    os.remove(p)
                    removed += 1
                else:
                    kept += 1
                    print("KEPT (not identical in R2):", p)
            print(f"{folder}: removed {removed}, kept {kept}")
            log({"cmd": "delete-local", "folder": folder, "removed": removed, "kept": kept})


if __name__ == "__main__":
    main()
