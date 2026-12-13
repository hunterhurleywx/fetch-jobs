//! Bench (research/87): replay the SAME merged byte-range plan as prototype/fetch.py (written by
//! bench/bench_rust_eps.py), but download with reqwest/tokio and decode with gribberish (Rust, libaec for CCSDS).
//!
//!   rust_eps <plan.json> <mode: download|full|decode> [--threads 48] [--decoders 4] [--http1] [--verify out.bin]
//!
//! download: fetch every merged request, count bytes (no decode).
//! full:     production-like: download with `threads` concurrent requests, every message decoded on a pool of
//!           `decoders` threads with a 256-message backlog (mirrors fetch.EC_DECODE_BACKLOG), cropped to our grid.
//! decode:   download everything first (untimed), then time decoding only: 1 thread on the first 500 messages,
//!           `decoders` threads on all of them.
//! Prints one JSON line of results. --verify writes the first `verify_n` cropped fields (plan order, f32 LE).
use anyhow::{anyhow, bail, Result};
use futures::{stream, StreamExt};
use serde::Deserialize;
use std::{io::Write, sync::Arc, time::{Duration, Instant}};
use tokio::sync::{oneshot, Semaphore};

#[derive(Deserialize)]
struct Group { url: String, start: u64, end: u64, parts: Vec<(u64, u64)> }

#[derive(Deserialize)]
struct Plan { groups: Vec<Group>, rows: Vec<usize>, cols: Vec<usize>, ni: usize, nj: usize, verify_n: usize }

fn client(http1: bool) -> reqwest::Client {
    let mut b = reqwest::Client::builder().pool_max_idle_per_host(512).timeout(Duration::from_secs(180));
    if http1 { b = b.http1_only(); }
    b.build().expect("client")
}

async fn get(c: &reqwest::Client, url: &str, s: u64, e: u64, retries: &std::sync::atomic::AtomicUsize) -> Result<bytes::Bytes> {
    let mut wait = 500u64;
    for _ in 0..8 {
        if let Ok(r) = c.get(url).header("Range", format!("bytes={s}-{e}")).send().await {
            if r.status().is_success() {
                if let Ok(b) = r.bytes().await {
                    if b.len() as u64 == e - s + 1 { return Ok(b); }
                }
            }
        }
        retries.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        tokio::time::sleep(Duration::from_millis(wait)).await;
        wait = (wait * 2).min(30_000);
    }
    bail!("gave up {url} {s}-{e}")
}

fn decode(buf: &[u8], p: &Plan) -> Result<Vec<f32>> {
    if &buf[..4] != b"GRIB" || &buf[buf.len() - 4..] != b"7777" { bail!("not one whole GRIB message"); }
    let m = gribberish::message::Message::from_data(buf, 0).ok_or_else(|| anyhow!("gribberish could not parse message"))?;
    let v = m.data().map_err(|e| anyhow!("gribberish data(): {e:?}"))?;
    if v.len() != p.ni * p.nj { bail!("got {} values, expected {}", v.len(), p.ni * p.nj); }
    let mut out = Vec::with_capacity(p.rows.len() * p.cols.len());
    for &r in &p.rows {
        let base = r * p.ni;
        for &c in &p.cols { out.push(v[base + c] as f32); }
    }
    Ok(out)
}

fn packing(buf: &[u8]) -> String {
    match gribberish::message::Message::from_data(buf, 0) {
        Some(m) => format!("template 5.{} ({})", m.data_template_number().unwrap_or(9999),
                           m.data_compression_type().unwrap_or_else(|_| "?".into())),
        None => "unparsed".into(),
    }
}

fn offsets(p: &Plan) -> Vec<usize> {
    let mut acc = 0;
    p.groups.iter().map(|g| { let o = acc; acc += g.parts.len(); o }).collect()
}

async fn fetch_all(p: &Arc<Plan>, threads: usize, http1: bool) -> Result<(Vec<(usize, bytes::Bytes)>, u64, usize, f64)> {
    let c = client(http1);
    let retries = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let offs = offsets(p);
    let t = Instant::now();
    let res: Vec<Result<(usize, bytes::Bytes)>> = stream::iter(0..p.groups.len())
        .map(|gi| {
            let (c, p, r) = (c.clone(), p.clone(), retries.clone());
            async move { let g = &p.groups[gi]; Ok((gi, get(&c, &g.url, g.start, g.end, &r).await?)) }
        })
        .buffer_unordered(threads)
        .collect()
        .await;
    let dt = t.elapsed().as_secs_f64();
    let mut msgs = Vec::new();
    let mut bytes_total = 0u64;
    for r in res {
        let (gi, body) = r?;
        bytes_total += body.len() as u64;
        let g = &p.groups[gi];
        for (k, &(s, e)) in g.parts.iter().enumerate() {
            msgs.push((offs[gi] + k, body.slice((s - g.start) as usize..=(e - g.start) as usize)));
        }
    }
    msgs.sort_by_key(|m| m.0);
    Ok((msgs, bytes_total, retries.load(std::sync::atomic::Ordering::Relaxed), dt))
}

async fn full(p: Arc<Plan>, threads: usize, decoders: usize, http1: bool) -> Result<(serde_json::Value, Vec<Option<Vec<f32>>>)> {
    let c = client(http1);
    let retries = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let pool = Arc::new(rayon::ThreadPoolBuilder::new().num_threads(decoders).build()?);
    let backlog = Arc::new(Semaphore::new(256));
    let offs = Arc::new(offsets(&p));
    let t = Instant::now();
    let res: Vec<Result<(u64, Vec<(usize, Result<Vec<f32>>)>)>> = stream::iter(0..p.groups.len())
        .map(|gi| {
            let (c, p, r, pool, backlog, offs) = (c.clone(), p.clone(), retries.clone(), pool.clone(), backlog.clone(), offs.clone());
            async move {
                let g = &p.groups[gi];
                let body = get(&c, &g.url, g.start, g.end, &r).await?;
                let mut rx = Vec::new();
                for (k, &(s, e)) in g.parts.iter().enumerate() {
                    let b = body.slice((s - g.start) as usize..=(e - g.start) as usize);
                    let permit = backlog.clone().acquire_owned().await?;
                    let (tx, r) = oneshot::channel();
                    let p2 = p.clone();
                    let idx = offs[gi] + k;
                    pool.spawn(move || { let out = decode(&b, &p2); drop(permit); let _ = tx.send((idx, out)); });
                    rx.push(r);
                }
                let mut out = Vec::new();
                for r in rx { out.push(r.await?); }
                Ok((body.len() as u64, out))
            }
        })
        .buffer_unordered(threads)
        .collect()
        .await;
    let dt = t.elapsed().as_secs_f64();
    let n_total: usize = p.groups.iter().map(|g| g.parts.len()).sum();
    let mut verify: Vec<Option<Vec<f32>>> = vec![None; p.verify_n.min(n_total)];
    let (mut bytes_total, mut n_ok, mut n_err, mut first_err) = (0u64, 0usize, 0usize, String::new());
    for r in res {
        let (b, outs) = r?;
        bytes_total += b;
        for (idx, o) in outs {
            match o {
                Ok(v) => { n_ok += 1; if idx < verify.len() { verify[idx] = Some(v); } }
                Err(e) => { n_err += 1; if first_err.is_empty() { first_err = e.to_string(); } }
            }
        }
    }
    let j = serde_json::json!({"seconds": dt, "bytes": bytes_total, "mb_s": bytes_total as f64 / 1e6 / dt,
        "messages": n_total, "decoded": n_ok, "decode_errors": n_err, "first_error": first_err,
        "msgs_per_s": n_ok as f64 / dt, "retries": retries.load(std::sync::atomic::Ordering::Relaxed)});
    Ok((j, verify))
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let plan: Arc<Plan> = Arc::new(serde_json::from_slice(&std::fs::read(&args[1])?)?);
    let mode = args[2].as_str();
    let opt = |name: &str, d: usize| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(d);
    let threads = opt("--threads", 48);
    let decoders = opt("--decoders", 4);
    let http1 = args.iter().any(|a| a == "--http1");
    let verify_path = args.iter().position(|a| a == "--verify").and_then(|i| args.get(i + 1)).cloned();
    let label = format!("rust_{mode}_{}", if http1 { "h1" } else { "h2" });
    let result = match mode {
        "download" => {
            let (msgs, b, retries, dt) = fetch_all(&plan, threads, http1).await?;
            serde_json::json!({"seconds": dt, "bytes": b, "mb_s": b as f64 / 1e6 / dt, "messages": msgs.len(), "retries": retries})
        }
        "full" => {
            let (j, verify) = full(plan.clone(), threads, decoders, http1).await?;
            if let Some(path) = verify_path {
                let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
                for v in verify.iter() {
                    match v {
                        Some(v) => for x in v { f.write_all(&x.to_le_bytes())?; },
                        None => for _ in 0..(plan.rows.len() * plan.cols.len()) { f.write_all(&f32::NAN.to_le_bytes())?; },
                    }
                }
            }
            j
        }
        "decode" => {
            let (msgs, _, _, _) = fetch_all(&plan, threads, http1).await?;
            let pk = packing(&msgs[0].1);
            let n1 = msgs.len().min(500);
            let t1 = Instant::now();
            let mut err1 = 0;
            for (_, b) in &msgs[..n1] { if decode(b, &plan).is_err() { err1 += 1; } }
            let s1 = t1.elapsed().as_secs_f64();
            let pool = rayon::ThreadPoolBuilder::new().num_threads(decoders).build()?;
            let t4 = Instant::now();
            use rayon::prelude::*;
            let errs: usize = pool.install(|| msgs.par_iter().map(|(_, b)| decode(b, &plan).is_err() as usize).sum());
            let s4 = t4.elapsed().as_secs_f64();
            let mb: f64 = msgs.iter().map(|m| m.1.len() as f64).sum::<f64>() / 1e6;
            serde_json::json!({"packing": pk, "one_thread_ms_per_field": 1000.0 * s1 / n1 as f64, "one_thread_errors": err1,
                "pool_threads": decoders, "pool_seconds": s4, "pool_msgs_per_s": msgs.len() as f64 / s4,
                "pool_mb_s": mb / s4, "pool_errors": errs, "messages": msgs.len()})
        }
        _ => bail!("mode must be download|full|decode"),
    };
    let mut out = serde_json::json!({"impl": label, "threads": threads, "decoders": decoders});
    out.as_object_mut().unwrap().extend(result.as_object().unwrap().clone());
    println!("RESULT {out}");
    Ok(())
}
