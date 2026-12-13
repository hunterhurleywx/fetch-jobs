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
mod prefix;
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

fn decode_early(buf: &[u8], p: &Plan, need: usize) -> Result<Vec<f32>> {
    let parsed = prefix::parse(buf)?;
    let (v, _) = prefix::decode_prefix(&parsed, need)?;
    Ok(prefix::crop(&v, &p.rows, &p.cols, p.ni))
}

fn need_samples(p: &Plan) -> usize { (p.rows.iter().max().copied().unwrap_or(0) + 1) * p.ni }

async fn full(p: Arc<Plan>, threads: usize, decoders: usize, http1: bool, early: bool) -> Result<(serde_json::Value, Vec<Option<Vec<f32>>>)> {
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
                    pool.spawn(move || {
                        let out = if early { decode_early(&b, &p2, need_samples(&p2)) } else { decode(&b, &p2) };
                        drop(permit);
                        let _ = tx.send((idx, out));
                    });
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
    let early = args.iter().any(|a| a == "--early");
    let optf = |name: &str, d: f64| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(d);
    let label = format!("rust_{mode}{}_{}", if early { "_early" } else { "" }, if http1 { "h1" } else { "h2" });
    let result = match mode {
        "download" => {
            let (msgs, b, retries, dt) = fetch_all(&plan, threads, http1).await?;
            serde_json::json!({"seconds": dt, "bytes": b, "mb_s": b as f64 / 1e6 / dt, "messages": msgs.len(), "retries": retries})
        }
        "full" => {
            let (j, verify) = full(plan.clone(), threads, decoders, http1, early).await?;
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
        "prefix" => prefix_mode(&plan, threads, decoders, http1).await?,
        "prefixfetch" => prefix_fetch(plan.clone(), threads, decoders, optf("--frac", 0.5), opt("--gap", 0) as u64).await?,
        _ => bail!("mode must be download|full|decode|prefix|prefixfetch"),
    };
    let mut out = serde_json::json!({"impl": label, "threads": threads, "decoders": decoders});
    out.as_object_mut().unwrap().extend(result.as_object().unwrap().clone());
    println!("RESULT {out}");
    Ok(())
}


fn pct(v: &mut Vec<f64>, q: f64) -> f64 {
    if v.is_empty() { return f64::NAN; }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * q).round() as usize]
}

/// Idea 1: early-stop decode. Correctness vs the full gribberish decode on EVERY message, bytes the decoder needs,
/// and decode-only timing full vs early (1 thread on 500 messages, pool on all).
async fn prefix_mode(p: &Arc<Plan>, threads: usize, decoders: usize, http1: bool) -> Result<serde_json::Value> {
    let (msgs, _, _, _) = fetch_all(p, threads, http1).await?;
    let need = need_samples(p);
    let (mut maxdiff, mut mism, mut errs, mut first_err) = (0f64, 0usize, 0usize, String::new());
    let (mut fr, mut need_bytes, mut tot_bytes) = (Vec::new(), 0usize, 0usize);
    for (_, b) in &msgs {
        let r = prefix::parse(b).and_then(|pp| { let (v, used) = prefix::decode_prefix(&pp, need)?; Ok((pp.data_off, v, used)) });
        match r {
            Ok((off, v, used)) => {
                let pc = prefix::crop(&v, &p.rows, &p.cols, p.ni);
                let fc = decode(b, p)?;
                for (a, c) in pc.iter().zip(fc.iter()) {
                    let dd = (*a as f64 - *c as f64).abs();
                    if dd > maxdiff { maxdiff = dd; }
                    if a.to_bits() != c.to_bits() { mism += 1; }
                }
                need_bytes += off + used;
                tot_bytes += b.len();
                fr.push((off + used) as f64 / b.len() as f64);
            }
            Err(e) => { errs += 1; if first_err.is_empty() { first_err = e.to_string(); } }
        }
    }
    let n1 = msgs.len().min(500);
    let t = Instant::now();
    for (_, b) in &msgs[..n1] { let _ = decode(b, p); }
    let full1 = 1000.0 * t.elapsed().as_secs_f64() / n1 as f64;
    let t = Instant::now();
    for (_, b) in &msgs[..n1] { let _ = decode_early(b, p, need); }
    let early1 = 1000.0 * t.elapsed().as_secs_f64() / n1 as f64;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(decoders).build()?;
    use rayon::prelude::*;
    let t = Instant::now();
    pool.install(|| msgs.par_iter().for_each(|(_, b)| { let _ = decode(b, p); }));
    let fullp = t.elapsed().as_secs_f64();
    let t = Instant::now();
    pool.install(|| msgs.par_iter().for_each(|(_, b)| { let _ = decode_early(b, p, need); }));
    let earlyp = t.elapsed().as_secs_f64();
    let n = msgs.len() as f64;
    Ok(serde_json::json!({"messages": msgs.len(), "need_samples": need, "field_samples": p.ni * p.nj,
        "sample_fraction": need as f64 / (p.ni * p.nj) as f64, "prefix_errors": errs, "first_error": first_err,
        "max_abs_diff_vs_full": maxdiff, "values_not_bit_identical": mism,
        "bytes_needed_fraction_total": need_bytes as f64 / tot_bytes.max(1) as f64,
        "bytes_needed_fraction_p50": pct(&mut fr.clone(), 0.5), "bytes_needed_fraction_p90": pct(&mut fr.clone(), 0.9),
        "bytes_needed_fraction_p99": pct(&mut fr.clone(), 0.99), "bytes_needed_fraction_max": pct(&mut fr, 1.0),
        "full_ms_per_field_1thread": full1, "early_ms_per_field_1thread": early1,
        "full_pool_msgs_per_s": n / fullp, "early_pool_msgs_per_s": n / earlyp, "pool_threads": decoders}))
}

/// Idea 2: fetch only the first `frac` of every message (+ 2 KB), coalesce with hole <= `gap` (cap 32 MB), decode
/// early-stop as bodies arrive; any message whose prefix was too short is fetched whole and decoded again.
async fn prefix_fetch(p: Arc<Plan>, threads: usize, decoders: usize, frac: f64, gap: u64) -> Result<serde_json::Value> {
    let need = need_samples(&p);
    let offs = offsets(&p);
    // (url, start, prefix_end, full_end, idx), coalesced per url
    let mut parts: Vec<(usize, u64, u64, u64, usize)> = Vec::new(); // (url index, s, pe, e, idx)
    let mut urls: Vec<String> = Vec::new();
    for (gi, g) in p.groups.iter().enumerate() {
        let ui = match urls.iter().position(|u| *u == g.url) { Some(i) => i, None => { urls.push(g.url.clone()); urls.len() - 1 } };
        for (k, &(s, e)) in g.parts.iter().enumerate() {
            let len = e - s + 1;
            let pe = (s + (len as f64 * frac).ceil() as u64 + 2048).min(e);
            parts.push((ui, s, pe, e, offs[gi] + k));
        }
    }
    parts.sort_by_key(|x| (x.0, x.1));
    let mut groups: Vec<(usize, u64, u64, Vec<(u64, u64, u64, usize)>)> = Vec::new();
    for (ui, s, pe, e, idx) in parts {
        if let Some(last) = groups.last_mut() {
            if last.0 == ui && s <= last.2 + 1 + gap && pe.max(last.2) - last.1 + 1 <= 32_000_000 {
                last.2 = last.2.max(pe);
                last.3.push((s, pe, e, idx));
                continue;
            }
        }
        groups.push((ui, s, pe, vec![(s, pe, e, idx)]));
    }
    let n_req = groups.len();
    let req_bytes: u64 = groups.iter().map(|g| g.2 - g.1 + 1).sum();
    let c = client(true);
    let retries = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let pool = Arc::new(rayon::ThreadPoolBuilder::new().num_threads(decoders).build()?);
    let backlog = Arc::new(Semaphore::new(256));
    let urls = Arc::new(urls);
    let t = Instant::now();
    let res: Vec<Result<Vec<(usize, u64, u64, bool)>>> = stream::iter(groups.into_iter())
        .map(|(ui, gs, ge, ps)| {
            let (c, p, r, pool, backlog, urls) = (c.clone(), p.clone(), retries.clone(), pool.clone(), backlog.clone(), urls.clone());
            async move {
                let body = get(&c, &urls[ui], gs, ge, &r).await?;
                let mut rx = Vec::new();
                for (s, pe, e, idx) in ps {
                    let b = body.slice((s - gs) as usize..=(pe - gs) as usize);
                    let permit = backlog.clone().acquire_owned().await?;
                    let (tx, rr) = oneshot::channel();
                    let p2 = p.clone();
                    pool.spawn(move || { let ok = decode_early(&b, &p2, need).is_ok(); drop(permit); let _ = tx.send((idx, s, e, ok)); });
                    rx.push(rr);
                }
                let mut out = Vec::new();
                for rr in rx { out.push(rr.await?); }
                Ok(out)
            }
        })
        .buffer_unordered(threads)
        .collect()
        .await;
    let mut redo: Vec<(u64, u64, usize)> = Vec::new();
    let mut ok_n = 0usize;
    let offs_ref = &offs;
    let idx_url: std::collections::HashMap<usize, String> = p.groups.iter().enumerate()
        .flat_map(|(gi, g)| (0..g.parts.len()).map(move |k| (offs_ref[gi] + k, g.url.clone())))
        .collect();
    for r in res {
        for (idx, s, e, ok) in r? { if ok { ok_n += 1 } else { redo.push((s, e, idx)) } }
    }
    let t_first = t.elapsed().as_secs_f64();
    let redo_n = redo.len();
    let redo_bytes: u64 = redo.iter().map(|x| x.1 - x.0 + 1).sum();
    let fixed: Vec<Result<bool>> = stream::iter(redo.into_iter())
        .map(|(s, e, idx)| {
            let (c, p, r, url) = (c.clone(), p.clone(), retries.clone(), idx_url[&idx].clone());
            async move { let b = get(&c, &url, s, e, &r).await?; Ok(decode_early(&b, &p, need).is_ok()) }
        })
        .buffer_unordered(threads)
        .collect()
        .await;
    let fixed_ok = fixed.iter().filter(|x| matches!(x, Ok(true))).count();
    let dt = t.elapsed().as_secs_f64();
    let total_bytes = req_bytes + redo_bytes;
    Ok(serde_json::json!({"frac": frac, "gap": gap, "requests": n_req, "seconds": dt, "first_pass_seconds": t_first,
        "bytes": total_bytes, "mb_s": total_bytes as f64 / 1e6 / dt, "messages": ok_n + redo_n, "decoded": ok_n + fixed_ok,
        "decode_errors": redo_n - fixed_ok, "refetched": redo_n, "refetch_bytes": redo_bytes,
        "msgs_per_s": (ok_n + fixed_ok) as f64 / dt, "retries": retries.load(std::sync::atomic::Ordering::Relaxed)}))
}
