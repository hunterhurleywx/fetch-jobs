//! pogsrs: Rust download + GRIB2 decode engine for prototype/fetch.py (research/87).
//!
//! Python keeps every selection / assembly / missing-data rule; it calls:
//!   set_grid(name, lats, lons)                      target grids ("main" 0.5 deg, "snd" 0.25 deg)
//!   fetch_decode_ll(url, msgs, grid, prefix_frac, gap, max_bytes) -> [float32 (nlat, nlon)] in `msgs` order
//!       regular lat/lon models (ECMWF, GFS, GEFS): merged ranges (or prefix-only ranges for CCSDS), early-stop decode
//!       of the rows our grid needs, crop exactly like fetch._grid_index. Raises NotFound on 403/404.
//!   decode_ll(buf, grid) -> float32 array
//!   lam_key(buf) -> (nx, ny, la1_microdeg, lo1_microdeg); has_lam(key); register_lam(key, cell_map, nlat, nlon)
//!   decode_lam(buf, key, use_max) -> float32 (nlat, nlon): CAM Lambert field binned to 0.5 deg cells (mean / max),
//!       same order of summation as fetch._decode_cam (np.bincount), with the point->cell map Python built via eccodes.
//!   stats() -> dict of counters
//! All network work runs with the GIL released; requests across all calls share one cap (POGS_RS_CONC, default 128).
mod grib;

use anyhow::{anyhow, bail, Result};
use futures::{stream, StreamExt};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::{PyException, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::Duration;

pyo3::create_exception!(pogsrs, NotFound, PyException);

static RT: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
static SEM: OnceLock<Arc<tokio::sync::Semaphore>> = OnceLock::new();
static GRIDS: OnceLock<RwLock<HashMap<String, (Vec<f64>, Vec<f64>)>>> = OnceLock::new();
static CROP: OnceLock<Mutex<HashMap<String, Arc<(Vec<usize>, Vec<usize>, usize)>>>> = OnceLock::new();
static LAM: OnceLock<RwLock<HashMap<(u64, u64, i64, i64), Arc<(Vec<i64>, usize, usize)>>>> = OnceLock::new();
static N_REQ: AtomicU64 = AtomicU64::new(0);
static N_BYTES: AtomicU64 = AtomicU64::new(0);
static N_RETRY: AtomicU64 = AtomicU64::new(0);
static N_REFETCH: AtomicU64 = AtomicU64::new(0);
static N_EARLY: AtomicU64 = AtomicU64::new(0);
static N_FULL: AtomicU64 = AtomicU64::new(0);

fn rt() -> &'static tokio::runtime::Runtime {
    RT.get_or_init(|| tokio::runtime::Builder::new_multi_thread().worker_threads(4).enable_all().build().expect("tokio"))
}
fn client() -> &'static reqwest::Client {
    CLIENT.get_or_init(|| {
        reqwest::Client::builder().http1_only().pool_max_idle_per_host(512).timeout(Duration::from_secs(180))
            .build().expect("client")
    })
}
fn sem() -> Arc<tokio::sync::Semaphore> {
    SEM.get_or_init(|| {
        let n = std::env::var("POGS_RS_CONC").ok().and_then(|v| v.parse().ok()).unwrap_or(128);
        Arc::new(tokio::sync::Semaphore::new(n))
    }).clone()
}
fn grids() -> &'static RwLock<HashMap<String, (Vec<f64>, Vec<f64>)>> { GRIDS.get_or_init(|| RwLock::new(HashMap::new())) }
fn crops() -> &'static Mutex<HashMap<String, Arc<(Vec<usize>, Vec<usize>, usize)>>> { CROP.get_or_init(|| Mutex::new(HashMap::new())) }
fn lams() -> &'static RwLock<HashMap<(u64, u64, i64, i64), Arc<(Vec<i64>, usize, usize)>>> { LAM.get_or_init(|| RwLock::new(HashMap::new())) }

#[derive(Debug)]
struct Gone(String);
impl std::fmt::Display for Gone { fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "not found: {}", self.0) } }
impl std::error::Error for Gone {}

/// One ranged GET with the global cap, 8 tries with backoff (like fetch.http_get). 403/404 -> Gone at once.
async fn get(url: &str, s: u64, e: u64) -> Result<bytes::Bytes> {
    let _permit = sem().acquire_owned().await?;
    let mut wait = 1500u64;
    for attempt in 0..8 {
        if attempt > 0 { N_RETRY.fetch_add(1, Ordering::Relaxed); }
        match client().get(url).header("Range", format!("bytes={s}-{e}")).send().await {
            Ok(r) if r.status().as_u16() == 403 || r.status().as_u16() == 404 => {
                return Err(Gone(format!("{url} {s}-{e}")).into());
            }
            Ok(r) if r.status().is_success() => {
                // a range that runs past the end of the file (fetch.py asks for "start + 20 MB" for a file's last
                // record) comes back short with Content-Range ".../<total>": accept it when it ends at the file end
                let total = r.headers().get("content-range").and_then(|v| v.to_str().ok())
                    .and_then(|v| v.rsplit('/').next()).and_then(|t| t.trim().parse::<u64>().ok());
                if let Ok(b) = r.bytes().await {
                    let got = b.len() as u64;
                    let to_eof = got > 0 && got < e - s + 1 && total == Some(s + got);
                    if got == e - s + 1 || to_eof {
                        N_REQ.fetch_add(1, Ordering::Relaxed);
                        N_BYTES.fetch_add(b.len() as u64, Ordering::Relaxed);
                        return Ok(b);
                    }
                }
            }
            _ => {}
        }
        tokio::time::sleep(Duration::from_millis(wait)).await;
        wait = (wait * 2).min(30_000);
    }
    bail!("gave up after 8 tries: {url} {s}-{e}")
}

/// Crop indices for a regular lat/lon source grid onto target grid `name`, exactly as fetch._grid_index:
/// rows = rint((lats - lat1) / (sgn * dlat)), cols = rint(((lons - lon1) % 360) / dlon) % ni (numpy rint = ties-even,
/// numpy % = floor mod). Returns (rows, cols, last row needed when scanning north to south).
fn crop_for(name: &str, g: &grib::Grid) -> Result<Arc<(Vec<usize>, Vec<usize>, usize)>> {
    let (ni, nj, la1, lo1, di, dj, s2n) = match g {
        grib::Grid::LatLon { ni, nj, la1, lo1, di, dj, s2n } => (*ni, *nj, *la1, *lo1, *di, *dj, *s2n),
        _ => bail!("not a regular lat/lon grid"),
    };
    let key = format!("{name}|{ni}|{nj}|{la1}|{lo1}|{di}|{dj}|{s2n}");
    if let Some(c) = crops().lock().unwrap().get(&key) { return Ok(c.clone()); }
    let (lats, lons) = grids().read().unwrap().get(name).cloned().ok_or_else(|| anyhow!("grid {name} not set"))?;
    let (lat1, lon1, dlat, dlon) = (la1 as f64 / 1e6, lo1 as f64 / 1e6, dj as f64 / 1e6, di as f64 / 1e6);
    let sgn = if s2n { 1.0 } else { -1.0 };
    let mut rows = Vec::with_capacity(lats.len());
    for &la in &lats {
        let r = ((la - lat1) / (sgn * dlat)).round_ties_even() as i64;
        if r < 0 || r >= nj as i64 { bail!("domain outside source grid"); }
        rows.push(r as usize);
    }
    let mut cols = Vec::with_capacity(lons.len());
    for &lo in &lons {
        let c = (((lo - lon1).rem_euclid(360.0)) / dlon).round_ties_even() as i64;
        cols.push(c.rem_euclid(ni as i64) as usize);
    }
    let last = if s2n { nj - 1 } else { *rows.iter().max().unwrap() };
    let c = Arc::new((rows, cols, last));
    crops().lock().unwrap().insert(key, c.clone());
    Ok(c)
}

/// One message (whole or a prefix) -> cropped float32 values. Early stop for CCSDS north-to-south fields; anything
/// else (or a prefix that turns out too short) through the full decoder, which needs the whole message.
fn decode_ll_msg(buf: &[u8], grid: &str, is_prefix: bool) -> Result<Vec<f32>> {
    let p = grib::parse(buf)?;
    let c = crop_for(grid, &p.grid)?;
    let ni = match p.grid { grib::Grid::LatLon { ni, .. } => ni, _ => unreachable!() };
    let s2n = matches!(p.grid, grib::Grid::LatLon { s2n: true, .. });
    let vals = if p.tmpl == 42 && !p.has_bitmap && !s2n {
        N_EARLY.fetch_add(1, Ordering::Relaxed);
        grib::decode_prefix(&p, (c.2 + 1) * ni)?
    } else {
        if is_prefix { bail!("needs the whole message"); }
        N_FULL.fetch_add(1, Ordering::Relaxed);
        grib::decode_full(buf)?
    };
    let mut out = Vec::with_capacity(c.0.len() * c.1.len());
    for &r in &c.0 {
        let base = r * ni;
        for &col in &c.1 { out.push(vals[base + col] as f32); }
    }
    Ok(out)
}

fn coalesce(r: &[(u64, u64, usize)], gap: u64, max_bytes: u64) -> Vec<(u64, u64, Vec<(u64, u64, usize)>)> {
    let mut v: Vec<(u64, u64, usize)> = r.to_vec();
    v.sort();
    let mut out: Vec<(u64, u64, Vec<(u64, u64, usize)>)> = Vec::new();
    for (s, e, i) in v {
        if let Some(last) = out.last_mut() {
            if s <= last.1 + 1 + gap && e.max(last.1) - last.0 + 1 <= max_bytes {
                last.1 = last.1.max(e);
                last.2.push((s, e, i));
                continue;
            }
        }
        out.push((s, e, vec![(s, e, i)]));
    }
    out
}

/// Download + decode `msgs` (inclusive byte ranges in one file). prefix_frac > 0: fetch only the first
/// prefix_frac of each message (+ 2 KB), then whole messages for any that need more.
fn fetch_decode_ll_impl(url: &str, msgs: &[(u64, u64)], grid: &str, prefix_frac: f64, gap: u64, max_bytes: u64)
                        -> Result<Vec<Vec<f32>>> {
    let n = msgs.len();
    let want: Vec<(u64, u64, usize)> = msgs.iter().enumerate().map(|(i, &(s, e))| {
        if prefix_frac > 0.0 {
            let len = e - s + 1;
            (s, (s + (len as f64 * prefix_frac).ceil() as u64 + 2048).min(e), i)
        } else { (s, e, i) }
    }).collect();
    let groups = coalesce(&want, gap, max_bytes);
    let bodies: Vec<Result<(Vec<(u64, u64, usize)>, u64, bytes::Bytes)>> = rt().block_on(async {
        stream::iter(groups.into_iter()).map(|(gs, ge, parts)| async move {
            let b = get(url, gs, ge).await?;
            Ok((parts, gs, b))
        }).buffer_unordered(512).collect().await
    });
    let mut pieces: Vec<(usize, bytes::Bytes, bool)> = Vec::with_capacity(n);
    for b in bodies {
        let (parts, gs, body) = b?;
        for (s, e, i) in parts {
            let full = e == msgs[i].1;
            if body.is_empty() || (s - gs) as usize >= body.len() { bail!("empty body for {url} {s}-{e}"); }
            let end = ((e - gs) as usize).min(body.len() - 1);  // a range past the end of the file was clamped
            pieces.push((i, body.slice((s - gs) as usize..=end), !full));
        }
    }
    let decoded: Vec<(usize, Result<Vec<f32>>, bool)> = pieces.par_iter()
        .map(|(i, b, pre)| (*i, decode_ll_msg(b, grid, *pre), *pre)).collect();
    let mut out: Vec<Option<Vec<f32>>> = vec![None; n];
    let mut redo = Vec::new();
    for (i, r, pre) in decoded {
        match r {
            Ok(v) => out[i] = Some(v),
            Err(e) if pre => { let _ = e; redo.push(i); }
            Err(e) => return Err(e),
        }
    }
    if !redo.is_empty() {
        N_REFETCH.fetch_add(redo.len() as u64, Ordering::Relaxed);
        let whole: Vec<Result<(usize, bytes::Bytes)>> = rt().block_on(async {
            stream::iter(redo.into_iter()).map(|i| async move {
                Ok((i, get(url, msgs[i].0, msgs[i].1).await?))
            }).buffer_unordered(512).collect().await
        });
        let whole: Vec<(usize, bytes::Bytes)> = whole.into_iter().collect::<Result<_>>()?;
        let dec: Vec<(usize, Result<Vec<f32>>)> = whole.par_iter().map(|(i, b)| (*i, decode_ll_msg(b, grid, false))).collect();
        for (i, r) in dec { out[i] = Some(r?); }
    }
    out.into_iter().map(|o| o.ok_or_else(|| anyhow!("message not decoded"))).collect()
}

fn to_py_err(e: anyhow::Error) -> PyErr {
    if e.downcast_ref::<Gone>().is_some() { NotFound::new_err(e.to_string()) } else { PyRuntimeError::new_err(format!("{e:#}")) }
}

fn grid_shape(grid: &str) -> PyResult<(usize, usize)> {
    let g = grids().read().unwrap();
    let (la, lo) = g.get(grid).ok_or_else(|| PyValueError::new_err(format!("grid {grid} not set")))?;
    Ok((la.len(), lo.len()))
}

#[pyfunction]
fn set_grid(name: String, lats: PyReadonlyArray1<f64>, lons: PyReadonlyArray1<f64>) -> PyResult<()> {
    grids().write().unwrap().insert(name, (lats.as_slice()?.to_vec(), lons.as_slice()?.to_vec()));
    Ok(())
}

#[pyfunction]
#[pyo3(signature = (url, msgs, grid, prefix_frac=0.0, gap=0, max_bytes=32_000_000))]
fn fetch_decode_ll<'py>(py: Python<'py>, url: String, msgs: Vec<(u64, u64)>, grid: String, prefix_frac: f64, gap: u64,
                        max_bytes: u64) -> PyResult<Vec<Bound<'py, numpy::PyArray2<f32>>>> {
    let (nr, nc) = grid_shape(&grid)?;
    let res = py.allow_threads(|| fetch_decode_ll_impl(&url, &msgs, &grid, prefix_frac, gap, max_bytes)).map_err(to_py_err)?;
    res.into_iter().map(|v| PyArray1::from_vec_bound(py, v).reshape([nr, nc])).collect()
}

#[pyfunction]
fn decode_ll<'py>(py: Python<'py>, buf: &[u8], grid: String) -> PyResult<Bound<'py, numpy::PyArray2<f32>>> {
    let (nr, nc) = grid_shape(&grid)?;
    let v = py.allow_threads(|| decode_ll_msg(buf, &grid, false)).map_err(to_py_err)?;
    PyArray1::from_vec_bound(py, v).reshape([nr, nc])
}

#[pyfunction]
fn lam_key(buf: &[u8]) -> PyResult<(u64, u64, i64, i64)> {
    let p = grib::parse(buf).map_err(to_py_err)?;
    match p.grid {
        grib::Grid::Lambert { nx, ny, la1, lo1 } => Ok((nx as u64, ny as u64, la1, lo1)),
        _ => Err(PyValueError::new_err("not a Lambert conformal grid")),
    }
}

#[pyfunction]
fn has_lam(key: (u64, u64, i64, i64)) -> bool { lams().read().unwrap().contains_key(&key) }

#[pyfunction]
fn register_lam(key: (u64, u64, i64, i64), cell: PyReadonlyArray1<i64>, nlat: usize, nlon: usize) -> PyResult<()> {
    lams().write().unwrap().insert(key, Arc::new((cell.as_slice()?.to_vec(), nlat, nlon)));
    Ok(())
}

fn decode_lam_impl(buf: &[u8], key: (u64, u64, i64, i64), use_max: bool) -> Result<Vec<f32>> {
    let m = lams().read().unwrap().get(&key).cloned().ok_or_else(|| anyhow!("Lambert map not registered"))?;
    let (cell, nlat, nlon) = (&m.0, m.1, m.2);
    N_FULL.fetch_add(1, Ordering::Relaxed);
    let vals = grib::decode_full(buf)?;
    if vals.len() != cell.len() { bail!("{} values for a {}-point map", vals.len(), cell.len()); }
    let ncell = nlat * nlon;
    if use_max {
        let mut out = vec![f64::NEG_INFINITY; ncell];
        for (v, &t) in vals.iter().zip(cell.iter()) {
            if t >= 0 && v.is_finite() { let o = &mut out[t as usize]; if *v > *o { *o = *v; } }
        }
        Ok(out.into_iter().map(|x| if x.is_infinite() { f32::NAN } else { x as f32 }).collect())
    } else {
        let mut sum = vec![0f64; ncell];
        let mut cnt = vec![0u64; ncell];
        for (v, &t) in vals.iter().zip(cell.iter()) {
            if t >= 0 && v.is_finite() { sum[t as usize] += *v; cnt[t as usize] += 1; }
        }
        Ok(sum.into_iter().zip(cnt).map(|(s, c)| if c > 0 { (s / c as f64) as f32 } else { f32::NAN }).collect())
    }
}

#[pyfunction]
fn decode_lam<'py>(py: Python<'py>, buf: &[u8], key: (u64, u64, i64, i64), use_max: bool)
                   -> PyResult<Bound<'py, numpy::PyArray2<f32>>> {
    let m = lams().read().unwrap().get(&key).cloned().ok_or_else(|| PyValueError::new_err("Lambert map not registered"))?;
    let (nlat, nlon) = (m.1, m.2);
    let v = py.allow_threads(|| decode_lam_impl(buf, key, use_max)).map_err(to_py_err)?;
    PyArray1::from_vec_bound(py, v).reshape([nlat, nlon])
}

#[pyfunction]
fn stats<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    for (k, v) in [("requests", &N_REQ), ("bytes", &N_BYTES), ("retries", &N_RETRY), ("refetched", &N_REFETCH),
                   ("early_decodes", &N_EARLY), ("full_decodes", &N_FULL)] {
        d.set_item(k, v.load(Ordering::Relaxed))?;
    }
    Ok(d)
}

#[pymodule]
fn pogsrs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("NotFound", m.py().get_type_bound::<NotFound>())?;
    m.add_function(wrap_pyfunction!(set_grid, m)?)?;
    m.add_function(wrap_pyfunction!(fetch_decode_ll, m)?)?;
    m.add_function(wrap_pyfunction!(decode_ll, m)?)?;
    m.add_function(wrap_pyfunction!(lam_key, m)?)?;
    m.add_function(wrap_pyfunction!(has_lam, m)?)?;
    m.add_function(wrap_pyfunction!(register_lam, m)?)?;
    m.add_function(wrap_pyfunction!(decode_lam, m)?)?;
    m.add_function(wrap_pyfunction!(stats, m)?)?;
    Ok(())
}
