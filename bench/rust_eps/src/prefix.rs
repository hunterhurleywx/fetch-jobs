//! Early-stop CCSDS decode (research/87, idea 1): a GRIB2 field is stored row by row from north to south, so the rows
//! of our box (20-55N) are all in the first ~40% of the samples. libaec decodes sequentially and stops when its output
//! buffer is full, so asking for only `need` samples decodes (and reads) only the start of the data section.
//! Scaling follows gribberish exactly: (X * 2^E + R) * 10^-D in f64 (gribberish matched eccodes bit for bit).
use anyhow::{bail, Result};
use libaec_sys::*;

pub struct Parsed<'a> {
    pub tmpl: u16,
    pub n: usize,
    pub r: f32,
    pub e: i16,
    pub d: i16,
    pub bits: u8,
    pub mask: u8,
    pub block: u8,
    pub rsi: u16,
    pub has_bitmap: bool,
    pub ni: usize,
    pub nj: usize,
    pub data: &'a [u8],
    pub data_off: usize, // byte offset of the first data byte from the start of the message
}

fn be_u32(b: &[u8], i: usize) -> u32 { u32::from_be_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]) }
fn be_u16(b: &[u8], i: usize) -> u16 { u16::from_be_bytes([b[i], b[i + 1]]) }
fn sm16(v: u16) -> i16 { if v & 0x8000 != 0 { -((v & 0x7fff) as i16) } else { v as i16 } } // GRIB sign-magnitude

/// Parse sections 3 (template 3.0), 5, 6 and 7 of one GRIB2 message. Works on a truncated message as long as the
/// data section header is present (prefix fetch): the data slice is then simply shorter.
pub fn parse(msg: &[u8]) -> Result<Parsed<'_>> {
    if msg.len() < 16 || &msg[..4] != b"GRIB" || msg[7] != 2 { bail!("not a GRIB2 message"); }
    let mut i = 16;
    let (mut tmpl, mut n, mut r, mut e, mut d, mut bits, mut mask, mut block, mut rsi) = (u16::MAX, 0, 0f32, 0, 0, 0, 0, 0, 0);
    let (mut has_bitmap, mut ni, mut nj) = (false, 0usize, 0usize);
    while i + 5 <= msg.len() {
        if &msg[i..i + 4] == b"7777" { break; }
        let len = be_u32(msg, i) as usize;
        let num = msg[i + 4];
        if num == 7 {
            let end = (i + len).min(msg.len());
            return Ok(Parsed { tmpl, n, r, e, d, bits, mask, block, rsi, has_bitmap, ni, nj, data: &msg[i + 5..end], data_off: i + 5 });
        }
        if i + len > msg.len() { bail!("section {num} truncated"); }
        let s = &msg[i..i + len];
        match num {
            3 => { if be_u16(s, 12) == 0 { ni = be_u32(s, 30) as usize; nj = be_u32(s, 34) as usize; } }
            5 => {
                n = be_u32(s, 5) as usize;
                tmpl = be_u16(s, 9);
                r = f32::from_bits(be_u32(s, 11));
                e = sm16(be_u16(s, 15));
                d = sm16(be_u16(s, 17));
                bits = s[19];
                if tmpl == 42 { mask = s[21]; block = s[22]; rsi = be_u16(s, 23); }
            }
            6 => { has_bitmap = s[5] != 255; }
            _ => {}
        }
        i += len;
    }
    bail!("no data section")
}

/// Decode the first `need` samples. Returns (values, bytes of the data section consumed). Errs when the data is not
/// CCSDS without a bitmap, or when the (possibly truncated) input runs out before `need` samples are out.
pub fn decode_prefix(p: &Parsed, need: usize) -> Result<(Vec<f64>, usize)> {
    if p.tmpl != 42 { bail!("template 5.{} is not CCSDS", p.tmpl); }
    if p.has_bitmap { bail!("bitmap present"); }
    let need = need.min(p.n);
    let bscale = 2f64.powi(p.e as i32);
    let dscale = 10f64.powi(-(p.d as i32));
    let rref = p.r as f64;
    if p.bits == 0 { return Ok((vec![rref * dscale; need], 0)); }
    let flags = p.mask as u32;
    let storage = match p.bits { 1..=8 => 1, 9..=16 => 2, 17..=24 => if flags & AEC_DATA_3BYTE != 0 { 3 } else { 4 }, _ => 4 };
    let mut out = vec![0u8; need * storage];
    let mut strm = unsafe { std::mem::zeroed::<aec_stream>() };
    strm.bits_per_sample = p.bits as u32;
    strm.block_size = p.block as u32;
    strm.rsi = p.rsi as u32;
    strm.flags = flags;
    if unsafe { aec_decode_init(&mut strm) } != AEC_OK as i32 { bail!("aec_decode_init failed"); }
    strm.next_in = p.data.as_ptr();
    strm.avail_in = p.data.len();
    strm.next_out = out.as_mut_ptr();
    strm.avail_out = out.len();
    let rc = unsafe { aec_decode(&mut strm, AEC_FLUSH as i32) };
    let (left, used) = (strm.avail_out, strm.total_in);
    unsafe { aec_decode_end(&mut strm) };
    if left != 0 { bail!("input ran out: {left} output bytes short (rc {rc})"); }
    let msb = flags & AEC_DATA_MSB != 0;
    let mut vals = Vec::with_capacity(need);
    for k in 0..need {
        let b = &out[k * storage..(k + 1) * storage];
        let x: u32 = match (storage, msb) {
            (1, _) => b[0] as u32,
            (2, true) => u16::from_be_bytes([b[0], b[1]]) as u32,
            (2, false) => u16::from_le_bytes([b[0], b[1]]) as u32,
            (3, true) => ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | b[2] as u32,
            (3, false) => ((b[2] as u32) << 16) | ((b[1] as u32) << 8) | b[0] as u32,
            (_, true) => u32::from_be_bytes([b[0], b[1], b[2], b[3]]),
            (_, false) => u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        };
        let x = if (p.bits as usize) < storage * 8 { x & ((1u32 << p.bits) - 1) } else { x };
        vals.push((x as f64 * bscale + rref) * dscale);
    }
    Ok((vals, used))
}

/// Crop the decoded prefix to our grid (same row/col indices as fetch._grid_index).
pub fn crop(vals: &[f64], rows: &[usize], cols: &[usize], ni: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows.len() * cols.len());
    for &r in rows {
        let base = r * ni;
        for &c in cols { out.push(vals[base + c] as f32); }
    }
    out
}
