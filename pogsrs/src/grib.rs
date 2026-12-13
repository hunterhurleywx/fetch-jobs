//! GRIB2 parsing and decoding for pogsrs.
//! - `parse`: sections 3 (template 3.0 regular lat/lon or 3.30 Lambert), 5, 6, 7 of one message; works on a truncated
//!   message (prefix fetch) as long as the data-section header is present.
//! - `decode_prefix`: CCSDS (template 5.42) early stop via libaec with an output budget (research/87 round 2).
//! - `decode_full`: any packing gribberish handles (5.0, 5.2, 5.3, 5.40, 5.41, 5.42), whole field.
//! Scaling matches gribberish ((X * 2^E + R) * 10^-D in f64), which matched eccodes bit for bit in every bench.
use anyhow::{anyhow, bail, Result};
use libaec_sys::*;

#[derive(Clone, Debug)]
pub enum Grid {
    LatLon { ni: usize, nj: usize, la1: i64, lo1: i64, di: i64, dj: i64, s2n: bool },
    Lambert { nx: usize, ny: usize, la1: i64, lo1: i64 },
    Other(u16),
}

pub struct Parsed<'a> {
    pub grid: Grid,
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
    pub data: &'a [u8],
}

fn be_u32(b: &[u8], i: usize) -> u32 { u32::from_be_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]) }
fn be_u16(b: &[u8], i: usize) -> u16 { u16::from_be_bytes([b[i], b[i + 1]]) }
fn sm16(v: u16) -> i16 { if v & 0x8000 != 0 { -((v & 0x7fff) as i16) } else { v as i16 } }
fn sm32(v: u32) -> i64 { if v & 0x8000_0000 != 0 { -((v & 0x7fff_ffff) as i64) } else { v as i64 } }

pub fn parse(msg: &[u8]) -> Result<Parsed<'_>> {
    if msg.len() < 16 || &msg[..4] != b"GRIB" || msg[7] != 2 { bail!("not a GRIB2 message"); }
    let mut i = 16;
    let mut grid = Grid::Other(u16::MAX);
    let (mut tmpl, mut n, mut r, mut e, mut d, mut bits, mut mask, mut block, mut rsi) = (u16::MAX, 0usize, 0f32, 0i16, 0i16, 0u8, 0u8, 0u8, 0u16);
    let mut has_bitmap = false;
    while i + 5 <= msg.len() {
        if &msg[i..i + 4] == b"7777" { break; }
        let len = be_u32(msg, i) as usize;
        let num = msg[i + 4];
        if len < 5 { bail!("bad section length"); }
        if num == 7 {
            let end = (i + len).min(msg.len());
            return Ok(Parsed { grid, tmpl, n, r, e, d, bits, mask, block, rsi, has_bitmap, data: &msg[i + 5..end] });
        }
        if i + len > msg.len() { bail!("section {num} truncated"); }
        let s = &msg[i..i + len];
        match num {
            3 => {
                let gt = be_u16(s, 12);
                grid = match gt {
                    0 => Grid::LatLon {
                        ni: be_u32(s, 30) as usize, nj: be_u32(s, 34) as usize,
                        la1: sm32(be_u32(s, 46)), lo1: sm32(be_u32(s, 50)),
                        di: be_u32(s, 63) as i64, dj: be_u32(s, 67) as i64,
                        s2n: s[71] & 0x40 != 0,
                    },
                    30 => Grid::Lambert { nx: be_u32(s, 30) as usize, ny: be_u32(s, 34) as usize,
                                          la1: sm32(be_u32(s, 38)), lo1: be_u32(s, 42) as i64 },
                    other => Grid::Other(other),
                };
            }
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

/// First `need` samples of a CCSDS field without a bitmap. Errs when the packing is not CCSDS, a bitmap is present,
/// or the (possibly truncated) input ends before `need` samples are out (caller then fetches / decodes the whole).
pub fn decode_prefix(p: &Parsed, need: usize) -> Result<Vec<f64>> {
    if p.tmpl != 42 { bail!("template 5.{} is not CCSDS", p.tmpl); }
    if p.has_bitmap { bail!("bitmap present"); }
    let need = need.min(p.n);
    let bscale = 2f64.powi(p.e as i32);
    let dscale = 10f64.powi(-(p.d as i32));
    let rref = p.r as f64;
    if p.bits == 0 { return Ok(vec![rref * dscale; need]); }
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
    let left = strm.avail_out;
    unsafe { aec_decode_end(&mut strm) };
    if left != 0 { bail!("input ended {left} output bytes short (rc {rc})"); }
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
    Ok(vals)
}

/// Whole field through gribberish (all packings it supports); bitmap points come back as NaN.
pub fn decode_full(msg: &[u8]) -> Result<Vec<f64>> {
    let m = gribberish::message::Message::from_data(msg, 0).ok_or_else(|| anyhow!("gribberish could not parse message"))?;
    m.data().map_err(|e| anyhow!("gribberish: {e:?}"))
}
