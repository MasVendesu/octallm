//! Quantized weight formats.
//!
//! Two simple, bandwidth-optimal formats are used:
//!
//! * **Q8 / Q4** — group-wise symmetric quantization along the *input* (contraction)
//!   dimension with group size `gs` (default 128) and `f16` scales.
//!   Matrix `(out, in)` is stored row-major:
//!     `packed[row * in/gs * gs/2 .. ]` followed by `scales[row * in/gs ..]`
//!   in one contiguous blob (`group_stride` bytes when `gs` is baked in).
//!
//! Rationale: every decode-step matvec is memory-bound and reads the entire weight
//! matrix exactly once, so the format must be dense and coalesced. 4 bits/weight
//! with per-128 scales gives ~4x fewer bytes than bf16 with negligible quality loss
//! on this architecture (see `docs/QUANT.md`).
//!
//! Both backends share this module so a quantized cache file is portable.

use anyhow::{bail, Result};
use half::f16;

pub const ALIGN: usize = 64;
pub const DEFAULT_GROUP: usize = 128;

/// How a 2-D weight matrix is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Quant {
    /// bf16, row-major `(out, in)`.
    Bf16,
    /// fp32, row-major `(out, in)` (tiny models / debugging).
    F32,
    /// int8 groupwise, gs must divide `in`.
    Int8 { gs: usize },
    /// int4 groupwise (packed nibbles, low nibble = even element).
    Int4 { gs: usize },
}

impl Quant {
    pub fn from_tag(tag: &str) -> Result<Self> {
        Ok(match tag {
            "bf16" => Quant::Bf16,
            "f32" => Quant::F32,
            "q8" | "int8" => Quant::Int8 { gs: DEFAULT_GROUP },
            "q4" | "int4" => Quant::Int4 { gs: DEFAULT_GROUP },
            "q8g64" => Quant::Int8 { gs: 64 },
            "q4g64" => Quant::Int4 { gs: 64 },
            other => bail!("unknown quant {other}; supported: bf16, f32, q8, q4, q4g64, q8g64"),
        })
    }

    pub fn tag(&self) -> String {
        match self {
            Quant::Bf16 => "bf16".into(),
            Quant::F32 => "f32".into(),
            Quant::Int8 { gs } => format!("q8g{gs}"),
            Quant::Int4 { gs } => format!("q4g{gs}"),
        }
    }

    pub fn group(&self) -> usize {
        match self {
            Quant::Int8 { gs } | Quant::Int4 { gs } => *gs,
            _ => 1,
        }
    }

    pub fn is_quantized(&self) -> bool {
        matches!(self, Quant::Int8 { .. } | Quant::Int4 { .. })
    }

    /// Bytes for an `(out, in)` matrix.
    pub fn blob_len(&self, out: usize, r#in: usize) -> usize {
        match self {
            Quant::Bf16 => out * r#in * 2,
            Quant::F32 => out * r#in * 4,
            Quant::Int8 { gs } => {
                let groups = r#in.div_ceil(*gs);
                align_up(out * r#in + out * groups * 2, ALIGN)
            }
            Quant::Int4 { gs } => {
                let groups = r#in.div_ceil(*gs);
                align_up(out * r#in.div_ceil(2) + out * groups * 2, ALIGN)
            }
        }
    }

    pub fn bytes_per_out_row(&self, r#in: usize) -> usize {
        match self {
            Quant::Bf16 => r#in * 2,
            Quant::F32 => r#in * 4,
            Quant::Int8 { gs } => r#in + r#in.div_ceil(*gs) * 2,
            Quant::Int4 { gs } => r#in.div_ceil(2) + r#in.div_ceil(*gs) * 2,
        }
    }
}

pub fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) / a * a
}


#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    f16::from_bits(bits).to_f32()
}

#[inline]
fn rd_u16(buf: &[u8], idx: usize) -> u16 {
    u16::from_le_bytes([buf[idx * 2], buf[idx * 2 + 1]])
}

#[inline]
fn wr_u16(buf: &mut [u8], idx: usize, v: u16) {
    let b = v.to_le_bytes();
    buf[idx * 2] = b[0];
    buf[idx * 2 + 1] = b[1];
}

#[inline]
fn rd_f32(buf: &[u8], idx: usize) -> f32 {
    f32::from_le_bytes([buf[idx * 4], buf[idx * 4 + 1], buf[idx * 4 + 2], buf[idx * 4 + 3]])
}

#[inline]
fn wr_f32(buf: &mut [u8], idx: usize, v: f32) {
    buf[idx * 4..idx * 4 + 4].copy_from_slice(&v.to_le_bytes());
}

/// Dequantize a full blob back to f32 (reference implementation, used by the CPU
/// backend and by tests). `out`/`in` are logical matrix dims.
pub fn dequant_to_f32(q: Quant, blob: &[u8], out: usize, r#in: usize) -> Vec<f32> {
    let mut dst = vec![0f32; out * r#in];
    dequant_row_range(q, blob, out, r#in, 0, out, &mut dst);
    dst
}

/// Dequantize rows `[row0, row1)` of the matrix into `dst` (row-major, `out*in` sized).
pub fn dequant_row_range(
    q: Quant,
    blob: &[u8],
    out: usize,
    r#in: usize,
    row0: usize,
    row1: usize,
    dst: &mut [f32],
) {
    let _ = out;
    // `dst` is row-local: its first element corresponds to matrix row `row0`.
    match q {
        Quant::Bf16 => {
            for r in row0..row1 {
                for c in 0..r#in {
                    let i = r * r#in + c;
                    dst[(r - row0) * r#in + c] = f32::from_bits((rd_u16(blob, i) as u32) << 16);
                }
            }
        }
        Quant::F32 => {
            for r in row0..row1 {
                for c in 0..r#in {
                    let i = r * r#in + c;
                    dst[(r - row0) * r#in + c] = rd_f32(blob, i);
                }
            }
        }
        Quant::Int8 { gs } => {
            let groups = r#in.div_ceil(gs);
            let data_len = out * r#in;
            let scales = &blob[data_len..];
            for r in row0..row1 {
                let row = &blob[r * r#in..(r + 1) * r#in];
                for c in 0..r#in {
                    let s = f16::from_bits(rd_u16(scales, r * groups + c / gs)).to_f32();
                    dst[(r - row0) * r#in + c] = row[c] as i8 as f32 * s;
                }
            }
        }
        Quant::Int4 { gs } => {
            let groups = r#in.div_ceil(gs);
            let row_bytes = r#in.div_ceil(2);
            let data_len = out * row_bytes;
            let scales = &blob[data_len..];
            for r in row0..row1 {
                let row = &blob[r * row_bytes..(r + 1) * row_bytes];
                for c in 0..r#in {
                    let byte = row[c / 2];
                    let nib = if c % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                    // symmetric int4: stored as (v + 8) & 0xF  →  v = nib - 8
                    let v = nib as i32 - 8;
                    let s = f16::from_bits(rd_u16(scales, r * groups + c / gs)).to_f32();
                    dst[(r - row0) * r#in + c] = v as f32 * s;
                }
            }
        }
    }
}

/// Quantize an f32 matrix `(out, in)` into the requested format. Returns the blob.
///
/// The per-row work is embarrassingly parallel; group-wise quantization keeps each
/// row independent, so this uses rayon (the checkpoint pass is the startup cost).
pub fn quantize_from_f32(q: Quant, src: &[f32], out: usize, r#in: usize) -> Vec<u8> {
    use rayon::prelude::*;
    match q {
        Quant::F32 => {
            let mut dst = vec![0u8; out * r#in * 4];
            for (i, v) in src.iter().enumerate() {
                wr_f32(&mut dst, i, *v);
            }
            dst
        }
        Quant::Bf16 => {
            let mut dst = vec![0u8; out * r#in * 2];
            for (i, v) in src.iter().enumerate() {
                wr_u16(&mut dst, i, (v.to_bits() >> 16) as u16);
            }
            dst
        }
        Quant::Int8 { gs } => {
            let groups = r#in.div_ceil(gs);
            let mut blob = vec![0u8; Quant::Int8 { gs }.blob_len(out, r#in)];
            let data_len = out * r#in;
            {
                let (data, scale_bytes) = blob.split_at_mut(data_len);
                let data_u8: &mut [u8] = data;
                data_u8
                    .par_chunks_mut(r#in)
                    .zip(scale_bytes.par_chunks_mut(groups * 2))
                    .enumerate()
                    .for_each(|(r, (drow, srow))| {
                        for g in 0..groups {
                            let c0 = g * gs;
                            let c1 = (c0 + gs).min(r#in);
                            let mut amax = 0f32;
                            for c in c0..c1 {
                                amax = amax.max(src[r * r#in + c].abs());
                            }
                            let scale = if amax > 0.0 { amax / 127.0 } else { 0.0 };
                            wr_u16(srow, g, f16::from_f32(scale).to_bits());
                            let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                            for c in c0..c1 {
                                let v = (src[r * r#in + c] * inv).round().clamp(-127.0, 127.0);
                                drow[c] = v as i8 as u8;
                            }
                        }
                    });
            }
            blob
        }
        Quant::Int4 { gs } => {
            let groups = r#in.div_ceil(gs);
            let row_bytes = r#in.div_ceil(2);
            let mut blob = vec![0u8; Quant::Int4 { gs }.blob_len(out, r#in)];
            let data_len = out * row_bytes;
            {
                let (data, scale_bytes) = blob.split_at_mut(data_len);
                data.par_chunks_mut(row_bytes)
                    .zip(scale_bytes.par_chunks_mut(groups * 2))
                    .enumerate()
                    .for_each(|(r, (drow, srow))| {
                        for g in 0..groups {
                            let c0 = g * gs;
                            let c1 = (c0 + gs).min(r#in);
                            let mut amax = 0f32;
                            for c in c0..c1 {
                                amax = amax.max(src[r * r#in + c].abs());
                            }
                            let scale = if amax > 0.0 { amax / 7.0 } else { 0.0 };
                            wr_u16(srow, g, f16::from_f32(scale).to_bits());
                            let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                            for c in c0..c1 {
                                let v = (src[r * r#in + c] * inv).round().clamp(-7.0, 7.0) as i32 + 8;
                                let v = (v & 0xF) as u8;
                                if c % 2 == 0 {
                                    drow[c / 2] = (drow[c / 2] & 0xF0) | v;
                                } else {
                                    drow[c / 2] = (drow[c / 2] & 0x0F) | (v << 4);
                                }
                            }
                        }
                    });
            }
            blob
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(out: usize, r#in: usize) -> Vec<f32> {
        let mut v = Vec::with_capacity(out * r#in);
        for i in 0..out * r#in {
            v.push(((i * 37 % 251) as f32 - 125.0) / 31.0);
        }
        v
    }

    #[test]
    fn int4_roundtrip_error_is_small() {
        let (out, inn) = (5, 256);
        let src = sample(out, inn);
        let q = Quant::Int4 { gs: 128 };
        let blob = quantize_from_f32(q, &src, out, inn);
        assert_eq!(blob.len(), q.blob_len(out, inn));
        let back = dequant_to_f32(q, &blob, out, inn);
        let mut max_err = 0f32;
        for (a, b) in src.iter().zip(back.iter()) {
            max_err = max_err.max((a - b).abs());
        }
        // per-128 group of values in [-4, 4] → step <= 8/15
        assert!(max_err < 0.6, "max_err {max_err}");
    }

    #[test]
    fn int4_open_roundtrip_small_cols() {
        // The PLE table has `cols == head_dim` (128 for the real model, 4 for the
        // tiny one) and gs = 128, i.e. exactly one group per row.
        for (out, inn) in [(8usize, 4usize), (8, 128), (3, 1), (5, 200)] {
            let src = sample(out, inn);
            let q = Quant::Int4 { gs: 128 };
            let blob = quantize_from_f32(q, &src, out, inn);
            assert_eq!(blob.len(), q.blob_len(out, inn), "blob len for ({out},{inn})");
            let back = dequant_to_f32(q, &blob, out, inn);
            let scale = src.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
            let mut max_err = 0f32;
            for (a, b) in src.iter().zip(back.iter()) {
                assert!(b.is_finite(), "non-finite dequant at ({out},{inn})");
                max_err = max_err.max((a - b).abs());
            }
            assert!(max_err / scale < 0.35, "({out},{inn}) max_err {max_err} scale {scale}");
        }
    }

    #[test]
    fn int8_roundtrip_error_is_small() {
        let (out, inn) = (3, 129);
        let src = sample(out, inn);
        let q = Quant::Int8 { gs: 128 };
        let blob = quantize_from_f32(q, &src, out, inn);
        let back = dequant_to_f32(q, &blob, out, inn);
        for (a, b) in src.iter().zip(back.iter()) {
            assert!((a - b).abs() < 0.02, "{a} vs {b}");
        }
    }

    #[test]
    fn bf16_roundtrip() {
        let (out, inn) = (2, 8);
        let src = sample(out, inn);
        let q = Quant::Bf16;
        let blob = quantize_from_f32(q, &src, out, inn);
        let back = dequant_to_f32(q, &blob, out, inn);
        for (a, b) in src.iter().zip(back.iter()) {
            assert!((a - b).abs() < 0.05 * a.abs().max(1.0));
        }
    }

    #[test]
    fn row_range_equals_full() {
        let (out, inn) = (7, 256);
        let src = sample(out, inn);
        let q = Quant::Int4 { gs: 128 };
        let blob = quantize_from_f32(q, &src, out, inn);
        let full = dequant_to_f32(q, &blob, out, inn);
        let mut part = vec![0f32; 3 * inn];
        dequant_row_range(q, &blob, out, inn, 2, 5, &mut part);
        assert_eq!(&full[2 * inn..5 * inn], &part[..]);
    }
}
