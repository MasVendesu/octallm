//! Round-trip test for the quantised PLE (n-gram) table.
//!
//! `quantize_ple_table` writes `ple.octq` and `HostTable::gather_bf16` reads it back.
//! This test checks the round trip against the original bf16 shards on the tiny
//! checkpoint: any row permutation / scale-offset bug shows up immediately.
//! (The 35B checkpoint exposed exactly such a bug: the gathered embedding was
//! uncorrelated with the reference, which corrupted the PLE layer.)

use octallm_core::config::TextGeometry;
use octallm_core::quant::Quant;
use octallm_core::safetensors::SafetensorsSet;
use octallm_engine::loader::{load_ple_from_octq_public, quantize_ple_table};
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[test]
fn ple_cache_roundtrip_matches_shards() {
    let model_dir = root().join("models/tiny");
    if !model_dir.join("model.safetensors").exists() {
        eprintln!("skipping: models/tiny missing (run tools/tiny-model)");
        return;
    }
    let geom = TextGeometry::from_dir(&model_dir).expect("geometry");
    let set = SafetensorsSet::open(&model_dir).expect("open shards");
    let ple_layer = *geom.ple_layers.first().expect("tiny model has a PLE layer");
    let cols = geom.ngram_head_dim;
    let rows_total = geom.ngram_padded_vocab;
    let parts = geom.ngram_split_parts;
    let rows_per_part = rows_total / parts;

    let out = std::env::temp_dir().join("octallm-ple-roundtrip");
    let _ = std::fs::remove_file(&out);
    let quant = Quant::Int4 { gs: 128 };
    quantize_ple_table(&set, &geom, ple_layer, quant, &out, 1 << 16).expect("quantize ple");
    let table = load_ple_from_octq_public(&out, cols).expect("load ple cache");

    // Sample rows across every shard.
    let mut ids: Vec<u32> = Vec::new();
    for part in 0..parts {
        for frac in [0usize, 1, 7, 123, 999] {
            let local = (rows_per_part / 1000) * frac + frac;
            let id = part * rows_per_part + (local % rows_per_part);
            if (id as usize) < rows_total {
                ids.push(id as u32);
            }
        }
    }
    let mut gathered = vec![0u16; ids.len() * cols];
    table.gather_bf16(&ids, &mut gathered);

    let mut worst = 0f32;
    let mut worst_id = 0u32;
    let mut sum_sq_err = 0f64;
    let mut sum_sq_ref = 0f64;
    for (i, &id) in ids.iter().enumerate() {
        let part = (id as usize) / rows_per_part;
        let local = (id as usize) % rows_per_part;
        let name = format!(
            "model.language_model.layers.{ple_layer}.ple.ple_embedding.ngram_embedding.shard_{part}.weight"
        );
        let raw = set.bytes(&name).expect("shard");
        let row = &raw[local * cols * 2..(local + 1) * cols * 2];
        for c in 0..cols {
            let want = bf16_to_f32(u16::from_le_bytes([row[c * 2], row[c * 2 + 1]]));
            let got = bf16_to_f32(gathered[i * cols + c]);
            let ae = (want - got).abs();
            sum_sq_err += (ae as f64) * (ae as f64);
            sum_sq_ref += (want as f64) * (want as f64);
            // int4 has ~7 levels; relative error per element can be large for tiny
            // values, so compare against the row scale instead.
            let scale = want.abs().max(1e-3);
            if ae / scale > worst {
                worst = ae / scale;
                worst_id = id;
            }
        }
    }
    // debug: show one row from shard 0 and the octq header facts
    {
        let name = format!(
            "model.language_model.layers.{ple_layer}.ple.ple_embedding.ngram_embedding.shard_0.weight"
        );
        let raw = set.bytes(&name).expect("shard");
        let want0: Vec<f32> = (0..cols)
            .map(|c| bf16_to_f32(u16::from_le_bytes([raw[c * 2], raw[c * 2 + 1]])))
            .collect();
        let got0: Vec<f32> = (0..cols)
            .map(|c| bf16_to_f32(gathered[c]))
            .collect();
        eprintln!("rows_total={rows_total} parts={parts} rows_per_part={rows_per_part} cols={cols}");
        eprintln!("row0 expected: {want0:?}");
        eprintln!("row0 gathered: {got0:?}");
        let mut ids1 = vec![7u32];
        let mut g1 = vec![0u16; cols];
        table.gather_bf16(&ids1, &mut g1);
        let got7: Vec<f32> = (0..cols).map(|c| bf16_to_f32(g1[c])).collect();
        let want7: Vec<f32> = (0..cols)
            .map(|c| bf16_to_f32(u16::from_le_bytes([raw[(7 * cols + c) * 2], raw[(7 * cols + c) * 2 + 1]])))
            .collect();
        eprintln!("row7 expected: {want7:?}");
        eprintln!("row7 gathered: {got7:?}");
        ids1.clear();
    }
    // Compare the stored bytes for one row against a freshly quantised row.
    {
        let bytes = std::fs::read(&out).expect("read octq");
        let hlen = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
        let hdr: serde_json::Value = serde_json::from_slice(&bytes[16..16 + hlen]).expect("hdr");
        let data_off = hdr["data_off"].as_u64().unwrap() as usize;
        let rows_h = hdr["kind"]["Table"]["rows"].as_u64().unwrap() as usize;
        let cols_h = hdr["kind"]["Table"]["cols"].as_u64().unwrap() as usize;
        let row_data = cols_h.div_ceil(2);
        let name = format!(
            "model.language_model.layers.{ple_layer}.ple.ple_embedding.ngram_embedding.shard_0.weight"
        );
        let raw = set.bytes(&name).expect("shard");
        let row7: Vec<f32> = (0..cols_h)
            .map(|c| bf16_to_f32(u16::from_le_bytes([raw[(7 * cols_h + c) * 2], raw[(7 * cols_h + c) * 2 + 1]])))
            .collect();
        let blob = octallm_core::quant::quantize_from_f32(quant, &row7, 1, cols_h);
        let groups = cols_h.div_ceil(128);
        eprintln!("octq hdr: rows={rows_h} cols={cols_h} data_off={data_off} row_data={row_data} groups={groups}");
        eprintln!("expected data {:?} scale {:?}", &blob[..row_data], &blob[row_data..row_data + groups * 2]);
        let off = data_off + 7 * row_data;
        let soff = data_off + rows_h * row_data + 7 * groups * 2;
        eprintln!("octq     data {:?} scale {:?}", &bytes[off..off + row_data], &bytes[soff..soff + groups * 2]);
        let row0: Vec<f32> = (0..cols_h)
            .map(|c| bf16_to_f32(u16::from_le_bytes([raw[c * 2], raw[c * 2 + 1]])))
            .collect();
        let b0 = octallm_core::quant::quantize_from_f32(quant, &row0, 1, cols_h);
        eprintln!("row0 expected data {:?} scale {:?}", &b0[..row_data], &b0[row_data..row_data + groups * 2]);
        eprintln!("row0 octq     data {:?} scale {:?}", &bytes[data_off..data_off + row_data], &bytes[data_off + rows_h * row_data..data_off + rows_h * row_data + groups * 2]);
    }
    let rel = (sum_sq_err / sum_sq_ref.max(1e-30)).sqrt();
    eprintln!(
        "PLE round-trip: {} rows x {} cols, relative L2 error {:.4}, worst per-element {:.2} (row {worst_id})",
        ids.len(),
        cols,
        rel,
        worst
    );
    assert!(rel < 0.10, "PLE cache round-trip diverges (rel L2 {rel})");
    assert!(worst < 1.5, "PLE cache round-trip has a broken row ({worst_id})");
}
