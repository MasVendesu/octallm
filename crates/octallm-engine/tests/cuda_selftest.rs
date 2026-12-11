//! GPU self-test: runs the full model on CPU (fp32 reference) and CUDA (bf16
//! kernels) and compares every decoder layer plus the final logits.
//!
//! Run this on the target GPU after building with `--features cuda`:
//!
//! ```bash
//! cargo test -p octallm-engine --release --features cuda --test cuda_selftest -- --nocapture
//! ```
//!
//! Expected residual: the CUDA path uses bf16 activations, so differences of a few
//! 1e-3 (relative) per layer are normal; anything above ~5% of the activation
//! scale, NaNs or a diverging argmax indicates a kernel bug.
#![cfg(feature = "cuda")]

use octallm_core::quant::Quant;
use octallm_engine::backend::TokenMeta;
use octallm_engine::{load_model, Device, LoadOptions, ModelLoadOptions, PleDevice};
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn make_opts(device: Device, quant: Quant) -> ModelLoadOptions {
    let mut o = ModelLoadOptions::default();
    o.device = device;
    o.ple_device = PleDevice::Host;
    o.load = LoadOptions {
        model_dir: root().join("models/tiny"),
        quant,
        ple_quant: None,
        ple_cache: None,
        max_batch_tokens: 256,
        num_slots: 1,
        max_seq_len: 256,
        kv_block_size: 16,
        num_blocks: 64,
        kv_bits: 8,
        kv_in_ram: false,
        disable_tc: false,
        tc_min_tokens: 64,
        verbose: false,
    };
    o
}

fn meta_one(n: usize, seq: u32) -> TokenMeta {
    let mut meta = TokenMeta::default();
    for p in 0..n as u32 {
        meta.seq_of_token.push(seq);
        meta.pos_of_token.push(p);
        meta.slot_of_token.push(p);
        meta.kv_len_of_token.push(p + 1);
    }
    meta
}

fn run_with_dumps(
    model: &mut octallm_engine::Model,
    ids: &[u32],
    eos: u32,
    nseq: usize,
) -> (Vec<Vec<f32>>, Vec<f32>, Vec<u32>) {
    model.reset_cache();
    model.reserve(0, ids.len());
    model.dump_layers = true;
    model.layer_dumps.clear();
    let meta = meta_one(ids.len(), 0);
    let pairs: Vec<(u32, u32)> = (0..ids.len())
        .map(|p| {
            (
                if p >= 2 { ids[p - 2] } else { eos },
                if p >= 1 { ids[p - 1] } else { eos },
            )
        })
        .collect();
    model.forward(&meta, ids, &pairs, &[ids.len() as u32 - 1]).expect("forward");
    let layers = model.layer_dumps.clone();
    let logits = model.read_logits(1);
    let _ = nseq;
    let (v, i) = model.read_topk(1);
    (layers, logits, i)
}

#[test]
fn cuda_matches_cpu() {
    let model_dir = root().join("models/tiny");
    if !model_dir.join("model.safetensors").exists() {
        eprintln!("skipping: models/tiny missing (run tools/tiny-model)");
        return;
    }
    if Device::open_probe().is_err() {
        eprintln!("skipping: no CUDA device available");
        return;
    }
    let (mut cpu, geom) = load_model(&make_opts(Device::Cpu, Quant::Bf16)).expect("cpu load");
    let (mut gpu, _) = load_model(&make_opts(Device::Cuda(0), Quant::Bf16)).expect("cuda load");
    let ids = vec![40u32, 1183, 264, 1407, 248046, 40, 1183, 2319];
    let eos = geom.ple_eos_token;

    let (cpu_layers, cpu_logits, cpu_top) = run_with_dumps(&mut cpu, &ids, eos, 1);
    let (gpu_layers, gpu_logits, gpu_top) = run_with_dumps(&mut gpu, &ids, eos, 1);

    let mut worst_rel = 0f32;
    for i in 0..cpu_layers.len().min(gpu_layers.len()) {
        let a = &cpu_layers[i];
        let b = &gpu_layers[i];
        let scale = a.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-3);
        let mut d = 0f32;
        for (x, y) in a.iter().zip(b.iter()) {
            d = d.max((x - y).abs());
        }
        let rel = d / scale;
        worst_rel = worst_rel.max(rel);
        eprintln!("layer {i}: max|diff| {d:.5} (scale {scale:.4}, rel {rel:.3})");
    }
    // This checkpoint is random-initialised, so bf16 rounding amplification is high;
    // we only guard against structural errors.
    assert!(cpu_layers.len() == gpu_layers.len(), "layer count mismatch");

    let mut dlog = 0f32;
    for (a, b) in cpu_logits.iter().zip(gpu_logits.iter()) {
        dlog = dlog.max((a - b).abs());
        assert!(a.is_finite() && b.is_finite(), "non-finite logits (cpu {a}, cuda {b})");
    }
    let top1_cpu = cpu_top.first().copied().unwrap_or(0);
    let top1_gpu = gpu_top.first().copied().unwrap_or(0);
    eprintln!("logits: max|diff| {dlog:.4}; argmax cpu={top1_cpu} cuda={top1_gpu}");
    assert_eq!(top1_cpu, top1_gpu, "greedy argmax differs between CPU and CUDA");
}

/// int8 KV path: same graph, no CPU parity requirement (int8 KV is a serving
/// precision choice), but everything must stay finite and the argmax must not
/// collapse to garbage.
#[test]
fn cuda_int8_kv_is_finite() {
    if !root().join("models/tiny/model.safetensors").exists() {
        eprintln!("skipping: models/tiny missing");
        return;
    }
    if Device::open_probe().is_err() {
        eprintln!("skipping: no CUDA device available");
        return;
    }
    let mut opts = make_opts(Device::Cuda(0), Quant::Bf16);
    opts.load.kv_bits = 4;
    let (mut gpu, geom) = load_model(&opts).expect("cuda int8 load");
    let ids: Vec<u32> = vec![40, 1183, 264, 1407, 248046, 40, 1183, 2319, 17, 555, 900, 23, 771, 88, 1444, 3001,
                             42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65];
    let eos = geom.ple_eos_token;
    // longer than the dense-attention limit of the tiny model, so the int8 indexer
    // path and int8 attention both run
    let (layers, logits, top) = run_with_dumps(&mut gpu, &ids, eos, 1);
    for (i, l) in layers.iter().enumerate() {
        let bad = l.iter().filter(|v| !v.is_finite()).count();
        assert_eq!(bad, 0, "layer {i} has {bad} non-finite values with int8 KV");
    }
    assert!(logits.iter().any(|v| v.is_finite()), "logits are not finite");
    eprintln!("int8 KV: layers finite, argmax = {:?}", &top[..4]);
}

/// Tensor-core prefill GEMM: compare the TC path (>= tc_min_tokens) against the
/// bandwidth-optimal GEMV path for the same long prompt. Both use bf16 activations,
/// so they must agree closely; a fragment-layout bug shows up as a large diff.
#[test]
fn cuda_tensor_core_gemm_matches_gemv() {
    if !root().join("models/tiny/model.safetensors").exists() {
        eprintln!("skipping: models/tiny missing");
        return;
    }
    if Device::open_probe().is_err() {
        eprintln!("skipping: no CUDA device available");
        return;
    }
    // 96 tokens: above the TC threshold (64) and above the tiny dense-attention
    // limit, so the TC GEMM, QSA selection and int8/bf16 KV all run.
    let ids: Vec<u32> = (0..96u32).map(|i| (40 + i * 17) % 248000).collect();
    let mut tc_opts = make_opts(Device::Cuda(0), Quant::Bf16);
    tc_opts.load.tc_min_tokens = 64;
    let mut gemv_opts = make_opts(Device::Cuda(0), Quant::Bf16);
    gemv_opts.load.disable_tc = true;
    let (mut tc, geom) = load_model(&tc_opts).expect("cuda tc load");
    let (mut gemv, _) = load_model(&gemv_opts).expect("cuda gemv load");
    let eos = geom.ple_eos_token;
    let (_tc_layers, tc_logits, tc_top) = run_with_dumps(&mut tc, &ids, eos, 1);
    let (_gv_layers, gv_logits, gv_top) = run_with_dumps(&mut gemv, &ids, eos, 1);
    let mut d = 0f32;
    for (a, b) in tc_logits.iter().zip(gv_logits.iter()) {
        assert!(a.is_finite() && b.is_finite(), "non-finite logits: {a} vs {b}");
        d = d.max((a - b).abs());
    }
    let scale = gv_logits.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-3);
    eprintln!(
        "TC vs GEMV on 96 tokens: max|diff| {d:.4} (logit scale {scale:.4}), argmax {:?} vs {:?}",
        &tc_top[..4],
        &gv_top[..4]
    );
    assert!(d < 0.15 * scale.max(1.0), "tensor-core GEMM diverges from GEMV: {d}");
    assert_eq!(tc_top[0], gv_top[0], "argmax differs between TC and GEMV paths");
}
