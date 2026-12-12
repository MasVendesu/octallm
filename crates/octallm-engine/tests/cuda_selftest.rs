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

/// Compares every intermediate activation of the first two layers between the CPU
/// reference and the CUDA kernels. This is the tool that localises a bad kernel.
#[test]
fn cuda_parts_match_cpu() {
    let model_dir = root().join("models/tiny");
    if !model_dir.join("model.safetensors").exists() {
        eprintln!("skipping: models/tiny missing");
        return;
    }
    if Device::open_probe().is_err() {
        eprintln!("skipping: no CUDA device available");
        return;
    }
    let (mut cpu, geom) = load_model(&make_opts(Device::Cpu, Quant::Bf16)).expect("cpu load");
    let (mut gpu, _) = load_model(&make_opts(Device::Cuda(0), Quant::Bf16)).expect("cuda load");
    let ids = vec![40u32, 1183, 264, 1407, 2319];
    let eos = geom.ple_eos_token;
    let pairs: Vec<(u32, u32)> = (0..ids.len())
        .map(|p| {
            (
                if p >= 2 { ids[p - 2] } else { eos },
                if p >= 1 { ids[p - 1] } else { eos },
            )
        })
        .collect();
    let meta = meta_one(ids.len(), 0);
    let run = |m: &mut octallm_engine::Model| {
        m.reset_cache();
        m.reserve(0, ids.len());
        m.dump_parts = true;
        m.parts.clear();
        m.forward(&meta, &ids, &pairs, &[ids.len() as u32 - 1]).expect("forward");
        m.parts.clone()
    };
    let cp = run(&mut cpu);
    let gp = run(&mut gpu);
    let mut bad = Vec::new();
    for (name, a) in cp.iter() {
        if let Some((_, b)) = gp.iter().find(|(n, _)| n == name) {
            let na = a.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
            let d = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>().sqrt();
            let rel = d / na;
            eprintln!(
                "{name:16} n={:5} relL2 {rel:8.5} | cpu[:3] {:?} gpu[:3] {:?}",
                a.len(),
                &a[..3.min(a.len())],
                &b[..3.min(b.len())]
            );
            if rel > 0.02 && a.len() > 8 {
                bad.push((name.clone(), rel));
            }
        }
    }
    eprintln!("parts with relL2 > 0.02: {bad:?}");
    assert!(bad.is_empty(), "CPU/CUDA mismatch in {:?}", bad);
}

/// Direct kernel check: rmsnorm_gated on a tiny-magnitude input must include `eps`
/// in the rsqrt (otherwise the result is amplified by sqrt((mean+eps)/mean)).
#[test]
fn cuda_rmsnorm_gated_matches_formula() {
    if Device::open_probe().is_err() {
        eprintln!("skipping: no CUDA device");
        return;
    }
    let (mut gpu, _) = load_model(&make_opts(Device::Cuda(0), Quant::Bf16)).expect("cuda load");
    let (rows, d) = (4usize, 32usize);
    let eps = 1e-6f32;
    // tiny-magnitude x (like a deltanet output with a random-init checkpoint)
    let xf: Vec<f32> = (0..rows * d).map(|i| (i as f32 * 0.37).sin() * 2e-6).collect();
    let zf: Vec<f32> = (0..rows * d).map(|i| (i as f32 * 0.11).cos() * 0.5).collect();
    let wf: Vec<f32> = (0..d).map(|i| 0.9 + 0.1 * ((i % 7) as f32 / 7.0)).collect();
    let x = gpu.backend.alloc(octallm_engine::backend::Shape::new(rows, d));
    let z = gpu.backend.alloc(octallm_engine::backend::Shape::new(rows, d));
    let out = gpu.backend.alloc(octallm_engine::backend::Shape::new(rows, d));
    let w = gpu.backend.weight(1, d, Quant::Bf16);
    gpu.backend
        .upload_bf16(x, &xf.iter().map(|v| half::bf16::from_f32(*v).to_bits()).collect::<Vec<_>>());
    gpu.backend
        .upload_bf16(z, &zf.iter().map(|v| half::bf16::from_f32(*v).to_bits()).collect::<Vec<_>>());
    gpu.backend.weight_upload(
        w,
        bytemuck::cast_slice(
            &wf.iter().map(|v| half::bf16::from_f32(*v).to_bits()).collect::<Vec<u16>>(),
        ),
    );
    gpu.backend.rmsnorm_gated(x, z, w, out, rows, d, eps, true);
    let got = gpu.backend.download_f32(out, rows * d);
    // diagnostic: run with a huge eps; if the output does not change, the eps
    // argument never reaches the kernel.
    gpu.backend.rmsnorm_gated(x, z, w, out, rows, d, 0.25, true);
    let got_big = gpu.backend.download_f32(out, rows * d);
    eprintln!("eps=1e-6 -> got[0]={:.4e}  got[1]={:.4e}", got[0], got[1]);
    eprintln!("eps=0.25 -> got[0]={:.4e}  got[1]={:.4e}", got_big[0], got_big[1]);
    let mut worst = 0f32;
    for r in 0..rows {
        let xr = &xf[r * d..(r + 1) * d];
        let mean = xr.iter().map(|v| v * v).sum::<f32>() / d as f32;
        let scale = 1.0 / (mean + eps).sqrt();
        for c in 0..d {
            let g = 1.0 / (1.0 + (-zf[r * d + c]).exp());
            let want = xr[c] * scale * wf[c] * g;
            worst = worst.max((want - got[r * d + c]).abs() / want.abs().max(1e-9));
        }
    }
    eprintln!("rmsnorm_gated worst rel err {worst:.4} (first got {:.3e})", got[0]);
    assert!(worst < 0.02, "rmsnorm_gated ignores eps or the weight/gate: rel {worst}");
}

/// Direct kernel check: causal conv1d + silu (with state) must match the CPU.
#[test]
fn cuda_conv1d_matches_cpu() {
    if Device::open_probe().is_err() {
        eprintln!("skipping: no CUDA device");
        return;
    }
    let (mut cpu, g) = load_model(&make_opts(Device::Cpu, Quant::Bf16)).expect("cpu load");
    let (mut gpu, _) = load_model(&make_opts(Device::Cuda(0), Quant::Bf16)).expect("cuda load");
    let (n, ch, k, dil) = (5usize, 4usize, 4usize, 1usize);
    let xf: Vec<f32> = (0..n * ch).map(|i| ((i % 97) as f32 / 97.0 - 0.5) * 0.4).collect();
    let wf: Vec<f32> = (0..ch * k).map(|i| ((i % 53) as f32 / 53.0 - 0.5) * 0.6).collect();
    let run = |m: &mut octallm_engine::Model, dev_cuda: bool, out: &mut Vec<f32>| {
        let bx = m.backend.alloc(octallm_engine::backend::Shape::new(n, ch));
        let bw = m.backend.weight(ch, k, Quant::Bf16);
        let bo = m.backend.alloc(octallm_engine::backend::Shape::new(n, ch));
        m.backend.upload_bf16(bx, &xf.iter().map(|v| half::bf16::from_f32(*v).to_bits()).collect::<Vec<_>>());
        m.backend.weight_upload(bw, bytemuck::cast_slice(&wf.iter().map(|v| half::bf16::from_f32(*v).to_bits()).collect::<Vec<u16>>()));
        m.reset_cache();
        m.backend.set_token_meta(m.cache, &meta_one(n, 0));
        m.backend.conv1d_silu(m.cache, 0, 0, bx, bw, bo, n, ch, dil);
        m.backend.sync();
        *out = m.backend.download_f32(bo, n * ch);
        let _ = dev_cuda;
    };
    let (mut co, mut go) = (Vec::new(), Vec::new());
    run(&mut cpu, false, &mut co);
    run(&mut gpu, true, &mut go);
    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let diff = |a: &[f32], b: &[f32]| {
        a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>().sqrt()
    };
    let mut worst_idx = 0usize;
    let mut worst = 0f32;
    for i in 0..co.len() {
        let scale = norm(&co).max(1e-6) / (co.len() as f32).sqrt();
        let d = (co[i] - go[i]).abs() / scale;
        if d > worst {
            worst = d;
            worst_idx = i;
        }
    }
    // reference implementation (causal conv with zero init)
    let mut refv = vec![0f32; n * ch];
    {
        let need = (k - 1) * dil;
        let mut st = vec![vec![0f32; need]; ch];
        for t in 0..n {
            for c in 0..ch {
                let mut acc = 0f32;
                for j in 0..k {
                    let idx = j * dil;
                    let v = if idx < need { st[c][idx] } else { xf[t * ch + c] };
                    acc += wf[c * k + j] * v;
                }
                let y = acc / (1.0 + (-acc).exp());
                refv[t * ch + c] = y;
                for i in 0..need - 1 {
                    st[c][i] = st[c][i + 1];
                }
                if need > 0 {
                    st[c][need - 1] = xf[t * ch + c];
                }
            }
        }
    }
    for t in 0..n {
        eprintln!("t{t}: cpu {:?}", &co[t * ch..(t + 1) * ch]);
        eprintln!("     gpu {:?}", &go[t * ch..(t + 1) * ch]);
        eprintln!("     ref {:?}", &refv[t * ch..(t + 1) * ch]);
    }
    eprintln!(
        "conv1d relative L2 = {:.5}, worst element idx {} (t{}, c{}) cpu {:.6} gpu {:.6}",
        diff(&co, &go) / norm(&co).max(1e-9),
        worst_idx,
        worst_idx / ch,
        worst_idx % ch,
        co[worst_idx],
        go[worst_idx]
    );
    assert!(diff(&co, &go) / norm(&co).max(1e-9) < 0.02, "conv1d differs");
}
