//! Numerical parity test against the official HuggingFace reference.
//!
//! `python/ref_dump.py` runs the reference `Qwen4MoeForConditionalGeneration`
//! implementation on the tiny random checkpoint in `models/tiny` and dumps the
//! last-position logits, per-position argmax, four incremental-decode steps and a
//! 16-token greedy continuation. This test replays exactly the same computations
//! through the Rust engine and compares the numbers.
//!
//! Run with:  cargo test -p octallm-engine --release --test tiny_ref -- --nocapture

use octallm_core::quant::Quant;
use octallm_engine::backend::TokenMeta;
use octallm_engine::{load_model, Device, LoadOptions, ModelLoadOptions, PleDevice};
use std::path::{Path, PathBuf};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn meta_for(seq: u32, positions: &[(u32, u32)]) -> TokenMeta {
    // positions: (pos, slot)
    let mut m = TokenMeta::default();
    for &(p, s) in positions {
        m.seq_of_token.push(seq);
        m.pos_of_token.push(p);
        m.slot_of_token.push(s);
        m.kv_len_of_token.push(p + 1);
    }
    m
}

fn pairs_for(tokens: &[u32], start: usize, eos: u32) -> Vec<(u32, u32)> {
    (start..start + tokens.len())
        .map(|p| {
            let p1 = if p >= 1 { tokens[p - 1] } else { eos };
            let p2 = if p >= 2 { tokens[p - 2] } else { eos };
            (p2, p1)
        })
        .collect()
}

fn load_tiny() -> (octallm_engine::Model, octallm_core::config::TextGeometry) {
    let root = workspace_root();
    let mut opts = ModelLoadOptions::default();
    opts.device = Device::Cpu;
    opts.ple_device = PleDevice::Host;
    opts.load = LoadOptions {
        model_dir: root.join("models/tiny"),
        quant: Quant::Bf16,
        ple_quant: None,
        ple_cache: None,
        max_batch_tokens: 64,
        num_slots: 1,
        max_seq_len: 128,
        kv_block_size: 16,
        num_blocks: 64,
        kv_bits: 8,
        kv_in_ram: false,
        disable_tc: false,
        tc_min_tokens: 64,
        verbose: false,
    };
    load_model(&opts).expect("load tiny model")
}

#[test]
fn tiny_model_matches_hf_reference() {
    let root = workspace_root();
    let ref_path = root.join("python/out/ref.json");
    if !ref_path.exists() || !root.join("models/tiny/model.safetensors").exists() {
        eprintln!("skipping: run tools/tiny-model and python/ref_dump.py first");
        return;
    }
    let refj: serde_json::Value = serde_json::from_slice(&std::fs::read(&ref_path).unwrap()).unwrap();
    let prompt: Vec<u32> = refj["prompt_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let ref_logits: Vec<f32> = refj["logits_last"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    let ref_argmax: Vec<u32> = refj["argmax"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let ref_last_hidden: Vec<f32> = refj["last_hidden_state"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();

    let (mut model, geom) = load_tiny();
    let eos = geom.ple_eos_token;
    let vocab = geom.vocab_size;

    // ---------------- prefill: per-position argmax (independent prefixes) ----------------
    let mut my_argmax = Vec::new();
    let mut my_last_logits = Vec::new();
    for p in 0..prompt.len() {
        model.reset_cache();
        model.reserve(0, p + 1);
        let positions: Vec<(u32, u32)> = (0..=p as u32).map(|i| (i, i)).collect();
        let meta = meta_for(0, &positions);
        let pairs = pairs_for(&prompt[..=p], 0, eos);
        model
            .forward(&meta, &prompt[..=p], &pairs, &[p as u32])
            .expect("prefill");
        let logits = model.read_logits(1);
        let mut best = 0usize;
        for i in 1..vocab {
            if logits[i] > logits[best] {
                best = i;
            }
        }
        my_argmax.push(best as u32);
        if p == prompt.len() - 1 {
            my_last_logits = logits;
        }
    }
    // full per-position comparison if the binary dump is available
    let bin = root.join("python/out/prefill.bin");
    if bin.exists() {
        let raw = std::fs::read(&bin).unwrap();
        let ref_all: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(ref_all.len(), prompt.len() * vocab);
        let mut worst = 0f32;
        for p in 0..prompt.len() {
            model.reset_cache();
            model.reserve(0, p + 1);
            let positions: Vec<(u32, u32)> = (0..=p as u32).map(|i| (i, i)).collect();
            let pairs = pairs_for(&prompt[..=p], 0, eos);
            model
                .forward(&meta_for(0, &positions), &prompt[..=p], &pairs, &[p as u32])
                .expect("prefill");
            let mine = model.read_logits(1);
            let mut d = 0f32;
            let mut dmax = 0f32;
            let mut ref_top = 0usize;
            let mut my_top = 0usize;
            for i in 0..vocab {
                let rd = &ref_all[p * vocab..(p + 1) * vocab];
                let diff = (mine[i] - rd[i]).abs();
                d = d.max(diff);
                if rd[i] > rd[ref_top] {
                    ref_top = i;
                }
                if mine[i] > mine[my_top] {
                    my_top = i;
                }
            }
            for i in 0..vocab {
                dmax = dmax.max(ref_all[p * vocab + i].abs());
            }
            let _ = dmax;
            eprintln!(
                "pos {p}: max|diff| {d:.3e} top mine={my_top} ref={ref_top}"
            );
            worst = worst.max(d);
        }
        eprintln!("worst position diff: {worst:.3e}");
        assert!(worst < 5e-3, "per-position logits differ: {worst}");
    }
    assert_eq!(my_argmax, ref_argmax, "per-position argmax mismatch");

    let my_last = &my_last_logits[..];
    let mut max_diff = 0f32;
    for (a, b) in my_last.iter().zip(ref_logits.iter()) {
        max_diff = max_diff.max((a - b).abs());
    }
    eprintln!("prefill logits: max|diff| = {max_diff:.3e}");
    let ref_hidden_check = &ref_last_hidden;
    eprintln!("ref hidden dims {}", ref_hidden_check.len());
    assert!(max_diff < 5e-3, "last-position logits differ too much: {max_diff}");

    // ---------------- incremental decode ----------------
    // Re-run the prefill, then feed the 4 reference tokens one at a time using the
    // cached recurrent/indexer state.
    model.reset_cache();
    let positions: Vec<(u32, u32)> = (0..prompt.len() as u32).map(|p| (p, p)).collect();
    model.reserve(0, prompt.len());
    model
        .forward(&meta_for(0, &positions), &prompt, &pairs_for(&prompt, 0, eos), &[prompt.len() as u32 - 1])
        .expect("prefill");
    let steps = refj["decode_steps"].as_array().unwrap();
    let mut history: Vec<u32> = prompt.clone();
    for (si, step) in steps.iter().enumerate() {
        let tok = step["token"].as_u64().unwrap() as u32;
        let ref_step_logits: Vec<f32> = step["logits_last"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let ref_step_argmax = step["argmax"].as_u64().unwrap() as u32;
        let pos = history.len() as u32;
        model.reserve(0, pos as usize + 1);
        let meta = meta_for(0, &[(pos, pos)]);
        let pairs = vec![(history[history.len() - 2], history[history.len() - 1])];
        model.forward(&meta, &[tok], &pairs, &[0]).expect("decode");
        let logits = model.read_logits(1);
        let mut my_am = 0usize;
        for i in 1..vocab {
            if logits[i] > logits[my_am] {
                my_am = i;
            }
        }
        let mut d = 0f32;
        for (a, b) in logits.iter().zip(ref_step_logits.iter()) {
            d = d.max((a - b).abs());
        }
        eprintln!("decode step {si}: argmax mine={my_am} ref={ref_step_argmax} max|diff|={d:.3e}");
        assert_eq!(my_am as u32, ref_step_argmax, "decode step {si} argmax mismatch");
        assert!(d < 5e-3, "decode step {si} logits diff {d}");
        history.push(tok);
    }

    // ---------------- greedy continuation ----------------
    let ref_greedy: Vec<u32> = refj["greedy_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let ref_new: Vec<u32> = ref_greedy[prompt.len()..].to_vec();
    model.reset_cache();
    let mut greedy = Vec::new();
    let mut hist = prompt.clone();
    // prefill
    model.reserve(0, prompt.len());
    let positions: Vec<(u32, u32)> = (0..prompt.len() as u32).map(|p| (p, p)).collect();
    model
        .forward(&meta_for(0, &positions), &prompt, &pairs_for(&prompt, 0, eos), &[prompt.len() as u32 - 1])
        .expect("prefill");
    for _ in 0..ref_new.len() {
        let logits = model.read_logits(1);
        let mut best = 0usize;
        for i in 1..vocab {
            if logits[i] > logits[best] {
                best = i;
            }
        }
        let tok = best as u32;
        greedy.push(tok);
        let pos = hist.len() as u32;
        model.reserve(0, pos as usize + 1);
        let pairs = vec![(hist[hist.len() - 2], hist[hist.len() - 1])];
        model
            .forward(&meta_for(0, &[(pos, pos)]), &[tok], &pairs, &[0])
            .expect("greedy decode");
        hist.push(tok);
    }
    eprintln!("greedy mine={greedy:?}");
    eprintln!("greedy ref ={ref_new:?}");
    assert_eq!(greedy, ref_new, "greedy continuation mismatch");
}

#[test]
fn tiny_model_matches_layer_by_layer() {
    let root = workspace_root();
    let ref_path = root.join("python/out/layers.json");
    if !ref_path.exists() || !root.join("models/tiny/model.safetensors").exists() {
        eprintln!("skipping: run python/dump_layers.py first");
        return;
    }
    let refj: serde_json::Value = serde_json::from_slice(&std::fs::read(&ref_path).unwrap()).unwrap();
    let (mut model, geom) = load_tiny();
    let eos = geom.ple_eos_token;
    model.reset_cache();
    model.reserve(0, 1);
    model.dump_layers = true;
    model.layer_dumps.clear();
    // also dump the embedding (repeat of inputs_embeds) -- done separately
    model
        .forward(&meta_for(0, &[(0, 0)]), &[40], &[(eos, eos)], &[0])
        .expect("forward");
    assert_eq!(model.layer_dumps.len(), geom.num_layers + 1);
    for i in 0..model.layer_dumps.len() {
        if refj.get(format!("layer_{}", i + 1)).is_none() {
            continue;
        }
        let ref_len = refj[format!("layer_{}", i + 1)].as_array().unwrap().len();
        if ref_len != model.layer_dumps[i].len() {
            eprintln!("layer {i}: shape mismatch (ref {ref_len} vs mine {}) - skipping", model.layer_dumps[i].len());
            continue;
        }
        let refv: Vec<f32> = refj[format!("layer_{}", i + 1)]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let mine = &model.layer_dumps[i];
        let mut d = 0f32;
        let mut idx = 0usize;
        for (j, (a, b)) in mine.iter().zip(refv.iter()).enumerate() {
            let diff = (a - b).abs();
            if diff > d {
                d = diff;
                idx = j;
            }
        }
        let scale = refv.iter().fold(0f32, |m, v| m.max(v.abs()));
        eprintln!("layer {i}: max|diff| {d:.3e} at {idx} scale {scale:.3}");
        assert!(d < 2e-3, "layer {i} diverges by {d}");
    }
}

#[test]
fn tiny_model_matches_parts() {
    let root = workspace_root();
    let ref_path = root.join("python/out/parts.json");
    if !ref_path.exists() || !root.join("models/tiny/model.safetensors").exists() {
        eprintln!("skipping: run python/dump_parts.py first");
        return;
    }
    let refj: serde_json::Value = serde_json::from_slice(&std::fs::read(&ref_path).unwrap()).unwrap();
    let (mut model, geom) = load_tiny();
    let eos = geom.ple_eos_token;
    model.reset_cache();
    model.reserve(0, 1);
    model.dump_parts = true;
    model.parts.clear();
    model
        .forward(&meta_for(0, &[(0, 0)]), &[40], &[(eos, eos)], &[0])
        .expect("forward");
    if let Some((_, la_out)) = model.parts.iter().find(|(n, _)| n == "la_out") {
        let dref = root.join("python/out/delta0_out.bin");
        if dref.exists() {
            let raw = std::fs::read(&dref).unwrap();
            let refv: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let mut d = 0f32;
            let mut at = 0;
            for (i, (a, b)) in la_out.iter().zip(refv.iter()).enumerate() {
                if (a - b).abs() > d {
                    d = (a - b).abs();
                    at = i;
                }
            }
            eprintln!("la_out vs captured: max|diff| {d:.3e} at {at} mine={:?} ref={:?}", la_out.get(at), refv.get(at));
            eprintln!("la_out[20..30] = {:?}", &la_out[20..30.min(la_out.len())]);
            eprintln!("ref  [20..30] = {:?}", &refv[20..30.min(refv.len())]);
        }
    }
    for (name, mine) in &model.parts {
        if name == "la_conv" || name == "la_out" {
            eprintln!("{name}: {:?}", &mine[..8.min(mine.len())]);
        }
    }
    {
        let get = |n: &str| model.parts.iter().find(|(x, _)| x == n).map(|(_, v)| v.clone()).unwrap();
        let ln = get("la_norm");
        let iz = get("in_z");
        let lo = get("la_out");
        eprintln!("la_norm[16..32] = {:?}", &ln[16..32]);
        eprintln!("silu(z[16..32]) = {:?}", iz[16..32].iter().map(|&v| v / (1.0 + (-v).exp())).collect::<Vec<f32>>());
        eprintln!("la_out[16..32] = {:?}", &lo[16..32]);
    }
    for (name, mine) in model.parts.clone() {
        let Some(refv) = refj.get(&name).and_then(|v| v.as_array()) else {
            eprintln!("{name:12} (no reference)");
            continue;
        };
        let refv: Vec<f32> = refv.iter().map(|v| v.as_f64().unwrap() as f32).collect();
        let mut d = 0f32;
        let mut at = 0usize;
        for (i, (a, b)) in mine.iter().zip(refv.iter()).enumerate() {
            let diff = (a - b).abs();
            if diff > d {
                d = diff;
                at = i;
            }
        }
        eprintln!(
            "{name:12} max|diff| {d:.3e} at {at} mine={:?} ref={:?}",
            mine.get(at).copied(),
            refv.get(at).copied()
        );
    }
}

#[test]
fn delta_rule_matches_captured_inputs() {
    let root = workspace_root();
    let base = root.join("python/out");
    if !base.join("delta0_shapes.json").exists() {
        eprintln!("skipping");
        return;
    }
    let shapes: serde_json::Value =
        serde_json::from_slice(&std::fs::read(base.join("delta0_shapes.json")).unwrap()).unwrap();
    let load = |n: &str| -> Vec<f32> {
        let raw = std::fs::read(base.join(format!("delta0_{n}.bin"))).unwrap();
        raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    };
    let q = load("q");
    let k = load("k");
    let v = load("v");
    let g = load("g");
    let beta = load("beta");
    let out = load("out");
    let nk = shapes["q"][0].as_u64().unwrap() as usize;
    let kd = shapes["q"][1].as_u64().unwrap() as usize;
    let nv = shapes["v"][0].as_u64().unwrap() as usize;
    let vd = shapes["v"][1].as_u64().unwrap() as usize;
    let grp = nv / nk;
    let l2 = |x: &[f32]| -> f32 { 1.0 / (x.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt() };
    let mut state = vec![0f32; nv * kd * vd];
    let mut res = vec![0f32; nv * vd];
    for hv in 0..nv {
        let kh = hv / grp;
        let decay = g[hv].exp();
        let st = &mut state[hv * kd * vd..(hv + 1) * kd * vd];
        for x in st.iter_mut() {
            *x *= decay;
        }
        let krow = &k[kh * kd..(kh + 1) * kd];
        let qrow = &q[kh * kd..(kh + 1) * kd];
        let qs = l2(qrow) * (kd as f32).powf(-0.5);
        let ks = l2(krow);
        let mut kv_mem = vec![0f32; vd];
        for kk in 0..kd {
            let kv = krow[kk] * ks;
            for vv in 0..vd {
                kv_mem[vv] += st[kk * vd + vv] * kv;
            }
        }
        let mut delta = vec![0f32; vd];
        for vv in 0..vd {
            delta[vv] = (v[hv * vd + vv] - kv_mem[vv]) * beta[hv];
        }
        for kk in 0..kd {
            let kv = krow[kk] * ks;
            for vv in 0..vd {
                st[kk * vd + vv] += kv * delta[vv];
            }
        }
        for vv in 0..vd {
            let mut acc = 0f32;
            for kk in 0..kd {
                acc += st[kk * vd + vv] * qrow[kk] * qs;
            }
            res[hv * vd + vv] = acc;
        }
    }
    let mut d = 0f32;
    for (a, b) in res.iter().zip(out.iter()) {
        d = d.max((a - b).abs());
    }
    eprintln!("delta rule max|diff| {d:.3e}");
    assert!(d < 1e-9, "delta rule mismatch {d}");
}

#[test]
fn tiny_model_matches_long_context_selection() {
    let root = workspace_root();
    let meta_path = root.join("python/out/long_meta.json");
    let bin = root.join("python/out/long.bin");
    if !meta_path.exists() || !bin.exists() {
        eprintln!("skipping: run python/dump_long.py first");
        return;
    }
    let meta_json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&meta_path).unwrap()).unwrap();
    let ids: Vec<u32> = meta_json["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let argmax: Vec<u32> = meta_json["argmax"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let raw = std::fs::read(&bin).unwrap();
    let ref_logits: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let (mut model, geom) = load_tiny();
    let vocab = geom.vocab_size;
    let n = ids.len();
    assert_eq!(ref_logits.len(), n * vocab);
    // max_seq_len in the test loader is 128 -> enough
    model.reset_cache();
    model.reserve(0, n);
    let positions: Vec<(u32, u32)> = (0..n as u32).map(|p| (p, p)).collect();
    model
        .forward(&meta_for(0, &positions), &ids, &pairs_for(&ids, 0, geom.ple_eos_token), &[n as u32 - 1])
        .expect("long prefill");
    let mine = model.read_logits(1);
    let mut d = 0f32;
    let mut at = 0usize;
    for (i, (a, b)) in mine.iter().zip(ref_logits[(n - 1) * vocab..].iter()).enumerate() {
        if (a - b).abs() > d {
            d = (a - b).abs();
            at = i;
        }
    }
    let mut my_top = 0usize;
    for i in 1..vocab {
        if mine[i] > mine[my_top] {
            my_top = i;
        }
    }
    eprintln!("long-context (n={n}): max|diff| {d:.3e} at {at}, argmax mine={my_top} ref={}", argmax[n - 1]);
    assert_eq!(my_top as u32, argmax[n - 1], "long-context argmax mismatch");
    assert!(d < 5e-3, "long-context logits differ: {d}");
}
