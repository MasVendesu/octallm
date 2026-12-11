//! End-to-end engine test: scheduler + continuous batching + KV cache + sampling,
//! checked against the greedy continuation of the official reference.

use octallm_core::quant::Quant;
use octallm_core::sampling::SampleParams;
use octallm_core::tokenizer;
use octallm_engine::{load_model, Device, Engine, EngineConfig, GenerateRequest, LoadOptions, ModelLoadOptions, PleDevice};
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn engine(num_seqs: usize, batch_tokens: usize) -> (Engine, octallm_core::config::TextGeometry) {
    let r = root();
    let mut o = ModelLoadOptions::default();
    o.device = Device::Cpu;
    o.ple_device = PleDevice::Host;
    o.load = LoadOptions {
        model_dir: r.join("models/tiny"),
        quant: Quant::Bf16,
        ple_quant: None,
        ple_cache: None,
        max_batch_tokens: batch_tokens,
        num_slots: num_seqs,
        max_seq_len: 128,
        kv_block_size: 16,
        num_blocks: 128,
        kv_bits: 8,
        kv_in_ram: false,
        disable_tc: false,
        tc_min_tokens: 64,
        verbose: false,
    };
    let (model, geom) = load_model(&o).expect("load");
    let tok = Arc::new(tokenizer::load(&r.join("models/tiny")).expect("tokenizer"));
    let cfg = EngineConfig {
        max_batch_tokens: batch_tokens,
        max_num_seqs: num_seqs,
        max_prefill_chunk: 64,
        max_seq_len: 128,
        seed: 42,
        stop: vec![],
    };
    (Engine::new(model, tok, cfg), geom)
}

fn greedy_req(prompt: Vec<u32>, max_new: usize, eos: Vec<u32>) -> GenerateRequest {
    let mut p = SampleParams::default();
    p.temperature = 0.0;
    GenerateRequest {
        prompt_tokens: prompt,
        max_new_tokens: max_new,
        sampling: p,
        stop_ids: vec![],
        stop_strings: vec![],
        eos_ids: eos,
        ignore_eos: true,
        cancel: None,
    }
}

#[test]
fn engine_greedy_matches_reference() {
    let ref_path = root().join("python/out/ref.json");
    if !ref_path.exists() || !root().join("models/tiny/model.safetensors").exists() {
        eprintln!("skipping: reference/tiny model missing");
        return;
    }
    let refj: serde_json::Value = serde_json::from_slice(&std::fs::read(&ref_path).unwrap()).unwrap();
    let prompt: Vec<u32> = refj["prompt_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let ref_greedy: Vec<u32> = refj["greedy_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let want: Vec<String> = ref_greedy[prompt.len()..].iter().map(|v| v.to_string()).collect();

    let (mut eng, geom) = engine(2, 64);
    // Use the token ids directly as "text" so we can compare ids without a real
    // tokenizer round-trip; start from the full greedy sequence prefix.
    // Instead of decoding text we compare the number of generated tokens and the
    // decoded text from the checkpoint tokenizer.
    let req = greedy_req(prompt.clone(), want.len(), geom.eos_token_ids.clone());
    let (text, np, ng) = eng.generate_blocking(req).expect("generate");
    eprintln!("generated {ng} tokens for {np} prompt tokens: {:?}", &text[..text.len().min(80)]);
    assert_eq!(ng, want.len());
    // The reference continuation decoded with the same tokenizer must match.
    let tok = tokenizer::load(&root().join("models/tiny")).unwrap();
    let expect = tok.decode(&ref_greedy[prompt.len()..], true);
    assert_eq!(text, expect, "greedy continuation text mismatch");
}

#[test]
fn engine_batches_two_sequences() {
    if !root().join("models/tiny/model.safetensors").exists() {
        eprintln!("skipping");
        return;
    }
    let (mut eng, geom) = engine(4, 64);
    let p1: Vec<u32> = vec![40, 1183, 264, 1407];
    let p2: Vec<u32> = vec![100, 200, 300, 400, 500, 600];
    let eos = geom.eos_token_ids.clone();
    let (mut eng_single, _) = engine(1, 64);
    let expect1 = eng_single.generate_blocking(greedy_req(p1.clone(), 6, eos.clone())).unwrap();
    let expect2 = eng_single.generate_blocking(greedy_req(p2.clone(), 6, eos.clone())).unwrap();

    // Concurrent: both requests in flight, batched together.
    let out = Arc::new(parking_lot::Mutex::new(Vec::<(u64, String, usize)>::new()));
    for (i, p) in [p1.clone(), p2.clone()].into_iter().enumerate() {
        let sink_out = out.clone();
        let sink: octallm_engine::engine::EventSink = Box::new(move |ev| {
            if let octallm_engine::Event::Done { text, num_gen_tokens, .. } = ev {
                sink_out.lock().push((i as u64, text, num_gen_tokens));
            }
        });
        eng.add_request(greedy_req(p, 6, eos.clone()), sink).unwrap();
    }
    let mut steps = 0;
    while eng.has_work() && steps < 10_000 {
        eng.step().unwrap();
        steps += 1;
    }
    let results = out.lock().clone();
    assert_eq!(results.len(), 2, "both requests must finish");
    let r0 = results.iter().find(|r| r.0 == 0).unwrap();
    let r1 = results.iter().find(|r| r.0 == 1).unwrap();
    assert_eq!(r0.1, expect1.0, "batched seq 0 must match the single-sequence run");
    assert_eq!(r1.1, expect2.0, "batched seq 1 must match the single-sequence run");
    eprintln!("batched run matched single-sequence results in {steps} steps");
}

/// Validates that a large prefill chunk allocation works (workspace sizing, cache
/// layout) without running a full forward: the CUDA path uses the same sizing code.
#[test]
fn large_prefill_chunk_allocates() {
    if !root().join("models/tiny/model.safetensors").exists() {
        eprintln!("skipping");
        return;
    }
    let r = root();
    for chunk in [512usize, 4096] {
        let mut o = ModelLoadOptions::default();
        o.device = Device::Cpu;
        o.ple_device = PleDevice::Host;
        o.load = LoadOptions {
            model_dir: r.join("models/tiny"),
            quant: Quant::Bf16,
            ple_quant: None,
            ple_cache: None,
            max_batch_tokens: chunk,
            num_slots: 2,
            max_seq_len: 2048,
            kv_block_size: 16,
            num_blocks: 256,
            kv_bits: 8,
        kv_in_ram: false,
        disable_tc: false,
        tc_min_tokens: 64,
            verbose: false,
        };
        let (mut m, geom) = load_model(&o).expect("load");
        // tiny forward with a chunk-sized prefill (first `chunk` tokens capped by prompt)
        let n = chunk.min(2048);
        let ids: Vec<u32> = (0..n).map(|i| (40 + i as u32 * 7) % 248000).collect();
        m.reset_cache();
        m.reserve(0, n);
        let mut meta = octallm_engine::backend::TokenMeta::default();
        for p in 0..n as u32 {
            meta.seq_of_token.push(0);
            meta.pos_of_token.push(p);
            meta.slot_of_token.push(p);
            meta.kv_len_of_token.push(p + 1);
        }
        let pairs: Vec<(u32, u32)> = (0..n)
            .map(|p| {
                (
                    if p >= 2 { ids[p - 2] } else { geom.ple_eos_token },
                    if p >= 1 { ids[p - 1] } else { geom.ple_eos_token },
                )
            })
            .collect();
        if n >= 4096 {
            // CPU forward of 4096 tokens on the tiny model is too slow for CI; we
            // only validate allocation at that size.
            eprintln!("chunk {chunk}: allocated OK (forward skipped for speed)");
            continue;
        }
        m.forward(&meta, &ids, &pairs, &[n as u32 - 1]).expect("forward");
        let (v, _) = m.read_topk(1);
        assert!(v[0].is_finite(), "logits not finite");
        eprintln!("chunk {chunk}: forward OK, top1 = {}", v[0]);
    }
}

/// A cancelled request (client disconnected) must stop within a step and report
/// `Abort`, not keep generating.
#[test]
fn cancelled_request_stops() {
    if !root().join("models/tiny/model.safetensors").exists() {
        eprintln!("skipping");
        return;
    }
    let (mut eng, geom) = engine(2, 64);
    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let events = std::sync::Arc::new(parking_lot::Mutex::new(Vec::new()));
    let ev2 = events.clone();
    let sink: octallm_engine::engine::EventSink = Box::new(move |ev| ev2.lock().push(ev));
    let mut req = greedy_req(vec![40, 1183, 264, 1407], 64, geom.eos_token_ids.clone());
    req.cancel = Some(cancel.clone());
    eng.add_request(req, sink).unwrap();
    // one prefill step → one token generated
    eng.step().unwrap();
    let before = events.lock().len();
    cancel.store(true, std::sync::atomic::Ordering::Relaxed);
    let mut steps = 0;
    while eng.has_work() && steps < 100 {
        eng.step().unwrap();
        steps += 1;
    }
    assert!(!eng.has_work(), "cancelled request must not keep the engine busy");
    let evs = events.lock();
    let aborted = evs.iter().any(|e| matches!(e, octallm_engine::Event::Done { finish_reason, .. } if *finish_reason == octallm_engine::FinishReason::Abort));
    assert!(aborted, "expected a Done(Abort) event");
    eprintln!("cancelled after {before} events and {steps} step(s)");
}
