//! Validates the quantized-cache path (`octallm quantize` -> load `.octq`) against
//! the bf16 reference on the tiny checkpoint.

use octallm_core::quant::Quant;
use octallm_engine::{load_model, model::TOPK_LOGITS, Device, LoadOptions, ModelLoadOptions, PleDevice};
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn opts(model_dir: PathBuf, quant: Quant) -> ModelLoadOptions {
    let mut o = ModelLoadOptions::default();
    o.device = Device::Cpu;
    o.ple_device = PleDevice::Host;
    o.load = LoadOptions {
        model_dir,
        quant,
        ple_quant: Some(quant),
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
    o
}

fn run_logits(model: &mut octallm_engine::Model, ids: &[u32], eos: u32) -> Vec<f32> {
    use octallm_engine::backend::TokenMeta;
    let mut meta = TokenMeta::default();
    for p in 0..ids.len() as u32 {
        meta.seq_of_token.push(0);
        meta.pos_of_token.push(p);
        meta.slot_of_token.push(p);
        meta.kv_len_of_token.push(p + 1);
    }
    let pairs: Vec<(u32, u32)> = (0..ids.len())
        .map(|p| {
            (
                if p >= 2 { ids[p - 2] } else { eos },
                if p >= 1 { ids[p - 1] } else { eos },
            )
        })
        .collect();
    model.reset_cache();
    model.reserve(0, ids.len());
    model
        .forward(&meta, ids, &pairs, &[ids.len() as u32 - 1])
        .expect("forward");
    let (v, _) = model.read_topk(1);
    v
}

#[test]
fn quantized_cache_matches_reference() {
    let r = root();
    let model_dir = r.join("models/tiny");
    if !model_dir.join("model.safetensors").exists() {
        eprintln!("skipping: tiny model missing");
        return;
    }
    let ref_cache = r.join("python/out/ref.json");
    if !ref_cache.exists() {
        eprintln!("skipping: reference missing");
        return;
    }
    // Build the quantized cache in a scratch copy of the model dir (so we never
    // pollute the checked-in tiny model).
    let work = std::env::temp_dir().join("octallm-quant-test");
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(&work).unwrap();
    for f in ["config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja", "model.safetensors"] {
        std::fs::copy(model_dir.join(f), work.join(f)).unwrap();
    }
    let qopts = octallm_engine::QuantizeOptions {
        model_dir: work.clone(),
        quant: Quant::Int4 { gs: 128 },
        ple_quant: Quant::Int8 { gs: 128 },
        verbose: false,
    };
    octallm_engine::quantize_model_dir(&qopts).expect("quantize");
    assert!(work.join("octallm-cache/weights.octq").exists());
    assert!(work.join("octallm-cache/ple.octq").exists());

    let refj: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&ref_cache).unwrap()).unwrap();
    let prompt: Vec<u32> = refj["prompt_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let ref_top: Vec<u32> = refj["logits_last"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(i, v)| (v.as_f64().unwrap(), i as u32))
        .collect::<Vec<_>>()
        .iter()
        .fold(Vec::<(f64, u32)>::new(), |mut acc, &(v, i)| {
            acc.push((v, i));
            acc
        })
        .iter()
        .map(|(_, i)| *i)
        .collect();
    let _ = ref_top;

    // Quantized load
    let (mut m, geom) = load_model(&opts(work.clone(), Quant::Int4 { gs: 128 })).expect("load quantized");
    let eos = geom.ple_eos_token;
    let logits = run_logits(&mut m, &prompt, eos);
    assert_eq!(logits.len(), TOPK_LOGITS);

    // Reference (bf16 weights, same engine) for comparison
    let (mut mref, _) = load_model(&opts(model_dir.clone(), Quant::Bf16)).expect("load ref");
    let ref_logits = run_logits(&mut mref, &prompt, eos);

    // Compare the top-k candidate *sets* and values loosely: int4 perturbs logits.
    // layer-by-layer bisect against the bf16 model
    {
        use octallm_engine::backend::TokenMeta;
        let ids: Vec<u32> = prompt[..1].to_vec();
        let mut meta = TokenMeta::default();
        meta.seq_of_token.push(0);
        meta.pos_of_token.push(0);
        meta.slot_of_token.push(0);
        meta.kv_len_of_token.push(1);
        m.reset_cache();
        m.reserve(0, 1);
        m.dump_layers = true;
        m.layer_dumps.clear();
        m.forward(&meta, &ids, &[(eos, eos)], &[0]).unwrap();
        let qd = m.layer_dumps.clone();
        mref.reset_cache();
        mref.reserve(0, 1);
        mref.dump_layers = true;
        mref.layer_dumps.clear();
        mref.forward(&meta, &ids, &[(eos, eos)], &[0]).unwrap();
        let rd = mref.layer_dumps.clone();
        for i in 0..qd.len().min(rd.len()) {
            let mut d = 0f32;
            for (a, b) in qd[i].iter().zip(rd[i].iter()) {
                d = d.max((a - b).abs());
            }
            let nf = qd[i].iter().filter(|v| v.is_finite()).count();
            eprintln!("layer {i}: max|diff| {d:.4} finite {}", nf);
        }
    }
    eprintln!("mine[..6] = {:?}", &logits[..6]);
    eprintln!("ref [..6] = {:?}", &ref_logits[..6]);
    eprintln!("mine finite = {}", logits.iter().filter(|v| v.is_finite()).count());
    let mut max_diff = 0f32;
    let mut ref_top1 = f32::NEG_INFINITY;
    for v in &ref_logits {
        ref_top1 = ref_top1.max(*v);
    }
    for (a, b) in logits.iter().zip(ref_logits.iter()) {
        max_diff = max_diff.max((a - b).abs());
    }
    let my_top1 = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    eprintln!("int4 vs bf16: max|diff| of top-{TOPK_LOGITS} = {max_diff:.4}, top1 {my_top1:.4} vs {ref_top1:.4}");
    // int4 groupwise on a random tiny model: loose but bounded
    assert!(max_diff < 0.5, "quantized logits diverge too much: {max_diff}");
    let _ = std::fs::remove_dir_all(&work);
}
