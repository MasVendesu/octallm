//! Tokenizer wrapper (HF `tokenizers` JSON format).

use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};

pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
    pub eos_ids: Vec<u32>,
    pub bos_id: Option<u32>,
    pub vocab_size: usize,
    pub path: PathBuf,
}

impl Tokenizer {
    /// Loads `tokenizer.json` (or `tokenizer-compat/tokenizer.json`).
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let mut candidates = vec![dir.join("tokenizer.json")];
        candidates.push(dir.join("tokenizer-compat/tokenizer.json"));
        let path = candidates
            .into_iter()
            .find(|p| p.exists())
            .ok_or_else(|| anyhow::anyhow!("no tokenizer.json found in {}", dir.display()))?;
        let inner = tokenizers::Tokenizer::from_file(&path)
            .map_err(|e| anyhow::anyhow!("loading {}: {e}", path.display()))?;
        let vocab_size = inner.get_vocab_size(true);
        let mut t = Tokenizer { inner, eos_ids: Vec::new(), bos_id: None, vocab_size, path };
        // Special-token ids come from the config, but resolve names defensively.
        t.eos_ids = ["<|im_end|>", "<|endoftext|>"]
            .iter()
            .filter_map(|s| t.token_id(s))
            .collect();
        t.bos_id = t.token_id("<|endoftext|>");
        Ok(t)
    }

    pub fn set_special(&mut self, eos: Vec<u32>, bos: Option<u32>) {
        if !eos.is_empty() {
            self.eos_ids = eos;
        }
        if bos.is_some() {
            self.bos_id = bos;
        }
    }

    pub fn token_id(&self, s: &str) -> Option<u32> {
        self.inner.token_to_id(s)
    }

    pub fn token_str(&self, id: u32) -> Option<String> {
        self.inner.id_to_token(id)
    }

    pub fn encode(&self, text: &str, add_special: bool) -> Result<Vec<u32>> {
        let enc = self
            .inner
            .encode(text, add_special)
            .map_err(|e| anyhow::anyhow!("tokenize: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        self.inner.decode(ids, skip_special).unwrap_or_default()
    }

    /// Decodes incrementally, returning the new suffix of the decoded text.
    pub fn decode_delta(&self, all_generated: &[u32], prev_text: &str) -> (String, String) {
        let text = self.decode(all_generated, true);
        if text.len() >= prev_text.len() && text.starts_with(prev_text) {
            (text[prev_text.len()..].to_string(), text)
        } else {
            // BPE boundary re-write: emit the whole thing again
            (text.clone(), text)
        }
    }
}

/// Applies a byte-level sanity check to make sure the tokenizer matches the model.
pub fn check_vocab(tokenizer: &Tokenizer, model_vocab: usize) -> Result<()> {
    if tokenizer.vocab_size > model_vocab {
        bail!(
            "tokenizer vocab {} exceeds model vocab {} ({})",
            tokenizer.vocab_size,
            model_vocab,
            tokenizer.path.display()
        );
    }
    Ok(())
}

pub fn load(dir: &Path) -> Result<Tokenizer> {
    Tokenizer::from_dir(dir).with_context(|| format!("loading tokenizer from {}", dir.display()))
}
