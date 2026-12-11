//! Shared types for the octallm inference engine.

pub mod chat_template;
pub mod config;
pub mod quant;
pub mod safetensors;
pub mod sampling;
pub mod tokenizer;

use std::ops::Deref;
use std::sync::Arc;

/// Bytes of a (possibly huge) weight table: either owned or memory-mapped.
#[derive(Clone)]
pub enum TableBytes {
    Owned(Arc<Vec<u8>>),
    Mapped(Arc<memmap2::Mmap>),
}

impl TableBytes {
    pub fn from_file(path: &std::path::Path) -> anyhow::Result<Self> {
        let file = std::fs::File::open(path)?;
        let map = unsafe { memmap2::Mmap::map(&file)? };
        Ok(TableBytes::Mapped(Arc::new(map)))
    }
    pub fn len(&self) -> usize {
        self.deref().len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Deref for TableBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            TableBytes::Owned(v) => v.as_slice(),
            TableBytes::Mapped(m) => m.as_ref(),
        }
    }
}
