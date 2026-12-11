//! Minimal hand-written safetensors writer.
//!
//! Layout: `[u64 LE header_len][header JSON, space-padded to 8-byte alignment][data]`.
//! Every tensor is written contiguously in little-endian order; `data_offsets`
//! are relative to the start of the data section.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use serde_json::{json, Map, Value};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DType {
    Bf16,
    I64,
}

impl DType {
    pub fn name(self) -> &'static str {
        match self {
            DType::Bf16 => "BF16",
            DType::I64 => "I64",
        }
    }

    pub fn element_size(self) -> usize {
        match self {
            DType::Bf16 => 2,
            DType::I64 => 8,
        }
    }
}

/// One tensor, already serialised into little-endian bytes.
pub struct Tensor {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

impl Tensor {
    pub fn new(name: impl Into<String>, dtype: DType, shape: Vec<usize>, data: Vec<u8>) -> Self {
        let t = Self {
            name: name.into(),
            dtype,
            shape,
            data,
        };
        let numel: usize = t.shape.iter().product();
        assert_eq!(
            numel * dtype.element_size(),
            t.data.len(),
            "tensor {}: {} elements x {} bytes != {} data bytes",
            t.name,
            numel,
            dtype.element_size(),
            t.data.len()
        );
        t
    }

    pub fn nbytes(&self) -> usize {
        self.data.len()
    }
}

pub struct Safetensors {
    pub tensors: Vec<Tensor>,
}

impl Safetensors {
    pub fn new() -> Self {
        Self { tensors: Vec::new() }
    }

    pub fn push(&mut self, tensor: Tensor) {
        self.tensors.push(tensor);
    }

    pub fn data_bytes(&self) -> usize {
        self.tensors.iter().map(Tensor::nbytes).sum()
    }

    /// Serialise to `path`, returning the total file size in bytes.
    pub fn write(&self, path: &Path) -> std::io::Result<u64> {
        // Deterministic ordering by tensor name (serde_json::Map is a BTreeMap).
        let mut header = Map::new();
        let mut metadata = Map::new();
        metadata.insert("format".to_string(), Value::String("pt".to_string()));
        header.insert("__metadata__".to_string(), Value::Object(metadata));

        let mut offset: usize = 0;
        for tensor in &self.tensors {
            let mut entry = Map::new();
            entry.insert("dtype".to_string(), Value::String(tensor.dtype.name().to_string()));
            entry.insert(
                "shape".to_string(),
                Value::Array(tensor.shape.iter().map(|&d| json!(d)).collect()),
            );
            entry.insert(
                "data_offsets".to_string(),
                json!([offset, offset + tensor.data.len()]),
            );
            if header.insert(tensor.name.clone(), Value::Object(entry)).is_some() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("duplicate tensor name {}", tensor.name),
                ));
            }
            offset += tensor.data.len();
        }

        let mut json = serde_json::to_string(&Value::Object(header))?;
        // Pad the header so that the data section starts 8-byte aligned.
        while (json.len() + 8) % 8 != 0 {
            json.push(' ');
        }

        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        writer.write_all(&(json.len() as u64).to_le_bytes())?;
        writer.write_all(json.as_bytes())?;
        for tensor in &self.tensors {
            writer.write_all(&tensor.data)?;
        }
        writer.flush()?;
        Ok(8 + json.len() as u64 + self.data_bytes() as u64)
    }
}

impl Default for Safetensors {
    fn default() -> Self {
        Self::new()
    }
}
