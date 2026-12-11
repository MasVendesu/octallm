//! Minimal, mmap-based safetensors reader with sharded-index support.

use anyhow::{anyhow, bail, Context, Result};
use memmap2::Mmap;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StDtype {
    F32,
    F16,
    BF16,
    F64,
    I64,
    I32,
    I16,
    I8,
    U8,
    Bool,
}

impl StDtype {
    pub fn from_str(s: &str) -> Result<Self> {
        Ok(match s {
            "F32" => StDtype::F32,
            "F16" => StDtype::F16,
            "BF16" => StDtype::BF16,
            "F64" => StDtype::F64,
            "I64" => StDtype::I64,
            "I32" => StDtype::I32,
            "I16" => StDtype::I16,
            "I8" => StDtype::I8,
            "U8" => StDtype::U8,
            "BOOL" => StDtype::Bool,
            other => bail!("unsupported safetensors dtype {other}"),
        })
    }

    pub fn size(self) -> usize {
        match self {
            StDtype::F32 | StDtype::I32 => 4,
            StDtype::F16 | StDtype::BF16 | StDtype::I16 => 2,
            StDtype::F64 | StDtype::I64 => 8,
            StDtype::I8 | StDtype::U8 | StDtype::Bool => 1,
        }
    }

    pub fn is_bf16(self) -> bool {
        self == StDtype::BF16
    }
}

#[derive(Debug, Clone, Deserialize)]
struct RawTensorInfo {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: (usize, usize),
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub dtype: StDtype,
    pub shape: Vec<usize>,
    /// Offset inside the file's data region (after the header).
    pub offset: usize,
    pub len: usize,
}

impl TensorInfo {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

struct StFile {
    path: PathBuf,
    mmap: Arc<Mmap>,
    data_start: usize,
    tensors: HashMap<String, TensorInfo>,
}

impl StFile {
    fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let mmap = Arc::new(unsafe { Mmap::map(&file) }.with_context(|| format!("mmap {}", path.display()))?);
        if mmap.len() < 8 {
            bail!("{}: too small to be safetensors", path.display());
        }
        let header_len = u64::from_le_bytes(mmap[..8].try_into().unwrap()) as usize;
        if 8 + header_len > mmap.len() || header_len > 256 << 20 {
            bail!("{}: invalid safetensors header length {header_len}", path.display());
        }
        let header: HashMap<String, serde_json::Value> =
            serde_json::from_slice(&mmap[8..8 + header_len])
                .with_context(|| format!("{}: invalid safetensors JSON header", path.display()))?;
        let data_start = 8 + header_len;
        let mut tensors = HashMap::new();
        for (name, v) in header {
            if name == "__metadata__" {
                continue;
            }
            let info: RawTensorInfo = serde_json::from_value(v)
                .with_context(|| format!("{}: bad tensor entry {name}", path.display()))?;
            let (start, end) = info.data_offsets;
            if end < start || data_start + end > mmap.len() {
                bail!("{}: tensor {name} out of range", path.display());
            }
            let dtype = StDtype::from_str(&info.dtype)?;
            let numel: usize = info.shape.iter().product();
            let expect = numel * dtype.size();
            if end - start != expect {
                bail!(
                    "{}: tensor {name} byte length {} != numel*dtype {} (shape {:?}, dtype {:?})",
                    path.display(),
                    end - start,
                    expect,
                    info.shape,
                    dtype
                );
            }
            tensors.insert(
                name,
                TensorInfo {
                    dtype,
                    shape: info.shape,
                    offset: start,
                    len: end - start,
                },
            );
        }
        Ok(StFile { path: path.to_path_buf(), mmap, data_start, tensors })
    }

    fn bytes<'a>(&'a self, info: &TensorInfo) -> &'a [u8] {
        &self.mmap[self.data_start + info.offset..self.data_start + info.offset + info.len]
    }
}

#[derive(Default)]
pub struct SafetensorsSet {
    files: Vec<StFile>,
    map: HashMap<String, (usize, TensorInfo)>,
}

impl SafetensorsSet {
    /// Opens either a single `model.safetensors` or a sharded index directory.
    pub fn open(dir: &Path) -> Result<Self> {
        let mut set = SafetensorsSet::default();
        let index_path = dir.join("model.safetensors.index.json");
        if index_path.exists() {
            #[derive(Deserialize)]
            struct Index {
                weight_map: HashMap<String, String>,
            }
            let idx: Index = serde_json::from_slice(&std::fs::read(&index_path)?)?;
            let mut shards: Vec<String> = idx.weight_map.values().cloned().collect();
            shards.sort();
            shards.dedup();
            let mut name_to_file = HashMap::new();
            for shard in &shards {
                let file_idx = set.files.len();
                let f = StFile::open(&dir.join(shard))?;
                for name in f.tensors.keys() {
                    name_to_file.insert(name.clone(), file_idx);
                }
                set.files.push(f);
            }
            for (name, shard) in idx.weight_map {
                let file_idx = set.files.iter().position(|f| {
                    f.path.file_name().and_then(|s| s.to_str()) == Some(shard.as_str())
                });
                let file_idx = file_idx.ok_or_else(|| anyhow!("shard {shard} not loaded"))?;
                let info = set.files[file_idx]
                    .tensors
                    .get(&name)
                    .cloned()
                    .ok_or_else(|| anyhow!("tensor {name} missing from {shard}"))?;
                set.map.insert(name, (file_idx, info));
            }
        } else {
            let mut found = false;
            let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
                .with_context(|| format!("reading dir {}", dir.display()))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("safetensors"))
                .collect();
            entries.sort();
            for path in entries {
                found = true;
                let file_idx = set.files.len();
                let f = StFile::open(&path)?;
                for (name, info) in &f.tensors {
                    set.map.insert(name.clone(), (file_idx, info.clone()));
                }
                set.files.push(f);
            }
            if !found {
                bail!("no .safetensors files in {}", dir.display());
            }
        }
        Ok(set)
    }

    pub fn contains(&self, name: &str) -> bool {
        self.map.contains_key(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.map.keys()
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn info(&self, name: &str) -> Result<&TensorInfo> {
        self.map.get(name).map(|(_, i)| i).ok_or_else(|| anyhow!("missing tensor {name}"))
    }

    /// Raw little-endian bytes of a tensor.
    pub fn bytes(&self, name: &str) -> Result<&[u8]> {
        let (fi, info) = self.map.get(name).ok_or_else(|| anyhow!("missing tensor {name}"))?;
        Ok(self.files[*fi].bytes(info))
    }

    pub fn shape(&self, name: &str) -> Result<&[usize]> {
        Ok(&self.info(name)?.shape)
    }

    pub fn dtype(&self, name: &str) -> Result<StDtype> {
        Ok(self.info(name)?.dtype)
    }

    /// Absolute byte offset of a tensor's data inside its shard file.
    pub fn tensor_abs_offset(&self, name: &str) -> Result<(usize, usize)> {
        let (fi, info) = self.map.get(name).ok_or_else(|| anyhow!("missing tensor {name}"))?;
        Ok((*fi, self.files[*fi].data_start + info.offset))
    }

    pub fn file_count(&self) -> usize {
        self.files.len()
    }

    /// Shared mmap of a shard file (cheap to clone).
    pub fn file_mmap(&self, idx: usize) -> Arc<Mmap> {
        self.files[idx].mmap.clone()
    }

    /// Decodes a tensor into f32. Only used for 1-D parameters and small tensors;
    /// large matrices are streamed as raw bytes into the quantizer.
    pub fn to_f32(&self, name: &str) -> Result<Vec<f32>> {
        use rayon::prelude::*;
        let info = self.info(name)?;
        let bytes = self.bytes(name)?;
        let n = info.numel();
        let mut out = vec![0f32; n];
        match info.dtype {
            StDtype::F32 => {
                out.copy_from_slice(bytemuck::cast_slice(bytes));
            }
            StDtype::BF16 => {
                let src = bytemuck::cast_slice::<u8, u16>(bytes);
                out.par_iter_mut()
                    .zip(src.par_iter())
                    .for_each(|(d, &b)| *d = bf16_to_f32(b));
            }
            StDtype::F16 => {
                let src = bytemuck::cast_slice::<u8, u16>(bytes);
                out.par_iter_mut()
                    .zip(src.par_iter())
                    .for_each(|(d, &b)| *d = f16_to_f32(b));
            }
            StDtype::I64 => {
                let src = bytemuck::cast_slice::<u8, i64>(bytes);
                out.par_iter_mut()
                    .zip(src.par_iter())
                    .for_each(|(d, &v)| *d = v as f32);
            }
            StDtype::I32 => {
                let src = bytemuck::cast_slice::<u8, i32>(bytes);
                out.par_iter_mut()
                    .zip(src.par_iter())
                    .for_each(|(d, &v)| *d = v as f32);
            }
            other => bail!("to_f32: unsupported dtype {other:?} for {name}"),
        }
        Ok(out)
    }

    pub fn to_i64(&self, name: &str) -> Result<Vec<i64>> {
        let info = self.info(name)?;
        let bytes = self.bytes(name)?;
        match info.dtype {
            StDtype::I64 => Ok(bytemuck::cast_slice::<u8, i64>(bytes).to_vec()),
            StDtype::I32 => Ok(bytemuck::cast_slice::<u8, i32>(bytes).iter().map(|&v| v as i64).collect()),
            other => bail!("to_i64: unsupported dtype {other:?} for {name}"),
        }
    }
}

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    half::f16::from_bits(bits).to_f32()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_roundtrip() {
        for v in [0.0f32, 1.0, -2.5, 1234.5678] {
            let bits = (v.to_bits() >> 16) as u16;
            assert_eq!(bf16_to_f32(bits), f32::from_bits((bits as u32) << 16));
        }
    }
}
