//! Qwen4-MoE inference engine: model graph, backends, scheduler.

pub mod backend;
pub mod cpu;
pub mod engine;
pub mod load;
pub mod loader;
pub mod model;
pub use model::{TOPK_LOGITS};
#[cfg(feature = "cuda")]
pub mod cuda;

pub use backend::{Backend, CacheLayout, DType, ModelDims, SampleParams, TokenMeta};
pub use engine::{Engine, EngineConfig, Event, FinishReason, GenerateRequest, Metrics};
pub use loader::{LoadOptions, Weights};
pub use load::{cache_dir, load_model, quantize_model_dir, Device, ModelLoadOptions, PleDevice, QuantizeOptions};
pub use model::Model;
