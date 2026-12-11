//! CUDA kernel packaging: pre-compiled PTX (embedded, no toolkit needed) with an
//! NVRTC fallback for architectures the embedded PTX cannot serve.

pub const SOURCE: &str = include_str!("kernels/all.cu");

/// PTX for compute capability 8.6 (Ampere: A10/A40/3090/4090)
pub const PTX_SM86: &[u8] = include_bytes!("kernels/all_sm86.ptx");
/// PTX for compute capability 9.0 (Hopper: H100/H200)
pub const PTX_SM90: &[u8] = include_bytes!("kernels/all_sm90.ptx");
/// PTX for compute capability 12.0 (Blackwell: RTX PRO 6000, B-series)
pub const PTX_SM120: &[u8] = include_bytes!("kernels/all_sm120.ptx");

/// Picks the best embedded PTX image for a device compute capability.
pub fn embedded_ptx(cc_major: i32, cc_minor: i32) -> &'static [u8] {
    let arch = cc_major * 10 + cc_minor;
    if arch >= 120 {
        PTX_SM120
    } else if arch >= 90 {
        PTX_SM90
    } else {
        PTX_SM86
    }
}

/// Compiles the kernel source at runtime (requires libnvrtc).
pub fn compile_with_nvrtc(cc_major: i32, cc_minor: i32) -> anyhow::Result<String> {
    let nvrtc = crate::cuda::nvrtc::Nvrtc::load()?;
    nvrtc.compile(SOURCE, (cc_major, cc_minor))
}
