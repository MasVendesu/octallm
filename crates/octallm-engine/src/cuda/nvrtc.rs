//! NVRTC bindings: runtime compilation of the kernel sources.
//!
//! The engine normally ships **pre-compiled PTX** (see `kernels.rs`) so it runs
//! without any CUDA toolkit. If the embedded PTX cannot be loaded on the target
//! driver (e.g. an architecture that needs newer PTX-level features), we fall
//! back to compiling `kernels/all.cu` here. A `libnvrtc.so` is then required;
//! the pip wheels `nvidia-cuda-nvrtc-cu12` provide one.

use anyhow::{anyhow, bail, Result};
use libloading::Library;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::sync::Arc;

type Prog = *mut c_void;
type FnCreate = unsafe extern "C" fn(*mut Prog, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char) -> c_int;
type FnCompile = unsafe extern "C" fn(Prog, c_int, *const *const c_char) -> c_int;
type FnGetSize = unsafe extern "C" fn(Prog, *mut usize) -> c_int;
type FnGetLog = unsafe extern "C" fn(Prog, *mut c_char) -> c_int;
type FnGetPtx = unsafe extern "C" fn(Prog, *mut c_char) -> c_int;
type FnDestroy = unsafe extern "C" fn(*mut Prog) -> c_int;
type FnVersion = unsafe extern "C" fn(*mut c_int, *mut c_int) -> c_int;

pub struct Nvrtc {
    _lib: Library,
    create: FnCreate,
    compile: FnCompile,
    log_size: FnGetSize,
    log: FnGetLog,
    ptx_size: FnGetSize,
    ptx: FnGetPtx,
    destroy: FnDestroy,
    #[allow(dead_code)]
    version: FnVersion,
}

impl Nvrtc {
    pub fn load() -> Result<Arc<Nvrtc>> {
        let candidates = [
            "libnvrtc.so",
            "libnvrtc.so.13",
            "libnvrtc.so.12",
            "/tmp/nvrtc/nvidia/cuda_nvrtc/lib/libnvrtc.so.12",
        ];
        let mut last = anyhow!("libnvrtc not found");
        for cand in candidates {
            // SAFETY: stable C ABI, symbols verified below.
            let lib = match unsafe { Library::new(cand) } {
                Ok(l) => l,
                Err(e) => {
                    last = anyhow!("{cand}: {e}");
                    continue;
                }
            };
            macro_rules! sym {
                ($name:literal, $ty:ty) => {{
                    // SAFETY: symbol type matches the nvrtc ABI.
                    let f: $ty = unsafe { *lib.get(concat!($name, "\0").as_bytes())? };
                    f
                }};
            }
            let create = match unsafe { lib.get::<FnCreate>(b"nvrtcCreateProgram\0") } {
                Ok(f) => *f,
                Err(e) => {
                    last = anyhow!("nvrtcCreateProgram: {e}");
                    continue;
                }
            };
            let nv = Nvrtc {
                create,
                compile: sym!("nvrtcCompileProgram", FnCompile),
                log_size: sym!("nvrtcGetProgramLogSize", FnGetSize),
                log: sym!("nvrtcGetProgramLog", FnGetLog),
                ptx_size: sym!("nvrtcGetPTXSize", FnGetSize),
                ptx: sym!("nvrtcGetPTX", FnGetPtx),
                destroy: sym!("nvrtcDestroyProgram", FnDestroy),
                version: sym!("nvrtcVersion", FnVersion),
                _lib: lib,
            };
            return Ok(Arc::new(nv));
        }
        Err(last)
    }

    #[allow(dead_code)]
    pub fn version(&self) -> (i32, i32) {
        let (mut a, mut b) = (0i32, 0i32);
        // SAFETY: driver call with valid out-pointers.
        unsafe {
            let _ = (self.version)(&mut a, &mut b);
        }
        (a, b)
    }

    /// Compiles CUDA C to PTX for `compute_XX`.
    pub fn compile(&self, source: &str, arch: (i32, i32)) -> Result<String> {
        let src = CString::new(source)?;
        let name = CString::new("octallm_kernels.cu")?;
        let mut prog: Prog = std::ptr::null_mut();
        // SAFETY: all pointers are valid for the duration of the calls.
        unsafe {
            let res = (self.create)(
                &mut prog,
                src.as_ptr(),
                name.as_ptr(),
                0,
                std::ptr::null(),
                std::ptr::null(),
            );
            if res != 0 {
                bail!("nvrtcCreateProgram failed ({res})");
            }
            let opts = [
                format!("--gpu-architecture=compute_{}{}", arch.0, arch.1),
                "--std=c++17".to_string(),
                "-default-device".to_string(),
                "--use_fast_math".to_string(),
            ];
            let c_opts: Vec<CString> = opts.iter().map(|s| CString::new(s.as_str()).unwrap()).collect();
            let opt_ptrs: Vec<*const c_char> = c_opts.iter().map(|c| c.as_ptr()).collect();
            let res = (self.compile)(prog, opt_ptrs.len() as c_int, opt_ptrs.as_ptr());
            let log = self.program_log(prog);
            if res != 0 {
                let mut p = prog;
                (self.destroy)(&mut p);
                bail!("nvrtcCompileProgram failed: {log}");
            }
            let mut size = 0usize;
            if (self.ptx_size)(prog, &mut size) != 0 || size == 0 {
                bail!("nvrtcGetPTXSize failed: {log}");
            }
            let mut buf = vec![0u8; size];
            if (self.ptx)(prog, buf.as_mut_ptr() as *mut c_char) != 0 {
                bail!("nvrtcGetPTX failed: {log}");
            }
            let mut p = prog;
            (self.destroy)(&mut p);
            let ptx = CStr::from_ptr(buf.as_ptr() as *const c_char).to_string_lossy().to_string();
            Ok(ptx)
        }
    }

    fn program_log(&self, prog: Prog) -> String {
        unsafe {
            let mut size = 0usize;
            if (self.log_size)(prog, &mut size) != 0 || size == 0 {
                return String::new();
            }
            let mut buf = vec![0u8; size];
            if (self.log)(prog, buf.as_mut_ptr() as *mut c_char) != 0 {
                return String::new();
            }
            CStr::from_ptr(buf.as_ptr() as *const c_char).to_string_lossy().to_string()
        }
    }
}
