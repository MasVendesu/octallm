//! Minimal, dependency-free CUDA **driver API** bindings, loaded at runtime.
//!
//! We deliberately avoid `cudarc`/`cust`: the driver API surface we need is
//! small, stable and versioned (`cuMemAlloc_v2`, ...), and loading `libcuda.so.1`
//! at runtime means the engine binary builds on machines without any CUDA
//! installation (CI, CI-like containers, CPU-only dev boxes).
//!
//! Kernels are shipped as pre-compiled PTX and JIT-compiled by the driver at
//! module load time (`cuModuleLoadDataEx`), so no CUDA toolkit is required on the
//! target machine either. See `nvrtc.rs` for the runtime-compile fallback.

use anyhow::{anyhow, bail, Result};
use libloading::Library;
use std::ffi::c_void;
use std::os::raw::{c_char, c_int, c_uint, c_ulonglong};
use std::sync::Arc;

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUdeviceptr = c_ulonglong;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;

pub const CU_SUCCESS: CUresult = 0;
pub const CUDA_MEMCPY_HOST_TO_DEVICE: c_int = 1;
pub const CUDA_MEMCPY_DEVICE_TO_HOST: c_int = 2;
pub const CUDA_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;
pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: c_int = 97;
pub const CU_EVENT_DEFAULT: c_uint = 0;
/// `cuMemHostAlloc` flags: page-locked and mapped into the device address space.
pub const CU_MEMHOSTALLOC_PORTABLE: c_uint = 0x01;
pub const CU_MEMHOSTALLOC_DEVICEMAP: c_uint = 0x02;

/// One launch argument; we keep the typed value alive in a `KernelArg`.
#[derive(Clone, Copy)]
pub enum Arg {
    U32(u32),
    I32(i32),
    U64(u64),
    F32(f32),
    Ptr(CUdeviceptr),
}

impl Arg {
    fn as_bytes(&self) -> [u8; 8] {
        match self {
            Arg::U32(v) => (*v as u64).to_le_bytes(),
            Arg::I32(v) => (*v as u64).to_le_bytes(),
            Arg::U64(v) => v.to_le_bytes(),
            Arg::F32(v) => (v.to_bits() as u64).to_le_bytes(),
            Arg::Ptr(p) => p.to_le_bytes(),
        }
    }
}

type FnCuInit = unsafe extern "C" fn(c_uint) -> CUresult;
type FnCuDeviceGetCount = unsafe extern "C" fn(*mut c_int) -> CUresult;
type FnCuDeviceGet = unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult;
type FnCuDeviceGetName = unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult;
type FnCuDeviceGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> CUresult;
type FnCuDevicePrimaryCtxRetain = unsafe extern "C" fn(*mut CUcontext, CUdevice) -> CUresult;
type FnCuCtxSetCurrent = unsafe extern "C" fn(CUcontext) -> CUresult;
type FnCuMemAlloc = unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult;
type FnCuMemFree = unsafe extern "C" fn(CUdeviceptr) -> CUresult;
type FnCuMemGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> CUresult;
type FnCuMemcpyHtoD = unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult;
type FnCuMemcpyDtoH = unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult;
type FnCuMemcpyDtoD = unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize) -> CUresult;
type FnCuMemsetD8 = unsafe extern "C" fn(CUdeviceptr, u8, usize) -> CUresult;
type FnCuMemHostAlloc = unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CUresult;
type FnCuMemHostGetDevicePointer = unsafe extern "C" fn(*mut CUdeviceptr, *mut c_void, c_uint) -> CUresult;
type FnCuMemFreeHost = unsafe extern "C" fn(*mut c_void) -> CUresult;
type FnCuMemsetD32 = unsafe extern "C" fn(CUdeviceptr, c_uint, usize) -> CUresult;
type FnCuModuleLoadDataEx =
    unsafe extern "C" fn(*mut CUmodule, *const c_void, c_uint, *mut c_int, *mut *mut c_void) -> CUresult;
type FnCuModuleGetFunction =
    unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult;
type FnCuModuleUnload = unsafe extern "C" fn(CUmodule) -> CUresult;
type FnCuFuncSetAttribute = unsafe extern "C" fn(CUfunction, c_int, c_int) -> CUresult;
type FnCuLaunchKernel = unsafe extern "C" fn(
    CUfunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    CUstream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CUresult;
type FnCuStreamCreate = unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult;
type FnCuStreamSynchronize = unsafe extern "C" fn(CUstream) -> CUresult;
type FnCuEventCreate = unsafe extern "C" fn(*mut CUevent, c_uint) -> CUresult;
type FnCuEventRecord = unsafe extern "C" fn(CUevent, CUstream) -> CUresult;
type FnCuEventSynchronize = unsafe extern "C" fn(CUevent) -> CUresult;
type FnCuEventElapsedTime = unsafe extern "C" fn(*mut f32, CUevent, CUevent) -> CUresult;
type FnCuGetErrorString = unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult;

#[allow(non_snake_case)]
pub struct Driver {
    _lib: Library,
    pub cuInit: FnCuInit,
    pub cuDeviceGetCount: FnCuDeviceGetCount,
    pub cuDeviceGet: FnCuDeviceGet,
    pub cuDeviceGetName: FnCuDeviceGetName,
    pub cuDeviceGetAttribute: FnCuDeviceGetAttribute,
    pub cuDevicePrimaryCtxRetain: FnCuDevicePrimaryCtxRetain,
    pub cuCtxSetCurrent: FnCuCtxSetCurrent,
    pub cuMemAlloc: FnCuMemAlloc,
    pub cuMemFree: FnCuMemFree,
    pub cuMemGetInfo: FnCuMemGetInfo,
    pub cuMemcpyHtoD: FnCuMemcpyHtoD,
    pub cuMemcpyDtoH: FnCuMemcpyDtoH,
    pub cuMemcpyDtoD: FnCuMemcpyDtoD,
    pub cuMemsetD8: FnCuMemsetD8,
    pub cuMemHostAlloc: FnCuMemHostAlloc,
    pub cuMemHostGetDevicePointer: FnCuMemHostGetDevicePointer,
    pub cuMemFreeHost: FnCuMemFreeHost,
    pub cuMemsetD32: FnCuMemsetD32,
    pub cuModuleLoadDataEx: FnCuModuleLoadDataEx,
    pub cuModuleGetFunction: FnCuModuleGetFunction,
    pub cuModuleUnload: FnCuModuleUnload,
    pub cuFuncSetAttribute: FnCuFuncSetAttribute,
    pub cuLaunchKernel: FnCuLaunchKernel,
    pub cuStreamCreate: FnCuStreamCreate,
    pub cuStreamSynchronize: FnCuStreamSynchronize,
    pub cuEventCreate: FnCuEventCreate,
    pub cuEventRecord: FnCuEventRecord,
    pub cuEventSynchronize: FnCuEventSynchronize,
    pub cuEventElapsedTime: FnCuEventElapsedTime,
    pub cuGetErrorString: FnCuGetErrorString,
}

impl Driver {
    pub fn load() -> Result<Arc<Driver>> {
        // Try the common SONAMEs, then the pip-wheel layout.
        let candidates = [
            "libcuda.so.1",
            "libcuda.so",
            "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
            "/usr/lib64/libcuda.so.1",
        ];
        let mut last_err = anyhow!("libcuda not found");
        for cand in candidates {
            // SAFETY: the driver API is a stable C ABI; we check every symbol below.
            let lib = match unsafe { Library::new(cand) } {
                Ok(l) => l,
                Err(e) => {
                    last_err = anyhow!("{cand}: {e}");
                    continue;
                }
            };
            match Self::from_lib(lib) {
                Ok(d) => return Ok(Arc::new(d)),
                Err(e) => last_err = e,
            }
        }
        let _ = last_err;
        Err(anyhow!(
            "no NVIDIA CUDA driver found (looked for libcuda.so.1); install the driver or use --device cpu"
        ))
    }

    fn from_lib(lib: Library) -> Result<Driver> {
        macro_rules! sym {
            ($name:literal, $ty:ty) => {{
                // SAFETY: symbol type matches the CUDA driver ABI for this version suffix.
                let f: $ty = unsafe {
                    *lib.get(concat!($name, "\0").as_bytes())
                        .map_err(|e| anyhow!("missing symbol {}: {e}", $name))?
                };
                f
            }};
        }
        let d = Driver {
            cuInit: sym!("cuInit", FnCuInit),
            cuDeviceGetCount: sym!("cuDeviceGetCount", FnCuDeviceGetCount),
            cuDeviceGet: sym!("cuDeviceGet", FnCuDeviceGet),
            cuDeviceGetName: sym!("cuDeviceGetName", FnCuDeviceGetName),
            cuDeviceGetAttribute: sym!("cuDeviceGetAttribute", FnCuDeviceGetAttribute),
            cuDevicePrimaryCtxRetain: sym!("cuDevicePrimaryCtxRetain", FnCuDevicePrimaryCtxRetain),
            cuCtxSetCurrent: sym!("cuCtxSetCurrent", FnCuCtxSetCurrent),
            cuMemAlloc: sym!("cuMemAlloc_v2", FnCuMemAlloc),
            cuMemFree: sym!("cuMemFree_v2", FnCuMemFree),
            cuMemGetInfo: sym!("cuMemGetInfo_v2", FnCuMemGetInfo),
            cuMemcpyHtoD: sym!("cuMemcpyHtoD_v2", FnCuMemcpyHtoD),
            cuMemcpyDtoH: sym!("cuMemcpyDtoH_v2", FnCuMemcpyDtoH),
            cuMemcpyDtoD: sym!("cuMemcpyDtoD_v2", FnCuMemcpyDtoD),
            cuMemsetD8: sym!("cuMemsetD8_v2", FnCuMemsetD8),
            cuMemHostAlloc: sym!("cuMemHostAlloc", FnCuMemHostAlloc),
            cuMemHostGetDevicePointer: sym!("cuMemHostGetDevicePointer_v2", FnCuMemHostGetDevicePointer),
            cuMemFreeHost: sym!("cuMemFreeHost", FnCuMemFreeHost),
            cuMemsetD32: sym!("cuMemsetD32_v2", FnCuMemsetD32),
            cuModuleLoadDataEx: sym!("cuModuleLoadDataEx", FnCuModuleLoadDataEx),
            cuModuleGetFunction: sym!("cuModuleGetFunction", FnCuModuleGetFunction),
            cuModuleUnload: sym!("cuModuleUnload", FnCuModuleUnload),
            cuFuncSetAttribute: sym!("cuFuncSetAttribute", FnCuFuncSetAttribute),
            cuLaunchKernel: sym!("cuLaunchKernel", FnCuLaunchKernel),
            cuStreamCreate: sym!("cuStreamCreate", FnCuStreamCreate),
            cuStreamSynchronize: sym!("cuStreamSynchronize", FnCuStreamSynchronize),
            cuEventCreate: sym!("cuEventCreate", FnCuEventCreate),
            cuEventRecord: sym!("cuEventRecord", FnCuEventRecord),
            cuEventSynchronize: sym!("cuEventSynchronize", FnCuEventSynchronize),
            cuEventElapsedTime: sym!("cuEventElapsedTime", FnCuEventElapsedTime),
            cuGetErrorString: sym!("cuGetErrorString", FnCuGetErrorString),
            _lib: lib,
        };
        Ok(d)
    }
}

pub struct Device {
    pub driver: Arc<Driver>,
    pub index: usize,
    pub ctx: CUcontext,
    pub name: String,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub sm_count: i32,
    pub smem_per_block_optin: i32,
    pub total_mem: usize,
}

impl Device {
    pub fn open(index: usize) -> Result<Device> {
        let driver = Driver::load()?;
        // SAFETY: standard driver calls with valid out-pointers.
        unsafe {
            let mut n = 0i32;
            ck(&driver, (driver.cuInit)(0), "cuInit")?;
            ck(&driver, (driver.cuDeviceGetCount)(&mut n), "cuDeviceGetCount")?;
            if n == 0 {
                bail!("no CUDA devices found");
            }
            if index >= n as usize {
                bail!("cuda device {index} out of range (found {n})");
            }
            let mut dev: CUdevice = 0;
            ck(&driver, (driver.cuDeviceGet)(&mut dev, index as c_int), "cuDeviceGet")?;
            let mut name = [0i8; 256];
            ck(&driver, (driver.cuDeviceGetName)(name.as_mut_ptr(), 256, dev), "cuDeviceGetName")?;
            let name = std::ffi::CStr::from_ptr(name.as_ptr()).to_string_lossy().to_string();
            let mut cc_major = 0i32;
            let mut cc_minor = 0i32;
            let mut sm_count = 0i32;
            let mut smem = 0i32;
            (driver.cuDeviceGetAttribute)(
                &mut cc_major,
                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                dev,
            );
            (driver.cuDeviceGetAttribute)(
                &mut cc_minor,
                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                dev,
            );
            (driver.cuDeviceGetAttribute)(&mut sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
            (driver.cuDeviceGetAttribute)(
                &mut smem,
                CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
                dev,
            );
            let mut ctx: CUcontext = std::ptr::null_mut();
            ck(&driver, (driver.cuDevicePrimaryCtxRetain)(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
            ck(&driver, (driver.cuCtxSetCurrent)(ctx), "cuCtxSetCurrent")?;
            let mut free = 0usize;
            let mut total = 0usize;
            ck(&driver, (driver.cuMemGetInfo)(&mut free, &mut total), "cuMemGetInfo")?;
            Ok(Device {
                driver,
                index,
                ctx,
                name,
                cc_major,
                cc_minor,
                sm_count,
                smem_per_block_optin: smem,
                total_mem: total,
            })
        }
    }

    pub fn free_mem(&self) -> Result<usize> {
        let mut free = 0usize;
        let mut total = 0usize;
        // SAFETY: driver call with valid out-pointers.
        unsafe {
            ck(&self.driver, (self.driver.cuMemGetInfo)(&mut free, &mut total), "cuMemGetInfo")?;
        }
        Ok(free)
    }

    pub fn alloc(&self, bytes: usize) -> Result<CUdeviceptr> {
        let mut p: CUdeviceptr = 0;
        // SAFETY: driver call; `bytes` is a plain size.
        unsafe {
            ck(&self.driver, (self.driver.cuMemAlloc)(&mut p, bytes.max(8)), "cuMemAlloc")?;
        }
        Ok(p)
    }

    pub fn free(&self, p: CUdeviceptr) {
        if p != 0 {
            // SAFETY: pointer came from cuMemAlloc.
            unsafe {
                let _ = (self.driver.cuMemFree)(p);
            }
        }
    }

    /// Page-locked host memory mapped into the device address space: kernels can
    /// read/write it directly over PCIe. Used for the KV cache when it does not fit
    /// in VRAM ("the shortfall comes from RAM").
    pub fn alloc_host(&self, bytes: usize) -> Result<(CUdeviceptr, *mut c_void)> {
        let mut host: *mut c_void = std::ptr::null_mut();
        // SAFETY: driver call with a valid out-pointer.
        unsafe {
            ck(
                &self.driver,
                (self.driver.cuMemHostAlloc)(
                    &mut host,
                    bytes.max(4096),
                    CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP,
                ),
                "cuMemHostAlloc",
            )?;
            let mut dev: CUdeviceptr = 0;
            ck(
                &self.driver,
                (self.driver.cuMemHostGetDevicePointer)(&mut dev, host, 0),
                "cuMemHostGetDevicePointer",
            )?;
            Ok((dev, host))
        }
    }

    pub fn free_host(&self, host: *mut c_void) {
        if !host.is_null() {
            // SAFETY: pointer came from cuMemHostAlloc.
            unsafe {
                let _ = (self.driver.cuMemFreeHost)(host);
            }
        }
    }

    pub fn upload(&self, dst: CUdeviceptr, src: &[u8]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        // SAFETY: dst has at least src.len() bytes (caller contract), src is valid.
        unsafe {
            ck(
                &self.driver,
                (self.driver.cuMemcpyHtoD)(dst, src.as_ptr() as *const c_void, src.len()),
                "cuMemcpyHtoD",
            )
        }
    }

    pub fn upload_at(&self, dst: CUdeviceptr, byte_off: usize, src: &[u8]) -> Result<()> {
        self.upload(dst + byte_off as CUdeviceptr, src)
    }

    pub fn download(&self, src: CUdeviceptr, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        // SAFETY: src has at least dst.len() bytes (caller contract).
        unsafe {
            ck(
                &self.driver,
                (self.driver.cuMemcpyDtoH)(dst.as_mut_ptr() as *mut c_void, src, dst.len()),
                "cuMemcpyDtoH",
            )
        }
    }

    pub fn copy_d2d(&self, src: CUdeviceptr, dst: CUdeviceptr, bytes: usize) -> Result<()> {
        // SAFETY: driver memcpy with caller-provided valid ranges.
        unsafe {
            ck(&self.driver, (self.driver.cuMemcpyDtoD)(dst, src, bytes), "cuMemcpyDtoD")
        }
    }

    pub fn memset_zero(&self, dst: CUdeviceptr, bytes: usize) -> Result<()> {
        // SAFETY: driver call.
        unsafe { ck(&self.driver, (self.driver.cuMemsetD8)(dst, 0, bytes), "cuMemsetD8") }
    }
}

pub struct Module {
    pub driver: Arc<Driver>,
    pub module: CUmodule,
    functions: parking_lot::Mutex<std::collections::HashMap<String, CUfunction>>,
}

impl Module {
    pub fn load(dev: &Device, image: &[u8]) -> Result<Module> {
        let mut module: CUmodule = std::ptr::null_mut();
        // The driver expects a NUL-terminated image when the input is PTX, and
        // `numOptions` must be 0 (passing an option without values is an error).
        let mut image_nul = image.to_vec();
        image_nul.push(0);
        // SAFETY: image_nul is a valid PTX/cubin buffer kept alive for the call.
        let res = unsafe {
            (dev.driver.cuModuleLoadDataEx)(
                &mut module,
                image_nul.as_ptr() as *const c_void,
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        ck(&dev.driver, res, "cuModuleLoadDataEx")?;
        Ok(Module {
            driver: dev.driver.clone(),
            module,
            functions: parking_lot::Mutex::new(Default::default()),
        })
    }

    pub fn func(&self, name: &str) -> Result<CUfunction> {
        if let Some(f) = self.functions.lock().get(name) {
            return Ok(*f);
        }
        let cname = std::ffi::CString::new(name)?;
        let mut f: CUfunction = std::ptr::null_mut();
        // SAFETY: module is loaded, name is NUL-terminated.
        unsafe { ck(&self.driver, (self.driver.cuModuleGetFunction)(&mut f, self.module, cname.as_ptr()), "cuModuleGetFunction")? };
        self.functions.lock().insert(name.to_string(), f);
        Ok(f)
    }

    /// Enable up to `bytes` of dynamic shared memory for a kernel.
    pub fn set_smem(&self, name: &str, bytes: usize) -> Result<()> {
        let f = self.func(name)?;
        // SAFETY: f is a valid function handle.
        unsafe {
            ck(
                &self.driver,
                (self.driver.cuFuncSetAttribute)(
                    f,
                    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    bytes as c_int,
                ),
                "cuFuncSetAttribute",
            )
        }
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        if !self.module.is_null() {
            // SAFETY: module is loaded.
            unsafe {
                let _ = (self.driver.cuModuleUnload)(self.module);
            }
        }
    }
}

/// True when the per-kernel timing mode is enabled (cached).
fn launch_stats() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static STATE: AtomicU8 = AtomicU8::new(2);
    match STATE.load(Ordering::Relaxed) {
        2 => {
            let on = std::env::var("OCTALLM_LAUNCH_STATS").is_ok();
            STATE.store(on as u8, Ordering::Relaxed);
            on
        }
        v => v == 1,
    }
}

fn time_each_launch() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static STATE: AtomicU8 = AtomicU8::new(2);
    match STATE.load(Ordering::Relaxed) {
        2 => {
            let on = std::env::var("OCTALLM_TIME_EACH").is_ok();
            STATE.store(on as u8, Ordering::Relaxed);
            on
        }
        v => v == 1,
    }
}

/// True when the debug single-step mode is enabled (cached).
fn sync_each_launch() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static STATE: AtomicU8 = AtomicU8::new(2);
    match STATE.load(Ordering::Relaxed) {
        2 => {
            let on = std::env::var("OCTALLM_SYNC_EACH").is_ok();
            STATE.store(on as u8, Ordering::Relaxed);
            on
        }
        v => v == 1,
    }
}

pub struct Stream {
    pub driver: Arc<Driver>,
    pub stream: CUstream,
}

impl Stream {
    pub fn new(dev: &Device) -> Result<Stream> {
        let mut s: CUstream = std::ptr::null_mut();
        // SAFETY: driver call.
        unsafe { ck(&dev.driver, (dev.driver.cuStreamCreate)(&mut s, 0), "cuStreamCreate")? };
        Ok(Stream { driver: dev.driver.clone(), stream: s })
    }
    pub fn sync(&self) -> Result<()> {
        // SAFETY: stream is valid.
        unsafe { ck(&self.driver, (self.driver.cuStreamSynchronize)(self.stream), "cuStreamSynchronize") }
    }
    pub fn elapsed(&self) -> Result<f32> {
        let mut e0: CUevent = std::ptr::null_mut();
        let mut e1: CUevent = std::ptr::null_mut();
        // SAFETY: driver calls with valid out-pointers.
        unsafe {
            ck(&self.driver, (self.driver.cuEventCreate)(&mut e0, CU_EVENT_DEFAULT), "cuEventCreate")?;
            ck(&self.driver, (self.driver.cuEventCreate)(&mut e1, CU_EVENT_DEFAULT), "cuEventCreate")?;
            ck(&self.driver, (self.driver.cuEventRecord)(e0, self.stream), "cuEventRecord")?;
            ck(&self.driver, (self.driver.cuEventSynchronize)(e0), "cuEventSynchronize")?;
            ck(&self.driver, (self.driver.cuEventRecord)(e1, self.stream), "cuEventRecord")?;
            ck(&self.driver, (self.driver.cuEventSynchronize)(e1), "cuEventSynchronize")?;
            let mut ms = 0f32;
            ck(&self.driver, (self.driver.cuEventElapsedTime)(&mut ms, e0, e1), "cuEventElapsedTime")?;
            Ok(ms)
        }
    }

    /// Launches `name` on this stream.
    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        module: &Module,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem: usize,
        args: &[Arg],
    ) -> Result<()> {
        let t_host = std::time::Instant::now();
        let f = module.func(name)?;
        let mut raw = args.iter().map(|a| a.as_bytes()).collect::<Vec<_>>();
        let mut ptrs: Vec<*mut c_void> = raw
            .iter_mut()
            .map(|b| b.as_mut_ptr() as *mut c_void)
            .collect();
        // SAFETY: argument pointers outlive the call; grid/block sizes are caller-checked.
        let launch_res = unsafe {
            ck(
                &self.driver,
                (self.driver.cuLaunchKernel)(
                    f,
                    grid.0.max(1),
                    grid.1.max(1),
                    grid.2.max(1),
                    block.0.max(1),
                    block.1.max(1),
                    block.2.max(1),
                    smem as c_uint,
                    self.stream,
                    ptrs.as_mut_ptr(),
                    std::ptr::null_mut(),
                ),
                name,
            )
        };
        if let Err(e) = &launch_res {
            tracing::error!("launch {name} failed: {e:#}");
        }
        if launch_stats() {
            use std::sync::atomic::{AtomicU64, Ordering};
            static COUNT: AtomicU64 = AtomicU64::new(0);
            static NANOS: AtomicU64 = AtomicU64::new(0);
            let n = COUNT.fetch_add(1, Ordering::Relaxed) + 1;
            let ns = NANOS.fetch_add(t_host.elapsed().as_nanos() as u64, Ordering::Relaxed)
                + t_host.elapsed().as_nanos() as u64;
            if n % 2000 == 0 {
                tracing::info!(
                    "launch stats: {n} launches, host overhead {:.2} us/launch",
                    ns as f64 / n as f64 / 1000.0
                );
            }
        }
        // Profiling aid: `OCTALLM_TIME_EACH=1` times every kernel (synchronous) and
        // logs the ones above 1 ms, so a pathological kernel is obvious.
        if time_each_launch() {
            use std::time::Instant;
            let t0 = Instant::now();
            // SAFETY: the stream belongs to this context and is valid.
            unsafe {
                let _ = (self.driver.cuStreamSynchronize)(self.stream);
            }
            let dt = t0.elapsed();
            let thr: u128 = std::env::var("OCTALLM_TIME_THRESHOLD_US")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1000);
            if dt.as_micros() > thr {
                tracing::warn!("slow kernel {name}: {dt:?}");
            }
        }
        // Debug aid: `OCTALLM_SYNC_EACH=1` synchronises after every launch so a
        // failing kernel is reported by name instead of at the next sync point.
        if sync_each_launch() {
            // SAFETY: the stream belongs to this context and is valid.
            unsafe {
                ck(
                    &self.driver,
                    (self.driver.cuStreamSynchronize)(self.stream),
                    name,
                )?;
            }
        }
        Ok(())
    }
}

fn ck(driver: &Driver, res: CUresult, what: &str) -> Result<()> {
    if res == CU_SUCCESS {
        return Ok(());
    }
    let mut msg: *const c_char = std::ptr::null();
    // SAFETY: driver call, msg is written by the driver.
    unsafe {
        let _ = (driver.cuGetErrorString)(res, &mut msg);
    }
    let text = if msg.is_null() {
        format!("cuda error {res}")
    } else {
        // SAFETY: driver guarantees a NUL-terminated string on success.
        unsafe { std::ffi::CStr::from_ptr(msg).to_string_lossy().to_string() }
    };
    bail!("{what} failed: {text} (code {res})")
}

/// Number of CUDA devices (0 when the driver is missing).
pub fn device_count() -> Result<i32> {
    let driver = Driver::load()?;
    let mut n = 0i32;
    // SAFETY: driver calls with valid out-pointers.
    unsafe {
        ck(&driver, (driver.cuInit)(0), "cuInit")?;
        ck(&driver, (driver.cuDeviceGetCount)(&mut n), "cuDeviceGetCount")?;
    }
    Ok(n)
}

/// Human readable device list, used by `octallm info`.
pub fn list_devices() -> Result<Vec<String>> {
    let driver = Driver::load()?;
    let mut n = 0i32;
    // SAFETY: driver calls.
    unsafe {
        ck(&driver, (driver.cuInit)(0), "cuInit")?;
        ck(&driver, (driver.cuDeviceGetCount)(&mut n), "cuDeviceGetCount")?;
        let mut out = Vec::new();
        for i in 0..n {
            let mut dev: CUdevice = 0;
            ck(&driver, (driver.cuDeviceGet)(&mut dev, i), "cuDeviceGet")?;
            let mut name = [0i8; 256];
            ck(&driver, (driver.cuDeviceGetName)(name.as_mut_ptr(), 256, dev), "cuDeviceGetName")?;
            let name = std::ffi::CStr::from_ptr(name.as_ptr()).to_string_lossy().to_string();
            let mut cc_major = 0i32;
            let mut cc_minor = 0i32;
            let mut mem = 0usize;
            (driver.cuDeviceGetAttribute)(&mut cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
            (driver.cuDeviceGetAttribute)(&mut cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
            let mut ctx: CUcontext = std::ptr::null_mut();
            ck(&driver, (driver.cuDevicePrimaryCtxRetain)(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
            ck(&driver, (driver.cuCtxSetCurrent)(ctx), "cuCtxSetCurrent")?;
            let mut free = 0usize;
            ck(&driver, (driver.cuMemGetInfo)(&mut free, &mut mem), "cuMemGetInfo")?;
            out.push(format!(
                "cuda:{i} {name} sm_{cc_major}{cc_minor} {:.1} GiB total",
                mem as f64 / (1u64 << 30) as f64
            ));
        }
        Ok(out)
    }
}
