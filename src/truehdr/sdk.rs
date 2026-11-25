//! Runtime loading of the NVIDIA Video Effects SDK and the CUDA runtime it ships.
//!
//! NVIDIA does not allow redistributing the SDK, so niri never links against it: everything is
//! opened with `dlopen` by full path from the SDK directory, once, and kept loaded for the life
//! of the process.

use std::ffi::{c_char, c_void, CStr, CString};
use std::mem::ManuallyDrop;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::OnceLock;

use anyhow::{anyhow, bail, ensure, Context as _};
use libloading::os::unix::{Library, RTLD_GLOBAL, RTLD_NOW};

pub type CudaStream = *mut c_void;
pub type CudaGraphicsResource = *mut c_void;
pub type CudaArray = *mut c_void;
pub type VfxHandle = *mut c_void;

/// `cudaSuccess`.
const CUDA_SUCCESS: i32 = 0;
/// `cudaMemcpyDeviceToDevice`.
pub const CUDA_MEMCPY_DEVICE_TO_DEVICE: i32 = 3;
/// `cudaGraphicsRegisterFlagsReadOnly`.
pub const CUDA_REGISTER_READ_ONLY: u32 = 1;
/// `cudaGraphicsRegisterFlagsWriteDiscard`.
pub const CUDA_REGISTER_WRITE_DISCARD: u32 = 2;
/// `cudaGLDeviceListAll`.
const CUDA_GL_DEVICE_LIST_ALL: i32 = 1;

/// `NVCV_RGBA`.
pub const NVCV_RGBA: i32 = 6;
/// `NVCV_RGB10A2`.
pub const NVCV_RGB10A2: i32 = 13;
/// `NVCV_U8`.
pub const NVCV_U8: i32 = 1;
/// `NVCV_F16`.
pub const NVCV_F16: i32 = 4;
/// `NVCV_P32`.
pub const NVCV_P32: i32 = 11;
/// `NVCV_CHUNKY`.
pub const NVCV_CHUNKY: u32 = 0;
/// `NVCV_GPU`.
pub const NVCV_GPU: u32 = 1;

/// `NVCV_LOG_WARNING`.
const NVCV_LOG_WARNING: i32 = 2;

/// `NvCVImage` from `nvCVImage.h`.
#[repr(C)]
#[derive(Debug)]
pub struct NvCvImage {
    pub width: u32,
    pub height: u32,
    pub pitch: i32,
    pub pixel_format: i32,
    pub component_type: i32,
    pub pixel_bytes: u8,
    pub component_bytes: u8,
    pub num_components: u8,
    pub planar: u8,
    pub gpu_mem: u8,
    pub colorspace: u8,
    pub reserved: [u8; 2],
    pub pixels: *mut c_void,
    pub delete_ptr: *mut c_void,
    pub delete_proc: Option<unsafe extern "C" fn(*mut c_void)>,
    pub buffer_bytes: u64,
}

/// Function table of the CUDA runtime and the SDK.
pub struct Sdk {
    pub cuda_set_device: unsafe extern "C" fn(i32) -> i32,
    cuda_gl_get_devices: unsafe extern "C" fn(*mut u32, *mut i32, u32, i32) -> i32,
    pub cuda_stream_create: unsafe extern "C" fn(*mut CudaStream) -> i32,
    pub cuda_stream_synchronize: unsafe extern "C" fn(CudaStream) -> i32,
    pub cuda_graphics_gl_register_image:
        unsafe extern "C" fn(*mut CudaGraphicsResource, u32, u32, u32) -> i32,
    pub cuda_graphics_unregister_resource: unsafe extern "C" fn(CudaGraphicsResource) -> i32,
    pub cuda_graphics_map_resources:
        unsafe extern "C" fn(i32, *mut CudaGraphicsResource, CudaStream) -> i32,
    pub cuda_graphics_unmap_resources:
        unsafe extern "C" fn(i32, *mut CudaGraphicsResource, CudaStream) -> i32,
    pub cuda_graphics_sub_resource_get_mapped_array:
        unsafe extern "C" fn(*mut CudaArray, CudaGraphicsResource, u32, u32) -> i32,
    #[allow(clippy::type_complexity)]
    pub cuda_memcpy_2d_from_array_async: unsafe extern "C" fn(
        *mut c_void,
        usize,
        CudaArray,
        usize,
        usize,
        usize,
        usize,
        i32,
        CudaStream,
    ) -> i32,
    #[allow(clippy::type_complexity)]
    pub cuda_memcpy_2d_to_array_async: unsafe extern "C" fn(
        CudaArray,
        usize,
        usize,
        *const c_void,
        usize,
        usize,
        usize,
        i32,
        CudaStream,
    ) -> i32,
    cuda_get_error_string: unsafe extern "C" fn(i32) -> *const c_char,

    pub vfx_create_effect: unsafe extern "C" fn(*const c_char, *mut VfxHandle) -> i32,
    pub vfx_destroy_effect: unsafe extern "C" fn(VfxHandle),
    pub vfx_set_image: unsafe extern "C" fn(VfxHandle, *const c_char, *mut NvCvImage) -> i32,
    pub vfx_set_u32: unsafe extern "C" fn(VfxHandle, *const c_char, u32) -> i32,
    pub vfx_set_cuda_stream: unsafe extern "C" fn(VfxHandle, *const c_char, CudaStream) -> i32,
    pub vfx_load: unsafe extern "C" fn(VfxHandle) -> i32,
    pub vfx_run: unsafe extern "C" fn(VfxHandle, i32) -> i32,

    #[allow(clippy::type_complexity)]
    pub image_create:
        unsafe extern "C" fn(u32, u32, i32, i32, u32, u32, u32, *mut *mut NvCvImage) -> i32,
    pub image_destroy: unsafe extern "C" fn(*mut NvCvImage),
    pub image_transfer: unsafe extern "C" fn(
        *const NvCvImage,
        *mut NvCvImage,
        f32,
        CudaStream,
        *mut NvCvImage,
    ) -> i32,
    nvcv_error_string: unsafe extern "C" fn(i32) -> *const c_char,

    /// The stream every TrueHDR pass runs on.
    pub stream: CudaStream,

    /// Keeps NGX initialized for the life of the process. Releasing the last NGX feature shuts
    /// NGX down, and on NixOS that shutdown crashes inside the driver's libnvidia-ngx (one of its
    /// builtin snippets fails the signature check after patchelf). With this one never
    /// destroyed, every other effect can be created and destroyed freely.
    _anchor: VfxHandle,
    _anchor_images: [*mut NvCvImage; 2],
    /// Never unloaded, not even when loading fails halfway: the SDK's logger callback and
    /// NGX's own state would otherwise point into unmapped code.
    _libs: ManuallyDrop<Vec<Library>>,
}

// The pointers are only used from the main (render) thread; the CUDA stream and effect handles
// are plain opaque values.
unsafe impl Send for Sdk {}
unsafe impl Sync for Sdk {}

static SDK: OnceLock<Result<Sdk, String>> = OnceLock::new();

/// Loads the SDK on first use. Must be called with the GL context the TrueHDR textures belong to
/// current, since CUDA picks the device that drives it.
pub fn get() -> Result<&'static Sdk, &'static str> {
    SDK.get_or_init(|| match unsafe { Sdk::load() } {
        Ok(sdk) => {
            info!("TrueHDR: NVIDIA Video Effects SDK loaded");
            Ok(sdk)
        }
        Err(err) => {
            warn!("TrueHDR unavailable: {err:#}");
            Err(format!("{err:#}"))
        }
    })
    .as_ref()
    .map_err(|err| err.as_str())
}

/// The SDK directory: `$NIRI_TRUEHDR_SDK`, else `$XDG_DATA_HOME/nvidia-vfx/VideoFX`.
pub fn sdk_root() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("NIRI_TRUEHDR_SDK") {
        return Some(PathBuf::from(path));
    }
    let data = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".local/share"))
        })?;
    Some(data.join("nvidia-vfx/VideoFX"))
}

fn open(path: impl AsRef<Path>) -> anyhow::Result<Library> {
    let path = path.as_ref();
    unsafe { Library::open(Some(path), RTLD_NOW | RTLD_GLOBAL) }
        .with_context(|| format!("error loading {}", path.display()))
}

/// Path of a library that lives in the driver directory, or just its soname elsewhere.
fn driver_lib(name: &str) -> PathBuf {
    let dir = std::env::var_os("NIRI_TRUEHDR_DRIVER_LIB_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/run/opengl-driver/lib"));
    let path = dir.join(name);
    if path.exists() {
        path
    } else {
        PathBuf::from(name)
    }
}

unsafe extern "C" fn log_callback(_data: *mut c_void, msg: *const c_char) {
    if msg.is_null() {
        return;
    }
    let msg = unsafe { CStr::from_ptr(msg) }.to_string_lossy();
    warn!("TrueHDR SDK: {}", msg.trim_end());
}

macro_rules! sym {
    ($lib:expr, $name:literal) => {
        *$lib
            .get(concat!($name, "\0").as_bytes())
            .with_context(|| format!("missing symbol {}", $name))?
    };
}

impl Sdk {
    unsafe fn load() -> anyhow::Result<Self> {
        let root = sdk_root().context("cannot locate the SDK directory ($HOME is unset)")?;
        ensure!(
            root.join("features/nvvfxtruehdr/lib/libnvVFXTrueHDR.so")
                .exists(),
            "SDK with the TrueHDR feature not found in {} (run nvidia-vfx-sdk-fetch, or set \
             NIRI_TRUEHDR_SDK)",
            root.display()
        );

        let mut libs = ManuallyDrop::new(Vec::new());

        // Dependencies the SDK finds through the system library path, which NixOS doesn't have.
        // Loaded first with RTLD_GLOBAL, they satisfy the SDK's DT_NEEDED entries by soname.
        let stdcxx = option_env!("NIRI_TRUEHDR_LIBSTDCXX").unwrap_or("libstdc++.so.6");
        for path in [
            driver_lib("libcuda.so.1"),
            driver_lib("libnvidia-ngx.so.1"),
            PathBuf::from(stdcxx),
        ] {
            libs.push(open(&path)?);
        }

        // The TrueHDR model snippet opens the CUDA driver as plain "libcuda.so", which only the
        // library search path can satisfy: it is not a soname anything loaded carries.
        if Library::open(Some("libcuda.so"), RTLD_NOW).is_err() {
            bail!(
                "libcuda.so is not on the library search path; the TrueHDR model loads it by \
                 that name (on NixOS, start niri with LD_LIBRARY_PATH pointing at a directory \
                 with a libcuda.so symlink)"
            );
        }

        const SDK_LIBS: [&str; 14] = [
            "external/cuda/lib/libcudart.so.12",
            "external/cuda/lib/libnppc.so.12",
            "external/cuda/lib/libnppial.so.12",
            "external/cuda/lib/libnppicc.so.12",
            "external/cuda/lib/libnppidei.so.12",
            "external/cuda/lib/libnppig.so.12",
            "external/cuda/lib/libcublasLt.so.12",
            "external/cuda/lib/libcublas.so.12",
            "external/cuda/lib/libcudnn.so.9",
            "lib/libNVCVImage.so",
            "lib/libnvngxruntime.so",
            "lib/libVideoFXLocal.so",
            "lib/libVideoFX.so",
            "features/nvvfxtruehdr/lib/libnvVFXTrueHDR.so",
        ];
        let first = libs.len();
        for lib in SDK_LIBS {
            libs.push(open(root.join(lib))?);
        }
        let cudart = &libs[first];
        let cvimage = &libs[first + 9];
        let vfx = &libs[first + 12];

        let configure_logger: unsafe extern "C" fn(
            i32,
            *const c_char,
            Option<unsafe extern "C" fn(*mut c_void, *const c_char)>,
            *mut c_void,
        ) -> i32 = sym!(vfx, "NvVFX_ConfigureLogger");
        configure_logger(
            NVCV_LOG_WARNING,
            ptr::null(),
            Some(log_callback),
            ptr::null_mut(),
        );

        let mut sdk = Sdk {
            cuda_set_device: sym!(cudart, "cudaSetDevice"),
            cuda_gl_get_devices: sym!(cudart, "cudaGLGetDevices"),
            cuda_stream_create: sym!(cudart, "cudaStreamCreate"),
            cuda_stream_synchronize: sym!(cudart, "cudaStreamSynchronize"),
            cuda_graphics_gl_register_image: sym!(cudart, "cudaGraphicsGLRegisterImage"),
            cuda_graphics_unregister_resource: sym!(cudart, "cudaGraphicsUnregisterResource"),
            cuda_graphics_map_resources: sym!(cudart, "cudaGraphicsMapResources"),
            cuda_graphics_unmap_resources: sym!(cudart, "cudaGraphicsUnmapResources"),
            cuda_graphics_sub_resource_get_mapped_array: sym!(
                cudart,
                "cudaGraphicsSubResourceGetMappedArray"
            ),
            cuda_memcpy_2d_from_array_async: sym!(cudart, "cudaMemcpy2DFromArrayAsync"),
            cuda_memcpy_2d_to_array_async: sym!(cudart, "cudaMemcpy2DToArrayAsync"),
            cuda_get_error_string: sym!(cudart, "cudaGetErrorString"),

            vfx_create_effect: sym!(vfx, "NvVFX_CreateEffect"),
            vfx_destroy_effect: sym!(vfx, "NvVFX_DestroyEffect"),
            vfx_set_image: sym!(vfx, "NvVFX_SetImage"),
            vfx_set_u32: sym!(vfx, "NvVFX_SetU32"),
            vfx_set_cuda_stream: sym!(vfx, "NvVFX_SetCudaStream"),
            vfx_load: sym!(vfx, "NvVFX_Load"),
            vfx_run: sym!(vfx, "NvVFX_Run"),

            image_create: sym!(cvimage, "NvCVImage_Create"),
            image_destroy: sym!(cvimage, "NvCVImage_Destroy"),
            image_transfer: sym!(cvimage, "NvCVImage_Transfer"),
            nvcv_error_string: sym!(cvimage, "NvCV_GetErrorStringFromCode"),

            stream: ptr::null_mut(),
            _anchor: ptr::null_mut(),
            _anchor_images: [ptr::null_mut(); 2],
            _libs: ManuallyDrop::new(Vec::new()),
        };

        // Use the CUDA device that drives the current GL context.
        let mut count = 0u32;
        let mut devices = [0i32; 4];
        sdk.cuda(
            (sdk.cuda_gl_get_devices)(&mut count, devices.as_mut_ptr(), 4, CUDA_GL_DEVICE_LIST_ALL),
            "cudaGLGetDevices",
        )?;
        ensure!(count > 0, "no CUDA device drives the GL context");
        sdk.cuda((sdk.cuda_set_device)(devices[0]), "cudaSetDevice")?;
        let mut stream = ptr::null_mut();
        sdk.cuda((sdk.cuda_stream_create)(&mut stream), "cudaStreamCreate")?;
        sdk.stream = stream;

        // On failure the half-built anchor is leaked rather than destroyed: destroying the only
        // NGX effect is exactly the shutdown that crashes.
        let (anchor, images) = sdk
            .create_effect_inner(16, 16, true, false)
            .context("error creating the NGX anchor effect")?;
        sdk._anchor = anchor;
        sdk._anchor_images = images;
        sdk._libs = libs;
        Ok(sdk)
    }

    pub fn cuda(&self, code: i32, what: &str) -> anyhow::Result<()> {
        if code == CUDA_SUCCESS {
            return Ok(());
        }
        let msg = unsafe { CStr::from_ptr((self.cuda_get_error_string)(code)) };
        Err(anyhow!("{what}: {}", msg.to_string_lossy()))
    }

    pub fn nvcv(&self, code: i32, what: &str) -> anyhow::Result<()> {
        if code == 0 {
            return Ok(());
        }
        let msg = unsafe { CStr::from_ptr((self.nvcv_error_string)(code)) };
        Err(anyhow!("{what}: {}", msg.to_string_lossy()))
    }

    /// Creates a loaded TrueHDR effect for `width` × `height` frames, with its input (8-bit
    /// RGBA) and output (packed RGB10A2) images. The model only reads `DebandingOff` on load, so
    /// changing it means a new effect; the other parameters can be set on the running one.
    pub fn create_effect(
        &self,
        width: u32,
        height: u32,
        debanding: bool,
    ) -> anyhow::Result<(VfxHandle, [*mut NvCvImage; 2])> {
        self.create_effect_inner(width, height, debanding, true)
    }

    fn create_effect_inner(
        &self,
        width: u32,
        height: u32,
        debanding: bool,
        destroy_on_error: bool,
    ) -> anyhow::Result<(VfxHandle, [*mut NvCvImage; 2])> {
        let mut input = ptr::null_mut();
        let mut output = ptr::null_mut();
        let mut fx = ptr::null_mut();
        let res = unsafe {
            (|| {
                self.nvcv(
                    (self.image_create)(
                        width,
                        height,
                        NVCV_RGBA,
                        NVCV_U8,
                        NVCV_CHUNKY,
                        NVCV_GPU,
                        32,
                        &mut input,
                    ),
                    "NvCVImage_Create(input)",
                )?;
                self.nvcv(
                    (self.image_create)(
                        width,
                        height,
                        NVCV_RGB10A2,
                        NVCV_P32,
                        NVCV_CHUNKY,
                        NVCV_GPU,
                        1,
                        &mut output,
                    ),
                    "NvCVImage_Create(output)",
                )?;
                self.nvcv(
                    (self.vfx_create_effect)(c"TrueHDR".as_ptr(), &mut fx),
                    "NvVFX_CreateEffect",
                )?;
                self.nvcv(
                    (self.vfx_set_image)(fx, c"SrcImage0".as_ptr(), input),
                    "NvVFX_SetImage(input)",
                )?;
                self.nvcv(
                    (self.vfx_set_image)(fx, c"DstImage0".as_ptr(), output),
                    "NvVFX_SetImage(output)",
                )?;
                self.nvcv(
                    (self.vfx_set_cuda_stream)(fx, c"CudaStream".as_ptr(), self.stream),
                    "NvVFX_SetCudaStream",
                )?;
                self.nvcv(
                    (self.vfx_set_u32)(fx, c"DebandingOff".as_ptr(), u32::from(!debanding)),
                    "NvVFX_SetU32(DebandingOff)",
                )?;
                self.nvcv((self.vfx_load)(fx), "NvVFX_Load")
            })()
        };
        if let Err(err) = res {
            if !destroy_on_error {
                return Err(err);
            }
            unsafe {
                if !fx.is_null() {
                    (self.vfx_destroy_effect)(fx);
                }
                for image in [input, output] {
                    if !image.is_null() {
                        (self.image_destroy)(image);
                    }
                }
            }
            return Err(err);
        }
        Ok((fx, [input, output]))
    }

    /// Sets a live TrueHDR parameter.
    pub fn set_param(&self, fx: VfxHandle, name: &str, value: u32) -> anyhow::Result<()> {
        let c_name = CString::new(name).unwrap();
        self.nvcv(
            unsafe { (self.vfx_set_u32)(fx, c_name.as_ptr(), value) },
            name,
        )
    }
}
