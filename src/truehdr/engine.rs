use std::ptr;

use anyhow::{anyhow, Context as _};
use niri_ipc::TrueHdrSettings;
use smithay::backend::allocator::Fourcc;
use smithay::backend::renderer::damage::OutputDamageTracker;
use smithay::backend::renderer::element::{Id, RenderElement, RenderElementStates};
use smithay::backend::renderer::gles::GlesTexture;
use smithay::backend::renderer::utils::CommitCounter;
use smithay::backend::renderer::{Bind as _, Offscreen};
use smithay::utils::{Physical, Scale, Size};

use super::element::TrueHdrElement;
use super::sdk::{
    self, CudaArray, CudaGraphicsResource, NvCvImage, Sdk, VfxHandle, CUDA_MEMCPY_DEVICE_TO_DEVICE,
    CUDA_REGISTER_READ_ONLY, CUDA_REGISTER_WRITE_DISCARD, NVCV_CHUNKY, NVCV_F16, NVCV_GPU,
    NVCV_RGBA,
};
use crate::backend::tty::TtyRenderer;
use crate::render_helpers::renderer::AsGlesRenderer as _;

/// `GL_TEXTURE_2D`.
const GL_TEXTURE_2D: u32 = 0x0DE1;

/// The live TrueHDR parameters (`DebandingOff` is fixed per effect, see [`Sdk::create_effect`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LiveParams {
    peak_luminance: u32,
    contrast: u32,
    saturation: u32,
    middle_gray: u32,
}

impl From<&TrueHdrSettings> for LiveParams {
    fn from(s: &TrueHdrSettings) -> Self {
        Self {
            peak_luminance: s.peak_luminance,
            contrast: s.contrast,
            saturation: s.saturation,
            middle_gray: s.middle_gray,
        }
    }
}

/// TrueHDR state of one output: the SDR and HDR textures, their CUDA registrations and the
/// effect sized for the output.
#[derive(Debug)]
pub struct Engine {
    size: Size<i32, Physical>,
    scale: Scale<f64>,
    debanding: bool,
    sdr: GlesTexture,
    hdr: GlesTexture,
    /// SDR texture (read only), HDR texture (write discard).
    resources: [CudaGraphicsResource; 2],
    fx: VfxHandle,
    /// Effect input (RGBA8) and output (RGB10A2).
    images: [*mut NvCvImage; 2],
    /// The output converted to half-float RGBA, the layout of the HDR texture.
    half: *mut NvCvImage,
    params: Option<LiveParams>,
    damage: OutputDamageTracker,
    rendered: bool,
    id: Id,
    commit: CommitCounter,
    /// Set once the CUDA and SDK resources are freed.
    released: bool,
}

impl Engine {
    /// Creates the engine for an output of `size` physical pixels (output space) at `scale`.
    pub fn new(
        renderer: &mut TtyRenderer,
        size: Size<i32, Physical>,
        scale: Scale<f64>,
        debanding: bool,
    ) -> anyhow::Result<Self> {
        let _span = tracy_client::span!("truehdr::Engine::new");

        let buffer_size = size
            .to_logical(1)
            .to_buffer(1, smithay::utils::Transform::Normal);
        let sdr = Offscreen::<GlesTexture>::create_buffer(renderer, Fourcc::Abgr8888, buffer_size)
            .map_err(|err| anyhow!("error creating the SDR texture: {err:?}"))?;
        let hdr =
            Offscreen::<GlesTexture>::create_buffer(renderer, Fourcc::Abgr16161616f, buffer_size)
                .map_err(|err| anyhow!("error creating the HDR texture: {err:?}"))?;

        let gles = renderer
            .as_gles_renderer()
            .context("TrueHDR needs the GLES renderer")?;
        let (width, height) = (size.w as u32, size.h as u32);
        let sdr_id = sdr.tex_id();
        let hdr_id = hdr.tex_id();
        // CUDA interop calls need the GL context current; the SDK also loads in here because it
        // picks the CUDA device that drives this context.
        gles.with_context(|_| -> anyhow::Result<Self> {
            let sdk = sdk::get().map_err(|err| anyhow!("{err}"))?;
            let mut resources = [ptr::null_mut(); 2];
            let mut half = ptr::null_mut();
            unsafe {
                sdk.cuda(
                    (sdk.cuda_graphics_gl_register_image)(
                        &mut resources[0],
                        sdr_id,
                        GL_TEXTURE_2D,
                        CUDA_REGISTER_READ_ONLY,
                    ),
                    "registering the SDR texture",
                )?;
                let first = ResourceGuard::new(sdk, resources[0]);
                sdk.cuda(
                    (sdk.cuda_graphics_gl_register_image)(
                        &mut resources[1],
                        hdr_id,
                        GL_TEXTURE_2D,
                        CUDA_REGISTER_WRITE_DISCARD,
                    ),
                    "registering the HDR texture",
                )?;
                first.defuse();
                let res = sdk.nvcv(
                    (sdk.image_create)(
                        width,
                        height,
                        NVCV_RGBA,
                        NVCV_F16,
                        NVCV_CHUNKY,
                        NVCV_GPU,
                        1,
                        &mut half,
                    ),
                    "NvCVImage_Create(half)",
                );
                let effect = res.and_then(|()| sdk.create_effect(width, height, debanding));
                let (fx, images) = match effect {
                    Ok(effect) => effect,
                    Err(err) => {
                        if !half.is_null() {
                            (sdk.image_destroy)(half);
                        }
                        for resource in resources {
                            (sdk.cuda_graphics_unregister_resource)(resource);
                        }
                        return Err(err);
                    }
                };
                debug!("TrueHDR: engine ready for {width}×{height}");
                Ok(Self {
                    size,
                    scale,
                    debanding,
                    sdr,
                    hdr,
                    resources,
                    fx,
                    images,
                    half,
                    params: None,
                    damage: OutputDamageTracker::new(
                        size,
                        scale,
                        smithay::utils::Transform::Normal,
                    ),
                    rendered: false,
                    id: Id::new(),
                    commit: CommitCounter::default(),
                    released: false,
                })
            }
        })
        .map_err(|err| anyhow!("GL context error: {err:?}"))?
    }

    /// Whether this engine fits an output of this size and scale with these settings, or has to
    /// be recreated.
    pub fn fits(&self, size: Size<i32, Physical>, scale: Scale<f64>, debanding: bool) -> bool {
        self.size == size && self.scale == scale && self.debanding == debanding
    }

    /// Renders `elements` as an SDR frame, runs TrueHDR on it when anything changed, and returns
    /// the element showing the result together with the states of the SDR pass (which surfaces
    /// were drawn, for frame callbacks and presentation feedback).
    pub fn render<'r, E: RenderElement<TtyRenderer<'r>>>(
        &mut self,
        renderer: &mut TtyRenderer<'r>,
        elements: &[E],
        settings: &TrueHdrSettings,
        reference_luminance: u32,
    ) -> anyhow::Result<(TrueHdrElement, RenderElementStates)> {
        let _span = tracy_client::span!("truehdr::Engine::render");

        let (damaged, states) = {
            let mut fb = renderer
                .bind(&mut self.sdr)
                .map_err(|err| anyhow!("error binding the SDR texture: {err:?}"))?;
            let age = usize::from(self.rendered);
            let res = self
                .damage
                .render_output(renderer, &mut fb, age, elements, [0., 0., 0., 1.])
                .map_err(|err| anyhow!("error rendering the SDR frame: {err:?}"))?;
            (res.damage.is_some_and(|d| !d.is_empty()), res.states)
        };
        self.rendered = true;

        let params = LiveParams::from(settings);
        let params_changed = self.params != Some(params);
        if damaged || params_changed {
            let gles = renderer
                .as_gles_renderer()
                .context("TrueHDR needs the GLES renderer")?;
            gles.with_context(|_| self.run(params))
                .map_err(|err| anyhow!("GL context error: {err:?}"))??;
            self.commit.increment();
        }

        let element = TrueHdrElement {
            id: self.id.clone(),
            commit: self.commit,
            texture: self.hdr.clone(),
            size: self.size,
            reference_luminance,
        };
        Ok((element, states))
    }

    /// One TrueHDR pass: SDR texture → effect input → TrueHDR → half float → HDR texture.
    fn run(&mut self, params: LiveParams) -> anyhow::Result<()> {
        let _span = tracy_client::span!("truehdr::Engine::run");
        let sdk = sdk::get().map_err(|err| anyhow!("{err}"))?;

        if self.params != Some(params) {
            sdk.set_param(self.fx, "Luminance", params.peak_luminance)?;
            sdk.set_param(self.fx, "Contrast", params.contrast)?;
            sdk.set_param(self.fx, "Saturation", params.saturation)?;
            sdk.set_param(self.fx, "MiddleGray", params.middle_gray)?;
            self.params = Some(params);
        }

        let (width, height) = (self.size.w as usize, self.size.h as usize);
        let [input, output] = self.images;
        unsafe {
            // Mapping waits for the GL rendering of the SDR frame; unmapping makes the GL draw of
            // the HDR texture wait for the CUDA work.
            sdk.cuda(
                (sdk.cuda_graphics_map_resources)(2, self.resources.as_mut_ptr(), sdk.stream),
                "mapping the textures",
            )?;
            let res = self.run_mapped(sdk, width, height, input, output);
            let unmap = sdk.cuda(
                (sdk.cuda_graphics_unmap_resources)(2, self.resources.as_mut_ptr(), sdk.stream),
                "unmapping the textures",
            );
            res.and(unmap)
        }
    }

    unsafe fn run_mapped(
        &self,
        sdk: &Sdk,
        width: usize,
        height: usize,
        input: *mut NvCvImage,
        output: *mut NvCvImage,
    ) -> anyhow::Result<()> {
        let mut sdr_array: CudaArray = ptr::null_mut();
        let mut hdr_array: CudaArray = ptr::null_mut();
        unsafe {
            sdk.cuda(
                (sdk.cuda_graphics_sub_resource_get_mapped_array)(
                    &mut sdr_array,
                    self.resources[0],
                    0,
                    0,
                ),
                "SDR texture array",
            )?;
            sdk.cuda(
                (sdk.cuda_graphics_sub_resource_get_mapped_array)(
                    &mut hdr_array,
                    self.resources[1],
                    0,
                    0,
                ),
                "HDR texture array",
            )?;
            sdk.cuda(
                (sdk.cuda_memcpy_2d_from_array_async)(
                    (*input).pixels,
                    (*input).pitch as usize,
                    sdr_array,
                    0,
                    0,
                    width * 4,
                    height,
                    CUDA_MEMCPY_DEVICE_TO_DEVICE,
                    sdk.stream,
                ),
                "copying the SDR frame",
            )?;
            // Synchronous, so that failures surface here rather than in a later frame; all
            // the work is queued on our stream either way.
            sdk.nvcv((sdk.vfx_run)(self.fx, 0), "NvVFX_Run")?;
            sdk.nvcv(
                (sdk.image_transfer)(output, self.half, 1., sdk.stream, ptr::null_mut()),
                "converting to half float",
            )?;
            sdk.cuda(
                (sdk.cuda_memcpy_2d_to_array_async)(
                    hdr_array,
                    0,
                    0,
                    (*self.half).pixels,
                    (*self.half).pitch as usize,
                    width * 8,
                    height,
                    CUDA_MEMCPY_DEVICE_TO_DEVICE,
                    sdk.stream,
                ),
                "copying the HDR frame",
            )?;
        }
        Ok(())
    }
}

impl Engine {
    /// Frees the CUDA registrations and the effect with the GL context current, which CUDA's
    /// GL interop requires for unregistering.
    pub fn release(mut self, renderer: &mut TtyRenderer) {
        if let Some(gles) = renderer.as_gles_renderer() {
            if let Err(err) = gles.with_context(|_| self.free()) {
                warn!("TrueHDR: GL context error while releasing the engine: {err:?}");
            }
        }
    }

    fn free(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        // Only reachable after the SDK loaded (Engine::new needs it).
        let Ok(sdk) = sdk::get() else { return };
        unsafe {
            // Nothing may still be using the buffers.
            if let Err(err) = sdk.cuda((sdk.cuda_stream_synchronize)(sdk.stream), "sync") {
                warn!("TrueHDR: {err:#}");
            }
            for resource in self.resources {
                if let Err(err) = sdk.cuda(
                    (sdk.cuda_graphics_unregister_resource)(resource),
                    "unregistering a texture",
                ) {
                    warn!("TrueHDR: {err:#}");
                }
            }
            (sdk.vfx_destroy_effect)(self.fx);
            for image in self.images.into_iter().chain([self.half]) {
                (sdk.image_destroy)(image);
            }
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        // Normally released through Engine::release(). This fallback runs without the GL
        // context made current (output unplugged, device removed), which is fine on a single
        // GPU where niri's context stays current, and only logs otherwise.
        if !self.released {
            debug!("TrueHDR: engine dropped without release()");
            self.free();
        }
    }
}

/// Unregisters a CUDA graphics resource unless defused; for the error path between the two
/// texture registrations.
struct ResourceGuard<'a> {
    sdk: &'a Sdk,
    resource: CudaGraphicsResource,
    armed: bool,
}

impl<'a> ResourceGuard<'a> {
    fn new(sdk: &'a Sdk, resource: CudaGraphicsResource) -> Self {
        Self {
            sdk,
            resource,
            armed: true,
        }
    }

    fn defuse(mut self) {
        self.armed = false;
    }
}

impl Drop for ResourceGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            unsafe { (self.sdk.cuda_graphics_unregister_resource)(self.resource) };
        }
    }
}
