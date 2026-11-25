use smithay::backend::renderer::element::{Element, Id, Kind, RenderElement, UnderlyingStorage};
use smithay::backend::renderer::gles::{GlesError, GlesFrame, GlesRenderer, GlesTexture};
use smithay::backend::renderer::utils::{CommitCounter, DamageSet, OpaqueRegions};
use smithay::utils::user_data::UserDataMap;
use smithay::utils::{Buffer, Physical, Rectangle, Scale, Size, Transform};

use crate::backend::tty::{TtyFrame, TtyRenderer, TtyRendererError};
use crate::render_helpers::blend::{adjust_tex_program_for_content, ContentColor, ContentGamut};
use crate::render_helpers::renderer::AsGlesFrame as _;

/// The TrueHDR result for a whole output: an opaque, output-sized texture of BT.2020 PQ content.
#[derive(Debug, Clone)]
pub struct TrueHdrElement {
    pub(super) id: Id,
    pub(super) commit: CommitCounter,
    pub(super) texture: GlesTexture,
    /// Output size in physical pixels, in output space (before the output transform).
    pub(super) size: Size<i32, Physical>,
    /// The output's SDR reference luminance in cd/m². Tagging the content with it makes the
    /// blend shaders pass the values through without rescaling.
    pub(super) reference_luminance: u32,
}

impl TrueHdrElement {
    fn content(&self) -> ContentColor {
        ContentColor::HdrPq {
            gamut: ContentGamut::Bt2020,
            // Display-referred: TrueHDR already targets the display's peak, so no tone mapping.
            max_lum: None,
            ref_lum: self.reference_luminance,
        }
    }
}

impl Element for TrueHdrElement {
    fn id(&self) -> &Id {
        &self.id
    }

    fn current_commit(&self) -> CommitCounter {
        self.commit
    }

    fn geometry(&self, _scale: Scale<f64>) -> Rectangle<i32, Physical> {
        Rectangle::from_size(self.size)
    }

    fn src(&self) -> Rectangle<f64, Buffer> {
        Rectangle::from_size(
            self.size
                .to_f64()
                .to_logical(1.)
                .to_buffer(1., Transform::Normal),
        )
    }

    fn damage_since(
        &self,
        scale: Scale<f64>,
        commit: Option<CommitCounter>,
    ) -> DamageSet<i32, Physical> {
        if commit == Some(self.commit) {
            DamageSet::default()
        } else {
            DamageSet::from_slice(&[self.geometry(scale)])
        }
    }

    fn opaque_regions(&self, scale: Scale<f64>) -> OpaqueRegions<i32, Physical> {
        OpaqueRegions::from_slice(&[self.geometry(scale)])
    }

    fn kind(&self) -> Kind {
        Kind::Unspecified
    }
}

impl TrueHdrElement {
    fn draw_gles(
        &self,
        frame: &mut GlesFrame<'_, '_>,
        src: Rectangle<f64, Buffer>,
        dst: Rectangle<i32, Physical>,
        damage: &[Rectangle<i32, Physical>],
        opaque_regions: &[Rectangle<i32, Physical>],
    ) -> Result<(), GlesError> {
        let saved = adjust_tex_program_for_content(frame, self.content());
        let res = frame.render_texture_from_to(
            &self.texture,
            src,
            dst,
            damage,
            opaque_regions,
            Transform::Normal,
            1.,
            None,
            &[],
        );
        if let Some(saved) = saved {
            frame.set_tex_program_override(saved);
        }
        res
    }
}

impl RenderElement<GlesRenderer> for TrueHdrElement {
    fn draw(
        &self,
        frame: &mut GlesFrame<'_, '_>,
        src: Rectangle<f64, Buffer>,
        dst: Rectangle<i32, Physical>,
        damage: &[Rectangle<i32, Physical>],
        opaque_regions: &[Rectangle<i32, Physical>],
        _cache: Option<&UserDataMap>,
    ) -> Result<(), GlesError> {
        self.draw_gles(frame, src, dst, damage, opaque_regions)
    }

    fn underlying_storage(&self, _renderer: &mut GlesRenderer) -> Option<UnderlyingStorage<'_>> {
        None
    }
}

impl<'render> RenderElement<TtyRenderer<'render>> for TrueHdrElement {
    fn draw(
        &self,
        frame: &mut TtyFrame<'render, '_, '_>,
        src: Rectangle<f64, Buffer>,
        dst: Rectangle<i32, Physical>,
        damage: &[Rectangle<i32, Physical>],
        opaque_regions: &[Rectangle<i32, Physical>],
        _cache: Option<&UserDataMap>,
    ) -> Result<(), TtyRendererError<'render>> {
        let Some(frame) = frame.as_gles_frame() else {
            // TrueHDR only ever runs on the GLES renderer.
            return Err(TtyRendererError::VulkanUnsupported);
        };
        self.draw_gles(frame, src, dst, damage, opaque_regions)
            .map_err(Into::into)
    }

    fn underlying_storage(
        &self,
        _renderer: &mut TtyRenderer<'render>,
    ) -> Option<UnderlyingStorage<'_>> {
        None
    }
}
