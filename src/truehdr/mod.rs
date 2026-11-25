//! TrueHDR: NVIDIA's AI SDR→HDR conversion (the model behind RTX Video HDR, from the Maxine Video
//! Effects SDK) applied to what niri composites on an HDR output.
//!
//! Per frame, while TrueHDR is active on an output:
//!
//! 1. the output's elements are rendered as an SDR frame (sRGB, 8-bit) into an offscreen
//!    texture, exactly as niri would render them for an SDR output;
//! 2. CUDA maps that texture through GL interop, TrueHDR expands it into HDR10 (PQ, BT.2020),
//!    and the result is copied into a half-float texture;
//! 3. that texture is the only element handed to the DRM compositor, tagged as BT.2020 PQ
//!    content at the output's reference white, which the HDR blend path passes through as is.
//!
//! When the SDR pass has no damage, steps 2 and 3 are skipped and the previous result is shown
//! again, so a still screen costs nothing.

mod element;
mod engine;
pub mod sdk;

pub use element::TrueHdrElement;
pub use engine::Engine;
