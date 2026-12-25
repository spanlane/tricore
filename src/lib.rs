//! # tricore
//!
//! Pure Rust, host-agnostic WGPU graphics runtime with first-class offscreen rendering,
//! 2D batching, retained 3D scene arena, two-level sector RTE, WebGL2-safe PBR/CSM, and
//! hybrid GPU/CPU picking.
//!
//! `tricore` provides the reusable graphics engine foundations for:
//! - Dioxus applications via the `trioxus` facade
//! - Embedded native/CAD host plugins and C/C++ viewport overlays
//! - Standalone and headless simulation, test, and render pipelines

#![forbid(unsafe_code)]

pub use graphics_core;
pub use graphics_core::{
    batch2d, caps, depth, glam, handles, math, oit, pipelines, readback, renderer, rte, targets,
    wgpu,
};
pub use tricore_types;

pub mod camera;
pub mod pbr;
pub mod phase;
pub mod pick;
pub mod scene;
pub mod scene3d;

// Flat re-exports for high-frequency ergonomics (100% facade_compat preserved)
pub use batch2d::*;
pub use camera::*;
pub use caps::*;
pub use depth::*;
pub use handles::*;
pub use math::*;
pub use oit::*;
pub use pipelines::*;
pub use readback::*;
pub use renderer::*;
pub use rte::*;
pub use scene3d::*;
pub use targets::*;

/// Crate version string.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_version_exists() {
        assert!(!VERSION.is_empty());
    }

    #[test]
    fn test_cube_geometry() {
        let cube = Mesh3D::unit_cube();
        assert_eq!(cube.vertices.len(), 24);
        assert_eq!(cube.indices.len(), 36);
    }
}
