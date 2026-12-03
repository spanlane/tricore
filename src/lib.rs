//! # tricore
//!
//! Pure Rust, host-agnostic WGPU graphics runtime with first-class offscreen rendering,
//! 2D batching, and 3D scene core.
//!
//! `tricore` provides the reusable graphics engine foundations for:
//! - Dioxus applications via the `trioxus` facade
//! - Embedded native/CAD host plugins and C/C++ viewport overlays
//! - Standalone and headless simulation, test, and render pipelines

pub use graphics_core;
pub use graphics_core::{
    batch2d, glam, handles, math, pipelines, readback, renderer, targets, wgpu,
};

pub mod camera;
pub mod scene3d;

// Flat re-exports for high-frequency ergonomics
pub use batch2d::*;
pub use camera::*;
pub use handles::*;
pub use math::*;
pub use pipelines::*;
pub use readback::*;
pub use renderer::*;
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
