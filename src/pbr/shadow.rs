//! RTE-rebased, `f64` texel-snapped Cascaded Shadow Map (CSM) builder & 2x2 atlas resource
//! working identically under `StandardZeroToOne`, `ReverseZ { Finite }`, and `ReverseZ { Infinite }`.

use glam::{DMat4, DVec3};
use graphics_core::depth::DepthConvention;
use graphics_core::rte::snap_light_space_center_f64;
use graphics_core::wgpu;

use super::lights::{MAX_SHADOW_CASCADES, ShadowCascadeGpu};

/// Configuration for the 2x2 directional CSM shadow atlas.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CsmConfig {
    /// Resolution of each cascade tile (total 2x2 atlas is `2*tile_size x 2*tile_size`).
    pub tile_size: u32,
    /// Number of active cascades (`1..=4`; clamped to `1` on WebGL2 if requested).
    pub cascade_count: usize,
    /// World-space half-extents (orthographic radii) for cascades `0..4`.
    pub cascade_radii: [f64; MAX_SHADOW_CASCADES],
    /// View-space split distances `[far_0, far_1, far_2, far_3]`.
    pub split_depths: [f32; MAX_SHADOW_CASCADES],
    /// Orthographic depth half-range along the light ray.
    pub depth_half_extent: f64,
    /// Constant shadow comparison bias.
    pub depth_bias: f32,
    /// Normal-offset shadow bias.
    pub normal_bias: f32,
}

impl Default for CsmConfig {
    fn default() -> Self {
        Self {
            tile_size: 1024,
            cascade_count: 4,
            cascade_radii: [12.0, 36.0, 110.0, 320.0],
            split_depths: [15.0, 45.0, 140.0, 400.0],
            depth_half_extent: 250.0,
            depth_bias: 0.002,
            normal_bias: 0.02,
        }
    }
}

/// Computes `f64` texel-snapped directional CSM cascade matrices relative to `rte_origin_f64`
/// for any [`DepthConvention`].
///
/// Snapping the shadow-frustum center in `f64` light space via [`snap_light_space_center_f64`]
/// (`rem_euclid(texel_size)`) guarantees zero shadow-edge swimming under sub-texel camera panning
/// even at `1e9 m` world coordinates.
#[must_use]
pub fn build_csm_cascades(
    config: &CsmConfig,
    direction_to_light: DVec3,
    focus_world_f64: DVec3,
    rte_origin_f64: DVec3,
    convention: DepthConvention,
) -> [ShadowCascadeGpu; MAX_SHADOW_CASCADES] {
    let mut out = [ShadowCascadeGpu::default(); MAX_SHADOW_CASCADES];
    let count = config.cascade_count.clamp(1, MAX_SHADOW_CASCADES);
    let tile_size = config.tile_size.max(64) as f64;

    let light_dir = {
        let d = direction_to_light.normalize_or_zero();
        if d.length_squared() > 0.0 {
            d
        } else {
            DVec3::Y
        }
    };
    let up = if light_dir.y.abs() > 0.98 {
        DVec3::Z
    } else {
        DVec3::Y
    };

    // Light view rotation matrix centered at world origin (pure orientation in f64).
    let light_rot = DMat4::look_to_rh(DVec3::ZERO, -light_dir, up);
    let light_rot_inv = light_rot.transpose();

    // Project focus center into light space in f64, snap to texel grid per cascade,
    // and rebase the snapped center relative to rte_origin_f64 in f64 before narrowing to f32.
    let focus_light_space = light_rot.transform_point3(focus_world_f64);

    // 2x2 atlas layout: tiles (0,0), (1,0), (0,1), (1,1).
    let atlas_rects: [[f32; 4]; MAX_SHADOW_CASCADES] = [
        [0.0, 0.0, 0.5, 0.5],
        [0.5, 0.0, 0.5, 0.5],
        [0.0, 0.5, 0.5, 0.5],
        [0.5, 0.5, 0.5, 0.5],
    ];

    let mut prev_split = 0.0_f32;
    for i in 0..count {
        let radius = config.cascade_radii[i].max(0.5);
        let texel_size = (2.0 * radius) / tile_size;
        let snapped_light = snap_light_space_center_f64(focus_light_space, texel_size);
        let snapped_world = light_rot_inv.transform_point3(snapped_light);

        // Compute light eye/target in RTE space (exact f64 subtraction cancels 1e9/1e12 offset).
        let center_rte = snapped_world - rte_origin_f64;
        let half_z = config.depth_half_extent.max(radius * 2.0);
        let light_eye_rte = center_rte + light_dir * half_z;

        let light_view_rte = DMat4::look_at_rh(light_eye_rte, center_rte, up);
        let light_proj =
            convention.orthographic_rh_f64(-radius, radius, -radius, radius, 0.0, half_z * 2.0);
        let vp_rte = (light_proj * light_view_rte).as_mat4();

        out[i] = ShadowCascadeGpu {
            light_vp_rte: vp_rte.to_cols_array_2d(),
            atlas_rect: atlas_rects[i],
            split_bias: [
                prev_split,
                config.split_depths[i],
                config.depth_bias,
                config.normal_bias,
            ],
        };
        prev_split = config.split_depths[i];
    }

    out
}

/// GPU 2x2 depth texture atlas backing directional Cascaded Shadow Maps.
pub struct ShadowAtlas {
    pub tile_size: u32,
    pub atlas_size: u32,
    pub texture: wgpu::Texture,
    pub depth_view: wgpu::TextureView,
}

impl ShadowAtlas {
    pub fn new(device: &wgpu::Device, tile_size: u32) -> Self {
        let tile = tile_size.max(64);
        let atlas_size = tile * 2;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tricore_csm_shadow_atlas"),
            size: wgpu::Extent3d {
                width: atlas_size,
                height: atlas_size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let depth_view = texture.create_view(&wgpu::TextureViewDescriptor {
            aspect: wgpu::TextureAspect::DepthOnly,
            ..Default::default()
        });
        Self {
            tile_size: tile,
            atlas_size,
            texture,
            depth_view,
        }
    }

    /// Returns `(x, y, width, height)` viewport rectangle for cascade `idx` (`0..4`).
    #[must_use]
    pub const fn cascade_viewport(&self, cascade_idx: usize) -> (f32, f32, f32, f32) {
        let col = (cascade_idx & 1) as u32;
        let row = ((cascade_idx >> 1) & 1) as u32;
        let s = self.tile_size as f32;
        (
            (col * self.tile_size) as f32,
            (row * self.tile_size) as f32,
            s,
            s,
        )
    }
}
