//! Scene light definitions (directional, point, spot) and WebGL2-safe `4_096 B` `LightsUniform`
//! with RTE-rebased punctual light positions and 4-cascade CSM shadow slots.

use bytemuck::{Pod, Zeroable};
use glam::{DVec3, Vec3};

pub const MAX_DIR_LIGHTS: usize = 4;
pub const MAX_SHADOW_CASCADES: usize = 4;
pub const MAX_PUNCTUAL_LIGHTS: usize = 32;

/// Host-side scene light source stored in `SceneWorld::lights`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SceneLight {
    Directional {
        /// Direction FROM the surface TOWARD the light source (normalized on upload).
        direction_to_light: DVec3,
        color: [f32; 3],
        intensity: f32,
        casts_shadows: bool,
    },
    Point {
        position_f64: DVec3,
        color: [f32; 3],
        intensity: f32,
        range: f32,
    },
    Spot {
        position_f64: DVec3,
        direction: DVec3,
        color: [f32; 3],
        intensity: f32,
        range: f32,
        inner_cone_rad: f32,
        outer_cone_rad: f32,
    },
}

/// 32-byte GPU directional light entry.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct DirectionalLightGpu {
    /// `[dir_x, dir_y, dir_z, intensity]` (direction toward light).
    pub dir_intensity: [f32; 4],
    /// `[r, g, b, casts_shadows (0.0 or 1.0)]`.
    pub color_shadow: [f32; 4],
}

/// 96-byte GPU CSM cascade descriptor.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ShadowCascadeGpu {
    pub light_vp_rte: [[f32; 4]; 4],
    /// `[uv_offset_x, uv_offset_y, uv_scale_x, uv_scale_y]` inside the 2x2 shadow atlas.
    pub atlas_rect: [f32; 4],
    /// `[split_near, split_far, depth_bias, normal_bias]`.
    pub split_bias: [f32; 4],
}

/// 64-byte GPU punctual (point or spot) light entry rebased to RTE coordinates.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct PunctualLightGpu {
    /// `[pos_rte_x, pos_rte_y, pos_rte_z, inv_range]`.
    pub pos_inv_range: [f32; 4],
    /// `[r, g, b, intensity]`.
    pub color_intensity: [f32; 4],
    /// `[spot_dir_x, spot_dir_y, spot_dir_z, kind (0.0=point, 1.0=spot)]`.
    pub dir_kind: [f32; 4],
    /// `[cos_inner, cos_outer, 0.0, 0.0]`.
    pub spot_params: [f32; 4],
}

/// WebGL2-safe `4_096 B` uniform buffer bound at `@group(0) @binding(1)`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct LightsUniform {
    /// `[dir_count, punctual_count, cascade_count, shadow_dir_idx]`
    pub counts: [u32; 4],
    /// `[ambient_r, ambient_g, ambient_b, ambient_intensity]`
    pub ambient: [f32; 4],
    pub dir_lights: [DirectionalLightGpu; MAX_DIR_LIGHTS],
    pub cascades: [ShadowCascadeGpu; MAX_SHADOW_CASCADES],
    pub punctual_lights: [PunctualLightGpu; MAX_PUNCTUAL_LIGHTS],
    pub _reserved: [[f32; 4]; 94],
}

const _: () = assert!(std::mem::size_of::<DirectionalLightGpu>() == 32);
const _: () = assert!(std::mem::size_of::<ShadowCascadeGpu>() == 96);
const _: () = assert!(std::mem::size_of::<PunctualLightGpu>() == 64);
const _: () = assert!(std::mem::size_of::<LightsUniform>() == 4096);

impl Default for LightsUniform {
    fn default() -> Self {
        Self::new()
    }
}

impl LightsUniform {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            counts: [0; 4],
            ambient: [0.15, 0.16, 0.18, 1.0],
            dir_lights: [DirectionalLightGpu {
                dir_intensity: [0.0; 4],
                color_shadow: [0.0; 4],
            }; MAX_DIR_LIGHTS],
            cascades: [ShadowCascadeGpu {
                light_vp_rte: [[0.0; 4]; 4],
                atlas_rect: [0.0; 4],
                split_bias: [0.0; 4],
            }; MAX_SHADOW_CASCADES],
            punctual_lights: [PunctualLightGpu {
                pos_inv_range: [0.0; 4],
                color_intensity: [0.0; 4],
                dir_kind: [0.0; 4],
                spot_params: [0.0; 4],
            }; MAX_PUNCTUAL_LIGHTS],
            _reserved: [[0.0; 4]; 94],
        }
    }

    /// Packs scene lights into `LightsUniform`, rebasing all punctual positions relative to
    /// `rte_origin_f64` in `f64` before narrowing to `f32`.
    pub fn pack_lights<'a>(
        &mut self,
        lights: impl IntoIterator<Item = &'a SceneLight>,
        rte_origin_f64: DVec3,
        ambient_rgb: [f32; 3],
        ambient_intensity: f32,
    ) -> Option<DVec3> {
        self.ambient = [
            ambient_rgb[0],
            ambient_rgb[1],
            ambient_rgb[2],
            ambient_intensity,
        ];
        let mut dir_count = 0usize;
        let mut punctual_count = 0usize;
        let mut primary_shadow_dir: Option<DVec3> = None;
        let mut shadow_dir_idx = u32::MAX;

        for light in lights {
            match *light {
                SceneLight::Directional {
                    direction_to_light,
                    color,
                    intensity,
                    casts_shadows,
                } => {
                    if dir_count < MAX_DIR_LIGHTS {
                        let d = direction_to_light.normalize_or_zero();
                        let d_f32: Vec3 = if d.length_squared() > 0.0 {
                            d.as_vec3()
                        } else {
                            Vec3::Y
                        };
                        if casts_shadows && primary_shadow_dir.is_none() {
                            primary_shadow_dir = Some(if d.length_squared() > 0.0 {
                                d
                            } else {
                                DVec3::Y
                            });
                            shadow_dir_idx = dir_count as u32;
                        }
                        self.dir_lights[dir_count] = DirectionalLightGpu {
                            dir_intensity: [d_f32.x, d_f32.y, d_f32.z, intensity.max(0.0)],
                            color_shadow: [
                                color[0],
                                color[1],
                                color[2],
                                if casts_shadows { 1.0 } else { 0.0 },
                            ],
                        };
                        dir_count += 1;
                    }
                }
                SceneLight::Point {
                    position_f64,
                    color,
                    intensity,
                    range,
                } => {
                    if punctual_count < MAX_PUNCTUAL_LIGHTS {
                        let pos_rte = (position_f64 - rte_origin_f64).as_vec3();
                        let inv_range = if range > 1e-4 { 1.0 / range } else { 0.0 };
                        self.punctual_lights[punctual_count] = PunctualLightGpu {
                            pos_inv_range: [pos_rte.x, pos_rte.y, pos_rte.z, inv_range],
                            color_intensity: [color[0], color[1], color[2], intensity.max(0.0)],
                            dir_kind: [0.0, -1.0, 0.0, 0.0],
                            spot_params: [0.0; 4],
                        };
                        punctual_count += 1;
                    }
                }
                SceneLight::Spot {
                    position_f64,
                    direction,
                    color,
                    intensity,
                    range,
                    inner_cone_rad,
                    outer_cone_rad,
                } => {
                    if punctual_count < MAX_PUNCTUAL_LIGHTS {
                        let pos_rte = (position_f64 - rte_origin_f64).as_vec3();
                        let dir = direction.normalize_or_zero().as_vec3();
                        let inv_range = if range > 1e-4 { 1.0 / range } else { 0.0 };
                        let cos_inner =
                            inner_cone_rad.clamp(0.0, std::f32::consts::FRAC_PI_2).cos();
                        let cos_outer = outer_cone_rad
                            .clamp(inner_cone_rad, std::f32::consts::FRAC_PI_2)
                            .cos();
                        self.punctual_lights[punctual_count] = PunctualLightGpu {
                            pos_inv_range: [pos_rte.x, pos_rte.y, pos_rte.z, inv_range],
                            color_intensity: [color[0], color[1], color[2], intensity.max(0.0)],
                            dir_kind: [dir.x, dir.y, dir.z, 1.0],
                            spot_params: [cos_inner, cos_outer, 0.0, 0.0],
                        };
                        punctual_count += 1;
                    }
                }
            }
        }

        self.counts[0] = dir_count as u32;
        self.counts[1] = punctual_count as u32;
        self.counts[3] = shadow_dir_idx;
        primary_shadow_dir
    }
}
