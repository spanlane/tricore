//! WebGL2-safe 4-tier PBR & CSM render pipelines (`@group(0)` View Global, `@group(1)` Phase/CAD+OIT,
//! `@group(2)` `StandardMaterial`, `@group(3)` Per-Draw/Batch), supporting both `FrontFace::Ccw`
//! and `FrontFace::Cw` mirrored draws across `StandardZeroToOne` and `ReverseZ`.

pub mod lights;
pub mod material;
pub mod oit;
pub mod shadow;

use bytemuck::{Pod, Zeroable};
use glam::{DMat4, DVec3};
use graphics_core::depth::DepthConvention;
use graphics_core::rte::{SectorOffsetUniform, grid_phase_rte};
use graphics_core::wgpu;

use crate::camera::Camera3D64;
use crate::scene::{ClipPlanesUniform, InstanceData, MeshVertex};

pub use lights::{
    DirectionalLightGpu, LightsUniform, MAX_DIR_LIGHTS, MAX_PUNCTUAL_LIGHTS, MAX_SHADOW_CASCADES,
    PunctualLightGpu, SceneLight, ShadowCascadeGpu,
};
pub use material::{
    AlphaMode, DefaultPbrTextures, MATERIAL_FLAG_DOUBLE_SIDED, MATERIAL_FLAG_FLIP_NORMAL_Y,
    MATERIAL_FLAG_METALLIC_ROUGHNESS_RG, MATERIAL_FLAG_UNLIT, MATERIAL_FLAG_USE_NORMAL_MAP,
    MIN_PERCEPTUAL_ROUGHNESS, MaterialUniform, StandardMaterial,
};
pub use oit::{
    PBR_OIT_WGSL, PbrOitPipelines, PbrOitScratch, create_phase_cad_oit_bgl, pbr_oit_wgsl,
};
pub use shadow::{CsmConfig, ShadowAtlas, build_csm_cascades};

/// WGSL source for the WebGL2-safe Cook-Torrance PBR shader.
pub const PBR_WGSL: &str = include_str!("pbr.wgsl");

/// WGSL source for the WebGL2-safe CSM shadow depth shader.
pub const SHADOW_WGSL: &str = include_str!("shadow.wgsl");

/// 384-byte View Global uniform bound at `@group(0) @binding(0)`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct ViewUniform {
    pub view_proj_rte: [[f32; 4]; 4],
    pub inv_view_proj_rte: [[f32; 4]; 4],
    pub view_rte: [[f32; 4]; 4],
    /// `[cam_x_rte, cam_y_rte, cam_z_rte, exposure]`
    pub camera_pos_rte: [f32; 4],
    /// `[width, height, near, far]`
    pub viewport_info: [f32; 4],
    /// `[grid_phase_x, grid_phase_y, grid_phase_z, is_reverse_z]`
    pub grid_phase: [f32; 4],
    /// `[ambient_r, ambient_g, ambient_b, ibl_intensity]`
    pub ambient_color: [f32; 4],
    /// `[is_reverse_z, active_cascade_count, shadow_enabled, oit_enabled]`
    pub flags: [u32; 4],
    pub _reserved: [[f32; 4]; 7],
}

const _: () = assert!(std::mem::size_of::<ViewUniform>() == 384);

impl Default for ViewUniform {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl ViewUniform {
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn from_camera(
        camera: &Camera3D64,
        rte_origin: DVec3,
        convention: DepthConvention,
        viewport_w: u32,
        viewport_h: u32,
        cascade_count: u32,
        shadow_enabled: bool,
    ) -> Self {
        let aspect = (viewport_w.max(1) as f64) / (viewport_h.max(1) as f64);
        let view_rte_64 = camera.view_rte_f64(rte_origin);
        let vp_rte_64 = camera.view_proj_rte_f64(rte_origin, convention, aspect);
        let inv_vp_rte_64 = vp_rte_64.inverse();
        let cam_pos_rte = (camera.eye_f64 - rte_origin).as_vec3();
        let (near, far) = camera.projection.near_far();
        let gphase = grid_phase_rte(rte_origin, 1.0);
        let is_rev = if convention.is_reverse_z() {
            1u32
        } else {
            0u32
        };

        Self {
            view_proj_rte: vp_rte_64.as_mat4().to_cols_array_2d(),
            inv_view_proj_rte: inv_vp_rte_64.as_mat4().to_cols_array_2d(),
            view_rte: view_rte_64.as_mat4().to_cols_array_2d(),
            camera_pos_rte: [cam_pos_rte.x, cam_pos_rte.y, cam_pos_rte.z, 1.0],
            viewport_info: [
                viewport_w.max(1) as f32,
                viewport_h.max(1) as f32,
                near as f32,
                far as f32,
            ],
            grid_phase: [gphase.x, gphase.y, gphase.z, is_rev as f32],
            ambient_color: [0.15, 0.16, 0.18, 0.25],
            flags: [is_rev, cascade_count, u32::from(shadow_enabled), 0],
            _reserved: [[0.0; 4]; 7],
        }
    }

    /// Builds a [`ViewUniform`] using an explicit RTE view-projection matrix (e.g. cropped pick).
    #[must_use]
    pub fn from_explicit_vp(
        vp_rte_64: DMat4,
        view_rte_64: DMat4,
        cam_pos_rte: DVec3,
        convention: DepthConvention,
        width: u32,
        height: u32,
    ) -> Self {
        let is_rev = if convention.is_reverse_z() {
            1u32
        } else {
            0u32
        };
        Self {
            view_proj_rte: vp_rte_64.as_mat4().to_cols_array_2d(),
            inv_view_proj_rte: vp_rte_64.inverse().as_mat4().to_cols_array_2d(),
            view_rte: view_rte_64.as_mat4().to_cols_array_2d(),
            camera_pos_rte: [
                cam_pos_rte.x as f32,
                cam_pos_rte.y as f32,
                cam_pos_rte.z as f32,
                1.0,
            ],
            viewport_info: [width.max(1) as f32, height.max(1) as f32, 0.1, 1000.0],
            grid_phase: [0.0, 0.0, 0.0, is_rev as f32],
            ambient_color: [0.15, 0.16, 0.18, 0.25],
            flags: [is_rev, 0, 0, 0],
            _reserved: [[0.0; 4]; 7],
        }
    }
}

/// 256-byte CAD style uniform bound at `@group(1) @binding(2)` (non-colliding with OIT `b3..b5`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct CadStyleUniform {
    /// `[active_instance_slot, palette_height, flags, peeled_count]`
    pub header: [u32; 4],
    pub hover_tint: [f32; 4],
    pub select_tint: [f32; 4],
    pub cap_color: [f32; 4],
    pub hatch_params: [f32; 4],
    pub peeled_picks: [[u32; 4]; 8],
    pub _reserved: [[f32; 4]; 3],
}

const _: () = assert!(std::mem::size_of::<CadStyleUniform>() == 256);

impl Default for CadStyleUniform {
    fn default() -> Self {
        Self::zeroed()
    }
}

/// 64-byte per-draw / batch uniform bound at `@group(3) @binding(0)` (and `@group(1)` in shadow pass).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct DrawBatchUniform {
    pub tint: [f32; 4],
    /// `[cascade_idx, pick_kind, depth_offset, flags]`
    pub meta: [u32; 4],
    pub _reserved: [[f32; 4]; 2],
}

const _: () = assert!(std::mem::size_of::<DrawBatchUniform>() == 64);

impl Default for DrawBatchUniform {
    fn default() -> Self {
        Self {
            tint: [1.0, 1.0, 1.0, 1.0],
            meta: [0, 1, 0, 0],
            _reserved: [[0.0; 4]; 2],
        }
    }
}

/// Static WebGL2 limit audit summary for the 4-tier `tricore` PBR bind-group layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WebGl2LayoutBudget {
    pub bind_groups: u32,
    pub max_ubo_bytes: usize,
    pub total_ubos_per_stage: u32,
    pub sampled_textures_per_stage: u32,
    pub samplers_per_stage: u32,
    pub storage_buffers_per_stage: u32,
    pub vertex_buffers: u32,
    pub vertex_attributes: u32,
    pub max_vertex_stride_bytes: usize,
    pub inter_stage_vars: u32,
}

impl WebGl2LayoutBudget {
    /// Exact budget of the `tricore` 4-tier PBR layout (verified against `Limits::downlevel_webgl2_defaults()`).
    pub const PBR_TIER4: Self = Self {
        bind_groups: 4,
        max_ubo_bytes: std::mem::size_of::<ClipPlanesUniform>(), // 4_112 B <= 16_384 B
        total_ubos_per_stage: 7,                                 // 4(G0)+1(G1)+1(G2)+1(G3) <= 11
        sampled_textures_per_stage: 11,                          // 4(G0)+2(G1)+5(G2) <= 16
        samplers_per_stage: 5,                                   // 4(G0)+1(G2) <= 16
        storage_buffers_per_stage: 0,                            // 0 == 0
        vertex_buffers: 2,                                       // 2 <= 8
        vertex_attributes: 12,                                   // 4 + 8 <= 16
        max_vertex_stride_bytes: std::mem::size_of::<InstanceData>(), // 128 B <= 255 B
        inter_stage_vars: 6,                                     // 6 <= 15
    };

    /// Returns `true` iff every resource count is strictly within `Limits::downlevel_webgl2_defaults()`.
    #[must_use]
    pub fn fits_limits(&self, limits: &wgpu::Limits) -> bool {
        self.bind_groups <= limits.max_bind_groups
            && (self.max_ubo_bytes as u64) <= limits.max_uniform_buffer_binding_size
            && self.total_ubos_per_stage <= limits.max_uniform_buffers_per_shader_stage
            && self.sampled_textures_per_stage <= limits.max_sampled_textures_per_shader_stage
            && self.samplers_per_stage <= limits.max_samplers_per_shader_stage
            && self.storage_buffers_per_stage <= limits.max_storage_buffers_per_shader_stage
            && self.vertex_buffers <= limits.max_vertex_buffers
            && self.vertex_attributes <= limits.max_vertex_attributes
            && (self.max_vertex_stride_bytes as u32) <= limits.max_vertex_buffer_array_stride
    }
}

/// Shared 4-tier bind-group layouts exposed so downstream 3D/CAD extension passes bind `@group(0)`
/// read-only and plug CAD/OIT state into `@group(1)` without slot collisions.
pub struct PbrBindGroupLayouts {
    pub view_global_bgl: wgpu::BindGroupLayout,
    pub shadow_view_bgl: wgpu::BindGroupLayout,
    pub phase_cad_bgl: wgpu::BindGroupLayout,
    pub material_bgl: wgpu::BindGroupLayout,
    pub draw_batch_bgl: wgpu::BindGroupLayout,
}

impl PbrBindGroupLayouts {
    pub fn new(device: &wgpu::Device) -> Self {
        let uniform_entry =
            |binding: u32, vis: wgpu::ShaderStages, min_size: usize| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: vis,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: std::num::NonZeroU64::new(min_size as u64),
                },
                count: None,
            };

        let vs_fs = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let fs = wgpu::ShaderStages::FRAGMENT;

        // @group(0): View Global
        let view_global_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tricore_g0_view_global_bgl"),
            entries: &[
                uniform_entry(0, vs_fs, std::mem::size_of::<ViewUniform>()),
                uniform_entry(1, vs_fs, std::mem::size_of::<LightsUniform>()),
                uniform_entry(2, fs, std::mem::size_of::<ClipPlanesUniform>()),
                uniform_entry(
                    3,
                    wgpu::ShaderStages::VERTEX,
                    std::mem::size_of::<SectorOffsetUniform>(),
                ),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: fs,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: fs,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: fs,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: fs,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: fs,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                float_tex_entry(9, true),
                float_tex_entry(10, true),
                float_tex_entry(11, true),
            ],
        });

        // @group(1): Phase / CAD Palette (b0..b2; b3..b5 reserved for OIT peel)
        let phase_cad_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tricore_g1_phase_cad_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: fs,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: fs,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                uniform_entry(2, fs, std::mem::size_of::<CadStyleUniform>()),
            ],
        });

        // @group(2): StandardMaterial
        let material_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tricore_g2_material_bgl"),
            entries: &[
                uniform_entry(0, vs_fs, std::mem::size_of::<MaterialUniform>()),
                float_tex_entry(1, true),
                float_tex_entry(2, true),
                float_tex_entry(3, true),
                float_tex_entry(4, true),
                float_tex_entry(5, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: fs,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        // @group(3): Per-draw / batch uniform
        let draw_batch_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tricore_g3_draw_batch_bgl"),
            entries: &[uniform_entry(
                0,
                vs_fs,
                std::mem::size_of::<DrawBatchUniform>(),
            )],
        });

        // @group(0) for shadow depth pass (excludes dir_shadow_map so DEPTH_STENCIL_WRITE never aliases RESOURCE)
        let shadow_view_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tricore_g0_shadow_view_bgl"),
            entries: &[
                uniform_entry(
                    0,
                    wgpu::ShaderStages::VERTEX,
                    std::mem::size_of::<LightsUniform>(),
                ),
                uniform_entry(1, fs, std::mem::size_of::<ClipPlanesUniform>()),
                uniform_entry(
                    2,
                    wgpu::ShaderStages::VERTEX,
                    std::mem::size_of::<SectorOffsetUniform>(),
                ),
            ],
        });

        Self {
            view_global_bgl,
            shadow_view_bgl,
            phase_cad_bgl,
            material_bgl,
            draw_batch_bgl,
        }
    }
}

fn float_tex_entry(binding: u32, filterable: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

/// Complete PBR + CSM pipeline set supporting both `FrontFace::Ccw` (normal) and `FrontFace::Cw`
/// (mirrored `det < 0`) opaque & translucent rendering across any [`DepthConvention`].
pub struct PbrPipelineSet {
    pub layouts: PbrBindGroupLayouts,
    pub opaque_ccw: wgpu::RenderPipeline,
    pub opaque_cw: wgpu::RenderPipeline,
    pub opaque_stencil_ccw: wgpu::RenderPipeline,
    pub opaque_stencil_cw: wgpu::RenderPipeline,
    pub translucent_ccw: wgpu::RenderPipeline,
    pub translucent_cw: wgpu::RenderPipeline,
    pub shadow_ccw: wgpu::RenderPipeline,
    pub shadow_cw: wgpu::RenderPipeline,
    pub color_format: wgpu::TextureFormat,
    pub depth_format: wgpu::TextureFormat,
    pub convention: DepthConvention,
}

impl PbrPipelineSet {
    pub fn new(
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        convention: DepthConvention,
    ) -> Self {
        let layouts = PbrBindGroupLayouts::new(device);
        let pbr_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tricore_pbr_shader"),
            source: wgpu::ShaderSource::Wgsl(PBR_WGSL.into()),
        });
        let shadow_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tricore_shadow_shader"),
            source: wgpu::ShaderSource::Wgsl(SHADOW_WGSL.into()),
        });

        let pbr_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tricore_pbr_pipeline_layout"),
            bind_group_layouts: &[
                Some(&layouts.view_global_bgl),
                Some(&layouts.phase_cad_bgl),
                Some(&layouts.material_bgl),
                Some(&layouts.draw_batch_bgl),
            ],
            immediate_size: 0,
        });

        let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tricore_shadow_pipeline_layout"),
            bind_group_layouts: &[
                Some(&layouts.shadow_view_bgl),
                Some(&layouts.draw_batch_bgl),
            ],
            immediate_size: 0,
        });

        let make_pbr =
            |label: &str, front_face: wgpu::FrontFace, translucent: bool, section_stencil: bool| {
                let stencil = if section_stencil && depth_format.has_stencil_aspect() {
                    let face = wgpu::StencilFaceState {
                        compare: wgpu::CompareFunction::GreaterEqual, // 128 >= stencil
                        fail_op: wgpu::StencilOperation::Keep,
                        depth_fail_op: wgpu::StencilOperation::Keep,
                        pass_op: wgpu::StencilOperation::Keep,
                    };
                    wgpu::StencilState {
                        front: face,
                        back: face,
                        read_mask: 0xFF,
                        write_mask: 0x00,
                    }
                } else {
                    wgpu::StencilState::default()
                };

                let blend = if translucent {
                    Some(wgpu::BlendState::ALPHA_BLENDING)
                } else {
                    None
                };

                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pbr_layout),
                    vertex: wgpu::VertexState {
                        module: &pbr_shader,
                        entry_point: Some("vs_main"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        buffers: &[
                            Some(MeshVertex::buffer_layout()),
                            Some(InstanceData::buffer_layout()),
                        ],
                    },
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        front_face,
                        cull_mode: Some(wgpu::Face::Back),
                        ..Default::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: depth_format,
                        depth_write_enabled: Some(!translucent),
                        depth_compare: Some(convention.compare_less_equal()),
                        stencil,
                        bias: wgpu::DepthBiasState::default(),
                    }),
                    multisample: wgpu::MultisampleState::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &pbr_shader,
                        entry_point: Some("fs_main"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: color_format,
                            blend,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    multiview_mask: None,
                    cache: None,
                })
            };

        let make_shadow = |label: &str, front_face: wgpu::FrontFace| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&shadow_layout),
                vertex: wgpu::VertexState {
                    module: &shadow_shader,
                    entry_point: Some("vs_shadow"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[
                        Some(MeshVertex::buffer_layout()),
                        Some(InstanceData::buffer_layout()),
                    ],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face,
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(convention.compare_less_equal()),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shadow_shader,
                    entry_point: Some("fs_shadow"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[],
                }),
                multiview_mask: None,
                cache: None,
            })
        };

        let opaque_ccw = make_pbr("tricore_pbr_opaque_ccw", wgpu::FrontFace::Ccw, false, false);
        let opaque_cw = make_pbr("tricore_pbr_opaque_cw", wgpu::FrontFace::Cw, false, false);
        let opaque_stencil_ccw = make_pbr(
            "tricore_pbr_opaque_stencil_ccw",
            wgpu::FrontFace::Ccw,
            false,
            true,
        );
        let opaque_stencil_cw = make_pbr(
            "tricore_pbr_opaque_stencil_cw",
            wgpu::FrontFace::Cw,
            false,
            true,
        );
        let translucent_ccw = make_pbr(
            "tricore_pbr_translucent_ccw",
            wgpu::FrontFace::Ccw,
            true,
            false,
        );
        let translucent_cw = make_pbr(
            "tricore_pbr_translucent_cw",
            wgpu::FrontFace::Cw,
            true,
            false,
        );
        let shadow_ccw = make_shadow("tricore_shadow_ccw", wgpu::FrontFace::Ccw);
        let shadow_cw = make_shadow("tricore_shadow_cw", wgpu::FrontFace::Cw);

        Self {
            layouts,
            opaque_ccw,
            opaque_cw,
            opaque_stencil_ccw,
            opaque_stencil_cw,
            translucent_ccw,
            translucent_cw,
            shadow_ccw,
            shadow_cw,
            color_format,
            depth_format,
            convention,
        }
    }
}
