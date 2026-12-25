//! Phase 4 PBR Order-Independent Transparency (`FullDepthPeel`: `K = 4` depth-peel passes +
//! `Rgba16Float` 2-MRT tail + `graphics_core::oit::OitResolvePipeline` + premultiplied
//! `AlphaBlitPipeline` composite over the opaque scene).
//!
//! Uses non-colliding `@group(1) b3..b5` (`opaque_depth`, `prev_depth`, `PeelPassUniform`)
//! alongside `@group(1) b0..b2` CAD state and preserves CCW/CW mirrored face winding.

use graphics_core::caps::{DeviceCaps, OitTier};
use graphics_core::depth::DepthConvention;
use graphics_core::oit::{
    OitResolvePipeline, OitScratchSet, PEEL_LAYER_COUNT, PEEL_Z_THRESHOLD_WGSL_SNIPPET,
    PeelPassUniform,
};
use graphics_core::pipelines::AlphaBlitPipeline;
use graphics_core::wgpu;

use crate::scene::{InstanceData, MeshVertex};

use super::{CadStyleUniform, PBR_WGSL, PbrBindGroupLayouts};

/// Non-colliding PBR OIT peel & tail WGSL suffix (`@group(1) b3..b5`).
pub const PBR_OIT_WGSL: &str = include_str!("pbr_oit.wgsl");

/// Minimum `max_sampled_textures_per_shader_stage` required by PBR OIT peel/tail
/// (`4` in `@group(0)` + `4` in `@group(1)` + `5` in `@group(2)` = `13`).
const MIN_PBR_OIT_SAMPLED_TEXTURES: u32 = 13;

/// Returns the combined PBR + OIT depth-peeling WGSL source (used only on `OitTier::FullDepthPeel`).
#[must_use]
pub fn pbr_oit_wgsl() -> String {
    format!("{PBR_WGSL}\n{PEEL_Z_THRESHOLD_WGSL_SNIPPET}\n{PBR_OIT_WGSL}")
}

/// Creates the non-colliding `@group(1) b0..b5` bind-group layout binding CAD state (`b0..b2`)
/// simultaneously with OIT depth-peel inputs (`b3` `opaque_depth`, `b4` `prev_depth`,
/// `b5` `PeelPassUniform`).
#[must_use]
pub fn create_phase_cad_oit_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let fs = wgpu::ShaderStages::FRAGMENT;
    let uint_tex = |binding: u32| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: fs,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Uint,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    let depth_tex = |binding: u32| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: fs,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Depth,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    let ubo = |binding: u32, min_size: usize| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: fs,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: std::num::NonZeroU64::new(min_size as u64),
        },
        count: None,
    };

    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("tricore_g1_phase_cad_oit_bgl"),
        entries: &[
            uint_tex(0),
            uint_tex(1),
            ubo(2, std::mem::size_of::<CadStyleUniform>()),
            depth_tex(3),
            depth_tex(4),
            ubo(5, std::mem::size_of::<PeelPassUniform>()),
        ],
    })
}

/// Complete PBR `FullDepthPeel` pipeline bundle (CCW/CW peel & tail, fullscreen resolve,
/// and premultiplied alpha-over blit onto the scene color target).
pub struct PbrOitPipelines {
    pub phase_cad_oit_bgl: wgpu::BindGroupLayout,
    pub peel_ccw: wgpu::RenderPipeline,
    pub peel_cw: wgpu::RenderPipeline,
    pub tail_ccw: wgpu::RenderPipeline,
    pub tail_cw: wgpu::RenderPipeline,
    pub peel_uniforms: [wgpu::Buffer; PEEL_LAYER_COUNT],
    pub resolve: OitResolvePipeline,
    pub alpha_blit: AlphaBlitPipeline,
    pub color_format: wgpu::TextureFormat,
    pub depth_format: wgpu::TextureFormat,
    pub convention: DepthConvention,
}

impl PbrOitPipelines {
    /// Creates the PBR OIT pipelines when `caps` supports `OitTier::FullDepthPeel` with at least
    /// 13 sampled textures per fragment stage; returns `None` on WebGL2 / downlevel adapters.
    #[must_use]
    pub fn new(
        device: &wgpu::Device,
        caps: &DeviceCaps,
        layouts: &PbrBindGroupLayouts,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        convention: DepthConvention,
    ) -> Option<Self> {
        if caps.oit_tier() != OitTier::FullDepthPeel
            || caps.max_sampled_textures_per_shader_stage < MIN_PBR_OIT_SAMPLED_TEXTURES
        {
            return None;
        }

        let phase_cad_oit_bgl = create_phase_cad_oit_bgl(device);
        let wgsl = pbr_oit_wgsl();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tricore_pbr_oit_shader"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tricore_pbr_oit_pipeline_layout"),
            bind_group_layouts: &[
                Some(&layouts.view_global_bgl),
                Some(&phase_cad_oit_bgl),
                Some(&layouts.material_bgl),
                Some(&layouts.draw_batch_bgl),
            ],
            immediate_size: 0,
        });

        let make_peel = |label: &str, front_face: wgpu::FrontFace| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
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
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(convention.compare_less()),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_pbr_oit_peel"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };

        let make_tail = |label: &str, front_face: wgpu::FrontFace| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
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
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_pbr_oit_tail"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &OitScratchSet::tail_color_targets(),
                }),
                multiview_mask: None,
                cache: None,
            })
        };

        let peel_ccw = make_peel("tricore_pbr_oit_peel_ccw", wgpu::FrontFace::Ccw);
        let peel_cw = make_peel("tricore_pbr_oit_peel_cw", wgpu::FrontFace::Cw);
        let tail_ccw = make_tail("tricore_pbr_oit_tail_ccw", wgpu::FrontFace::Ccw);
        let tail_cw = make_tail("tricore_pbr_oit_tail_cw", wgpu::FrontFace::Cw);
        let peel_uniforms =
            OitScratchSet::create_peel_pass_uniforms(device, convention, depth_format);
        let resolve = OitResolvePipeline::new(device, color_format, depth_format, convention);
        let alpha_blit = AlphaBlitPipeline::new(device, color_format);

        Some(Self {
            phase_cad_oit_bgl,
            peel_ccw,
            peel_cw,
            tail_ccw,
            tail_cw,
            peel_uniforms,
            resolve,
            alpha_blit,
            color_format,
            depth_format,
            convention,
        })
    }

    /// Creates a `@group(1)` bind group binding CAD state (`b0..b2`) alongside OIT peel depth
    /// views (`b3`, `b4`) and `PeelPassUniform` (`b5`).
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn create_peel_bind_group(
        &self,
        device: &wgpu::Device,
        palette_view: &wgpu::TextureView,
        inst_override_view: &wgpu::TextureView,
        cad_style_buf: &wgpu::Buffer,
        opaque_depth_only_view: &wgpu::TextureView,
        prev_depth_only_view: &wgpu::TextureView,
        pass_idx: usize,
    ) -> wgpu::BindGroup {
        let clamped_idx = pass_idx.min(PEEL_LAYER_COUNT - 1);
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tricore_g1_phase_cad_oit_bg"),
            layout: &self.phase_cad_oit_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(palette_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(inst_override_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: cad_style_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(opaque_depth_only_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(prev_depth_only_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.peel_uniforms[clamped_idx].as_entire_binding(),
                },
            ],
        })
    }
}

/// Lazily allocated OIT scratch buffers and premultiplied resolve target for Phase 4.
///
/// Allocated ONLY when translucent draws are present under `OitTier::FullDepthPeel`.
pub struct PbrOitScratch {
    pub scratch: OitScratchSet,
    _resolved_color_tex: wgpu::Texture,
    pub resolved_color_view: wgpu::TextureView,
    _resolved_depth_tex: wgpu::Texture,
    pub resolved_depth_view: wgpu::TextureView,
    pub resolve_bg: wgpu::BindGroup,
    pub blit_bg: wgpu::BindGroup,
    opaque_cleared: bool,
}

impl PbrOitScratch {
    #[must_use]
    pub fn new(
        device: &wgpu::Device,
        pipelines: &PbrOitPipelines,
        width: u32,
        height: u32,
    ) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let scratch =
            OitScratchSet::new(device, w, h, pipelines.color_format, pipelines.depth_format);
        let resolved_color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tricore_oit_resolved_color"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: pipelines.color_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let resolved_color_view =
            resolved_color_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let resolved_depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tricore_oit_resolved_depth"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: pipelines.depth_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let resolved_depth_view = resolved_depth_tex.create_view(&wgpu::TextureViewDescriptor {
            aspect: wgpu::TextureAspect::All,
            ..Default::default()
        });

        let resolve_bg = pipelines.resolve.create_bind_group(device, &scratch);
        let blit_bg = pipelines
            .alpha_blit
            .create_bind_group(device, &resolved_color_view);

        Self {
            scratch,
            _resolved_color_tex: resolved_color_tex,
            resolved_color_view,
            _resolved_depth_tex: resolved_depth_tex,
            resolved_depth_view,
            resolve_bg,
            blit_bg,
            opaque_cleared: false,
        }
    }

    /// Reallocates scratch textures and cached bind groups only when `(width, height)` changes.
    pub fn ensure_dimensions(
        &mut self,
        device: &wgpu::Device,
        pipelines: &PbrOitPipelines,
        width: u32,
        height: u32,
    ) {
        let w = width.max(1);
        let h = height.max(1);
        if self.scratch.width == w && self.scratch.height == h {
            return;
        }
        *self = Self::new(device, pipelines, w, h);
    }

    /// Clears `scratch.opaque_color` (transparent) and `scratch.opaque_depth` (`clear_depth`)
    /// once after allocation/resize so `OitResolvePipeline` emits pure translucent premultiplied
    /// layers without double-blending an opaque copy.
    pub fn clear_empty_opaque_if_needed(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        convention: DepthConvention,
    ) {
        if self.opaque_cleared {
            return;
        }
        let stencil_ops = self
            .scratch
            .opaque_depth_format
            .has_stencil_aspect()
            .then_some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(0),
                store: wgpu::StoreOp::Store,
            });
        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("tricore_oit_clear_empty_opaque"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.scratch.opaque_color_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.scratch.opaque_depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(convention.clear_depth()),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        self.opaque_cleared = true;
    }
}
