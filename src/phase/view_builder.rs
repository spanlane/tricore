//! `ViewBuilder` and 4-stage `SceneRenderer` (`begin_frame` -> `prepare` -> `render_view` ->
//! `before_submit`) orchestrating CSM shadows, CCW/CW instanced PBR, OIT/sorted alpha, and
//! extension phases with zero VBO/instance re-uploads on camera orbit.

use std::collections::HashMap;

use glam::{DVec3, Mat4};
use graphics_core::caps::{DeviceCaps, DrawOffsetPolicy};
use graphics_core::depth::DepthConvention;
use graphics_core::oit::{OitResolvePipeline, OitScratchSet};
use graphics_core::rte::SectorOffsetUniform;
use graphics_core::wgpu;

use crate::camera::Camera3D64;
use crate::pbr::{
    CadStyleUniform, CsmConfig, DefaultPbrTextures, DrawBatchUniform, LightsUniform,
    MAX_SHADOW_CASCADES, MaterialUniform, PbrOitPipelines, PbrOitScratch, PbrPipelineSet,
    ShadowAtlas, ViewUniform, build_csm_cascades,
};
use crate::scene::{ClipPlanesUniform, MaterialId, SceneWorld};

use super::{DrawPhase, DrawPhaseManager, PhasePassContext, QueueableDrawData};

/// Borrowed color + depth/depth-only target views passed to [`SceneRenderer::render_view`].
pub struct ViewRenderTarget<'a> {
    pub color_view: &'a wgpu::TextureView,
    pub depth_view: &'a wgpu::TextureView,
    pub depth_only_view: &'a wgpu::TextureView,
    pub width: u32,
    pub height: u32,
}

/// Per-view configuration driving [`SceneRenderer::render_view`].
#[derive(Clone, Copy, Debug)]
pub struct ViewBuilder {
    pub clear_color: wgpu::Color,
    pub enable_shadows: bool,
    pub enable_oit: bool,
    pub section_caps_active: bool,
    pub override_draw_policy: Option<DrawOffsetPolicy>,
}

impl Default for ViewBuilder {
    fn default() -> Self {
        Self {
            clear_color: wgpu::Color {
                r: 0.08,
                g: 0.09,
                b: 0.11,
                a: 1.0,
            },
            enable_shadows: true,
            enable_oit: false,
            section_caps_active: false,
            override_draw_policy: None,
        }
    }
}

impl ViewBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub const fn with_clear_color(mut self, color: wgpu::Color) -> Self {
        self.clear_color = color;
        self
    }

    #[must_use]
    pub const fn with_shadows(mut self, enable: bool) -> Self {
        self.enable_shadows = enable;
        self
    }

    #[must_use]
    pub const fn with_oit(mut self, enable: bool) -> Self {
        self.enable_oit = enable;
        self
    }

    #[must_use]
    pub const fn with_section_caps_active(mut self, active: bool) -> Self {
        self.section_caps_active = active;
        self
    }

    #[must_use]
    pub const fn with_draw_offset_policy(mut self, policy: DrawOffsetPolicy) -> Self {
        self.override_draw_policy = Some(policy);
        self
    }
}

pub(super) struct MaterialGpuEntry {
    pub(super) uniform_buf: wgpu::Buffer,
    pub(super) bind_group: wgpu::BindGroup,
    pub(super) last_uniform: MaterialUniform,
}

/// 4-stage retained 3D scene renderer (`begin_frame` -> `prepare` -> `render_view` -> `before_submit`).
pub struct SceneRenderer {
    pub pipelines: PbrPipelineSet,
    pub csm_config: CsmConfig,
    pub shadow_atlas: ShadowAtlas,
    pub default_textures: DefaultPbrTextures,
    pub phase_manager: DrawPhaseManager,

    view_buf: wgpu::Buffer,
    lights_buf: wgpu::Buffer,
    clip_buf: wgpu::Buffer,
    sectors_buf: wgpu::Buffer,
    pub(super) cad_style_buf: wgpu::Buffer,
    _batch_buf: wgpu::Buffer,
    _shadow_cascade_bufs: [wgpu::Buffer; MAX_SHADOW_CASCADES],
    pub(super) shadow_cascade_bgs: [wgpu::BindGroup; MAX_SHADOW_CASCADES],

    linear_repeat_sampler: wgpu::Sampler,
    pub(super) view_global_bg: wgpu::BindGroup,
    pub(super) shadow_view_bg: wgpu::BindGroup,
    pub(super) phase_cad_bg: wgpu::BindGroup,
    pub(super) default_batch_bg: wgpu::BindGroup,

    pub(super) material_cache: HashMap<MaterialId, MaterialGpuEntry>,
    pub(super) oit_pipelines: Option<PbrOitPipelines>,
    pub(super) oit_scratch: Option<PbrOitScratch>,

    pub(super) last_view_rte: Mat4,
    pub(super) last_sector_offsets: SectorOffsetUniform,
    pub(super) sorted_translucent_items: Vec<(usize, u32)>,
    pub(super) sorted_translucent_queue: Vec<QueueableDrawData>,

    last_lights_uniform: Option<LightsUniform>,
    last_clip_uniform: Option<ClipPlanesUniform>,
    pub(super) active_cascades: usize,
    shadow_pass_active: bool,
    pub frame_index: u64,
}

impl SceneRenderer {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        caps: &DeviceCaps,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        convention: DepthConvention,
    ) -> Self {
        let pipelines = PbrPipelineSet::new(device, color_format, depth_format, convention);
        let mut csm_config = CsmConfig::default();
        if matches!(caps.backend, wgpu::Backend::Gl) {
            csm_config.cascade_count = 1;
        }
        let shadow_atlas = ShadowAtlas::new(device, csm_config.tile_size);
        let default_textures = DefaultPbrTextures::new(device, queue);

        let create_ubo = |label: &str, size: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };

        let view_buf = create_ubo("tricore_view_u", std::mem::size_of::<ViewUniform>());
        let lights_buf = create_ubo("tricore_lights_u", std::mem::size_of::<LightsUniform>());
        let clip_buf = create_ubo("tricore_clip_u", std::mem::size_of::<ClipPlanesUniform>());
        let sectors_buf = create_ubo(
            "tricore_sectors_u",
            std::mem::size_of::<SectorOffsetUniform>(),
        );
        let cad_style_buf = create_ubo(
            "tricore_cad_style_u",
            std::mem::size_of::<CadStyleUniform>(),
        );
        let batch_buf = create_ubo("tricore_batch_u", std::mem::size_of::<DrawBatchUniform>());

        queue.write_buffer(
            &cad_style_buf,
            0,
            bytemuck::bytes_of(&CadStyleUniform::default()),
        );
        queue.write_buffer(
            &batch_buf,
            0,
            bytemuck::bytes_of(&DrawBatchUniform::default()),
        );

        let shadow_cascade_bufs: [wgpu::Buffer; MAX_SHADOW_CASCADES] = std::array::from_fn(|i| {
            let buf = create_ubo(
                "tricore_shadow_cascade_select",
                std::mem::size_of::<DrawBatchUniform>(),
            );
            let u = DrawBatchUniform {
                meta: [i as u32, 0, 0, 0],
                ..Default::default()
            };
            queue.write_buffer(&buf, 0, bytemuck::bytes_of(&u));
            buf
        });
        let shadow_cascade_bgs: [wgpu::BindGroup; MAX_SHADOW_CASCADES] = std::array::from_fn(|i| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tricore_shadow_cascade_bg"),
                layout: &pipelines.layouts.draw_batch_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: shadow_cascade_bufs[i].as_entire_binding(),
                }],
            })
        });

        let linear_repeat_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("tricore_linear_repeat"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let linear_clamp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("tricore_linear_clamp"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let nearest_clamp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("tricore_nearest_clamp"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let shadow_comparison_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("tricore_shadow_cmp"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(convention.compare_less_equal()),
            ..Default::default()
        });

        let view_global_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tricore_g0_view_global_bg"),
            layout: &pipelines.layouts.view_global_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: view_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: lights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: clip_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: sectors_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&linear_repeat_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(&linear_clamp_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(&nearest_clamp_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::Sampler(&shadow_comparison_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&shadow_atlas.depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(&default_textures.white_view),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::TextureView(&default_textures.white_view),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: wgpu::BindingResource::TextureView(&default_textures.brdf_lut_view),
                },
            ],
        });

        let shadow_view_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tricore_g0_shadow_view_bg"),
            layout: &pipelines.layouts.shadow_view_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: lights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: clip_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: sectors_buf.as_entire_binding(),
                },
            ],
        });

        let phase_cad_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tricore_g1_phase_cad_bg"),
            layout: &pipelines.layouts.phase_cad_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(
                        &default_textures.palette_dummy_view,
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(
                        &default_textures.palette_dummy_view,
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: cad_style_buf.as_entire_binding(),
                },
            ],
        });

        let default_batch_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tricore_g3_default_batch_bg"),
            layout: &pipelines.layouts.draw_batch_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: batch_buf.as_entire_binding(),
            }],
        });

        let oit_pipelines = PbrOitPipelines::new(
            device,
            caps,
            &pipelines.layouts,
            color_format,
            depth_format,
            convention,
        );

        Self {
            pipelines,
            csm_config,
            shadow_atlas,
            default_textures,
            phase_manager: DrawPhaseManager::new(),
            view_buf,
            lights_buf,
            clip_buf,
            sectors_buf,
            cad_style_buf,
            _batch_buf: batch_buf,
            _shadow_cascade_bufs: shadow_cascade_bufs,
            shadow_cascade_bgs,
            linear_repeat_sampler,
            view_global_bg,
            shadow_view_bg,
            phase_cad_bg,
            default_batch_bg,
            material_cache: HashMap::new(),
            oit_pipelines,
            oit_scratch: None,
            last_view_rte: Mat4::IDENTITY,
            last_sector_offsets: SectorOffsetUniform::new(),
            sorted_translucent_items: Vec::new(),
            sorted_translucent_queue: Vec::new(),
            last_lights_uniform: None,
            last_clip_uniform: None,
            active_cascades: 0,
            shadow_pass_active: false,
            frame_index: 0,
        }
    }

    /// Stage 1: Resets per-frame upload metrics and advances the frame counter.
    pub fn begin_frame(&mut self, scene: &mut SceneWorld) {
        self.frame_index = self.frame_index.saturating_add(1);
        scene.upload_metrics.reset();
    }

    /// Stage 2: Propagates dirty transforms, uploads ONLY dirty geometry/instances/materials,
    /// and uploads compact per-frame RTE view + sector-offset uniforms (`<= 4_480 B` on orbit).
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &mut SceneWorld,
        camera: &Camera3D64,
        viewport_w: u32,
        viewport_h: u32,
        enable_shadows: bool,
    ) {
        scene.prepare_gpu(device, queue);
        self.sync_materials(device, queue, scene);

        let rte_origin = camera.rte_origin_f64();
        let convention = self.pipelines.convention;

        // Pack lights and CSM cascades; upload LightsUniform only when changed.
        let mut lights_u = LightsUniform::new();
        let shadow_dir = lights_u.pack_lights(
            scene.lights.iter().map(|(_, l)| l),
            rte_origin,
            [0.15, 0.16, 0.18],
            1.0,
        );
        if enable_shadows && let Some(dir) = shadow_dir {
            let focus = camera.target_f64;
            let count = self.csm_config.cascade_count.clamp(1, MAX_SHADOW_CASCADES);
            lights_u.counts[2] = count as u32;
            lights_u.cascades =
                build_csm_cascades(&self.csm_config, dir, focus, rte_origin, convention);
            self.active_cascades = count;
            self.shadow_pass_active = true;
        } else {
            self.active_cascades = 0;
            self.shadow_pass_active = false;
        }

        if self.last_lights_uniform.as_ref() != Some(&lights_u) {
            let bytes = bytemuck::bytes_of(&lights_u);
            queue.write_buffer(&self.lights_buf, 0, bytes);
            scene.upload_metrics.uniform_bytes_uploaded += bytes.len() as u64;
            self.last_lights_uniform = Some(lights_u);
        }

        // Upload ClipPlanesUniform only when clip planes exist or changed.
        let clip_u = ClipPlanesUniform::from_world_planes(&scene.clip_planes, rte_origin);
        if self.last_clip_uniform.as_ref() != Some(&clip_u) {
            let bytes = bytemuck::bytes_of(&clip_u);
            queue.write_buffer(&self.clip_buf, 0, bytes);
            scene.upload_metrics.uniform_bytes_uploaded += bytes.len() as u64;
            self.last_clip_uniform = Some(clip_u);
        }

        // Always upload ViewUniform (384 B) + SectorOffsetUniform (4_096 B) = 4_480 B on orbit.
        let view_u = ViewUniform::from_camera(
            camera,
            rte_origin,
            convention,
            viewport_w,
            viewport_h,
            self.active_cascades as u32,
            self.shadow_pass_active,
        );
        let view_bytes = bytemuck::bytes_of(&view_u);
        queue.write_buffer(&self.view_buf, 0, view_bytes);
        scene.upload_metrics.uniform_bytes_uploaded += view_bytes.len() as u64;
        self.last_view_rte = Mat4::from_cols_array_2d(&view_u.view_rte);

        let sectors_u = scene.build_sector_offsets(rte_origin);
        let sector_bytes = bytemuck::bytes_of(&sectors_u);
        queue.write_buffer(&self.sectors_buf, 0, sector_bytes);
        scene.upload_metrics.uniform_bytes_uploaded += sector_bytes.len() as u64;
        self.last_sector_offsets = sectors_u;

        self.phase_manager.prepare_all(device, queue, scene);
    }

    /// Stage 3: Executes the canonical 8-phase `DrawPhase` pipeline for a single viewport.
    #[allow(clippy::too_many_arguments)]
    pub fn render_view(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        caps: &DeviceCaps,
        encoder: &mut wgpu::CommandEncoder,
        scene: &SceneWorld,
        target: &ViewRenderTarget<'_>,
        builder: &ViewBuilder,
    ) {
        let policy = builder
            .override_draw_policy
            .unwrap_or_else(|| caps.draw_offset_policy());
        let convention = self.pipelines.convention;

        // Phase 0..3 execute before Phase 4 (which mutably lazily allocates OIT scratch only when
        // translucent batches exist under FullDepthPeel).
        {
            let ctx = PhasePassContext {
                device,
                queue,
                caps,
                convention,
                color_view: target.color_view,
                depth_view: target.depth_view,
                depth_only_view: target.depth_only_view,
                view_global_bind_group: &self.view_global_bg,
                phase_cad_bind_group: &self.phase_cad_bg,
                viewport_size: [target.width, target.height],
                section_caps_active: builder.section_caps_active,
                scene,
            };

            // Phase 0: ShadowCascade
            if builder.enable_shadows && self.shadow_pass_active && self.active_cascades > 0 {
                self.encode_shadow_pass(encoder, scene, policy);
            }
            self.phase_manager
                .render_phase(DrawPhase::ShadowCascade, encoder, &ctx);

            // Phase 1: A0OccluderAndSectionCap (downstream section caps + A0 occluders)
            self.phase_manager
                .render_phase(DrawPhase::A0OccluderAndSectionCap, encoder, &ctx);

            // Phase 2: OpaquePbr (LoadOp::Load + stencil GreaterEqual when section_caps_active)
            self.encode_opaque_pbr_pass(encoder, scene, target, builder, policy);
            self.phase_manager
                .render_phase(DrawPhase::OpaquePbr, encoder, &ctx);

            // Phase 3: CadWideEdges
            self.phase_manager
                .render_phase(DrawPhase::CadWideEdges, encoder, &ctx);
        }

        // Phase 4: TranslucentOitOrSorted (K=4 Depth Peel + Tail + Resolve, or Far-to-Near Sorted Alpha)
        self.encode_translucent_pass(device, caps, encoder, scene, target, builder, policy);

        {
            let ctx = PhasePassContext {
                device,
                queue,
                caps,
                convention,
                color_view: target.color_view,
                depth_view: target.depth_view,
                depth_only_view: target.depth_only_view,
                view_global_bind_group: &self.view_global_bg,
                phase_cad_bind_group: &self.phase_cad_bg,
                viewport_size: [target.width, target.height],
                section_caps_active: builder.section_caps_active,
                scene,
            };

            self.phase_manager
                .render_phase(DrawPhase::TranslucentOitOrSorted, encoder, &ctx);

            // Phase 5: PickPass
            self.phase_manager
                .render_phase(DrawPhase::PickPass, encoder, &ctx);

            // Phase 6: AlwaysOnTopAndGizmo
            self.phase_manager
                .render_phase(DrawPhase::AlwaysOnTopAndGizmo, encoder, &ctx);

            // Phase 7: PostAndTonemap
            self.phase_manager
                .render_phase(DrawPhase::PostAndTonemap, encoder, &ctx);
        }
    }

    /// Stage 4: Deterministic frame-end GPU resource reclamation.
    pub fn before_submit(&mut self, scene: &mut SceneWorld) -> usize {
        scene.drop_queue.flush()
    }

    #[must_use]
    pub fn view_global_bind_group(&self) -> &wgpu::BindGroup {
        &self.view_global_bg
    }

    #[must_use]
    pub fn oit_resolve_pipeline(&self) -> Option<&OitResolvePipeline> {
        self.oit_pipelines.as_ref().map(|p| &p.resolve)
    }

    #[must_use]
    pub fn oit_scratch(&self) -> Option<&OitScratchSet> {
        self.oit_scratch.as_ref().map(|s| &s.scratch)
    }

    /// Exposes the `@group(0)` view uniform buffer and sector buffer for sharing with pick passes.
    #[must_use]
    pub fn view_uniform_buffer(&self) -> &wgpu::Buffer {
        &self.view_buf
    }

    #[must_use]
    pub fn clip_planes_buffer(&self) -> &wgpu::Buffer {
        &self.clip_buf
    }

    #[must_use]
    pub fn sector_offsets_buffer(&self) -> &wgpu::Buffer {
        &self.sectors_buf
    }

    #[must_use]
    pub fn cad_style_buffer(&self) -> &wgpu::Buffer {
        &self.cad_style_buf
    }

    fn sync_materials(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, scene: &SceneWorld) {
        for (mat_id, mat) in scene.materials.iter() {
            let uniform = mat.to_uniform();
            if let Some(entry) = self.material_cache.get_mut(&mat_id) {
                if entry.last_uniform != uniform {
                    queue.write_buffer(&entry.uniform_buf, 0, bytemuck::bytes_of(&uniform));
                    entry.last_uniform = uniform;
                }
            } else {
                let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("tricore_material_u"),
                    size: std::mem::size_of::<MaterialUniform>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                queue.write_buffer(&uniform_buf, 0, bytemuck::bytes_of(&uniform));
                let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("tricore_g2_material_bg"),
                    layout: &self.pipelines.layouts.material_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(
                                &self.default_textures.white_view,
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(
                                &self.default_textures.white_view,
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(
                                &self.default_textures.normal_view,
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(
                                &self.default_textures.black_view,
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::TextureView(
                                &self.default_textures.white_view,
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: wgpu::BindingResource::Sampler(&self.linear_repeat_sampler),
                        },
                    ],
                });
                self.material_cache.insert(
                    mat_id,
                    MaterialGpuEntry {
                        uniform_buf,
                        bind_group,
                        last_uniform: uniform,
                    },
                );
            }
        }
    }
}

/// Utility for checking `f64` world-to-NDC projection accuracy against GPU RTE path.
#[must_use]
pub fn project_world_point_f64(
    world_pos: DVec3,
    camera: &Camera3D64,
    convention: DepthConvention,
    aspect: f64,
) -> DVec3 {
    let rte = camera.rte_origin_f64();
    let vp = camera.view_proj_rte_f64(rte, convention, aspect);
    vp.project_point3(world_pos - rte)
}
