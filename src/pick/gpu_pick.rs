//! `GpuIdPickBackend`: cropped `16x16` `Rgba32Uint` GPU ID picking with `PickReadbackRing`,
//! stale `(scene_rev, camera_rev)` rejection, mirrored `FrontFace::Cw` winding, section clip
//! planes, downstream `16x16` section-cap hook, and exact `f64` world-hit reconstruction.

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use glam::{DMat4, DVec2, DVec3};
use graphics_core::caps::{DeviceCaps, DrawOffsetPolicy};
use graphics_core::depth::DepthConvention;
use graphics_core::math::ViewportRect;
use graphics_core::readback::{PickReadbackRing, PickRoi, ReadbackError, ReadbackSlotId};
use graphics_core::rte::SectorOffsetUniform;
use graphics_core::wgpu;

use crate::camera::Camera3D64;
use crate::scene::{ClipPlanesUniform, InstanceData, MeshVertex, SceneWorld};

use super::{FramePickTable, PickHit, PickKind, PickTicket};

/// Default cropped pick region side length (`16x16` pixels).
pub const DEFAULT_PICK_ROI_SIZE: u32 = 16;

/// WGSL source for the WebGL2-safe `Rgba32Uint` GPU ID pick shader.
pub const PICK_WGSL: &str = include_str!("pick.wgsl");

/// 80-byte cropped pick view uniform bound at `@group(0) @binding(0)` in `pick.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct PickViewUniform {
    pub cropped_vp_rte: [[f32; 4]; 4],
    /// `[kind_flags, is_reverse_z, 0, 0]`
    pub meta: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<PickViewUniform>() == 80);

/// Borrowed GPU resources exposed to downstream [`PickCapHook`] implementations (e.g. `graphics-3d`
/// mirrored `16x16` depth-stencil section-cap subpass inside `PickPass`).
pub struct PickPassResources<'a> {
    pub color_view: &'a wgpu::TextureView,
    pub depth_view: &'a wgpu::TextureView,
    pub depth_format: wgpu::TextureFormat,
    pub convention: DepthConvention,
    pub roi: PickRoi,
    pub cropped_vp_rte_f64: DMat4,
    pub rte_origin_f64: DVec3,
    pub pick_bind_group: &'a wgpu::BindGroup,
}

/// Extension hook allowing downstream `graphics-3d` to execute its mirrored `16x16` depth-stencil
/// section-cap subpass before `GpuIdPickBackend`'s opaque mesh pick pass.
pub trait PickCapHook {
    /// Encodes `StencilInit -> SectionCount -> PickCapFill -> SectionCapDepth` into `encoder`.
    /// Returns `true` when section caps were rendered (so opaque pick uses `LoadOp::Load` +
    /// `stencil_compare: GreaterEqual` `128 >= stencil`).
    fn encode_cap_subpass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        resources: &PickPassResources<'_>,
        scene: &SceneWorld,
    ) -> bool;
}

/// Decoded single `Rgba32Uint` texel from `pick.wgsl`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecodedPickTexel {
    pub instance_slot: u32,
    pub sub_local: u32,
    pub kind: PickKind,
    pub cap_plane_idx: u8,
    pub ndc_depth: f32,
}

/// Decodes a raw `[x, y, z, w]` `Rgba32Uint` pick texel. Returns `None` for sky (`x == 0`).
#[must_use]
pub fn decode_pick_texel(texel: [u32; 4]) -> Option<DecodedPickTexel> {
    if texel[0] == 0 {
        return None;
    }
    let kind = PickKind::from_kind_flags(texel[2])?;
    Some(DecodedPickTexel {
        instance_slot: texel[0],
        sub_local: texel[1],
        kind,
        cap_plane_idx: PickKind::cap_plane_index(texel[2]),
        ndc_depth: f32::from_bits(texel[3]),
    })
}

/// Reconstructs exact `f64` world-space hit position from a pixel `(px, py)` inside a `roi_w x roi_h`
/// cropped pick attachment and its fragment depth `ndc_depth = f32::from_bits(texel[3])`.
#[must_use]
pub fn reconstruct_world_pos_f64(
    px: u32,
    py: u32,
    roi_w: u32,
    roi_h: u32,
    ndc_depth: f32,
    inv_cropped_vp_rte: DMat4,
    rte_origin_f64: DVec3,
) -> DVec3 {
    let ndc_x = ((px as f64 + 0.5) / (roi_w.max(1) as f64)) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((py as f64 + 0.5) / (roi_h.max(1) as f64)) * 2.0;
    let p_rte = inv_cropped_vp_rte.project_point3(DVec3::new(ndc_x, ndc_y, ndc_depth as f64));
    rte_origin_f64 + p_rte
}

#[derive(Clone, Copy, Debug)]
struct PendingPickMeta {
    inv_cropped_vp_rte: DMat4,
    rte_origin_f64: DVec3,
    cursor_local_px: [u32; 2],
    roi_size: u32,
}

/// Cropped `NxN` (`16x16`) `Rgba32Uint` GPU ID picking backend backed by [`PickReadbackRing`].
pub struct GpuIdPickBackend {
    roi_size: u32,
    convention: DepthConvention,
    depth_format: wgpu::TextureFormat,
    pick_color_tex: wgpu::Texture,
    pick_color_view: wgpu::TextureView,
    pick_depth_tex: wgpu::Texture,
    pick_depth_view: wgpu::TextureView,
    pick_bgl: wgpu::BindGroupLayout,
    pick_view_buf: wgpu::Buffer,
    clip_buf: wgpu::Buffer,
    sectors_buf: wgpu::Buffer,
    pick_bg: wgpu::BindGroup,
    pipeline_ccw: wgpu::RenderPipeline,
    pipeline_cw: wgpu::RenderPipeline,
    pipeline_stencil_ccw: wgpu::RenderPipeline,
    pipeline_stencil_cw: wgpu::RenderPipeline,
    ring: PickReadbackRing,
    pending_meta: HashMap<u64, PendingPickMeta>,
    next_ticket_id: u64,
}

impl GpuIdPickBackend {
    pub fn new(
        device: &wgpu::Device,
        caps: &DeviceCaps,
        convention: DepthConvention,
        roi_size: u32,
    ) -> Self {
        let size = roi_size.max(1);
        let depth_format = caps.depth_stencil_format();

        let pick_color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tricore_gpu_pick_rgba32uint"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Uint,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let pick_color_view = pick_color_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let pick_depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tricore_gpu_pick_depth_stencil"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: depth_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let pick_depth_view = pick_depth_tex.create_view(&wgpu::TextureViewDescriptor {
            aspect: wgpu::TextureAspect::All,
            ..Default::default()
        });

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

        let pick_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tricore_gpu_pick_bgl"),
            entries: &[
                uniform_entry(
                    0,
                    wgpu::ShaderStages::VERTEX,
                    std::mem::size_of::<PickViewUniform>(),
                ),
                uniform_entry(
                    1,
                    wgpu::ShaderStages::FRAGMENT,
                    std::mem::size_of::<ClipPlanesUniform>(),
                ),
                uniform_entry(
                    2,
                    wgpu::ShaderStages::VERTEX,
                    std::mem::size_of::<SectorOffsetUniform>(),
                ),
            ],
        });

        let create_ubo = |label: &str, bytes: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };

        let pick_view_buf = create_ubo(
            "tricore_pick_view_u",
            std::mem::size_of::<PickViewUniform>(),
        );
        let clip_buf = create_ubo(
            "tricore_pick_clip_u",
            std::mem::size_of::<ClipPlanesUniform>(),
        );
        let sectors_buf = create_ubo(
            "tricore_pick_sectors_u",
            std::mem::size_of::<SectorOffsetUniform>(),
        );

        let pick_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tricore_gpu_pick_bg"),
            layout: &pick_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: pick_view_buf.as_entire_binding(),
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

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tricore_gpu_pick_shader"),
            source: wgpu::ShaderSource::Wgsl(PICK_WGSL.into()),
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tricore_gpu_pick_pipeline_layout"),
            bind_group_layouts: &[Some(&pick_bgl)],
            immediate_size: 0,
        });

        let make_pipeline = |label: &str, front_face: wgpu::FrontFace, section_stencil: bool| {
            let stencil = if section_stencil && depth_format.has_stencil_aspect() {
                let face = wgpu::StencilFaceState {
                    compare: wgpu::CompareFunction::GreaterEqual,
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
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_pick"),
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
                    depth_write_enabled: Some(true),
                    depth_compare: Some(convention.compare_less_equal()),
                    stencil,
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_pick"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba32Uint,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };

        let pipeline_ccw = make_pipeline("tricore_gpu_pick_ccw", wgpu::FrontFace::Ccw, false);
        let pipeline_cw = make_pipeline("tricore_gpu_pick_cw", wgpu::FrontFace::Cw, false);
        let pipeline_stencil_ccw =
            make_pipeline("tricore_gpu_pick_stencil_ccw", wgpu::FrontFace::Ccw, true);
        let pipeline_stencil_cw =
            make_pipeline("tricore_gpu_pick_stencil_cw", wgpu::FrontFace::Cw, true);

        Self {
            roi_size: size,
            convention,
            depth_format,
            pick_color_tex,
            pick_color_view,
            pick_depth_tex,
            pick_depth_view,
            pick_bgl,
            pick_view_buf,
            clip_buf,
            sectors_buf,
            pick_bg,
            pipeline_ccw,
            pipeline_cw,
            pipeline_stencil_ccw,
            pipeline_stencil_cw,
            ring: PickReadbackRing::new(),
            pending_meta: HashMap::new(),
            next_ticket_id: 0,
        }
    }

    pub fn pick_depth_texture(&self) -> &wgpu::Texture {
        &self.pick_depth_tex
    }

    #[must_use]
    pub const fn roi_size(&self) -> u32 {
        self.roi_size
    }

    #[must_use]
    pub fn in_flight_count(&self) -> usize {
        self.ring.in_flight_count()
    }

    #[must_use]
    pub fn bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.pick_bgl
    }

    /// Computes a clamped `roi_size x roi_size` [`PickRoi`] centered around `cursor_px` inside
    /// `viewport`, returning `(roi, local_cursor_px)`.
    #[must_use]
    pub fn compute_roi(&self, cursor_px: DVec2, viewport: ViewportRect) -> (PickRoi, [u32; 2]) {
        let half = (self.roi_size / 2) as i64;
        let vw = (viewport.width as i64).max(1);
        let vh = (viewport.height as i64).max(1);
        let cx = ((cursor_px.x - viewport.x as f64).floor() as i64).clamp(0, vw - 1);
        let cy = ((cursor_px.y - viewport.y as f64).floor() as i64).clamp(0, vh - 1);

        let max_x = (vw - self.roi_size as i64).max(0);
        let max_y = (vh - self.roi_size as i64).max(0);
        let rx = (cx - half).clamp(0, max_x);
        let ry = (cy - half).clamp(0, max_y);

        let local_x = (cx - rx).clamp(0, (self.roi_size - 1) as i64) as u32;
        let local_y = (cy - ry).clamp(0, (self.roi_size - 1) as i64) as u32;
        let roi = PickRoi::new(
            (viewport.x as i64 + rx).max(0) as u32,
            (viewport.y as i64 + ry).max(0) as u32,
            self.roi_size,
            self.roi_size,
        );
        (roi, [local_x, local_y])
    }

    /// Encodes the cropped `16x16` `Rgba32Uint` pick pass + staging copy into `encoder`.
    ///
    /// Callers MUST invoke [`Self::arm_after_submit`] with the returned [`ReadbackSlotId`]
    /// strictly after `queue.submit(...)` returns.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_pick(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        caps: &DeviceCaps,
        scene: &SceneWorld,
        camera: &Camera3D64,
        viewport: ViewportRect,
        cursor_px: DVec2,
        cap_hook: Option<&dyn PickCapHook>,
    ) -> Result<(PickTicket, ReadbackSlotId), ReadbackError> {
        let (roi, cursor_local_px) = self.compute_roi(cursor_px, viewport);
        let rte_origin = camera.rte_origin_f64();
        let cropped_vp_rte =
            camera.cropped_view_proj_rte_f64(rte_origin, self.convention, viewport, roi);
        let inv_cropped_vp_rte = cropped_vp_rte.inverse();

        let pick_view_u = PickViewUniform {
            cropped_vp_rte: cropped_vp_rte.as_mat4().to_cols_array_2d(),
            meta: [
                PickKind::Face.to_u32(),
                u32::from(self.convention.is_reverse_z()),
                0,
                0,
            ],
        };
        queue.write_buffer(&self.pick_view_buf, 0, bytemuck::bytes_of(&pick_view_u));

        let clip_u = ClipPlanesUniform::from_world_planes(&scene.clip_planes, rte_origin);
        queue.write_buffer(&self.clip_buf, 0, bytemuck::bytes_of(&clip_u));

        let sectors_u = scene.build_sector_offsets(rte_origin);
        queue.write_buffer(&self.sectors_buf, 0, bytemuck::bytes_of(&sectors_u));

        let section_caps_ran = if let Some(hook) = cap_hook {
            let res = PickPassResources {
                color_view: &self.pick_color_view,
                depth_view: &self.pick_depth_view,
                depth_format: self.depth_format,
                convention: self.convention,
                roi,
                cropped_vp_rte_f64: cropped_vp_rte,
                rte_origin_f64: rte_origin,
                pick_bind_group: &self.pick_bg,
            };
            hook.encode_cap_subpass(encoder, &res, scene)
        } else {
            false
        };

        self.encode_mesh_pick_pass(encoder, caps.draw_offset_policy(), scene, section_caps_ran);

        self.next_ticket_id = self.next_ticket_id.saturating_add(1);
        let ticket = PickTicket::new(self.next_ticket_id, scene.scene_revision, camera.revision);
        let core_ticket = ticket.to_core_ticket(
            [cursor_px.x.max(0.0) as u32, cursor_px.y.max(0.0) as u32],
            roi,
        );

        let slot_id = self
            .ring
            .encode_copy(device, encoder, &self.pick_color_tex, core_ticket)?;

        self.pending_meta.insert(
            ticket.id,
            PendingPickMeta {
                inv_cropped_vp_rte,
                rte_origin_f64: rte_origin,
                cursor_local_px,
                roi_size: self.roi_size,
            },
        );

        Ok((ticket, slot_id))
    }

    /// Arms non-blocking `map_async` on `slot_id` strictly after `queue.submit(...)`.
    pub fn arm_after_submit(&mut self, slot_id: ReadbackSlotId) -> Result<(), ReadbackError> {
        self.ring.arm_after_submit(slot_id)
    }

    /// Non-blockingly polls the readback ring, rejects stale `(scene_rev, camera_rev)` tickets,
    /// resolves `(instance_slot, sub_local) -> (EntityId, SubElementId)` via `pick_table`, and
    /// reconstructs exact `f64` world hit coordinates.
    pub fn poll_pick(
        &mut self,
        device: &wgpu::Device,
        current_scene_rev: u64,
        current_camera_rev: u64,
        pick_table: &FramePickTable,
    ) -> Result<Option<PickHit>, ReadbackError> {
        let Some(result) = self
            .ring
            .poll_latest(device, current_scene_rev, current_camera_rev)?
        else {
            return Ok(None);
        };

        let Some(meta) = self.pending_meta.remove(&result.ticket.request_id) else {
            return Ok(None);
        };

        let px = meta.cursor_local_px[0].min(result.width.saturating_sub(1));
        let py = meta.cursor_local_px[1].min(result.height.saturating_sub(1));
        let idx = (py * result.width + px) as usize;
        let Some(&texel) = result.texels.get(idx) else {
            return Ok(None);
        };
        let Some(decoded) = decode_pick_texel(texel) else {
            return Ok(None);
        };
        let Some((entity_id, sub_element_id)) =
            pick_table.resolve(decoded.instance_slot, decoded.sub_local)
        else {
            return Ok(None);
        };

        let world_pos_f64 = reconstruct_world_pos_f64(
            px,
            py,
            meta.roi_size,
            meta.roi_size,
            decoded.ndc_depth,
            meta.inv_cropped_vp_rte,
            meta.rte_origin_f64,
        );

        Ok(Some(PickHit {
            entity_id,
            sub_element_id,
            kind: decoded.kind,
            world_pos_f64,
            view_depth: decoded.ndc_depth,
            instance_slot: decoded.instance_slot,
            sub_local: decoded.sub_local,
        }))
    }

    fn encode_mesh_pick_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        policy: DrawOffsetPolicy,
        scene: &SceneWorld,
        section_caps_ran: bool,
    ) {
        let color_load = if section_caps_ran {
            wgpu::LoadOp::Load
        } else {
            wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)
        };
        let depth_load = if section_caps_ran {
            wgpu::LoadOp::Load
        } else {
            wgpu::LoadOp::Clear(self.convention.clear_depth())
        };
        let stencil_ops = self
            .depth_format
            .has_stencil_aspect()
            .then_some(wgpu::Operations {
                load: if section_caps_ran {
                    wgpu::LoadOp::Load
                } else {
                    wgpu::LoadOp::Clear(128)
                },
                store: wgpu::StoreOp::Store,
            });

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("tricore_gpu_pick_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.pick_color_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: color_load,
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.pick_depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: depth_load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        let Some(inst_buf) = scene.instance_buffer() else {
            return;
        };
        if section_caps_ran {
            pass.set_stencil_reference(128);
        }
        pass.set_bind_group(0, &self.pick_bg, &[]);

        for batch in scene.draw_batches() {
            let Some(alloc) = scene.chunks.get(batch.mesh_id) else {
                continue;
            };
            let pipeline = match (section_caps_ran, batch.mirrored) {
                (false, false) => &self.pipeline_ccw,
                (false, true) => &self.pipeline_cw,
                (true, false) => &self.pipeline_stencil_ccw,
                (true, true) => &self.pipeline_stencil_cw,
            };
            pass.set_pipeline(pipeline);
            scene.chunks.draw_indexed_instanced(
                &mut pass,
                policy,
                inst_buf,
                alloc,
                batch.first_instance,
                batch.instance_count,
            );
        }
    }
}
