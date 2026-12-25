//! Internal render-pass encoders (`encode_shadow_pass`, `encode_opaque_pbr_pass`,
//! `encode_translucent_pass`) for [`SceneRenderer`].

use glam::Vec3;
use graphics_core::caps::{DeviceCaps, DrawOffsetPolicy, OitTier};
use graphics_core::oit::PEEL_LAYER_COUNT;
use graphics_core::pipelines::SourceAlphaMode;
use graphics_core::rte::MAX_UNIFORM_SECTORS;
use graphics_core::wgpu;

use crate::pbr::PbrOitScratch;
use crate::scene::SceneWorld;

use super::view_builder::{SceneRenderer, ViewBuilder, ViewRenderTarget};
use super::{DrawPhase, QueueableDrawData};

impl SceneRenderer {
    pub(super) fn encode_shadow_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        scene: &SceneWorld,
        policy: DrawOffsetPolicy,
    ) {
        let Some(inst_buf) = scene.instance_buffer() else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("tricore_shadow_cascade_pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.shadow_atlas.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(self.pipelines.convention.clear_depth()),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        pass.set_bind_group(0, &self.shadow_view_bg, &[]);
        for cascade_idx in 0..self.active_cascades {
            let (vx, vy, vw, vh) = self.shadow_atlas.cascade_viewport(cascade_idx);
            pass.set_viewport(vx, vy, vw, vh, 0.0, 1.0);
            pass.set_bind_group(1, &self.shadow_cascade_bgs[cascade_idx], &[]);

            for batch in scene.draw_batches() {
                if batch.translucent {
                    continue;
                }
                let Some(alloc) = scene.chunks.get(batch.mesh_id) else {
                    continue;
                };
                pass.set_pipeline(if batch.mirrored {
                    &self.pipelines.shadow_cw
                } else {
                    &self.pipelines.shadow_ccw
                });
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

    pub(super) fn encode_opaque_pbr_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        scene: &SceneWorld,
        target: &ViewRenderTarget<'_>,
        builder: &ViewBuilder,
        policy: DrawOffsetPolicy,
    ) {
        let color_load = if builder.section_caps_active {
            wgpu::LoadOp::Load
        } else {
            wgpu::LoadOp::Clear(builder.clear_color)
        };
        let depth_load = if builder.section_caps_active {
            wgpu::LoadOp::Load
        } else {
            wgpu::LoadOp::Clear(self.pipelines.convention.clear_depth())
        };
        let stencil_ops =
            self.pipelines
                .depth_format
                .has_stencil_aspect()
                .then_some(wgpu::Operations {
                    load: if builder.section_caps_active {
                        wgpu::LoadOp::Load
                    } else {
                        wgpu::LoadOp::Clear(128)
                    },
                    store: wgpu::StoreOp::Store,
                });

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("tricore_opaque_pbr_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target.color_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: color_load,
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: target.depth_view,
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

        if builder.section_caps_active {
            pass.set_stencil_reference(128);
        }
        pass.set_bind_group(0, &self.view_global_bg, &[]);
        pass.set_bind_group(1, &self.phase_cad_bg, &[]);
        pass.set_bind_group(3, &self.default_batch_bg, &[]);

        for batch in scene.draw_batches() {
            if batch.translucent {
                continue;
            }
            let Some(alloc) = scene.chunks.get(batch.mesh_id) else {
                continue;
            };
            let Some(mat_entry) = self.material_cache.get(&batch.material_id) else {
                continue;
            };
            let pipeline = match (builder.section_caps_active, batch.mirrored) {
                (false, false) => &self.pipelines.opaque_ccw,
                (false, true) => &self.pipelines.opaque_cw,
                (true, false) => &self.pipelines.opaque_stencil_ccw,
                (true, true) => &self.pipelines.opaque_stencil_cw,
            };
            pass.set_pipeline(pipeline);
            pass.set_bind_group(2, &mat_entry.bind_group, &[]);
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

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_translucent_pass(
        &mut self,
        device: &wgpu::Device,
        caps: &DeviceCaps,
        encoder: &mut wgpu::CommandEncoder,
        scene: &SceneWorld,
        target: &ViewRenderTarget<'_>,
        builder: &ViewBuilder,
        policy: DrawOffsetPolicy,
    ) {
        let has_translucent = scene.draw_batches().iter().any(|b| b.translucent);
        let Some(inst_buf) = scene.instance_buffer() else {
            return;
        };
        if !has_translucent {
            return;
        }

        if builder.enable_oit
            && caps.oit_tier() == OitTier::FullDepthPeel
            && self.oit_pipelines.is_some()
        {
            self.encode_translucent_oit_pass(device, encoder, scene, inst_buf, target, policy);
        } else {
            self.encode_translucent_sorted_pass(encoder, scene, inst_buf, target, policy);
        }
    }

    fn encode_translucent_oit_pass(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        scene: &SceneWorld,
        inst_buf: &wgpu::Buffer,
        target: &ViewRenderTarget<'_>,
        policy: DrawOffsetPolicy,
    ) {
        let Some(oit) = self.oit_pipelines.as_ref() else {
            return;
        };
        let oit_scratch = self
            .oit_scratch
            .get_or_insert_with(|| PbrOitScratch::new(device, oit, target.width, target.height));
        oit_scratch.ensure_dimensions(device, oit, target.width, target.height);
        oit_scratch.clear_empty_opaque_if_needed(encoder, oit.convention);

        // K = 4 front-to-back depth-peel passes targeting Depth32Float + Rgba8Unorm layers.
        for pass_idx in 0..PEEL_LAYER_COUNT {
            let prev_depth_view = if pass_idx == 0 {
                target.depth_only_view
            } else {
                &oit_scratch.scratch.peel_depth_only_views[pass_idx - 1]
            };
            let g1_oit_bg = oit.create_peel_bind_group(
                device,
                &self.default_textures.palette_dummy_view,
                &self.default_textures.palette_dummy_view,
                &self.cad_style_buf,
                target.depth_only_view,
                prev_depth_view,
                pass_idx,
            );
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("tricore_pbr_oit_peel_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &oit_scratch.scratch.peel_color_views[pass_idx],
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &oit_scratch.scratch.peel_depth_views[pass_idx],
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(oit.convention.clear_depth()),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &self.view_global_bg, &[]);
            pass.set_bind_group(1, &g1_oit_bg, &[]);
            pass.set_bind_group(3, &self.default_batch_bg, &[]);

            for batch in scene.draw_batches() {
                if !batch.translucent {
                    continue;
                }
                let Some(alloc) = scene.chunks.get(batch.mesh_id) else {
                    continue;
                };
                let Some(mat_entry) = self.material_cache.get(&batch.material_id) else {
                    continue;
                };
                pass.set_pipeline(if batch.mirrored {
                    &oit.peel_cw
                } else {
                    &oit.peel_ccw
                });
                pass.set_bind_group(2, &mat_entry.bind_group, &[]);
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

        // Tail pass (k > 4) into 2-MRT Rgba16Float accum + meta (no depth attachment).
        let tail_g1_bg = oit.create_peel_bind_group(
            device,
            &self.default_textures.palette_dummy_view,
            &self.default_textures.palette_dummy_view,
            &self.cad_style_buf,
            target.depth_only_view,
            &oit_scratch.scratch.peel_depth_only_views[PEEL_LAYER_COUNT - 1],
            PEEL_LAYER_COUNT - 1,
        );
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("tricore_pbr_oit_tail_pass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &oit_scratch.scratch.tail_accum_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                        depth_slice: None,
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &oit_scratch.scratch.tail_meta_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 1.0,
                                g: 1.0,
                                b: 1.0,
                                a: 0.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                        depth_slice: None,
                    }),
                ],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &self.view_global_bg, &[]);
            pass.set_bind_group(1, &tail_g1_bg, &[]);
            pass.set_bind_group(3, &self.default_batch_bg, &[]);

            for batch in scene.draw_batches() {
                if !batch.translucent {
                    continue;
                }
                let Some(alloc) = scene.chunks.get(batch.mesh_id) else {
                    continue;
                };
                let Some(mat_entry) = self.material_cache.get(&batch.material_id) else {
                    continue;
                };
                pass.set_pipeline(if batch.mirrored {
                    &oit.tail_cw
                } else {
                    &oit.tail_ccw
                });
                pass.set_bind_group(2, &mat_entry.bind_group, &[]);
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

        // Resolve K=4 peel layers + 2-MRT tail into premultiplied resolved_color_view via
        // graphics_core::oit::OitResolvePipeline, then composite alpha-over target.color_view
        // with LoadOp::Load so the opaque scene, section caps, and CAD edges remain intact.
        oit.resolve.resolve(
            encoder,
            &oit_scratch.resolved_color_view,
            &oit_scratch.resolved_depth_view,
            &oit_scratch.resolve_bg,
        );
        oit.alpha_blit.composite_with_bind_group(
            encoder,
            &oit_scratch.blit_bg,
            target.color_view,
            SourceAlphaMode::Premultiplied,
        );
    }

    fn encode_translucent_sorted_pass(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        scene: &SceneWorld,
        inst_buf: &wgpu::Buffer,
        target: &ViewRenderTarget<'_>,
        policy: DrawOffsetPolicy,
    ) {
        self.sorted_translucent_items.clear();
        self.sorted_translucent_queue.clear();

        let batches = scene.draw_batches();
        let cpu_instances = scene.cpu_instances();
        let view_rte = self.last_view_rte;
        let sector_entries = &self.last_sector_offsets.entries;

        for (batch_idx, batch) in batches.iter().enumerate() {
            if !batch.translucent {
                continue;
            }
            let Some(alloc) = scene.chunks.get(batch.mesh_id) else {
                continue;
            };
            if !self.material_cache.contains_key(&batch.material_id) {
                continue;
            }
            let c = alloc.local_centroid;
            let end = batch.first_instance.saturating_add(batch.instance_count);
            for inst_idx in batch.first_instance..end {
                let Some(inst) = cpu_instances.get(inst_idx as usize) else {
                    continue;
                };
                let pos_sector = Vec3::new(
                    inst.model_0[0] * c[0]
                        + inst.model_1[0] * c[1]
                        + inst.model_2[0] * c[2]
                        + inst.model_3[0],
                    inst.model_0[1] * c[0]
                        + inst.model_1[1] * c[1]
                        + inst.model_2[1] * c[2]
                        + inst.model_3[1],
                    inst.model_0[2] * c[0]
                        + inst.model_1[2] * c[1]
                        + inst.model_2[2] * c[2]
                        + inst.model_3[2],
                );
                let sector_idx = (inst.meta[0] as usize).min(MAX_UNIFORM_SECTORS - 1);
                let sec_off = Vec3::from_array(sector_entries[sector_idx].offset_rte);
                let world_pos_rte = pos_sector + sec_off;
                let view_pos = view_rte.transform_point3(world_pos_rte);
                let dist_sq = view_pos.length_squared();

                let item_idx = self.sorted_translucent_items.len() as u32;
                self.sorted_translucent_items.push((batch_idx, inst_idx));
                self.sorted_translucent_queue.push(QueueableDrawData {
                    phase: DrawPhase::TranslucentOitOrSorted,
                    renderer_rank: 0,
                    draw_data_idx: item_idx,
                    dist_sq,
                });
            }
        }

        if self.sorted_translucent_queue.is_empty() {
            return;
        }

        // Sort strictly far-to-near in RTE camera space.
        self.sorted_translucent_queue.sort_by(|a, b| {
            b.dist_sq
                .total_cmp(&a.dist_sq)
                .then_with(|| a.draw_data_idx.cmp(&b.draw_data_idx))
        });

        let stencil_ops =
            self.pipelines
                .depth_format
                .has_stencil_aspect()
                .then_some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("tricore_translucent_sorted_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target.color_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: target.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        pass.set_bind_group(0, &self.view_global_bg, &[]);
        pass.set_bind_group(1, &self.phase_cad_bg, &[]);
        pass.set_bind_group(3, &self.default_batch_bg, &[]);

        // Coalesce adjacent sorted runs sharing the same batch and contiguous instance indices.
        let mut cursor = 0usize;
        let total = self.sorted_translucent_queue.len();
        while cursor < total {
            let (batch_idx, start_inst) = self.sorted_translucent_items
                [self.sorted_translucent_queue[cursor].draw_data_idx as usize];
            let mut run_len = 1u32;
            while cursor + (run_len as usize) < total {
                let next_key = self.sorted_translucent_queue[cursor + (run_len as usize)];
                let (next_batch, next_inst) =
                    self.sorted_translucent_items[next_key.draw_data_idx as usize];
                if next_batch == batch_idx && next_inst == start_inst.saturating_add(run_len) {
                    run_len += 1;
                } else {
                    break;
                }
            }

            let batch = &batches[batch_idx];
            if let (Some(alloc), Some(mat_entry)) = (
                scene.chunks.get(batch.mesh_id),
                self.material_cache.get(&batch.material_id),
            ) {
                pass.set_pipeline(if batch.mirrored {
                    &self.pipelines.translucent_cw
                } else {
                    &self.pipelines.translucent_ccw
                });
                pass.set_bind_group(2, &mat_entry.bind_group, &[]);
                scene.chunks.draw_indexed_instanced(
                    &mut pass, policy, inst_buf, alloc, start_inst, run_len,
                );
            }
            cursor += run_len as usize;
        }
    }
}
