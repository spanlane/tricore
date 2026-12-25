use std::collections::HashMap;
use std::sync::Arc;

use glam::{DAffine3, DVec2, DVec3};
use tricore::camera::Camera3D64;
use tricore::depth::{DepthConvention, Ray64};
use tricore::math::ViewportRect;
use tricore::pbr::StandardMaterial;
use tricore::pick::{
    BodyTriangle, ClipPlane64, CpuBodyPickData, CpuRayPickBackend, DEFAULT_PICK_ROI_SIZE,
    FramePickTable, GpuIdPickBackend, MarqueeMode, MarqueeQuery, MarqueeRect, OsnapEdge, PICK_WGSL,
    PickBackend, PickKind, PlacedPickInstance, snap_edge_segment_screen_f64,
    snap_vertex_screen_f64,
};
use tricore::scene::{SceneWorld, ingest_display_body_batch};
use tricore::tricore_types::{
    Aabb3, BodyId, DisplayBodyBatch, EntityId, FaceFlags, FaceSpan, FaceTessChunk, ShellMeta,
    SubElementId, VertexPin,
};
use tricore::wgpu;

use crate::shared_gpu;

fn assert_pick_wgsl_compiles_webgl2() {
    assert!(
        !PICK_WGSL.contains("@builtin(primitive_index)"),
        "pick.wgsl must never use @builtin(primitive_index)"
    );
    let module = naga::front::wgsl::parse_str(PICK_WGSL)
        .unwrap_or_else(|err| panic!("pick.wgsl parse failed: {}", err.emit_to_string(PICK_WGSL)));
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    );
    let info = validator
        .validate(&module)
        .expect("pick.wgsl Naga validation failed");
    let options = naga::back::glsl::Options {
        version: naga::back::glsl::Version::Embedded {
            version: 300,
            is_webgl: true,
        },
        writer_flags: naga::back::glsl::WriterFlags::ADJUST_COORDINATE_SPACE,
        binding_map: Default::default(),
        zero_initialize_workgroup_memory: true,
    };
    for &(stage, entry) in &[
        (naga::ShaderStage::Vertex, "vs_pick"),
        (naga::ShaderStage::Fragment, "fs_pick"),
    ] {
        let mut glsl = String::new();
        let pipeline_options = naga::back::glsl::PipelineOptions {
            shader_stage: stage,
            entry_point: entry.to_owned(),
            multiview: None,
        };
        let mut writer = naga::back::glsl::Writer::new(
            &mut glsl,
            &module,
            &info,
            &options,
            &pipeline_options,
            naga::proc::BoundsCheckPolicies::default(),
        )
        .expect("GLSL ES 3.00 Writer::new");
        writer.write().expect("GLSL ES 3.00 write");
        assert!(glsl.starts_with("#version 300 es"));
    }
}

fn make_two_face_box_batch(body_id: BodyId) -> DisplayBodyBatch {
    // Front (+Z = +0.5) face -> sub_local = 10, SubElementId(1001)
    // Back (-Z = -0.5) face facing +Z (interior) -> sub_local = 20, SubElementId(1002)
    let chunk = Arc::new(FaceTessChunk {
        positions_f64: vec![
            // Front face (+Z)
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
            // Back face (-Z) facing camera (+Z) so visible when front is clipped
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5],
            [-0.5, 0.5, -0.5],
        ],
        normals: vec![[0.0, 0.0, 1.0]; 8],
        uvs: vec![[0.0, 0.0]; 8],
        indices: vec![0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7],
        revision: 1,
    });
    DisplayBodyBatch {
        body_id,
        origin_f64: [0.0; 3],
        aabb_f64: Aabb3::new([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]),
        shells: vec![ShellMeta::closed_manifold()],
        face_chunks: vec![chunk],
        face_spans: vec![
            FaceSpan {
                sub_id: SubElementId(1001),
                sub_local: 10,
                chunk_idx: 0,
                first_index: 0,
                index_count: 6,
                material_slot: 0,
                shell_idx: 0,
                flags: FaceFlags::PLANAR,
            },
            FaceSpan {
                sub_id: SubElementId(1002),
                sub_local: 20,
                chunk_idx: 0,
                first_index: 6,
                index_count: 6,
                material_slot: 0,
                shell_idx: 0,
                flags: FaceFlags::PLANAR,
            },
        ],
        edge_vertices: Vec::new(),
        edge_spans: Vec::new(),
        vertex_pins: Vec::new(),
        revision: 1,
    }
}

fn poll_gpu_pick_until_ready(
    device: &wgpu::Device,
    backend: &mut GpuIdPickBackend,
    scene_rev: u64,
    cam_rev: u64,
    table: &FramePickTable,
) -> Option<tricore::pick::PickHit> {
    for _ in 0..256 {
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        if let Some(hit) = backend
            .poll_pick(device, scene_rev, cam_rev, table)
            .expect("poll_pick")
        {
            return Some(hit);
        }
        if backend.in_flight_count() == 0 {
            return None;
        }
    }
    None
}

/// FM-S4-1 & FM-S4-2: Cropped 16x16 Rgba32Uint GPU ID pick at (1e9, 1e9, 0) on 3 instanced
/// sub-elements (including mirrored + section-clipped), exact f64 world-hit reconstruction
/// (< 1e-4 m), Naga GLSL ES 3.00 validation of pick.wgsl, and stale PickTicket drop.
#[test]
fn fm_s4_1_and_2_gpu_id_pick_1e9_clipped_and_stale_ticket_drop() {
    assert_pick_wgsl_compiles_webgl2();

    let gpu = shared_gpu();
    let origin = DVec3::new(1e9, 1e9, 0.0);
    let viewport = ViewportRect::new(0.0, 0.0, 256.0, 256.0);
    let conv = DepthConvention::StandardZeroToOne;

    let mut scene = SceneWorld::new();
    let batch = make_two_face_box_batch(BodyId(1));
    let ingested = ingest_display_body_batch(&mut scene.chunks, &batch).expect("ingest");
    let mesh_id = ingested.mesh_ids[0];
    let mat_id = scene.add_material(StandardMaterial::default());

    // Place 3 instances at 1e9 m:
    // - Entity 100 at x = -2.0 (normal)
    // - Entity 200 at x =  0.0 (normal)
    // - Entity 300 at x = +2.0 (mirrored scale = [-1, 1, 1])
    let n1 = scene.add_node(
        DAffine3::from_translation(origin + DVec3::new(-2.0, 0.0, 0.0)),
        None,
    );
    let n2 = scene.add_node(DAffine3::from_translation(origin), None);
    let n3 = scene.add_node(
        DAffine3::from_scale_rotation_translation(
            DVec3::new(-1.0, 1.0, 1.0),
            glam::DQuat::IDENTITY,
            origin + DVec3::new(2.0, 0.0, 0.0),
        ),
        None,
    );
    let i1 = scene.spawn_instance(EntityId(100), mesh_id, mat_id, n1);
    let i2 = scene.spawn_instance(EntityId(200), mesh_id, mat_id, n2);
    let i3 = scene.spawn_instance(EntityId(300), mesh_id, mat_id, n3);

    scene.prepare_gpu(&gpu.device, &gpu.queue);

    let mut pick_table = FramePickTable::new();
    let mut sub_map = HashMap::new();
    sub_map.insert(10, SubElementId(1001));
    sub_map.insert(20, SubElementId(1002));
    for inst_id in [i1, i2, i3] {
        let inst = scene.instance(inst_id).expect("inst");
        pick_table.register_instance(
            inst.instance_slot,
            inst.entity_id,
            BodyId(1),
            sub_map.clone(),
        );
    }

    let mut camera = Camera3D64::new_perspective(
        origin + DVec3::new(0.0, 0.0, 8.0),
        origin,
        DVec3::Y,
        45.0_f64.to_radians(),
        0.1,
        100.0,
    );
    let mut gpu_pick = GpuIdPickBackend::new(&gpu.device, gpu.caps(), conv, DEFAULT_PICK_ROI_SIZE);

    let project_to_px = |world_pt: DVec3| -> DVec2 {
        let rte = camera.rte_origin_f64();
        let vp = camera.view_proj_rte_f64(rte, conv, 1.0);
        let ndc = vp.project_point3(world_pt - rte);
        DVec2::new((ndc.x * 0.5 + 0.5) * 256.0, (0.5 - ndc.y * 0.5) * 256.0)
    };

    // Pick all 3 instances (front face at z = +0.5 -> SubElementId(1001))
    let targets = [
        (EntityId(100), origin + DVec3::new(-2.0, 0.0, 0.5)),
        (EntityId(200), origin + DVec3::new(0.0, 0.0, 0.5)),
        (EntityId(300), origin + DVec3::new(2.0, 0.0, 0.5)),
    ];
    for (expected_entity, analytical_pt) in targets {
        let cursor_px = project_to_px(analytical_pt);
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("fm_s4_1_pick"),
            });
        let (_, slot_id) = gpu_pick
            .encode_pick(
                &gpu.device,
                &gpu.queue,
                &mut encoder,
                gpu.caps(),
                &scene,
                &camera,
                viewport,
                cursor_px,
                None,
            )
            .expect("encode_pick");
        gpu.queue.submit(std::iter::once(encoder.finish()));
        gpu_pick.arm_after_submit(slot_id).expect("arm");

        let hit = poll_gpu_pick_until_ready(
            &gpu.device,
            &mut gpu_pick,
            scene.scene_revision,
            camera.revision,
            &pick_table,
        )
        .expect("expected GPU pick hit");

        assert_eq!(hit.entity_id, expected_entity);
        assert_eq!(hit.sub_element_id, SubElementId(1001));
        assert_eq!(hit.kind, PickKind::Face);
        // Verify reconstructed f64 world z matches front face z = 0.5 within < 1e-4 m at 1e9 m!
        // Note: pixel center quantization in x/y is <= half a pixel (~0.013 m), so reconstruct
        // analytical ray hit at the exact picked pixel center for exact 3D error verification.
        let (roi, local_px) = gpu_pick.compute_roi(cursor_px, viewport);
        let px_center = DVec2::new(
            roi.x as f64 + local_px[0] as f64 + 0.5,
            roi.y as f64 + local_px[1] as f64 + 0.5,
        );
        let ray = camera.unproject_ray_f64(px_center, viewport, conv);
        let t_plane = (analytical_pt.z - ray.origin.z) / ray.direction.z;
        let exact_px_hit = ray.point_at(t_plane);
        let err = (hit.world_pos_f64 - exact_px_hit).length();
        assert!(
            err < 1e-4,
            "entity {expected_entity}: 1e9 m world_pos_f64 reconstruction error {err} >= 1e-4 m"
        );
    }

    // Section-clipped GPU pick: clip z > 0.0 (keep z <= 0.0) so front face (+0.5) discards and
    // back face (-0.5, SubElementId(1002)) is picked!
    scene.set_clip_planes(vec![ClipPlane64::from_point_normal(origin, -DVec3::Z)]);
    {
        let cursor_px = project_to_px(origin + DVec3::new(0.0, 0.0, -0.5));
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("fm_s4_1_clipped_pick"),
            });
        let (_, slot_id) = gpu_pick
            .encode_pick(
                &gpu.device,
                &gpu.queue,
                &mut encoder,
                gpu.caps(),
                &scene,
                &camera,
                viewport,
                cursor_px,
                None,
            )
            .expect("encode clipped pick");
        gpu.queue.submit(std::iter::once(encoder.finish()));
        gpu_pick.arm_after_submit(slot_id).expect("arm");
        let hit = poll_gpu_pick_until_ready(
            &gpu.device,
            &mut gpu_pick,
            scene.scene_revision,
            camera.revision,
            &pick_table,
        )
        .expect("clipped pick should hit interior back face");
        assert_eq!(hit.entity_id, EntityId(200));
        assert_eq!(hit.sub_element_id, SubElementId(1002));
        assert!((hit.world_pos_f64.z - (-0.5)).abs() < 1e-4);
    }

    // FM-S4-2: Stale PickTicket rejection when camera_rev or scene_rev bumps before polling.
    {
        let cursor_px = project_to_px(origin + DVec3::new(0.0, 0.0, -0.5));
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("fm_s4_2_stale_pick"),
            });
        let (ticket, slot_id) = gpu_pick
            .encode_pick(
                &gpu.device,
                &gpu.queue,
                &mut encoder,
                gpu.caps(),
                &scene,
                &camera,
                viewport,
                cursor_px,
                None,
            )
            .expect("encode stale pick");
        gpu.queue.submit(std::iter::once(encoder.finish()));
        gpu_pick.arm_after_submit(slot_id).expect("arm");

        // Bump camera revision BEFORE polling -> stale ticket MUST be dropped cleanly!
        let new_cam_rev = camera.bump_revision();
        assert_ne!(ticket.camera_rev, new_cam_rev);
        let stale = poll_gpu_pick_until_ready(
            &gpu.device,
            &mut gpu_pick,
            scene.scene_revision,
            new_cam_rev,
            &pick_table,
        );
        assert!(stale.is_none(), "stale camera_rev ticket must be dropped");
    }
}

/// FM-S4-3: Body-local 8-bin SAH f64 BVH straddling-clip skip, scaled-instance world-t ordering,
/// zero per-instance BVH duplication, and behind-eye perspective-correct f64 OSNAP.
#[test]
fn fm_s4_3_cpu_bvh_straddling_clip_scaled_t_and_osnap() {
    let body_id = BodyId(77);
    // Single large front triangle at z = +0.5 spanning x in [-1, +1] (straddles clip plane x = 0),
    // and interior back quad at z = -0.5.
    let tris = vec![
        BodyTriangle {
            v0: DVec3::new(-1.0, -1.0, 0.5),
            v1: DVec3::new(1.0, -1.0, 0.5),
            v2: DVec3::new(0.0, 1.5, 0.5),
            sub_local: 1,
            sub_id: SubElementId(501),
            face_flags: FaceFlags::PLANAR,
        },
        BodyTriangle {
            v0: DVec3::new(-1.0, -1.0, -0.5),
            v1: DVec3::new(1.0, -1.0, -0.5),
            v2: DVec3::new(1.0, 1.5, -0.5),
            sub_local: 2,
            sub_id: SubElementId(502),
            face_flags: FaceFlags::PLANAR,
        },
        BodyTriangle {
            v0: DVec3::new(-1.0, -1.0, -0.5),
            v1: DVec3::new(1.0, 1.5, -0.5),
            v2: DVec3::new(-1.0, 1.5, -0.5),
            sub_local: 2,
            sub_id: SubElementId(502),
            face_flags: FaceFlags::PLANAR,
        },
    ];
    let mut cpu = CpuRayPickBackend::new();
    cpu.register_body(CpuBodyPickData::from_parts(
        body_id,
        tris,
        Vec::new(),
        Vec::new(),
    ));

    // Place a non-uniformly scaled [0.5, 2.0, 1.0] instance at origin AND a second scaled
    // [2.0, 2.0, 3.0] instance farther back at z = -4.0 sharing the SAME body BVH!
    cpu.set_instances(&[
        PlacedPickInstance {
            entity_id: EntityId(10),
            body_id,
            instance_slot: 1,
            transform_f64: DAffine3::from_scale(DVec3::new(0.5, 2.0, 1.0)),
        },
        PlacedPickInstance {
            entity_id: EntityId(20),
            body_id,
            instance_slot: 2,
            transform_f64: DAffine3::from_scale_rotation_translation(
                DVec3::new(2.0, 2.0, 3.0),
                glam::DQuat::IDENTITY,
                DVec3::new(0.0, 0.0, -4.0),
            ),
        },
    ]);
    assert_eq!(
        cpu.body_count(),
        1,
        "shared body BVH must not duplicate per instance"
    );

    // Clip plane keeping x <= 0.0 (clips positive x > 0) AND z <= 0.0? No: let's clip z > 0 on x > 0
    // using an oblique clip plane passing through (0, 0, 0) with normal (-1, 0, -1).normalize():
    // - At (-0.2, 0, +0.5): dot = -(-0.2) - 0.5 = -0.3 -> wait, let's pick clean plane:
    // Keep normal = (-1, 0, -0.5):
    //   At (-0.25, 0, +0.5): n·p = +0.25 - 0.25 = 0 (let's use x = -0.35 -> kept!).
    //   At (+0.15, 0, +0.5): n·p = -0.15 - 0.25 = -0.40 < 0 (front clipped!).
    //   At (+0.15, 0, -0.5): n·p = -0.15 + 0.25 = +0.10 > 0 (interior back face KEPT!).
    let clip = ClipPlane64::from_point_normal(DVec3::ZERO, DVec3::new(-1.0, 0.0, -0.5));

    // Ray on kept side (x = -0.35, y = -1.5 => y_local = -0.75, triangle spans x_world in [-0.45, +0.45]):
    // must hit front straddling triangle (SubElementId(501)) at z = +0.5!
    let ray_kept = Ray64::new(DVec3::new(-0.35, -1.5, 5.0), -DVec3::Z);
    let hit_kept = cpu
        .raycast_sync(ray_kept, &[clip])
        .expect("kept side ray should hit front triangle");
    assert_eq!(hit_kept.entity_id, EntityId(10));
    assert_eq!(hit_kept.sub_element_id, SubElementId(501));
    assert!((hit_kept.world_pos_f64.z - 0.5).abs() < 1e-9);

    // Ray on clipped side (x = +0.15, y = -1.5): front triangle at z = +0.5 is clipped -> skips front and
    // hits interior back face (SubElementId(502)) at z = -0.5!
    let ray_clipped = Ray64::new(DVec3::new(0.15, -1.5, 5.0), -DVec3::Z);
    let hit_clipped = cpu
        .raycast_sync(ray_clipped, &[clip])
        .expect("clipped side ray should skip clipped front triangle and hit interior back face");
    assert_eq!(hit_clipped.entity_id, EntityId(10));
    assert_eq!(hit_clipped.sub_element_id, SubElementId(502));
    assert!((hit_clipped.world_pos_f64.z - (-0.5)).abs() < 1e-9);

    // Verify world-t ordering across differently scaled instances (no clip):
    // Instance 10 front is at z = +0.5 (t = 4.5); Instance 20 front is at z = -4.0 + 1.5 = -2.5 (t = 7.5).
    // Even though instance 20 has 3x Z-scale (making local t smaller), world t MUST keep instance 10 first!
    let ray_order = Ray64::new(DVec3::new(0.0, 0.0, 5.0), -DVec3::Z);
    let hit_near = cpu.raycast_sync(ray_order, &[]).expect("order hit");
    assert_eq!(hit_near.entity_id, EntityId(10));
    assert!((hit_near.world_pos_f64.z - 0.5).abs() < 1e-9);

    // Perspective-correct f64 OSNAP on an edge crossing z_near (endpoint A behind eye!).
    let viewport = ViewportRect::new(0.0, 0.0, 800.0, 600.0);
    let conv = DepthConvention::StandardZeroToOne;
    let cam = Camera3D64::new_perspective(
        DVec3::new(0.0, 0.0, 0.0),
        DVec3::new(0.0, 0.0, -10.0),
        DVec3::Y,
        60.0_f64.to_radians(),
        1.0,
        100.0,
    );
    let rte = cam.rte_origin_f64();
    let vp_rte = cam.view_proj_rte_f64(rte, conv, 800.0 / 600.0);

    // Edge from A = (-2, 0, +4) [BEHIND eye!] to B = (+4, 0, -14) [in front of eye].
    let a = DVec3::new(-2.0, 0.0, 4.0);
    let b = DVec3::new(4.0, 0.0, -14.0);
    // Pick an analytical point on the visible half of the segment (t_exact = 0.65 -> z = -7.7 < -1.0).
    let t_exact = 0.65_f64;
    let p_exact = a.lerp(b, t_exact);
    let clip_exact = vp_rte * (p_exact - rte).extend(1.0);
    let cursor_px = DVec2::new(
        (clip_exact.x / clip_exact.w * 0.5 + 0.5) * 800.0,
        (0.5 - clip_exact.y / clip_exact.w * 0.5) * 600.0,
    );

    let (snapped_pt, snapped_t, dist_px) =
        snap_edge_segment_screen_f64(a, b, cursor_px, viewport, vp_rte, rte, conv, &[], 10.0)
            .expect("behind-eye edge OSNAP must succeed on visible portion");

    assert!(dist_px < 1e-9);
    assert!(
        (snapped_t - t_exact).abs() < 1e-9,
        "perspective-correct t={snapped_t} vs exact={t_exact}"
    );
    assert!(
        (snapped_pt - p_exact).length() < 1e-9,
        "snapped pt {snapped_pt:?} vs exact {p_exact:?}"
    );

    // Vertex OSNAP check.
    let v_dist = snap_vertex_screen_f64(
        b,
        {
            let cb = vp_rte * (b - rte).extend(1.0);
            DVec2::new(
                (cb.x / cb.w * 0.5 + 0.5) * 800.0,
                (0.5 - cb.y / cb.w * 0.5) * 600.0,
            )
        },
        viewport,
        vp_rte,
        rte,
        conv,
        &[],
        5.0,
    )
    .expect("vertex OSNAP");
    assert!(v_dist < 1e-9);
}

/// FM-S4-4: MarqueeMode::Window vs Crossing with partial-overlap edge, section-clipped edge
/// straddling the marquee, and large face enclosing a small marquee with 0 vertices/edges inside.
#[test]
fn fm_s4_4_marquee_window_vs_crossing_clipped_and_enclosed_face() {
    let viewport = ViewportRect::new(0.0, 0.0, 400.0, 400.0);
    let conv = DepthConvention::ReverseZ {
        far: tricore::depth::DepthFar::Infinite,
    };
    let cam = Camera3D64::new_orthographic(
        DVec3::new(0.0, 0.0, 10.0),
        DVec3::ZERO,
        DVec3::Y,
        10.0, // world x, y in [-10, +10]
        -50.0,
        50.0,
    );

    // Small marquee box in center of viewport: screen [180..220, 180..220] => world [-1..+1, -1..+1].
    let marquee_rect =
        MarqueeRect::from_corners(DVec2::new(180.0, 180.0), DVec2::new(220.0, 220.0));

    let mut cpu = CpuRayPickBackend::new();

    // Entity 1: Small edge + vertices fully inside [-1..+1] (at [-0.3..+0.3]).
    cpu.register_body(CpuBodyPickData::from_parts(
        BodyId(1),
        Vec::new(),
        vec![OsnapEdge {
            a_local: DVec3::new(-0.3, 0.0, 0.0),
            b_local: DVec3::new(0.3, 0.0, 0.0),
            sub_id: SubElementId(1),
            sub_local: 1,
        }],
        vec![
            VertexPin {
                sub_id: SubElementId(2),
                sub_local: 2,
                local_pos: [-0.3, 0.0, 0.0],
            },
            VertexPin {
                sub_id: SubElementId(3),
                sub_local: 3,
                local_pos: [0.3, 0.0, 0.0],
            },
        ],
    ));

    // Entity 2: Edge crossing through marquee from x = -4 to x = +4 (vertices outside, segment crosses!).
    cpu.register_body(CpuBodyPickData::from_parts(
        BodyId(2),
        Vec::new(),
        vec![OsnapEdge {
            a_local: DVec3::new(-4.0, 0.2, 0.0),
            b_local: DVec3::new(4.0, 0.2, 0.0),
            sub_id: SubElementId(10),
            sub_local: 1,
        }],
        vec![
            VertexPin {
                sub_id: SubElementId(11),
                sub_local: 2,
                local_pos: [-4.0, 0.2, 0.0],
            },
            VertexPin {
                sub_id: SubElementId(12),
                sub_local: 3,
                local_pos: [4.0, 0.2, 0.0],
            },
        ],
    ));

    // Entity 3: Edge from x = -4 to x = 0.0 (crosses marquee ONLY on x in [-1, 0]); we will clip
    // away x > -2.0 (keep x <= -2.0) so its ENTIRE marquee-crossing half is clipped away!
    cpu.register_body(CpuBodyPickData::from_parts(
        BodyId(3),
        Vec::new(),
        vec![OsnapEdge {
            a_local: DVec3::new(-4.0, -0.5, 0.0),
            b_local: DVec3::new(0.5, -0.5, 0.0),
            sub_id: SubElementId(20),
            sub_local: 1,
        }],
        vec![
            VertexPin {
                sub_id: SubElementId(21),
                sub_local: 2,
                local_pos: [-4.0, -0.5, 0.0],
            },
            VertexPin {
                sub_id: SubElementId(22),
                sub_local: 3,
                local_pos: [0.5, -0.5, 0.0],
            },
        ],
    ));

    // Entity 4: Large single triangle [-8..+8] strictly enclosing the small [-1..+1] marquee with
    // ZERO vertices and ZERO edges crossing or inside the marquee (must be caught via 4-corner ray hit!).
    cpu.register_body(CpuBodyPickData::from_parts(
        BodyId(4),
        vec![BodyTriangle {
            v0: DVec3::new(-8.0, -6.0, -1.0),
            v1: DVec3::new(8.0, -6.0, -1.0),
            v2: DVec3::new(0.0, 9.0, -1.0),
            sub_local: 1,
            sub_id: SubElementId(30),
            face_flags: FaceFlags::PLANAR,
        }],
        Vec::new(),
        Vec::new(),
    ));

    cpu.set_instances(&[
        PlacedPickInstance {
            entity_id: EntityId(1),
            body_id: BodyId(1),
            instance_slot: 1,
            transform_f64: DAffine3::IDENTITY,
        },
        PlacedPickInstance {
            entity_id: EntityId(2),
            body_id: BodyId(2),
            instance_slot: 2,
            transform_f64: DAffine3::IDENTITY,
        },
        PlacedPickInstance {
            entity_id: EntityId(4),
            body_id: BodyId(4),
            instance_slot: 4,
            transform_f64: DAffine3::IDENTITY,
        },
    ]);

    // Window mode (no clip): ONLY Entity 1 (fully enclosed) is selected.
    let win_hits = cpu.marquee_query(&MarqueeQuery {
        rect: marquee_rect,
        mode: MarqueeMode::Window,
        viewport,
        camera: &cam,
        convention: conv,
        clip_planes: &[],
    });
    assert_eq!(win_hits, vec![EntityId(1)]);

    // Crossing mode (no clip): Entity 1 (vertex inside), Entity 2 (edge Cyrus-Beck crossing),
    // AND Entity 4 (large enclosing face detected via 4 marquee corner rays!) are ALL selected.
    let mut cross_hits = cpu.marquee_query(&MarqueeQuery {
        rect: marquee_rect,
        mode: MarqueeMode::Crossing,
        viewport,
        camera: &cam,
        convention: conv,
        clip_planes: &[],
    });
    cross_hits.sort();
    assert_eq!(cross_hits, vec![EntityId(1), EntityId(2), EntityId(4)]);

    // Now test Entity 3 with section plane keeping x <= -2.0 (clips away the marquee-overlapping half!):
    // Both Window AND Crossing MUST exclude Entity 3!
    cpu.set_instances(&[PlacedPickInstance {
        entity_id: EntityId(3),
        body_id: BodyId(3),
        instance_slot: 3,
        transform_f64: DAffine3::IDENTITY,
    }]);
    let section_clip = ClipPlane64::from_point_normal(DVec3::new(-2.0, 0.0, 0.0), -DVec3::X);
    let win_clipped = cpu.marquee_query(&MarqueeQuery {
        rect: marquee_rect,
        mode: MarqueeMode::Window,
        viewport,
        camera: &cam,
        convention: conv,
        clip_planes: &[section_clip],
    });
    let cross_clipped = cpu.marquee_query(&MarqueeQuery {
        rect: marquee_rect,
        mode: MarqueeMode::Crossing,
        viewport,
        camera: &cam,
        convention: conv,
        clip_planes: &[section_clip],
    });
    assert!(win_clipped.is_empty());
    assert!(
        cross_clipped.is_empty(),
        "section-clipped half crossing marquee must be excluded before frustum checks"
    );
}

/// Verifies `GpuIdPickBackend::compute_roi` symmetry for non-zero viewport origins AND
/// `MarqueeMode::Crossing` finite-far corner-ray `t_max` clamping.
#[test]
fn fm_s4_non_zero_viewport_compute_roi_and_crossing_finite_far_clamp() {
    let gpu = shared_gpu();
    let conv = DepthConvention::StandardZeroToOne;
    let gpu_pick = GpuIdPickBackend::new(&gpu.device, gpu.caps(), conv, DEFAULT_PICK_ROI_SIZE);

    // 1. Non-zero viewport origin: compute_roi must subtract viewport.x / viewport.y so
    //    (roi.x + local_x + 0.5, roi.y + local_y + 0.5) lands on cursor_px inside viewport!
    let offset_vp = ViewportRect::new(100.0, 50.0, 256.0, 256.0);
    let cursor = DVec2::new(228.5, 178.5); // Exact center of offset_vp
    let (roi, local_px) = gpu_pick.compute_roi(cursor, offset_vp);
    assert_eq!(roi.x, 220);
    assert_eq!(roi.y, 170);
    assert_eq!(local_px, [8, 8]);
    let reconstructed_x = roi.x as f64 + local_px[0] as f64 + 0.5;
    let reconstructed_y = roi.y as f64 + local_px[1] as f64 + 0.5;
    assert!((reconstructed_x - cursor.x).abs() < 1e-9);
    assert!((reconstructed_y - cursor.y).abs() < 1e-9);

    // 2. Crossing corner-ray t_max clamp: large enclosing triangle past finite `far` must NOT be
    //    selected under StandardZeroToOne or ReverseZ::Finite, while an in-range triangle IS selected
    //    and ReverseZ::Infinite keeps infinite reach.
    let vp = ViewportRect::new(0.0, 0.0, 400.0, 400.0);
    let cam = Camera3D64::new_perspective(
        DVec3::new(0.0, 0.0, 10.0),
        DVec3::ZERO,
        DVec3::Y,
        45.0_f64.to_radians(),
        0.1,
        50.0, // far plane at z_world = -40.0
    );
    let marquee = MarqueeRect::from_corners(DVec2::new(190.0, 190.0), DVec2::new(210.0, 210.0));

    let mut cpu = CpuRayPickBackend::new();
    cpu.register_body(CpuBodyPickData::from_parts(
        BodyId(90),
        vec![BodyTriangle {
            v0: DVec3::new(-500.0, -500.0, -100.0),
            v1: DVec3::new(500.0, -500.0, -100.0),
            v2: DVec3::new(0.0, 500.0, -100.0),
            sub_local: 1,
            sub_id: SubElementId(901),
            face_flags: FaceFlags::PLANAR,
        }],
        Vec::new(),
        Vec::new(),
    ));
    cpu.set_instances(&[PlacedPickInstance {
        entity_id: EntityId(90),
        body_id: BodyId(90),
        instance_slot: 1,
        transform_f64: DAffine3::IDENTITY,
    }]);

    for finite_conv in [
        DepthConvention::StandardZeroToOne,
        DepthConvention::ReverseZ {
            far: tricore::depth::DepthFar::Finite,
        },
    ] {
        let hits = cpu.marquee_query(&MarqueeQuery {
            rect: marquee,
            mode: MarqueeMode::Crossing,
            viewport: vp,
            camera: &cam,
            convention: finite_conv,
            clip_planes: &[],
        });
        assert!(
            hits.is_empty(),
            "{finite_conv:?}: enclosing triangle past finite far (z=-100 < -40) must NOT match Crossing"
        );
    }

    let inf_hits = cpu.marquee_query(&MarqueeQuery {
        rect: marquee,
        mode: MarqueeMode::Crossing,
        viewport: vp,
        camera: &cam,
        convention: DepthConvention::ReverseZ {
            far: tricore::depth::DepthFar::Infinite,
        },
        clip_planes: &[],
    });
    assert_eq!(
        inf_hits,
        vec![EntityId(90)],
        "ReverseZ::Infinite perspective must still select distant enclosing triangle"
    );
}
