use std::sync::Arc;

use glam::{DAffine3, DMat3, DVec3, Vec3};
use tricore::camera::Camera3D64;
use tricore::caps::{DeviceCaps, OitTier};
use tricore::depth::{DepthConvention, DepthFar};
use tricore::pbr::{
    CsmConfig, PBR_WGSL, SHADOW_WGSL, SceneLight, StandardMaterial, WebGl2LayoutBudget,
    build_csm_cascades, pbr_oit_wgsl,
};
use tricore::phase::{SceneRenderer, ViewBuilder, ViewRenderTarget, project_world_point_f64};
use tricore::pick::ClipPlane64;
use tricore::scene::{MeshVertex, SceneWorld, ingest_display_body_batch, ingest_mesh3d};
use tricore::scene3d::Mesh3D;
use tricore::targets::{OffscreenTarget, TargetDimensions};
use tricore::tricore_types::{
    Aabb3, BodyId, DisplayBodyBatch, EntityId, FaceFlags, FaceSpan, FaceTessChunk, ShellMeta,
    SubElementId,
};
use tricore::{
    DrawOffsetPolicy, ReadbackOptions, ReadbackSurface, normal_matrix_from_affine_f64, wgpu,
};

use crate::shared_gpu;

fn assert_wgsl_compiles_to_webgl2_glsl_es300(
    label: &str,
    wgsl: &str,
    entries: &[(naga::ShaderStage, &str)],
) {
    assert!(
        !wgsl.contains("@builtin(primitive_index)"),
        "{label}: forbidden @builtin(primitive_index) found in WebGL2 shader"
    );
    let module = naga::front::wgsl::parse_str(wgsl)
        .unwrap_or_else(|err| panic!("{label}: WGSL parse failed: {}", err.emit_to_string(wgsl)));
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    );
    let info = validator
        .validate(&module)
        .unwrap_or_else(|err| panic!("{label}: Naga validation failed: {err:?}"));

    let options = naga::back::glsl::Options {
        version: naga::back::glsl::Version::Embedded {
            version: 300,
            is_webgl: true,
        },
        writer_flags: naga::back::glsl::WriterFlags::ADJUST_COORDINATE_SPACE,
        binding_map: Default::default(),
        zero_initialize_workgroup_memory: true,
    };

    for &(stage, entry_point) in entries {
        let pipeline_options = naga::back::glsl::PipelineOptions {
            shader_stage: stage,
            entry_point: entry_point.to_owned(),
            multiview: None,
        };
        let mut glsl_out = String::new();
        let mut writer = naga::back::glsl::Writer::new(
            &mut glsl_out,
            &module,
            &info,
            &options,
            &pipeline_options,
            naga::proc::BoundsCheckPolicies::default(),
        )
        .unwrap_or_else(|err| {
            panic!("{label}::{entry_point}: GLSL ES 3.00 Writer::new failed: {err:?}")
        });
        writer.write().unwrap_or_else(|err| {
            panic!("{label}::{entry_point}: GLSL ES 3.00 write failed: {err:?}")
        });
        assert!(
            glsl_out.starts_with("#version 300 es"),
            "{label}::{entry_point}: expected #version 300 es header"
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn render_scene_rgba_with_caps(
    gpu: &tricore::GpuContext,
    caps: &DeviceCaps,
    renderer: &mut SceneRenderer,
    scene: &mut SceneWorld,
    camera: &Camera3D64,
    width: u32,
    height: u32,
    builder: &ViewBuilder,
) -> Vec<u8> {
    let target = OffscreenTarget::new(
        &gpu.device,
        TargetDimensions::new(width, height, 1.0),
        wgpu::TextureFormat::Rgba8Unorm,
        Some(gpu.caps().depth_stencil_format()),
    );
    renderer.begin_frame(scene);
    renderer.prepare(
        &gpu.device,
        &gpu.queue,
        scene,
        camera,
        width,
        height,
        builder.enable_shadows,
    );
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("tricore_test_render"),
        });
    let view_target = ViewRenderTarget {
        color_view: &target.color_view,
        depth_view: target.depth_view.as_ref().expect("depth_view"),
        depth_only_view: target.depth_only_view().expect("depth_only_view"),
        width,
        height,
    };
    renderer.render_view(
        &gpu.device,
        &gpu.queue,
        caps,
        &mut encoder,
        scene,
        &view_target,
        builder,
    );
    gpu.queue.submit(std::iter::once(encoder.finish()));
    let _ = renderer.before_submit(scene);

    let mut rb = ReadbackSurface::new(ReadbackOptions::default());
    rb.readback_sync(&gpu.device, &gpu.queue, &target.color_texture)
        .expect("readback")
        .to_vec()
}

fn render_scene_rgba(
    gpu: &tricore::GpuContext,
    renderer: &mut SceneRenderer,
    scene: &mut SceneWorld,
    camera: &Camera3D64,
    width: u32,
    height: u32,
    builder: &ViewBuilder,
) -> Vec<u8> {
    render_scene_rgba_with_caps(
        gpu,
        gpu.caps(),
        renderer,
        scene,
        camera,
        width,
        height,
        builder,
    )
}

/// FM-S3-1: Zero VBO/instance uploads across 100,000 instances x 10 orbit frames at 1e9 m across
/// 4 sectors, Arc::ptr_eq chunk caching, mirrored det < 0 FrontFace::Cw lighting parity, and f64
/// non-uniform-scale normal accuracy.
#[test]
fn fm_s3_1_zero_reupload_orbit_1e9_mirrored_parity_and_chunk_cache() {
    let gpu = shared_gpu();
    let mut scene = SceneWorld::new();

    // 1. Verify Arc::ptr_eq DisplayBodyBatch chunk caching.
    let chunk = Arc::new(FaceTessChunk {
        positions_f64: vec![
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
        ],
        normals: vec![[0.0, 0.0, 1.0]; 4],
        uvs: vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        indices: vec![0, 1, 2, 0, 2, 3],
        revision: 1,
    });
    let batch = DisplayBodyBatch {
        body_id: BodyId(1),
        origin_f64: [0.0; 3],
        aabb_f64: Aabb3::new([-0.5, -0.5, 0.5], [0.5, 0.5, 0.5]),
        shells: vec![ShellMeta::open_surface()],
        face_chunks: vec![Arc::clone(&chunk)],
        face_spans: vec![FaceSpan {
            sub_id: SubElementId(101),
            sub_local: 1,
            chunk_idx: 0,
            first_index: 0,
            index_count: 6,
            material_slot: 0,
            shell_idx: 0,
            flags: FaceFlags::PLANAR,
        }],
        edge_vertices: Vec::new(),
        edge_spans: Vec::new(),
        vertex_pins: Vec::new(),
        revision: 1,
    };
    let ing1 = ingest_display_body_batch(&mut scene.chunks, &batch).expect("ingest 1");
    assert_eq!(ing1.uploaded_chunks, 1);
    assert_eq!(ing1.reused_chunks, 0);
    let ing2 = ingest_display_body_batch(&mut scene.chunks, &batch).expect("ingest 2");
    assert_eq!(ing2.uploaded_chunks, 0);
    assert_eq!(ing2.reused_chunks, 1);

    // 2. Populate 100,000 instances across 4 distinct sectors centered at (1e9, 1e9, 0).
    let cube_mesh = ingest_mesh3d(&mut scene.chunks, &Mesh3D::unit_cube(), 1);
    let mat = scene.add_material(StandardMaterial::from_color(0.75, 0.45, 0.25, 1.0));
    let _light = scene.add_light(SceneLight::Directional {
        direction_to_light: DVec3::new(0.4, 0.7, 0.6),
        color: [1.0, 1.0, 1.0],
        intensity: 2.5,
        casts_shadows: false,
    });

    let base_origin = DVec3::new(1e9, 1e9, 0.0);
    let sector_offsets = [
        DVec3::new(0.0, 0.0, 0.0),
        DVec3::new(4096.0, 0.0, 0.0),
        DVec3::new(0.0, 4096.0, 0.0),
        DVec3::new(4096.0, 4096.0, 0.0),
    ];
    for i in 0..100_000usize {
        let s = sector_offsets[i % 4];
        let local = DVec3::new(
            (i % 100) as f64 * 2.0,
            ((i / 100) % 100) as f64 * 2.0,
            (i / 10_000) as f64 * 2.0,
        );
        let node = scene.add_node(DAffine3::from_translation(base_origin + s + local), None);
        scene.spawn_instance(EntityId((i + 1) as u64), cube_mesh, mat, node);
    }
    assert_eq!(scene.instance_count(), 100_000);
    assert!(scene.sectors.len() <= 4);

    let conv = DepthConvention::StandardZeroToOne;
    let mut renderer = new_renderer(gpu, gpu.caps(), conv);

    // Warm-up frame uploads VBO + IBO + static instance buffer ONCE.
    let mut camera = Camera3D64::new_perspective(
        base_origin + DVec3::new(0.0, 0.0, 10.0),
        base_origin,
        DVec3::Y,
        45.0_f64.to_radians(),
        0.1,
        500.0,
    );
    renderer.begin_frame(&mut scene);
    renderer.prepare(
        &gpu.device,
        &gpu.queue,
        &mut scene,
        &camera,
        128,
        128,
        false,
    );
    assert!(scene.upload_metrics.instance_bytes_uploaded > 0);
    assert_eq!(scene.sectors.len(), 4);

    // 10 orbit frames: ZERO vertex, index, or instance buffer uploads; ONLY ViewUniform (384 B)
    // + SectorOffsetUniform (4_096 B) = 4_480 B <= 4_500 B!
    for frame in 0..10u32 {
        let angle = (frame as f64) * 0.05;
        camera.eye_f64 = base_origin + DVec3::new(angle.sin() * 10.0, 2.0, angle.cos() * 10.0);
        camera.bump_revision();

        renderer.begin_frame(&mut scene);
        renderer.prepare(
            &gpu.device,
            &gpu.queue,
            &mut scene,
            &camera,
            128,
            128,
            false,
        );

        assert_eq!(scene.upload_metrics.vertex_bytes_uploaded, 0);
        assert_eq!(scene.upload_metrics.index_bytes_uploaded, 0);
        assert_eq!(scene.upload_metrics.instance_bytes_uploaded, 0);
        assert!(
            scene.upload_metrics.uniform_bytes_uploaded <= 4_500,
            "frame {frame}: uniform upload {} > 4500 B",
            scene.upload_metrics.uniform_bytes_uploaded
        );

        // Verify projected vertex via sector RTE matches f64 reference within < 0.5 px.
        let world_pt = base_origin + DVec3::new(0.5, 0.5, 0.5);
        let ndc_ref = project_world_point_f64(world_pt, &camera, conv, 1.0);
        let rte = camera.rte_origin_f64();
        let sector_table = scene.build_sector_offsets(rte);
        let inst0 = scene.cpu_instances()[0];
        let sec_off = Vec3::from_array(sector_table.entries[inst0.meta[0] as usize].offset_rte);
        let pos_sector = Vec3::from_array([
            inst0.model_3[0] + 0.5,
            inst0.model_3[1] + 0.5,
            inst0.model_3[2] + 0.5,
        ]);
        let vp_f32 = camera.view_proj_rte_f64(rte, conv, 1.0).as_mat4();
        let ndc_gpu = vp_f32.project_point3(pos_sector + sec_off);
        let px_err = ((ndc_gpu.x as f64 - ndc_ref.x).abs() * 64.0)
            .hypot((ndc_gpu.y as f64 - ndc_ref.y).abs() * 64.0);
        assert!(
            px_err < 0.5,
            "frame {frame}: RTE projection error {px_err} px >= 0.5 px"
        );
    }

    // 3. Mirrored det < 0 FrontFace::Cw winding + lighting parity test.
    let mut pair_scene = SceneWorld::new();
    let mesh = ingest_mesh3d(&mut pair_scene.chunks, &Mesh3D::unit_cube(), 1);
    let mat = pair_scene.add_material(StandardMaterial::from_color(0.8, 0.6, 0.4, 1.0));
    pair_scene.add_light(SceneLight::Directional {
        direction_to_light: DVec3::new(0.0, 0.3, 1.0),
        color: [1.0, 1.0, 1.0],
        intensity: 3.0,
        casts_shadows: false,
    });
    // Left cube: normal (+1, +1, +1) at x = -1.2; Right cube: mirrored (-1, +1, +1) at x = +1.2.
    let n_left = pair_scene.add_node(DAffine3::from_translation(DVec3::new(-1.2, 0.0, 0.0)), None);
    let n_right = pair_scene.add_node(
        DAffine3::from_scale_rotation_translation(
            DVec3::new(-1.0, 1.0, 1.0),
            glam::DQuat::IDENTITY,
            DVec3::new(1.2, 0.0, 0.0),
        ),
        None,
    );
    pair_scene.spawn_instance(EntityId(1), mesh, mat, n_left);
    pair_scene.spawn_instance(EntityId(2), mesh, mat, n_right);

    let pair_cam = Camera3D64::new_perspective(
        DVec3::new(0.0, 0.0, 5.0),
        DVec3::ZERO,
        DVec3::Y,
        45.0_f64.to_radians(),
        0.1,
        100.0,
    );
    let mut pair_renderer = new_renderer(gpu, gpu.caps(), conv);
    let w = 128u32;
    let h = 128u32;
    let pixels = render_scene_rgba(
        gpu,
        &mut pair_renderer,
        &mut pair_scene,
        &pair_cam,
        w,
        h,
        &ViewBuilder::new().with_shadows(false),
    );

    // Sample symmetric centers of left & right cubes (y = 64, x = 28 vs x = 99).
    let sample_luma = |x: u32, y: u32| -> i32 {
        let idx = ((y * w + x) * 4) as usize;
        (pixels[idx] as i32 + pixels[idx + 1] as i32 + pixels[idx + 2] as i32) / 3
    };
    let left_luma = sample_luma(28, 64);
    let right_luma = sample_luma(99, 64);
    assert!(
        left_luma > 40,
        "normal cube must be visibly lit, got {left_luma}"
    );
    assert!(
        right_luma > 40,
        "mirrored cube must be visibly lit, got {right_luma}"
    );
    assert!(
        (left_luma - right_luma).abs() <= 2,
        "mirrored vs normal cube luminance mismatch: left={left_luma}, right={right_luma}"
    );

    // 4. Non-uniform-scale f64 normal matrix check ([1e-4, 1.0, 1e4]).
    let linear = DMat3::from_diagonal(DVec3::new(1e-4, 1.0, 1e4));
    let nm = normal_matrix_from_affine_f64(linear);
    let n_local = Vec3::new(0.6, 0.8, 0.0).normalize();
    let t_local = Vec3::new(-0.8, 0.6, 0.0).normalize();
    let n_world = (nm * n_local).normalize();
    let t_world = (linear * t_local.as_dvec3()).normalize().as_vec3();
    assert!(n_world.is_finite());
    assert!(n_world.dot(t_world).abs() < 1e-4);
}

/// FM-S3-2: Generational stale handle rejection, dirty-tree subtree skip (< 10 of 1,000 nodes),
/// and !supports_base_vertex / !supports_indirect_first_instance byte-offset fallback parity.
#[test]
fn fm_s3_2_stale_handles_dirty_tree_and_base_vertex_fallback() {
    let gpu = shared_gpu();

    // 1. Stale generational handle safety.
    let mut scene = SceneWorld::new();
    let n1 = scene.add_node(DAffine3::from_translation(DVec3::new(1.0, 0.0, 0.0)), None);
    let removed = scene.transforms.remove(n1);
    assert!(removed.is_some());
    let n2 = scene.add_node(DAffine3::from_translation(DVec3::new(2.0, 0.0, 0.0)), None);
    assert_eq!(n1.index, n2.index);
    assert_ne!(n1.generation, n2.generation);
    assert!(scene.transforms.get(n1).is_none());
    assert!(!scene.set_node_transform(n1, DAffine3::from_translation(DVec3::new(99.0, 0.0, 0.0))));
    assert_eq!(
        scene
            .transforms
            .get(n2)
            .expect("n2 live")
            .local_transform
            .translation,
        DVec3::new(2.0, 0.0, 0.0)
    );

    let m1 = ingest_mesh3d(&mut scene.chunks, &Mesh3D::unit_cube(), 1);
    assert!(scene.chunks.remove(m1).is_some());
    let m2 = ingest_mesh3d(&mut scene.chunks, &Mesh3D::unit_cube(), 2);
    assert_eq!(m1.index, m2.index);
    assert_ne!(m1.generation, m2.generation);
    assert!(scene.chunks.get(m1).is_none());
    assert!(scene.chunks.get(m2).is_some());

    // 2. 1,000-node hierarchy dirty-tree skip (< 10 nodes updated on single leaf mutation).
    let mut tree_scene = SceneWorld::new();
    let mut leaves = Vec::new();
    for branch in 0..100 {
        let root = tree_scene.add_node(
            DAffine3::from_translation(DVec3::new(branch as f64, 0.0, 0.0)),
            None,
        );
        let mut parent = root;
        for depth in 0..9 {
            let child = tree_scene.add_node(
                DAffine3::from_translation(DVec3::new(0.0, depth as f64, 0.0)),
                Some(parent),
            );
            parent = child;
        }
        leaves.push(parent);
    }
    assert_eq!(tree_scene.transforms.len(), 1_000);
    let (init_count, _) = tree_scene.transforms.propagate_dirty();
    assert_eq!(init_count, 1_000);

    // Mutate 1 leaf -> only that leaf (1 node < 10) propagates!
    let target_leaf = leaves[42];
    assert!(tree_scene.set_node_transform(
        target_leaf,
        DAffine3::from_translation(DVec3::new(0.0, 50.0, 0.0)),
    ));
    let (delta_count, updated) = tree_scene.transforms.propagate_dirty();
    assert!(
        delta_count < 10,
        "expected < 10 propagated nodes, got {delta_count}"
    );
    assert_eq!(updated, vec![target_leaf]);

    // 3. !supports_base_vertex & !supports_indirect_first_instance fallback parity.
    let mut fb_scene = SceneWorld::new();
    // Insert a dummy first mesh so the second mesh has non-zero vertex_offset & index_offset.
    let mesh_a = ingest_mesh3d(&mut fb_scene.chunks, &Mesh3D::unit_cube(), 1);
    let mesh_b = fb_scene.chunks.insert_raw(
        &[
            MeshVertex {
                position: [-0.6, -0.6, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 0.0],
                sub_local: 2,
            },
            MeshVertex {
                position: [0.6, -0.6, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [1.0, 0.0],
                sub_local: 2,
            },
            MeshVertex {
                position: [0.6, 0.6, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [1.0, 1.0],
                sub_local: 2,
            },
            MeshVertex {
                position: [-0.6, 0.6, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 1.0],
                sub_local: 2,
            },
        ],
        &[0, 1, 2, 0, 2, 3],
        Vec::new(),
        Vec::new(),
    );
    assert!(fb_scene.chunks.get(mesh_b).expect("mesh_b").vertex_offset > 0);

    let mat_a = fb_scene.add_material(StandardMaterial::from_color(0.9, 0.2, 0.2, 1.0));
    let mat_b = fb_scene.add_material(StandardMaterial::from_color(0.2, 0.85, 0.3, 1.0));
    fb_scene.add_light(SceneLight::Directional {
        direction_to_light: DVec3::new(0.0, 0.0, 1.0),
        color: [1.0, 1.0, 1.0],
        intensity: 2.0,
        casts_shadows: false,
    });
    let na = fb_scene.add_node(DAffine3::from_translation(DVec3::new(-1.0, 0.0, 0.0)), None);
    let nb = fb_scene.add_node(DAffine3::from_translation(DVec3::new(1.0, 0.0, 0.0)), None);
    fb_scene.spawn_instance(EntityId(1), mesh_a, mat_a, na);
    fb_scene.spawn_instance(EntityId(2), mesh_b, mat_b, nb);

    let cam = Camera3D64::new_perspective(
        DVec3::new(0.0, 0.0, 5.0),
        DVec3::ZERO,
        DVec3::Y,
        45.0_f64.to_radians(),
        0.1,
        100.0,
    );
    let mut renderer = new_renderer(gpu, gpu.caps(), DepthConvention::StandardZeroToOne);

    let px_native = render_scene_rgba(
        gpu,
        &mut renderer,
        &mut fb_scene,
        &cam,
        96,
        96,
        &ViewBuilder::new()
            .with_shadows(false)
            .with_draw_offset_policy(DrawOffsetPolicy {
                use_base_vertex: true,
                use_indirect_first_instance: true,
            }),
    );
    let px_fallback = render_scene_rgba(
        gpu,
        &mut renderer,
        &mut fb_scene,
        &cam,
        96,
        96,
        &ViewBuilder::new()
            .with_shadows(false)
            .with_draw_offset_policy(DrawOffsetPolicy {
                use_base_vertex: false,
                use_indirect_first_instance: false,
            }),
    );
    assert_eq!(
        px_native, px_fallback,
        "!BASE_VERTEX + !FIRST_INSTANCE slice-rebind fallback must render bit-identically"
    );
}

/// FM-S3-3 & FM-S3-4: Naga WGSL -> GLSL ES 3.00 validation, WebGL2 limit assertions, and CSM
/// shadow umbra parity (>= 98% overlap) across StandardZeroToOne, ReverseZ::Finite, and
/// ReverseZ::Infinite at 1e9 m world offset + texel-snap stability under 0.01 m pans.
#[test]
fn fm_s3_3_and_4_naga_webgl2_limits_and_csm_depth_convention_parity() {
    use naga::ShaderStage::{Fragment, Vertex};

    // 1. WebGL2 limits & Naga GLSL ES 3.00 compilation checks.
    let gl2_limits = wgpu::Limits::downlevel_webgl2_defaults();
    let budget = WebGl2LayoutBudget::PBR_TIER4;
    assert!(budget.bind_groups <= 4);
    assert!(budget.max_ubo_bytes <= 16_384);
    assert_eq!(budget.storage_buffers_per_stage, 0);
    assert!(
        budget.fits_limits(&gl2_limits),
        "PBR 4-tier layout exceeds WebGL2 downlevel limits: {budget:?}"
    );

    assert_wgsl_compiles_to_webgl2_glsl_es300(
        "tricore::pbr",
        PBR_WGSL,
        &[(Vertex, "vs_main"), (Fragment, "fs_main")],
    );
    assert_wgsl_compiles_to_webgl2_glsl_es300(
        "tricore::shadow",
        SHADOW_WGSL,
        &[(Vertex, "vs_shadow"), (Fragment, "fs_shadow")],
    );

    // 2. Verify f64 texel-snapped CSM cascades do not swim across 0.01 m pans at 1e9 m.
    let world_origin = DVec3::new(1e9, 0.0, 1e9);
    let light_dir = DVec3::new(0.6, 0.8, 0.0).normalize();
    let cfg = CsmConfig::default();
    let c0 = build_csm_cascades(
        &cfg,
        light_dir,
        world_origin,
        world_origin,
        DepthConvention::StandardZeroToOne,
    );
    // Pan by 0.01 m (sub-texel compared to cascade 0 texel size = 24 / 1024 = 0.0234 m).
    // Check that snapped center stays locked to the same texel grid in world space.
    let pan = DVec3::new(0.01, 0.0, 0.0);
    let c1 = build_csm_cascades(
        &cfg,
        light_dir,
        world_origin + pan,
        world_origin + pan,
        DepthConvention::StandardZeroToOne,
    );
    // Transform the same fixed world point through both cascades; shadow UV must stay stable.
    let p_world = world_origin + DVec3::new(1.0, 0.0, 0.5);
    let m0 = glam::Mat4::from_cols_array_2d(&c0[0].light_vp_rte);
    let m1 = glam::Mat4::from_cols_array_2d(&c1[0].light_vp_rte);
    let uv0 = m0.project_point3((p_world - world_origin).as_vec3());
    let uv1 = m1.project_point3((p_world - (world_origin + pan)).as_vec3());
    let texel_step_ndc = 2.0 / (cfg.tile_size as f32);
    assert!(
        (uv0.x - uv1.x).abs() <= texel_step_ndc * 1.05
            && (uv0.y - uv1.y).abs() <= texel_step_ndc * 1.05,
        "CSM cascade swam more than 1 texel under 0.01 m pan: uv0={uv0:?}, uv1={uv1:?}"
    );

    // 3. Headless GPU CSM render across all 3 DepthConventions at 1e9 m world offset.
    let gpu = shared_gpu();
    let conventions = [
        DepthConvention::StandardZeroToOne,
        DepthConvention::ReverseZ {
            far: DepthFar::Finite,
        },
        DepthConvention::ReverseZ {
            far: DepthFar::Infinite,
        },
    ];

    let mut shadow_masks: Vec<Vec<bool>> = Vec::new();
    let w = 128u32;
    let h = 128u32;

    for conv in conventions {
        let mut scene = SceneWorld::new();
        let cube = ingest_mesh3d(&mut scene.chunks, &Mesh3D::unit_cube(), 1);
        let ground_mat = scene.add_material(StandardMaterial::from_color(0.85, 0.85, 0.85, 1.0));
        let pillar_mat = scene.add_material(StandardMaterial::from_color(0.3, 0.4, 0.8, 1.0));
        scene.add_light(SceneLight::Directional {
            direction_to_light: DVec3::new(0.7, 0.7, 0.0).normalize(),
            color: [1.0, 1.0, 1.0],
            intensity: 3.0,
            casts_shadows: true,
        });

        // Ground plane slab at y = -0.5 (top face at y = 0.0)
        let ground_node = scene.add_node(
            DAffine3::from_scale_rotation_translation(
                DVec3::new(16.0, 1.0, 16.0),
                glam::DQuat::IDENTITY,
                world_origin + DVec3::new(0.0, -0.5, 0.0),
            ),
            None,
        );
        // Pillar casting shadow toward -X onto ground
        let pillar_node = scene.add_node(
            DAffine3::from_scale_rotation_translation(
                DVec3::new(1.0, 4.0, 1.0),
                glam::DQuat::IDENTITY,
                world_origin + DVec3::new(1.5, 2.0, 0.0),
            ),
            None,
        );
        scene.spawn_instance(EntityId(1), cube, ground_mat, ground_node);
        scene.spawn_instance(EntityId(2), cube, pillar_mat, pillar_node);

        let cam = Camera3D64::new_perspective(
            world_origin + DVec3::new(0.0, 8.0, 8.0),
            world_origin,
            DVec3::Y,
            45.0_f64.to_radians(),
            0.1,
            200.0,
        );
        let mut renderer = new_renderer(gpu, gpu.caps(), conv);

        let px_lit = render_scene_rgba(
            gpu,
            &mut renderer,
            &mut scene,
            &cam,
            w,
            h,
            &ViewBuilder::new().with_shadows(false),
        );
        let px_shadow = render_scene_rgba(
            gpu,
            &mut renderer,
            &mut scene,
            &cam,
            w,
            h,
            &ViewBuilder::new().with_shadows(true),
        );

        // Classify umbra pixels as pixels significantly darkened by the shadow pass.
        let mut mask = vec![false; (w * h) as usize];
        let mut umbra_count = 0usize;
        for i in 0..(w * h) as usize {
            let l_lit = px_lit[i * 4] as i32 + px_lit[i * 4 + 1] as i32 + px_lit[i * 4 + 2] as i32;
            let l_sh =
                px_shadow[i * 4] as i32 + px_shadow[i * 4 + 1] as i32 + px_shadow[i * 4 + 2] as i32;
            if l_lit - l_sh > 40 {
                mask[i] = true;
                umbra_count += 1;
            }
        }
        assert!(
            umbra_count > 50,
            "{conv:?}: expected clear shadow umbra (> 50 px), got {umbra_count}"
        );
        shadow_masks.push(mask);
    }

    // Assert >= 98% umbra pixel overlap across StandardZeroToOne, ReverseZ::Finite, and ReverseZ::Infinite.
    for (idx, other) in shadow_masks.iter().enumerate().skip(1) {
        let mut inter = 0usize;
        let mut union = 0usize;
        for (&a, &b) in shadow_masks[0].iter().zip(other.iter()) {
            if a && b {
                inter += 1;
            }
            if a || b {
                union += 1;
            }
        }
        let overlap = (inter as f64) / (union.max(1) as f64);
        assert!(
            overlap >= 0.98,
            "CSM shadow overlap between Standard and convention[{idx}] = {overlap:.4} < 0.98"
        );
    }
}

fn insert_facing_quad(scene: &mut SceneWorld, hw: f32, hh: f32) -> tricore::scene::MeshId {
    let corners = [
        ([-hw, -hh, 0.0], [0.0, 1.0]),
        ([hw, -hh, 0.0], [1.0, 1.0]),
        ([hw, hh, 0.0], [1.0, 0.0]),
        ([-hw, hh, 0.0], [0.0, 0.0]),
    ];
    let verts: Vec<MeshVertex> = corners
        .into_iter()
        .map(|(position, uv)| MeshVertex {
            position,
            normal: [0.0, 0.0, 1.0],
            uv,
            sub_local: 1,
        })
        .collect();
    scene
        .chunks
        .insert_raw(&verts, &[0, 1, 2, 0, 2, 3], Vec::new(), Vec::new())
}

fn unlit_rgba(c: [f32; 4]) -> StandardMaterial {
    let mut m = StandardMaterial::from_color(c[0], c[1], c[2], c[3]);
    m.unlit = true;
    m
}

fn max_rgba_delta(a: &[u8], b: &[u8]) -> u8 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| x.abs_diff(y))
        .max()
        .unwrap_or(0)
}

fn pixel_rgba(buf: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * width + x) * 4) as usize;
    [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
}

fn new_renderer(
    gpu: &tricore::GpuContext,
    caps: &DeviceCaps,
    conv: DepthConvention,
) -> SceneRenderer {
    SceneRenderer::new(
        &gpu.device,
        &gpu.queue,
        caps,
        wgpu::TextureFormat::Rgba8Unorm,
        gpu.caps().depth_stencil_format(),
        conv,
    )
}

fn build_two_quad_scene(near_first: bool, with_blocker: bool, mirror_far: bool) -> SceneWorld {
    let mut scene = SceneWorld::new();
    let quad = insert_facing_quad(&mut scene, 2.0, 2.0);
    let near_mat = scene.add_material(unlit_rgba([1.0, 0.0, 0.0, 0.5]));
    let far_mat = scene.add_material(unlit_rgba([0.0, 0.0, 1.0, 0.5]));
    if with_blocker {
        let blk_mesh = insert_facing_quad(&mut scene, 0.9, 2.0);
        let blk_mat = scene.add_material(unlit_rgba([0.5, 0.5, 0.5, 1.0]));
        let n_blk = scene.add_node(
            DAffine3::from_translation(DVec3::new(-1.1, 0.0, -1.0)),
            None,
        );
        scene.spawn_instance(EntityId(1), blk_mesh, blk_mat, n_blk);
    }
    let n_near = scene.add_node(DAffine3::IDENTITY, None);
    let far_xf = if mirror_far {
        DAffine3::from_scale_rotation_translation(
            DVec3::new(-1.0, 1.0, 1.0),
            glam::DQuat::IDENTITY,
            DVec3::new(0.0, 0.0, -2.0),
        )
    } else {
        DAffine3::from_translation(DVec3::new(0.0, 0.0, -2.0))
    };
    let n_far = scene.add_node(far_xf, None);
    let order = if near_first {
        [(10, near_mat, n_near), (20, far_mat, n_far)]
    } else {
        [(20, far_mat, n_far), (10, near_mat, n_near)]
    };
    for (eid, mat, node) in order {
        scene.spawn_instance(EntityId(eid), quad, mat, node);
    }
    scene
}

/// Phase 4 (`TranslucentOitOrSorted`) headless GPU proof:
/// (a) `FullDepthPeel` K=4 peel + 2-MRT tail + `OitResolvePipeline` alpha-over opaque scene
///     (`AB` vs `BA` delta <= 2/255, CW mirrored split, opaque occlusion, clip planes, 0 scratch
///     allocation when translucent draws are empty);
/// (b) `SortedAlphaFallback` far-to-near RTE sorting (`AB` vs `BA` identical near-over-far blend);
/// (c) `pbr.wgsl` non-peel path GLSL ES 3.00 clean + `pbr_oit_wgsl()` Naga WGSL validation.
#[test]
fn fm_s3_phase4_oit_full_depth_peel_and_sorted_alpha_fallback() {
    // (c) Verify non-peel PBR WGSL -> GLSL ES 3.00 and full OIT WGSL validation.
    assert_wgsl_compiles_to_webgl2_glsl_es300(
        "tricore::pbr_non_peel",
        PBR_WGSL,
        &[
            (naga::ShaderStage::Vertex, "vs_main"),
            (naga::ShaderStage::Fragment, "fs_main"),
        ],
    );
    let oit_wgsl = pbr_oit_wgsl();
    let oit_mod = naga::front::wgsl::parse_str(&oit_wgsl)
        .unwrap_or_else(|e| panic!("pbr_oit_wgsl parse failed: {}", e.emit_to_string(&oit_wgsl)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&oit_mod)
    .expect("pbr_oit_wgsl Naga validation failed");

    let gpu = shared_gpu();
    let (w, h) = (64u32, 64u32);
    let cam = Camera3D64::new_perspective(
        DVec3::new(0.0, 0.0, 5.0),
        DVec3::ZERO,
        DVec3::Y,
        45.0_f64.to_radians(),
        0.1,
        100.0,
    );
    let bg = wgpu::Color {
        r: 0.0,
        g: 0.4,
        b: 0.0,
        a: 1.0,
    };
    let oit_builder = ViewBuilder::new()
        .with_clear_color(bg)
        .with_shadows(false)
        .with_oit(true);

    // (a1) Zero OIT scratch allocation when scene has NO translucent meshes.
    {
        let mut opaque_only = SceneWorld::new();
        let quad = insert_facing_quad(&mut opaque_only, 1.0, 1.0);
        let mat = opaque_only.add_material(unlit_rgba([0.2, 0.7, 0.3, 1.0]));
        let node = opaque_only.add_node(DAffine3::IDENTITY, None);
        opaque_only.spawn_instance(EntityId(1), quad, mat, node);
        let mut r = new_renderer(gpu, gpu.caps(), DepthConvention::StandardZeroToOne);
        let _ = render_scene_rgba(gpu, &mut r, &mut opaque_only, &cam, w, h, &oit_builder);
        assert!(
            r.oit_scratch().is_none(),
            "0 OIT scratch textures expected when translucent draws are empty"
        );
    }

    // (a2) FullDepthPeel across StandardZeroToOne & ReverseZ::Infinite (AB vs BA <= 2/255,
    // mirrored CW quad, opaque depth occlusion, active clip plane, and k > 4 2-MRT tail).
    if gpu.caps().oit_tier() == OitTier::FullDepthPeel {
        for conv in [
            DepthConvention::StandardZeroToOne,
            DepthConvention::ReverseZ {
                far: DepthFar::Infinite,
            },
        ] {
            let mut r = new_renderer(gpu, gpu.caps(), conv);
            let mut s_ab = build_two_quad_scene(true, true, true);
            let mut s_ba = build_two_quad_scene(false, true, true);
            let px_ab = render_scene_rgba(gpu, &mut r, &mut s_ab, &cam, w, h, &oit_builder);
            let px_ba = render_scene_rgba(gpu, &mut r, &mut s_ba, &cam, w, h, &oit_builder);
            assert!(
                r.oit_scratch().is_some(),
                "{conv:?}: expected lazy OitScratchSet"
            );
            let delta = max_rgba_delta(&px_ab, &px_ba);
            assert!(delta <= 2, "{conv:?}: OIT AB vs BA delta {delta} > 2");

            // Center: Near Red(0.5) over Far Blue(0.5) over BG(0,0.4,0) => (128, 26, 64).
            let c = pixel_rgba(&px_ab, w, w / 2, h / 2);
            assert!(
                c[0].abs_diff(128) <= 4 && c[1].abs_diff(26) <= 4 && c[2].abs_diff(64) <= 4,
                "{conv:?}: OIT center {c:?} != ~(128, 26, 64)"
            );
            // Left strip: opaque grey blocker at z=-1 occludes Far Blue (z=-2) => (191, 64, 64).
            let l = pixel_rgba(&px_ab, w, 16, h / 2);
            assert!(
                l[0].abs_diff(191) <= 5 && l[1].abs_diff(64) <= 5 && l[2].abs_diff(64) <= 5,
                "{conv:?}: OIT opaque occlusion {l:?} != ~(191, 64, 64)"
            );
            // Active clip plane keeping z <= -0.5 discards Near Red (z=0), leaving Far Blue.
            s_ab.set_clip_planes(vec![ClipPlane64::from_point_normal(
                DVec3::new(0.0, 0.0, -0.5),
                -DVec3::Z,
            )]);
            let px_clip = render_scene_rgba(gpu, &mut r, &mut s_ab, &cam, w, h, &oit_builder);
            let cc = pixel_rgba(&px_clip, w, w / 2, h / 2);
            assert!(
                cc[0] <= 4 && cc[2].abs_diff(128) <= 4,
                "{conv:?}: clipped OIT pixel {cc:?} must discard near red quad"
            );
        }

        // 5-layer stack exercising k > 4 Rgba16Float 2-MRT tail (AB vs BA).
        let layers: [(f64, [f32; 4]); 5] = [
            (0.0, [1.0, 0.0, 0.0, 0.2]),
            (-0.4, [0.0, 1.0, 0.0, 0.2]),
            (-0.8, [1.0, 1.0, 0.0, 0.2]),
            (-1.2, [1.0, 0.0, 1.0, 0.2]),
            (-1.6, [0.0, 0.0, 1.0, 0.8]),
        ];
        let build5 = |rev: bool| {
            let mut s = SceneWorld::new();
            let quad = insert_facing_quad(&mut s, 2.0, 2.0);
            let order = if rev {
                [4, 3, 2, 1, 0]
            } else {
                [0, 1, 2, 3, 4]
            };
            for i in order {
                let (z, rgba) = layers[i];
                let mat = s.add_material(unlit_rgba(rgba));
                let node = s.add_node(DAffine3::from_translation(DVec3::new(0.0, 0.0, z)), None);
                s.spawn_instance(EntityId((i + 1) as u64), quad, mat, node);
            }
            s
        };
        let mut r5 = new_renderer(gpu, gpu.caps(), DepthConvention::StandardZeroToOne);
        let b5 = ViewBuilder::new()
            .with_clear_color(wgpu::Color::BLACK)
            .with_shadows(false)
            .with_oit(true);
        let px5_ab = render_scene_rgba(gpu, &mut r5, &mut build5(false), &cam, w, h, &b5);
        let px5_ba = render_scene_rgba(gpu, &mut r5, &mut build5(true), &cam, w, h, &b5);
        assert!(max_rgba_delta(&px5_ab, &px5_ba) <= 2);
        let c5 = pixel_rgba(&px5_ab, w, w / 2, h / 2);
        assert!(c5[2] >= 95, "5th layer tail contribution missing: {c5:?}");
    }

    // (b) SortedAlphaFallback (both OitTier::SortedAlphaFallback caps AND !builder.enable_oit)
    // sorts strictly far-to-near so AB vs BA submission order renders identical near-over-far blend.
    let mut gl_caps = *gpu.caps();
    gl_caps.backend = wgpu::Backend::Gl;
    assert_eq!(gl_caps.oit_tier(), OitTier::SortedAlphaFallback);
    for (label, caps, bld) in [
        ("gl_caps_fallback", gl_caps, oit_builder),
        ("enable_oit_false", *gpu.caps(), oit_builder.with_oit(false)),
    ] {
        let mut r = new_renderer(gpu, &caps, DepthConvention::StandardZeroToOne);
        let mut s_ab = build_two_quad_scene(true, false, true);
        let mut s_ba = build_two_quad_scene(false, false, true);
        let px_ab = render_scene_rgba_with_caps(gpu, &caps, &mut r, &mut s_ab, &cam, w, h, &bld);
        let px_ba = render_scene_rgba_with_caps(gpu, &caps, &mut r, &mut s_ba, &cam, w, h, &bld);
        assert!(
            r.oit_scratch().is_none(),
            "{label}: SortedAlphaFallback must allocate 0 OIT scratch textures"
        );
        assert_eq!(
            max_rgba_delta(&px_ab, &px_ba),
            0,
            "{label}: SortedAlphaFallback AB vs BA mismatch"
        );
        let sc = pixel_rgba(&px_ab, w, w / 2, h / 2);
        assert!(
            sc[0].abs_diff(128) <= 3 && sc[1].abs_diff(26) <= 3 && sc[2].abs_diff(64) <= 3,
            "{label}: SortedAlphaFallback center {sc:?} != ~(128, 26, 64)"
        );
    }
}
