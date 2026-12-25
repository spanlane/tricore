// Non-colliding PBR OIT depth-peel & tail entry points appended onto pbr.wgsl +
// graphics_core::oit::PEEL_Z_THRESHOLD_WGSL_SNIPPET.
// Binds @group(1) b3..b5 simultaneously alongside @group(1) b0..b2 CAD state.

struct PeelPassUniform {
    pass_idx: u32,
    is_reverse_z: u32,
    a0_depth_min_step: f32,
    _pad0: u32,
};

@group(1) @binding(3) var opaque_depth_tex: texture_depth_2d;
@group(1) @binding(4) var prev_depth_tex: texture_depth_2d;
@group(1) @binding(5) var<uniform> peel_params: PeelPassUniform;

@fragment
fn fs_pbr_oit_peel(in: VsOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    // Evaluate all implicit-derivative textureSample / textureSampleCompare in uniform control flow.
    let shaded = eval_pbr_fragment(in, is_front);
    if (shaded.discarded || shaded.color.a <= 1e-5) {
        discard;
    }
    let px = vec2<i32>(in.clip_pos.xy);
    let rev = peel_params.is_reverse_z != 0u;
    let z_opaque = textureLoad(opaque_depth_tex, px, 0);
    if (is_occluded_by_opaque(in.clip_pos.z, z_opaque, rev, peel_params.a0_depth_min_step)) {
        discard;
    }
    if (peel_params.pass_idx > 0u) {
        let z_prev = textureLoad(prev_depth_tex, px, 0);
        if (is_not_behind_prev_peel(in.clip_pos.z, z_prev, rev)) {
            discard;
        }
    }
    return shaded.color;
}

struct PbrOitTailOut {
    @location(0) accum: vec4<f32>,
    @location(1) tail_meta: vec4<f32>,
};

@fragment
fn fs_pbr_oit_tail(in: VsOut, @builtin(front_facing) is_front: bool) -> PbrOitTailOut {
    // Evaluate all implicit-derivative textureSample / textureSampleCompare in uniform control flow.
    let shaded = eval_pbr_fragment(in, is_front);
    let a = shaded.color.a;
    if (shaded.discarded || a <= 1e-5) {
        discard;
    }
    let px = vec2<i32>(in.clip_pos.xy);
    let rev = peel_params.is_reverse_z != 0u;
    let z_opaque = textureLoad(opaque_depth_tex, px, 0);
    let z_peel3 = textureLoad(prev_depth_tex, px, 0);
    if (is_occluded_by_opaque(in.clip_pos.z, z_opaque, rev, peel_params.a0_depth_min_step)
        || is_not_behind_prev_peel(in.clip_pos.z, z_peel3, rev)) {
        discard;
    }
    let rgb = clamp(shaded.color.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    var out: PbrOitTailOut;
    out.accum = vec4<f32>(rgb * a, a);
    let z_meta = select(1.0 - in.clip_pos.z, in.clip_pos.z, rev);
    out.tail_meta = vec4<f32>(a, a, a, z_meta);
    return out;
}
