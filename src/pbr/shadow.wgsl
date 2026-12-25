// WebGL2-safe CSM directional shadow depth pass with two-level Sector RTE and section clip planes.

struct DirectionalLightGpu {
    dir_intensity: vec4<f32>,
    color_shadow: vec4<f32>,
};

struct ShadowCascadeGpu {
    light_vp_rte: mat4x4<f32>,
    atlas_rect: vec4<f32>,
    split_bias: vec4<f32>,
};

struct PunctualLightGpu {
    pos_inv_range: vec4<f32>,
    color_intensity: vec4<f32>,
    dir_kind: vec4<f32>,
    spot_params: vec4<f32>,
};

struct LightsUniform {
    counts: vec4<u32>,
    ambient: vec4<f32>,
    dir_lights: array<DirectionalLightGpu, 4>,
    cascades: array<ShadowCascadeGpu, 4>,
    punctual_lights: array<PunctualLightGpu, 32>,
    _reserved: array<vec4<f32>, 94>,
};

struct ClipPlanesUniform {
    count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    planes: array<vec4<f32>, 256>,
};

struct SectorOffsetUniform {
    entries: array<vec4<f32>, 256>,
};

struct ShadowCascadeSelectUniform {
    tint: vec4<f32>,
    batch_info: vec4<u32>,
    _reserved: array<vec4<f32>, 2>,
};

@group(0) @binding(0) var<uniform> lights_u: LightsUniform;
@group(0) @binding(1) var<uniform> clip_u: ClipPlanesUniform;
@group(0) @binding(2) var<uniform> sectors_u: SectorOffsetUniform;
@group(1) @binding(0) var<uniform> batch_u: ShadowCascadeSelectUniform;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) sub_local: u32,
};

struct InstanceIn {
    @location(4) model_0: vec4<f32>,
    @location(5) model_1: vec4<f32>,
    @location(6) model_2: vec4<f32>,
    @location(7) model_3: vec4<f32>,
    @location(8) normal_0: vec4<f32>,
    @location(9) normal_1: vec4<f32>,
    @location(10) normal_2: vec4<f32>,
    @location(11) inst_info: vec4<u32>,
};

struct ShadowVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos_rte: vec3<f32>,
};

@vertex
fn vs_shadow(v: VertexIn, inst: InstanceIn) -> ShadowVsOut {
    let model = mat4x4<f32>(inst.model_0, inst.model_1, inst.model_2, inst.model_3);
    let sector_idx = min(inst.inst_info.x, 255u);
    let sector_offset = sectors_u.entries[sector_idx].xyz;
    let pos_rte = (model * vec4<f32>(v.position, 1.0)).xyz + sector_offset;

    let cascade_idx = min(batch_u.batch_info.x, 3u);
    let light_vp = lights_u.cascades[cascade_idx].light_vp_rte;

    var out: ShadowVsOut;
    out.clip_pos = light_vp * vec4<f32>(pos_rte, 1.0);
    out.world_pos_rte = pos_rte;
    return out;
}

@fragment
fn fs_shadow(in: ShadowVsOut) {
    let clip_count = min(clip_u.count, 256u);
    for (var i: u32 = 0u; i < clip_count; i = i + 1u) {
        let p = clip_u.planes[i];
        if (dot(p.xyz, in.world_pos_rte) + p.w < 0.0) {
            discard;
        }
    }
}
