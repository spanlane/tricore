// WebGL2-safe cropped Rgba32Uint GPU ID pick shader.
// Uses flat per-vertex sub_local (zero primitive-index builtin) and outputs fragment
// position.z as bitcast<u32> in .w (eliminating depth-texture readback on WebGL2).

struct PickViewUniform {
    cropped_vp_rte: mat4x4<f32>,
    pick_info: vec4<u32>,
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

@group(0) @binding(0) var<uniform> pick_view_u: PickViewUniform;
@group(0) @binding(1) var<uniform> clip_u: ClipPlanesUniform;
@group(0) @binding(2) var<uniform> sectors_u: SectorOffsetUniform;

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

struct PickVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos_rte: vec3<f32>,
    @location(1) @interpolate(flat) instance_slot: u32,
    @location(2) @interpolate(flat) sub_local: u32,
    @location(3) @interpolate(flat) kind_flags: u32,
};

@vertex
fn vs_pick(v: VertexIn, inst: InstanceIn) -> PickVsOut {
    let model = mat4x4<f32>(inst.model_0, inst.model_1, inst.model_2, inst.model_3);
    let sector_idx = min(inst.inst_info.x, 255u);
    let sector_offset = sectors_u.entries[sector_idx].xyz;
    let pos_rte = (model * vec4<f32>(v.position, 1.0)).xyz + sector_offset;

    var out: PickVsOut;
    out.clip_pos = pick_view_u.cropped_vp_rte * vec4<f32>(pos_rte, 1.0);
    out.world_pos_rte = pos_rte;
    out.instance_slot = inst.inst_info.z;
    out.sub_local = v.sub_local;
    out.kind_flags = pick_view_u.pick_info.x;
    return out;
}

@fragment
fn fs_pick(in: PickVsOut) -> @location(0) vec4<u32> {
    let clip_count = min(clip_u.count, 256u);
    for (var i: u32 = 0u; i < clip_count; i = i + 1u) {
        let p = clip_u.planes[i];
        if (dot(p.xyz, in.world_pos_rte) + p.w < 0.0) {
            discard;
        }
    }
    return vec4<u32>(
        in.instance_slot,
        in.sub_local,
        in.kind_flags,
        bitcast<u32>(in.clip_pos.z),
    );
}
