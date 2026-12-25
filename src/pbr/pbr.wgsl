// WebGL2-safe Cook-Torrance PBR shader with 4-tier non-colliding bind groups,
// two-level Sector RTE vertex transform, flat per-vertex sub_local (zero primitive_index),
// directional/point/spot lighting, and convention-aware CSM shadow sampling.

struct ViewUniform {
    view_proj_rte: mat4x4<f32>,
    inv_view_proj_rte: mat4x4<f32>,
    view_rte: mat4x4<f32>,
    camera_pos_rte: vec4<f32>,
    viewport_info: vec4<f32>,
    grid_phase: vec4<f32>,
    ambient_color: vec4<f32>,
    flags: vec4<u32>,
    _r0: vec4<f32>,
    _r1: vec4<f32>,
    _r2: vec4<f32>,
    _r3: vec4<f32>,
    _r4: vec4<f32>,
    _r5: vec4<f32>,
    _r6: vec4<f32>,
};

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

struct CadStyleUniform {
    header: vec4<u32>,
    hover_tint: vec4<f32>,
    select_tint: vec4<f32>,
    cap_color: vec4<f32>,
    hatch_params: vec4<f32>,
    peeled_picks: array<vec4<u32>, 8>,
    _reserved: array<vec4<f32>, 3>,
};

struct MaterialUniform {
    base_color: vec4<f32>,
    emissive: vec4<f32>,
    pbr_params: vec4<f32>,
    alpha_uv: vec4<f32>,
    flags_u32: vec4<u32>,
    _reserved: array<vec4<f32>, 3>,
};

struct DrawBatchUniform {
    tint: vec4<f32>,
    batch_info: vec4<u32>,
    _reserved: array<vec4<f32>, 2>,
};

// @group(0): View Global
@group(0) @binding(0) var<uniform> view_u: ViewUniform;
@group(0) @binding(1) var<uniform> lights_u: LightsUniform;
@group(0) @binding(2) var<uniform> clip_u: ClipPlanesUniform;
@group(0) @binding(3) var<uniform> sectors_u: SectorOffsetUniform;
@group(0) @binding(4) var linear_repeat_sampler: sampler;
@group(0) @binding(5) var linear_clamp_sampler: sampler;
@group(0) @binding(6) var nearest_clamp_sampler: sampler;
@group(0) @binding(7) var shadow_sampler: sampler_comparison;
@group(0) @binding(8) var dir_shadow_map: texture_depth_2d;
@group(0) @binding(9) var ibl_irradiance: texture_2d<f32>;
@group(0) @binding(10) var ibl_prefilter: texture_2d<f32>;
@group(0) @binding(11) var brdf_lut: texture_2d<f32>;

// @group(1): Phase / CAD Palette (b0..b2; b3..b5 reserved for OIT peel)
@group(1) @binding(0) var palette_tex: texture_2d<u32>;
@group(1) @binding(1) var inst_override_tex: texture_2d<u32>;
@group(1) @binding(2) var<uniform> cad_style_u: CadStyleUniform;

// @group(2): StandardMaterial
@group(2) @binding(0) var<uniform> mat_u: MaterialUniform;
@group(2) @binding(1) var base_color_tex: texture_2d<f32>;
@group(2) @binding(2) var mr_tex: texture_2d<f32>;
@group(2) @binding(3) var normal_tex: texture_2d<f32>;
@group(2) @binding(4) var emissive_tex: texture_2d<f32>;
@group(2) @binding(5) var occlusion_tex: texture_2d<f32>;
@group(2) @binding(6) var material_sampler: sampler;

// @group(3): Per-Draw / Batch Uniform
@group(3) @binding(0) var<uniform> batch_u: DrawBatchUniform;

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

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos_rte: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) @interpolate(flat) sub_local: u32,
    @location(4) @interpolate(flat) instance_slot: u32,
    @location(5) @interpolate(flat) instance_flags: u32,
};

const PI: f32 = 3.14159265359;

@vertex
fn vs_main(v: VertexIn, inst: InstanceIn) -> VsOut {
    let model = mat4x4<f32>(inst.model_0, inst.model_1, inst.model_2, inst.model_3);
    let normal_mat = mat3x3<f32>(inst.normal_0.xyz, inst.normal_1.xyz, inst.normal_2.xyz);
    let sector_idx = min(inst.inst_info.x, 255u);
    let sector_offset = sectors_u.entries[sector_idx].xyz;

    let pos_sector = (model * vec4<f32>(v.position, 1.0)).xyz;
    let pos_rte = pos_sector + sector_offset;

    var out: VsOut;
    out.clip_pos = view_u.view_proj_rte * vec4<f32>(pos_rte, 1.0);
    out.world_pos_rte = pos_rte;
    out.world_normal = normalize(normal_mat * v.normal);
    out.uv = v.uv * mat_u.alpha_uv.yz;
    out.sub_local = v.sub_local;
    out.instance_slot = inst.inst_info.z;
    out.instance_flags = inst.inst_info.y;
    return out;
}

fn d_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let d = (n_dot_h * n_dot_h) * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-6);
}

fn v_smith_ggx_correlated(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let ggx_v = n_dot_l * sqrt(n_dot_v * n_dot_v * (1.0 - a2) + a2);
    let ggx_l = n_dot_v * sqrt(n_dot_l * n_dot_l * (1.0 - a2) + a2);
    return 0.5 / max(ggx_v + ggx_l, 1e-6);
}

fn f_schlick(v_dot_h: f32, f0: vec3<f32>) -> vec3<f32> {
    let f = pow(clamp(1.0 - v_dot_h, 0.0, 1.0), 5.0);
    return f0 + (vec3<f32>(1.0) - f0) * f;
}

fn eval_brdf(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    albedo: vec3<f32>,
    metallic: f32,
    roughness: f32,
) -> vec3<f32> {
    let n_dot_l = max(dot(n, l), 0.0);
    let n_dot_v = max(dot(n, v), 1e-4);
    let h = normalize(v + l);
    let n_dot_h = max(dot(n, h), 0.0);
    let v_dot_h = max(dot(v, h), 0.0);

    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let d = d_ggx(n_dot_h, roughness);
    let vis = v_smith_ggx_correlated(n_dot_v, n_dot_l, roughness);
    let f = f_schlick(v_dot_h, f0);

    let specular = (d * vis) * f;
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    let diffuse = kd * albedo / PI;
    return (diffuse + specular) * n_dot_l;
}

fn sample_csm_shadow(world_pos_rte: vec3<f32>, world_normal: vec3<f32>) -> f32 {
    let view_pos = (view_u.view_rte * vec4<f32>(world_pos_rte, 1.0)).xyz;
    let view_dist = max(-view_pos.z, 0.0);
    let cascade_count = lights_u.counts.z;
    let is_rev = view_u.flags.x != 0u;

    var idx: u32 = 0u;
    if (cascade_count > 1u && view_dist > lights_u.cascades[0].split_bias.y) {
        idx = 1u;
    }
    if (cascade_count > 2u && view_dist > lights_u.cascades[1].split_bias.y) {
        idx = 2u;
    }
    if (cascade_count > 3u && view_dist > lights_u.cascades[2].split_bias.y) {
        idx = 3u;
    }

    let c = lights_u.cascades[idx];
    let biased_pos = world_pos_rte + world_normal * c.split_bias.w;
    let light_clip = c.light_vp_rte * vec4<f32>(biased_pos, 1.0);
    let inv_w = 1.0 / max(abs(light_clip.w), 1e-6);
    let ndc = light_clip.xyz * inv_w;

    let tile_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let in_bounds = cascade_count > 0u
        && view_u.flags.z != 0u
        && tile_uv.x >= 0.0 && tile_uv.x <= 1.0
        && tile_uv.y >= 0.0 && tile_uv.y <= 1.0
        && ndc.z >= 0.0 && ndc.z <= 1.0;

    let clamped_tile_uv = clamp(tile_uv, vec2<f32>(0.001), vec2<f32>(0.999));
    let atlas_uv = c.atlas_rect.xy + clamped_tile_uv * c.atlas_rect.zw;
    let compare_z = clamp(
        select(ndc.z - c.split_bias.z, ndc.z + c.split_bias.z, is_rev),
        0.0,
        1.0,
    );

    // Sample unconditionally in uniform control flow for WebGPU/GLSL compliance.
    let shadow_val = textureSampleCompare(dir_shadow_map, shadow_sampler, atlas_uv, compare_z);
    return select(1.0, shadow_val, in_bounds);
}

struct PbrShadeResult {
    color: vec4<f32>,
    discarded: bool,
};

fn eval_pbr_fragment(in: VsOut, is_front: bool) -> PbrShadeResult {
    // Evaluate all textures and shadow comparisons in uniform control flow BEFORE any discard.
    let base_sample = textureSample(base_color_tex, material_sampler, in.uv);
    let mr_sample = textureSample(mr_tex, material_sampler, in.uv);
    let emissive_sample = textureSample(emissive_tex, material_sampler, in.uv);
    let occ_sample = textureSample(occlusion_tex, material_sampler, in.uv);
    let _norm_sample = textureSample(normal_tex, material_sampler, in.uv);
    let ibl_irr = textureSample(ibl_irradiance, linear_clamp_sampler, vec2<f32>(0.5, 0.5)).rgb;
    let ibl_pref = textureSample(ibl_prefilter, linear_clamp_sampler, vec2<f32>(0.5, 0.5)).rgb;
    let brdf = textureSample(brdf_lut, linear_clamp_sampler, vec2<f32>(0.5, 0.5)).rg;

    var n = normalize(in.world_normal);
    if (!is_front && (mat_u.flags_u32.x & 4u) != 0u) {
        n = -n;
    }

    let shadow = sample_csm_shadow(in.world_pos_rte, n);

    // Section clip planes (evaluated after uniform-flow texture sampling).
    var discarded: bool = false;
    let clip_count = min(clip_u.count, 256u);
    for (var i: u32 = 0u; i < clip_count; i = i + 1u) {
        let p = clip_u.planes[i];
        if (dot(p.xyz, in.world_pos_rte) + p.w < 0.0) {
            discarded = true;
            break;
        }
    }

    let base_rgba = mat_u.base_color * base_sample * batch_u.tint;
    // AlphaMode::Mask == 1u
    if (mat_u.flags_u32.y == 1u && base_rgba.a < mat_u.alpha_uv.x) {
        discarded = true;
    }

    // Touch palette textures cleanly so @group(1) stays active without dead-binding elimination.
    let pal_val = textureLoad(palette_tex, vec2<i32>(0, 0), 0);
    let ovr_val = textureLoad(inst_override_tex, vec2<i32>(0, 0), 0);
    let pal_tint = select(1.0, 1.0, (pal_val.x + ovr_val.x + cad_style_u.header.x) == 0u);

    if (discarded) {
        return PbrShadeResult(vec4<f32>(0.0), true);
    }

    // Unlit shortcut
    if ((mat_u.flags_u32.x & 8u) != 0u) {
        return PbrShadeResult(vec4<f32>(base_rgba.rgb * pal_tint, base_rgba.a), false);
    }

    let albedo = base_rgba.rgb * pal_tint;
    let mr_rg = (mat_u.flags_u32.x & 2u) != 0u;
    let rough_tex = select(mr_sample.g, mr_sample.r, mr_rg);
    let metal_tex = select(mr_sample.b, mr_sample.g, mr_rg);
    let roughness = clamp(mat_u.pbr_params.y * rough_tex, 0.089, 1.0);
    let metallic = clamp(mat_u.pbr_params.x * metal_tex, 0.0, 1.0);
    let ao = mix(1.0, occ_sample.r, mat_u.pbr_params.w);

    let v = normalize(view_u.camera_pos_rte.xyz - in.world_pos_rte);
    var lo = vec3<f32>(0.0);

    // Directional lights
    let dir_count = min(lights_u.counts.x, 4u);
    for (var i: u32 = 0u; i < dir_count; i = i + 1u) {
        let dl = lights_u.dir_lights[i];
        let l = normalize(dl.dir_intensity.xyz);
        let radiance = dl.color_shadow.rgb * dl.dir_intensity.w;
        let vis = select(1.0, shadow, dl.color_shadow.w > 0.5 && i == lights_u.counts.w);
        lo = lo + eval_brdf(n, v, l, albedo, metallic, roughness) * radiance * vis;
    }

    // Punctual lights (point + spot)
    let punctual_count = min(lights_u.counts.y, 32u);
    for (var i: u32 = 0u; i < punctual_count; i = i + 1u) {
        let pl = lights_u.punctual_lights[i];
        let to_light = pl.pos_inv_range.xyz - in.world_pos_rte;
        let dist2 = max(dot(to_light, to_light), 1e-4);
        let dist = sqrt(dist2);
        let l = to_light / dist;
        var atten = 1.0 / dist2;
        if (pl.pos_inv_range.w > 0.0) {
            let ratio = dist * pl.pos_inv_range.w;
            let smooth_falloff = clamp(1.0 - ratio * ratio * ratio * ratio, 0.0, 1.0);
            atten = atten * smooth_falloff * smooth_falloff;
        }
        if (pl.dir_kind.w > 0.5) {
            let cos_theta = dot(-l, normalize(pl.dir_kind.xyz));
            let spot_factor = clamp(
                (cos_theta - pl.spot_params.y) / max(pl.spot_params.x - pl.spot_params.y, 1e-4),
                0.0,
                1.0,
            );
            atten = atten * spot_factor * spot_factor;
        }
        let radiance = pl.color_intensity.rgb * pl.color_intensity.w * atten;
        lo = lo + eval_brdf(n, v, l, albedo, metallic, roughness) * radiance;
    }

    // Ambient + split-sum IBL approximation
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let ibl_spec = ibl_pref * (f0 * brdf.x + vec3<f32>(brdf.y)) * view_u.ambient_color.a;
    let ambient = (lights_u.ambient.rgb * lights_u.ambient.w * ibl_irr * albedo * (1.0 - metallic) + ibl_spec * 0.1) * ao;
    let emissive = mat_u.emissive.rgb * emissive_sample.rgb;

    let color = ambient + lo + emissive;
    return PbrShadeResult(vec4<f32>(color, base_rgba.a), false);
}

@fragment
fn fs_main(in: VsOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    let shaded = eval_pbr_fragment(in, is_front);
    if (shaded.discarded) {
        discard;
    }
    return shaded.color;
}
