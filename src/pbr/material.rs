//! Cook-Torrance PBR `StandardMaterial` and `@group(2)` WebGL2-safe material bindings.

use bytemuck::{Pod, Zeroable};
use graphics_core::wgpu;

/// Minimum Filament/Bevy perceptual roughness clamp preventing GGX specular NaN/fireflies.
pub const MIN_PERCEPTUAL_ROUGHNESS: f32 = 0.089;

/// Material bitflags packed into `MaterialUniform::flags_u32[0]`.
pub const MATERIAL_FLAG_FLIP_NORMAL_Y: u32 = 1 << 0;
pub const MATERIAL_FLAG_METALLIC_ROUGHNESS_RG: u32 = 1 << 1;
pub const MATERIAL_FLAG_DOUBLE_SIDED: u32 = 1 << 2;
pub const MATERIAL_FLAG_UNLIT: u32 = 1 << 3;
pub const MATERIAL_FLAG_USE_NORMAL_MAP: u32 = 1 << 4;

/// Alpha blending / cutoff mode for [`StandardMaterial`].
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AlphaMode {
    #[default]
    Opaque = 0,
    Mask = 1,
    Blend = 2,
}

/// 128-byte std140-aligned PBR material uniform bound at `@group(2) @binding(0)`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct MaterialUniform {
    pub base_color: [f32; 4],
    pub emissive: [f32; 4],
    /// `[metallic, perceptual_roughness, normal_scale, occlusion_strength]`
    pub pbr_params: [f32; 4],
    /// `[alpha_cutoff, uv_scale_x, uv_scale_y, 0.0]`
    pub alpha_uv: [f32; 4],
    /// `[flags, alpha_mode, 0, 0]`
    pub flags_u32: [u32; 4],
    pub _reserved: [[f32; 4]; 3],
}

const _: () = assert!(std::mem::size_of::<MaterialUniform>() == 128);

impl Default for MaterialUniform {
    fn default() -> Self {
        StandardMaterial::default().to_uniform()
    }
}

/// Host-side Cook-Torrance PBR material descriptor (`Filament`/`Bevy` parameterization).
#[derive(Clone, Debug, PartialEq)]
pub struct StandardMaterial {
    pub base_color: [f32; 4],
    pub emissive: [f32; 3],
    pub metallic: f32,
    pub perceptual_roughness: f32,
    pub normal_scale: f32,
    pub occlusion_strength: f32,
    pub alpha_mode: AlphaMode,
    pub alpha_cutoff: f32,
    pub double_sided: bool,
    pub unlit: bool,
    pub flip_normal_map_y: bool,
    pub metallic_roughness_rg: bool,
    pub use_normal_map: bool,
    pub uv_scale: [f32; 2],
}

impl Default for StandardMaterial {
    fn default() -> Self {
        Self {
            base_color: [0.8, 0.8, 0.8, 1.0],
            emissive: [0.0, 0.0, 0.0],
            metallic: 0.0,
            perceptual_roughness: 0.5,
            normal_scale: 1.0,
            occlusion_strength: 1.0,
            alpha_mode: AlphaMode::Opaque,
            alpha_cutoff: 0.5,
            double_sided: false,
            unlit: false,
            flip_normal_map_y: false,
            metallic_roughness_rg: false,
            use_normal_map: false,
            uv_scale: [1.0, 1.0],
        }
    }
}

impl StandardMaterial {
    #[must_use]
    pub fn from_color(r: f32, g: f32, b: f32, a: f32) -> Self {
        let alpha_mode = if a < 0.999 {
            AlphaMode::Blend
        } else {
            AlphaMode::Opaque
        };
        Self {
            base_color: [r, g, b, a],
            alpha_mode,
            ..Default::default()
        }
    }

    #[must_use]
    pub const fn is_translucent(&self) -> bool {
        matches!(self.alpha_mode, AlphaMode::Blend)
    }

    /// Converts material parameters into GPU [`MaterialUniform`], clamping `perceptual_roughness`
    /// to `[0.089, 1.0]` per D1.
    #[must_use]
    pub fn to_uniform(&self) -> MaterialUniform {
        let mut flags = 0u32;
        if self.flip_normal_map_y {
            flags |= MATERIAL_FLAG_FLIP_NORMAL_Y;
        }
        if self.metallic_roughness_rg {
            flags |= MATERIAL_FLAG_METALLIC_ROUGHNESS_RG;
        }
        if self.double_sided {
            flags |= MATERIAL_FLAG_DOUBLE_SIDED;
        }
        if self.unlit {
            flags |= MATERIAL_FLAG_UNLIT;
        }
        if self.use_normal_map {
            flags |= MATERIAL_FLAG_USE_NORMAL_MAP;
        }
        MaterialUniform {
            base_color: self.base_color,
            emissive: [self.emissive[0], self.emissive[1], self.emissive[2], 1.0],
            pbr_params: [
                self.metallic.clamp(0.0, 1.0),
                self.perceptual_roughness
                    .clamp(MIN_PERCEPTUAL_ROUGHNESS, 1.0),
                self.normal_scale,
                self.occlusion_strength.clamp(0.0, 1.0),
            ],
            alpha_uv: [self.alpha_cutoff, self.uv_scale[0], self.uv_scale[1], 0.0],
            flags_u32: [flags, self.alpha_mode as u32, 0, 0],
            _reserved: [[0.0; 4]; 3],
        }
    }
}

/// GPU-side default 1x1 fallback textures (white, flat normal, black) for unbound material slots.
pub struct DefaultPbrTextures {
    pub white_tex: wgpu::Texture,
    pub white_view: wgpu::TextureView,
    pub normal_tex: wgpu::Texture,
    pub normal_view: wgpu::TextureView,
    pub black_tex: wgpu::Texture,
    pub black_view: wgpu::TextureView,
    pub brdf_lut_tex: wgpu::Texture,
    pub brdf_lut_view: wgpu::TextureView,
    pub palette_dummy_tex: wgpu::Texture,
    pub palette_dummy_view: wgpu::TextureView,
}

impl DefaultPbrTextures {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let (white_tex, white_view) =
            create_1x1_rgba8(device, queue, "tricore_white_1x1", [255, 255, 255, 255]);
        let (normal_tex, normal_view) =
            create_1x1_rgba8(device, queue, "tricore_normal_1x1", [128, 128, 255, 255]);
        let (black_tex, black_view) =
            create_1x1_rgba8(device, queue, "tricore_black_1x1", [0, 0, 0, 255]);
        let (brdf_lut_tex, brdf_lut_view) =
            create_1x1_rgba8(device, queue, "tricore_brdf_1x1", [255, 0, 0, 255]);
        let (palette_dummy_tex, palette_dummy_view) =
            create_1x1_rg32uint(device, queue, "tricore_palette_dummy");
        Self {
            white_tex,
            white_view,
            normal_tex,
            normal_view,
            black_tex,
            black_view,
            brdf_lut_tex,
            brdf_lut_view,
            palette_dummy_tex,
            palette_dummy_view,
        }
    }
}

fn create_1x1_rgba8(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    pixel: [u8; 4],
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &pixel,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn create_1x1_rg32uint(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rg32Uint,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let zero: [u32; 2] = [0, 0];
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::bytes_of(&zero),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(8),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}
