//! Canonical 8-phase `DrawPhase` pipeline ordering, typed extension trait (`DrawPhaseRenderer`),
//! `DrawPhaseManager`, `ViewBuilder`, and 4-stage `SceneRenderer`.

mod passes;
pub mod view_builder;

use graphics_core::caps::DeviceCaps;
use graphics_core::depth::DepthConvention;
use graphics_core::wgpu;

use crate::scene::{SceneSendSync, SceneWorld};

pub use view_builder::{SceneRenderer, ViewBuilder, ViewRenderTarget, project_world_point_f64};

/// Canonical 8-phase execution order locked in D1.
///
/// Downstream engines (such as `graphics-3d`) register extension passes into any phase without
/// forking `tricore`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DrawPhase {
    ShadowCascade = 0,
    A0OccluderAndSectionCap = 1,
    OpaquePbr = 2,
    CadWideEdges = 3,
    TranslucentOitOrSorted = 4,
    PickPass = 5,
    AlwaysOnTopAndGizmo = 6,
    PostAndTonemap = 7,
}

impl DrawPhase {
    /// Complete ordered array of all 8 canonical phases.
    pub const ALL: [Self; 8] = [
        Self::ShadowCascade,
        Self::A0OccluderAndSectionCap,
        Self::OpaquePbr,
        Self::CadWideEdges,
        Self::TranslucentOitOrSorted,
        Self::PickPass,
        Self::AlwaysOnTopAndGizmo,
        Self::PostAndTonemap,
    ];
}

/// Draw item key queued for deterministic front-to-back or back-to-front sorting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QueueableDrawData {
    pub phase: DrawPhase,
    pub renderer_rank: u16,
    pub draw_data_idx: u32,
    pub dist_sq: f32,
}

/// Read-only context supplied to [`DrawPhaseRenderer::render`] callbacks during `render_view`.
pub struct PhasePassContext<'a> {
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
    pub caps: &'a DeviceCaps,
    pub convention: DepthConvention,
    pub color_view: &'a wgpu::TextureView,
    pub depth_view: &'a wgpu::TextureView,
    pub depth_only_view: &'a wgpu::TextureView,
    pub view_global_bind_group: &'a wgpu::BindGroup,
    pub phase_cad_bind_group: &'a wgpu::BindGroup,
    pub viewport_size: [u32; 2],
    /// When `true`, section caps ran in `A0OccluderAndSectionCap`, so downstream passes preserve
    /// cap color/depth via `LoadOp::Load` and `stencil_compare: GreaterEqual` (`128 >= stencil`).
    pub section_caps_active: bool,
    pub scene: &'a SceneWorld,
}

/// Extension renderer trait allowing downstream crates (`graphics-3d`) to plug custom passes
/// (section caps, wide B-Rep edges, CAD pick subpasses, gizmos, tonemap/UI) into [`ViewBuilder`].
pub trait DrawPhaseRenderer: SceneSendSync {
    fn phase(&self) -> DrawPhase;

    fn renderer_rank(&self) -> u16 {
        0
    }

    fn prepare(&mut self, _device: &wgpu::Device, _queue: &wgpu::Queue, _scene: &SceneWorld) {}

    fn render(&self, encoder: &mut wgpu::CommandEncoder, ctx: &PhasePassContext<'_>);
}

/// Registry executing registered [`DrawPhaseRenderer`] extensions in `(phase, renderer_rank)` order.
#[derive(Default)]
pub struct DrawPhaseManager {
    extensions: Vec<Box<dyn DrawPhaseRenderer>>,
}

impl DrawPhaseManager {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a custom phase extension renderer and maintains canonical sort order.
    pub fn register(&mut self, renderer: Box<dyn DrawPhaseRenderer>) {
        self.extensions.push(renderer);
        self.extensions
            .sort_by_key(|r| (r.phase(), r.renderer_rank()));
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.extensions.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.extensions.is_empty()
    }

    /// Invokes `prepare` on all registered extensions in phase order.
    pub fn prepare_all(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, scene: &SceneWorld) {
        for ext in &mut self.extensions {
            ext.prepare(device, queue, scene);
        }
    }

    /// Executes all extensions registered for `phase` in `renderer_rank` order.
    pub fn render_phase(
        &self,
        phase: DrawPhase,
        encoder: &mut wgpu::CommandEncoder,
        ctx: &PhasePassContext<'_>,
    ) {
        for ext in &self.extensions {
            if ext.phase() == phase {
                ext.render(encoder, ctx);
            }
        }
    }
}
