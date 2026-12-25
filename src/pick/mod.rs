//! Hybrid GPU + CPU 3D picking subsystem (`PickBackend`, `GpuIdPickBackend`,
//! `CpuRayPickBackend`, 8-bin SAH `f64` `BodyBvh64`, OSNAP, and `Window`/`Crossing` marquee).

pub mod bvh;
pub mod cpu_pick;
pub mod gpu_pick;
pub mod marquee;

use std::collections::HashMap;

use glam::{DAffine3, DVec2, DVec3};
use graphics_core::depth::{DepthConvention, Ray64};
use graphics_core::math::ViewportRect;
use graphics_core::readback::PickRoi;
use tricore_types::{BodyId, EntityId, SubElementId};

use crate::camera::Camera3D64;

pub use bvh::{BodyBvh64, BodyTriangle, BvhNode64, LocalTriHit};
pub use cpu_pick::{
    CpuBodyPickData, CpuRayPickBackend, OsnapEdge, OsnapHit, PlacedPickInstance,
    snap_edge_segment_screen_f64, snap_vertex_screen_f64,
};
pub use gpu_pick::{
    DEFAULT_PICK_ROI_SIZE, GpuIdPickBackend, PICK_WGSL, PickCapHook, PickPassResources,
    PickViewUniform, decode_pick_texel, reconstruct_world_pos_f64,
};
pub use marquee::{
    MarqueeFrustum64, MarqueeMode, MarqueeQuery, MarqueeRect, clip_segment_by_planes_f64,
    cyrus_beck_frustum_f64,
};

/// Topological kind of a picked 3D element (bits `0..3` of `kind_flags` in `Rgba32Uint`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PickKind {
    Face = 1,
    Edge = 2,
    Vertex = 3,
    Cap = 4,
    Gizmo = 5,
    Solid = 6,
}

impl PickKind {
    #[must_use]
    pub const fn to_u32(self) -> u32 {
        self as u32
    }

    #[must_use]
    pub const fn from_kind_flags(kind_flags: u32) -> Option<Self> {
        match kind_flags & 0x0F {
            1 => Some(Self::Face),
            2 => Some(Self::Edge),
            3 => Some(Self::Vertex),
            4 => Some(Self::Cap),
            5 => Some(Self::Gizmo),
            6 => Some(Self::Solid),
            _ => None,
        }
    }

    /// Extracts the optional section cap plane index packed into bits `4..7` of `kind_flags`.
    #[must_use]
    pub const fn cap_plane_index(kind_flags: u32) -> u8 {
        ((kind_flags >> 4) & 0x0F) as u8
    }

    /// Packs `self` and optional `cap_plane_idx` into the `z` channel of `Rgba32Uint`.
    #[must_use]
    pub const fn pack_kind_flags(self, cap_plane_idx: u8) -> u32 {
        (self as u32) | (((cap_plane_idx & 0x0F) as u32) << 4)
    }
}

/// Resolved 3D pick hit returned by both GPU and CPU pick backends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PickHit {
    pub entity_id: EntityId,
    pub sub_element_id: SubElementId,
    pub kind: PickKind,
    pub world_pos_f64: DVec3,
    pub view_depth: f32,
    pub instance_slot: u32,
    pub sub_local: u32,
}

/// Revision-tagged asynchronous pick ticket used to reject stale readbacks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PickTicket {
    pub id: u64,
    pub scene_rev: u64,
    pub camera_rev: u64,
}

impl PickTicket {
    #[must_use]
    pub const fn new(id: u64, scene_rev: u64, camera_rev: u64) -> Self {
        Self {
            id,
            scene_rev,
            camera_rev,
        }
    }

    #[must_use]
    pub const fn to_core_ticket(
        self,
        cursor_px: [u32; 2],
        roi: PickRoi,
    ) -> graphics_core::readback::PickTicket {
        graphics_core::readback::PickTicket {
            request_id: self.id,
            scene_revision: self.scene_rev,
            camera_revision: self.camera_rev,
            cursor_px,
            roi,
        }
    }

    #[must_use]
    pub const fn from_core_ticket(ticket: &graphics_core::readback::PickTicket) -> Self {
        Self {
            id: ticket.request_id,
            scene_rev: ticket.scene_revision,
            camera_rev: ticket.camera_revision,
        }
    }
}

/// Double-precision world-space half-space clip plane `normal · p + d >= 0.0` (kept region).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClipPlane64 {
    pub normal: DVec3,
    pub d: f64,
}

impl ClipPlane64 {
    /// Creates a normalized world-space clip plane keeping points with `normal · p + d >= 0`.
    #[must_use]
    pub fn new(normal: DVec3, d: f64) -> Self {
        let len = normal.length();
        if len > 1e-18 {
            Self {
                normal: normal / len,
                d: d / len,
            }
        } else {
            Self {
                normal: DVec3::Y,
                d,
            }
        }
    }

    /// Creates a clip plane passing through `point` keeping the side pointed to by `normal`.
    #[must_use]
    pub fn from_point_normal(point: DVec3, normal: DVec3) -> Self {
        let n = normal.normalize_or_zero();
        let n = if n.length_squared() > 0.0 {
            n
        } else {
            DVec3::Y
        };
        Self {
            normal: n,
            d: -n.dot(point),
        }
    }

    /// Evaluates signed distance `normal · p + d` (`>= 0` is kept, `< 0` is clipped).
    #[inline]
    #[must_use]
    pub fn signed_distance(&self, p: DVec3) -> f64 {
        self.normal.dot(p) + self.d
    }

    /// Returns `true` when `p` is on the kept side of the plane (with small tolerance `eps`).
    #[inline]
    #[must_use]
    pub fn keeps_point(&self, p: DVec3, eps: f64) -> bool {
        self.signed_distance(p) >= -eps
    }

    /// Transforms this world-space clip plane into body-local space for an instance with
    /// `world = M * local + t`: `(M^T n_w, d_w + n_w · t_w)`.
    #[must_use]
    pub fn to_body_local(&self, instance_transform: &DAffine3) -> Self {
        let m_t_n = instance_transform.matrix3.transpose() * self.normal;
        let d_local = self.d + self.normal.dot(instance_transform.translation);
        Self {
            normal: m_t_n,
            d: d_local,
        }
    }
}

/// CPU lookup entry resolving `(instance_slot, sub_local)` to persistent `(EntityId, SubElementId)`.
#[derive(Clone, Debug)]
pub struct InstancePickEntry {
    pub entity_id: EntityId,
    pub body_id: BodyId,
    pub sub_local_map: HashMap<u32, SubElementId>,
}

/// Per-frame CPU resolution table mapping GPU `Rgba32Uint` `(instance_slot, sub_local)` to
/// persistent kernel `(EntityId, SubElementId)` handles.
#[derive(Clone, Debug, Default)]
pub struct FramePickTable {
    entries: HashMap<u32, InstancePickEntry>,
}

impl FramePickTable {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn register_instance(
        &mut self,
        instance_slot: u32,
        entity_id: EntityId,
        body_id: BodyId,
        sub_local_map: HashMap<u32, SubElementId>,
    ) {
        if instance_slot == 0 {
            return;
        }
        self.entries.insert(
            instance_slot,
            InstancePickEntry {
                entity_id,
                body_id,
                sub_local_map,
            },
        );
    }

    /// Resolves `(instance_slot, sub_local)` to `(EntityId, SubElementId)`.
    /// Returns `None` if `instance_slot == 0` (sky) or unknown.
    #[must_use]
    pub fn resolve(&self, instance_slot: u32, sub_local: u32) -> Option<(EntityId, SubElementId)> {
        if instance_slot == 0 {
            return None;
        }
        let entry = self.entries.get(&instance_slot)?;
        let sub_id = entry
            .sub_local_map
            .get(&sub_local)
            .copied()
            .unwrap_or_else(|| {
                SubElementId::new(sub_local as u64).unwrap_or(SubElementId::INVALID)
            });
        Some((entry.entity_id, sub_id))
    }
}

/// Request descriptor for screen-space picking.
#[derive(Clone, Debug)]
pub struct PickRequest<'a> {
    pub cursor_px: DVec2,
    pub viewport: ViewportRect,
    pub camera: &'a Camera3D64,
    pub convention: DepthConvention,
    pub clip_planes: &'a [ClipPlane64],
    pub scene_rev: u64,
}

/// Pluggable 3D picking backend contract shared by GPU ID readback and CPU BVH raycasting.
pub trait PickBackend {
    /// Submits an asynchronous pick request and returns a revision-tagged [`PickTicket`].
    fn submit_pick(&mut self, request: &PickRequest<'_>) -> Option<PickTicket>;

    /// Non-blockingly polls for the latest non-stale [`PickHit`].
    fn poll_pick(&mut self, current_scene_rev: u64, current_camera_rev: u64) -> Option<PickHit>;

    /// Synchronously casts an exact `f64` world ray against active geometry honoring `clip_planes`.
    fn raycast_sync(&self, ray: Ray64, clip_planes: &[ClipPlane64]) -> Option<PickHit>;

    /// Evaluates a 6-plane `f64` Window or Crossing marquee query honoring `clip_planes`.
    fn marquee_query(&self, query: &MarqueeQuery<'_>) -> Vec<EntityId>;
}
