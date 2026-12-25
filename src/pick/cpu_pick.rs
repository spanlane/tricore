//! `CpuRayPickBackend`: `rstar` 3D `AABB<[f64; 3]>` broadphase + body-local 8-bin SAH `f64` BVH
//! (zero per-instance BVH duplication), near-plane-clipped perspective-correct `f64` edge/vertex
//! OSNAP, and 6-plane `f64` Window/Crossing marquee dispatch.

use std::collections::HashMap;
use std::sync::Arc;

use glam::{DAffine3, DMat4, DVec2, DVec3, DVec4};
use graphics_core::depth::{DepthConvention, Ray64};
use graphics_core::math::ViewportRect;
use rstar::{AABB, RTree, RTreeObject, SelectionFunction};
use tricore_types::{Aabb3, BodyId, DisplayBodyBatch, EntityId, SubElementId, VertexPin};

use super::bvh::{BodyBvh64, BodyTriangle};
use super::marquee::{MarqueeQuery, clip_segment_by_planes_f64, evaluate_marquee_cpu};
use super::{ClipPlane64, PickBackend, PickHit, PickKind, PickRequest, PickTicket};

/// Pickable B-Rep edge polyline segment in body-local `f64` coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OsnapEdge {
    pub a_local: DVec3,
    pub b_local: DVec3,
    pub sub_id: SubElementId,
    pub sub_local: u32,
}

/// Shared body-local CPU pick data (one BVH + edge/vertex table per `BodyId`).
#[derive(Clone, Debug)]
pub struct CpuBodyPickData {
    pub body_id: BodyId,
    pub bvh: Arc<BodyBvh64>,
    pub edges: Vec<OsnapEdge>,
    pub vertex_pins: Vec<VertexPin>,
    pub local_aabb: Aabb3,
}

impl CpuBodyPickData {
    /// Builds shared body-local CPU pick data directly from a [`DisplayBodyBatch`].
    #[must_use]
    pub fn from_display_body_batch(batch: &DisplayBodyBatch) -> Self {
        let bvh = Arc::new(BodyBvh64::from_display_body_batch(batch));
        let mut edges = Vec::new();
        for span in &batch.edge_spans {
            if !span.continuity.pickable() || span.vertex_count < 2 {
                continue;
            }
            let start = span.first_vertex as usize;
            let count = span.vertex_count as usize;
            if start + count > batch.edge_vertices.len() {
                continue;
            }
            for seg in batch.edge_vertices[start..start + count].windows(2) {
                edges.push(OsnapEdge {
                    a_local: DVec3::from_array(seg[0]),
                    b_local: DVec3::from_array(seg[1]),
                    sub_id: span.sub_id,
                    sub_local: span.sub_local,
                });
            }
        }
        let local_aabb = if batch.aabb_f64.is_valid() {
            batch.aabb_f64
        } else {
            bvh.bounds()
        };
        Self {
            body_id: batch.body_id,
            bvh,
            edges,
            vertex_pins: batch.vertex_pins.clone(),
            local_aabb,
        }
    }

    /// Builds shared body-local CPU pick data from explicit triangles, edges, and vertex pins.
    #[must_use]
    pub fn from_parts(
        body_id: BodyId,
        triangles: Vec<BodyTriangle>,
        edges: Vec<OsnapEdge>,
        vertex_pins: Vec<VertexPin>,
    ) -> Self {
        let bvh = Arc::new(BodyBvh64::build(triangles));
        let mut local_aabb = bvh.bounds();
        for e in &edges {
            local_aabb.expand_point(e.a_local.to_array());
            local_aabb.expand_point(e.b_local.to_array());
        }
        for v in &vertex_pins {
            local_aabb.expand_point(v.local_pos);
        }
        Self {
            body_id,
            bvh,
            edges,
            vertex_pins,
            local_aabb,
        }
    }
}

/// Placed instance registered in [`CpuRayPickBackend`].
#[derive(Clone, Copy, Debug)]
pub struct PlacedPickInstance {
    pub entity_id: EntityId,
    pub body_id: BodyId,
    pub instance_slot: u32,
    pub transform_f64: DAffine3,
}

#[derive(Clone, Debug)]
pub(crate) struct RTreeInstanceItem {
    pub entity_id: EntityId,
    pub body_id: BodyId,
    pub instance_slot: u32,
    pub transform_f64: DAffine3,
    pub inv_transform_f64: DAffine3,
    pub world_aabb: AABB<[f64; 3]>,
}

impl RTreeObject for RTreeInstanceItem {
    type Envelope = AABB<[f64; 3]>;

    fn envelope(&self) -> Self::Envelope {
        self.world_aabb
    }
}

struct RaySlabSelection {
    origin: DVec3,
    inv_dir: DVec3,
}

impl RaySlabSelection {
    fn new(ray: Ray64) -> Self {
        let safe_inv = |v: f64| {
            if v.abs() > 1e-30 {
                1.0 / v
            } else if v.is_sign_negative() {
                -1e30
            } else {
                1e30
            }
        };
        Self {
            origin: ray.origin,
            inv_dir: DVec3::new(
                safe_inv(ray.direction.x),
                safe_inv(ray.direction.y),
                safe_inv(ray.direction.z),
            ),
        }
    }

    fn hits_aabb(&self, aabb: &AABB<[f64; 3]>) -> bool {
        let min = aabb.lower();
        let max = aabb.upper();
        let tx1 = (min[0] - self.origin.x) * self.inv_dir.x;
        let tx2 = (max[0] - self.origin.x) * self.inv_dir.x;
        let mut tmin = tx1.min(tx2);
        let mut tmax = tx1.max(tx2);

        let ty1 = (min[1] - self.origin.y) * self.inv_dir.y;
        let ty2 = (max[1] - self.origin.y) * self.inv_dir.y;
        tmin = tmin.max(ty1.min(ty2));
        tmax = tmax.min(ty1.max(ty2));

        let tz1 = (min[2] - self.origin.z) * self.inv_dir.z;
        let tz2 = (max[2] - self.origin.z) * self.inv_dir.z;
        tmin = tmin.max(tz1.min(tz2));
        tmax = tmax.min(tz1.max(tz2));

        tmax >= tmin.max(0.0)
    }
}

impl SelectionFunction<RTreeInstanceItem> for RaySlabSelection {
    fn should_unpack_parent(&self, envelope: &AABB<[f64; 3]>) -> bool {
        self.hits_aabb(envelope)
    }

    fn should_unpack_leaf(&self, leaf: &RTreeInstanceItem) -> bool {
        self.hits_aabb(&leaf.world_aabb)
    }
}

/// Screen-space OSNAP hit on a B-Rep edge or vertex in full `f64` world precision.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OsnapHit {
    pub entity_id: EntityId,
    pub sub_element_id: SubElementId,
    pub kind: PickKind,
    pub world_pos_f64: DVec3,
    pub screen_dist_px: f64,
    pub edge_param_t: f64,
    pub instance_slot: u32,
    pub sub_local: u32,
}

/// Exact `f64` CPU raycast, OSNAP, and marquee backend backed by `rstar` + per-body 8-bin SAH BVH.
#[derive(Default)]
pub struct CpuRayPickBackend {
    pub(crate) bodies: HashMap<BodyId, CpuBodyPickData>,
    pub(crate) rtree: RTree<RTreeInstanceItem>,
    pub(crate) instances: Vec<RTreeInstanceItem>,
    next_ticket_id: u64,
    last_sync_hit: Option<(PickTicket, PickHit)>,
}

impl CpuRayPickBackend {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a body's shared BVH and edge/vertex data (reused across all instances of `body_id`).
    pub fn register_body(&mut self, data: CpuBodyPickData) {
        self.bodies.insert(data.body_id, data);
    }

    /// Convenience helper building and registering shared body data from a [`DisplayBodyBatch`].
    pub fn register_display_body_batch(&mut self, batch: &DisplayBodyBatch) {
        self.register_body(CpuBodyPickData::from_display_body_batch(batch));
    }

    #[must_use]
    pub fn body(&self, body_id: BodyId) -> Option<&CpuBodyPickData> {
        self.bodies.get(&body_id)
    }

    #[must_use]
    pub fn body_count(&self) -> usize {
        self.bodies.len()
    }

    /// Replaces placed instances and bulk-loads the `rstar` 3D `AABB<[f64; 3]>` broadphase R-tree.
    pub fn set_instances(&mut self, placed: &[PlacedPickInstance]) {
        let mut items = Vec::with_capacity(placed.len());
        for inst in placed {
            let Some(body) = self.bodies.get(&inst.body_id) else {
                continue;
            };
            let det = inst.transform_f64.matrix3.determinant();
            if !det.is_finite() || det.abs() <= 1e-24 {
                continue;
            }
            let inv = inst.transform_f64.inverse();
            let tc_affine = tricore_types::DAffine3::from_glam_daffine3(inst.transform_f64);
            let world_bounds = tc_affine.transform_aabb(body.local_aabb);
            if !world_bounds.is_valid() {
                continue;
            }
            items.push(RTreeInstanceItem {
                entity_id: inst.entity_id,
                body_id: inst.body_id,
                instance_slot: inst.instance_slot,
                transform_f64: inst.transform_f64,
                inv_transform_f64: inv,
                world_aabb: AABB::from_corners(world_bounds.min, world_bounds.max),
            });
        }
        self.rtree = RTree::bulk_load(items.clone());
        self.instances = items;
    }

    /// Casts a world-space `f64` ray against all placed instances honoring `clip_planes`,
    /// returning the closest world-distance hit (including interior back faces behind clipped fronts).
    #[must_use]
    pub fn raycast_world(&self, ray: Ray64, clip_planes: &[ClipPlane64]) -> Option<PickHit> {
        let selector = RaySlabSelection::new(ray);
        let mut best_t = f64::INFINITY;
        let mut best_hit: Option<PickHit> = None;
        let mut local_clips = Vec::with_capacity(clip_planes.len());

        for item in self.rtree.locate_with_selection_function(selector) {
            let Some(body) = self.bodies.get(&item.body_id) else {
                continue;
            };
            // Transform ray into body-local space WITHOUT renormalizing direction so `t` stays
            // in exact world distance units across non-uniformly scaled instances!
            let local_origin = item.inv_transform_f64.transform_point3(ray.origin);
            let local_dir = item.inv_transform_f64.transform_vector3(ray.direction);

            local_clips.clear();
            for plane in clip_planes {
                local_clips.push(plane.to_body_local(&item.transform_f64));
            }

            if let Some(hit) = body
                .bvh
                .raycast_local(local_origin, local_dir, best_t, &local_clips)
            {
                best_t = hit.t;
                let world_pos_f64 = ray.point_at(hit.t);
                best_hit = Some(PickHit {
                    entity_id: item.entity_id,
                    sub_element_id: hit.sub_id,
                    kind: PickKind::Face,
                    world_pos_f64,
                    view_depth: hit.t as f32,
                    instance_slot: item.instance_slot,
                    sub_local: hit.sub_local,
                });
            }
        }

        best_hit
    }

    /// Evaluates perspective-correct `f64` screen-space vertex and edge OSNAP across all placed
    /// instances within `max_radius_px`, prioritizing `Vertex < Edge` and smaller screen distance.
    #[must_use]
    pub fn osnap_screen(&self, request: &PickRequest<'_>, max_radius_px: f64) -> Option<OsnapHit> {
        let aspect =
            (request.viewport.width as f64).max(1.0) / (request.viewport.height as f64).max(1.0);
        let rte_origin = request.camera.rte_origin_f64();
        let vp_rte = request
            .camera
            .view_proj_rte_f64(rte_origin, request.convention, aspect);

        let mut best: Option<OsnapHit> = None;

        for item in &self.instances {
            let Some(body) = self.bodies.get(&item.body_id) else {
                continue;
            };

            // Vertices first (higher priority tier than edges).
            for pin in &body.vertex_pins {
                let p_world = item
                    .transform_f64
                    .transform_point3(DVec3::from_array(pin.local_pos));
                if let Some(dist_px) = snap_vertex_screen_f64(
                    p_world,
                    request.cursor_px,
                    request.viewport,
                    vp_rte,
                    rte_origin,
                    request.convention,
                    request.clip_planes,
                    max_radius_px,
                ) {
                    let cand = OsnapHit {
                        entity_id: item.entity_id,
                        sub_element_id: pin.sub_id,
                        kind: PickKind::Vertex,
                        world_pos_f64: p_world,
                        screen_dist_px: dist_px,
                        edge_param_t: 0.0,
                        instance_slot: item.instance_slot,
                        sub_local: pin.sub_local,
                    };
                    if is_better_osnap(&cand, best.as_ref()) {
                        best = Some(cand);
                    }
                }
            }

            // Pickable edges with near-plane clipping & perspective-correct post-clip `t` recovery.
            for edge in &body.edges {
                let a_world = item.transform_f64.transform_point3(edge.a_local);
                let b_world = item.transform_f64.transform_point3(edge.b_local);
                if let Some((pt_world, t_world, dist_px)) = snap_edge_segment_screen_f64(
                    a_world,
                    b_world,
                    request.cursor_px,
                    request.viewport,
                    vp_rte,
                    rte_origin,
                    request.convention,
                    request.clip_planes,
                    max_radius_px,
                ) {
                    let cand = OsnapHit {
                        entity_id: item.entity_id,
                        sub_element_id: edge.sub_id,
                        kind: PickKind::Edge,
                        world_pos_f64: pt_world,
                        screen_dist_px: dist_px,
                        edge_param_t: t_world,
                        instance_slot: item.instance_slot,
                        sub_local: edge.sub_local,
                    };
                    if is_better_osnap(&cand, best.as_ref()) {
                        best = Some(cand);
                    }
                }
            }
        }

        best
    }
}

impl PickBackend for CpuRayPickBackend {
    fn submit_pick(&mut self, request: &PickRequest<'_>) -> Option<PickTicket> {
        self.next_ticket_id = self.next_ticket_id.saturating_add(1);
        let ticket = PickTicket::new(
            self.next_ticket_id,
            request.scene_rev,
            request.camera.revision,
        );
        let ray = request.camera.unproject_ray_f64(
            request.cursor_px,
            request.viewport,
            request.convention,
        );
        self.last_sync_hit = self
            .raycast_world(ray, request.clip_planes)
            .map(|hit| (ticket, hit));
        Some(ticket)
    }

    fn poll_pick(&mut self, current_scene_rev: u64, current_camera_rev: u64) -> Option<PickHit> {
        let (ticket, hit) = self.last_sync_hit.take()?;
        if ticket.scene_rev == current_scene_rev && ticket.camera_rev == current_camera_rev {
            Some(hit)
        } else {
            None
        }
    }

    fn raycast_sync(&self, ray: Ray64, clip_planes: &[ClipPlane64]) -> Option<PickHit> {
        self.raycast_world(ray, clip_planes)
    }

    fn marquee_query(&self, query: &MarqueeQuery<'_>) -> Vec<EntityId> {
        evaluate_marquee_cpu(self, query)
    }
}

fn is_better_osnap(cand: &OsnapHit, cur: Option<&OsnapHit>) -> bool {
    let Some(cur) = cur else {
        return true;
    };
    let tier = |k: PickKind| match k {
        PickKind::Vertex => 0u8,
        PickKind::Edge => 1u8,
        _ => 2u8,
    };
    let tc = tier(cand.kind);
    let tb = tier(cur.kind);
    tc < tb || (tc == tb && cand.screen_dist_px < cur.screen_dist_px)
}

/// Tests a single `f64` world vertex against clip planes, near plane, and screen-space radius.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn snap_vertex_screen_f64(
    point_world: DVec3,
    cursor_px: DVec2,
    viewport: ViewportRect,
    vp_rte: DMat4,
    rte_origin: DVec3,
    convention: DepthConvention,
    clip_planes: &[ClipPlane64],
    max_radius_px: f64,
) -> Option<f64> {
    if !clip_planes
        .iter()
        .all(|pl| pl.keeps_point(point_world, 1e-12))
    {
        return None;
    }
    let clip = vp_rte * (point_world - rte_origin).extend(1.0);
    if clip.w <= 1e-12 {
        return None;
    }
    let ndc_z = clip.z / clip.w;
    if !(0.0..=1.0).contains(&ndc_z) {
        let _ = convention;
        return None;
    }
    let screen = clip_to_screen_f64(clip, viewport);
    let dist = screen.distance(cursor_px);
    if dist <= max_radius_px {
        Some(dist)
    } else {
        None
    }
}

/// Perspective-correct `f64` screen-space edge snap with exact near-plane clip-space clipping.
///
/// Clips `(a_world, b_world)` against section planes first, then clips in `f64` clip space
/// against `w_clip > 1e-12` and the near plane BEFORE perspective divide, computes screen-space
/// parameter `s`, recovers `t_clipped = (s * ca.w) / ((1.0 - s) * cb.w + s * ca.w)` from
/// post-clip `ca.w`/`cb.w`, and remaps `t_world` back onto `[0, 1]` of the original segment.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn snap_edge_segment_screen_f64(
    a_world: DVec3,
    b_world: DVec3,
    cursor_px: DVec2,
    viewport: ViewportRect,
    vp_rte: DMat4,
    rte_origin: DVec3,
    convention: DepthConvention,
    clip_planes: &[ClipPlane64],
    max_radius_px: f64,
) -> Option<(DVec3, f64, f64)> {
    // 1. Clip against world-space section planes first, tracking original segment parameter span.
    let (a_sec, b_sec, sec_t0, sec_t1) =
        clip_segment_by_planes_with_span(a_world, b_world, clip_planes)?;

    // 2. Transform section-clipped segment into RTE clip space.
    let ca0 = vp_rte * (a_sec - rte_origin).extend(1.0);
    let cb0 = vp_rte * (b_sec - rte_origin).extend(1.0);

    // 3. Clip against w_clip >= 1e-12 AND near plane BEFORE perspective divide!
    let mut t0 = 0.0_f64;
    let mut t1 = 1.0_f64;

    // Guard w > 1e-12
    clip_1d_linear(ca0.w - 1e-12, cb0.w - 1e-12, &mut t0, &mut t1)?;

    // Near-plane clip:
    // StandardZeroToOne: z_clip >= 0.0
    // ReverseZ: w_clip - z_clip >= 0.0
    let (near_a, near_b) = match convention {
        DepthConvention::StandardZeroToOne => (ca0.z, cb0.z),
        DepthConvention::ReverseZ { .. } => (ca0.w - ca0.z, cb0.w - cb0.z),
    };
    clip_1d_linear(near_a, near_b, &mut t0, &mut t1)?;

    let ca = ca0.lerp(cb0, t0);
    let cb = ca0.lerp(cb0, t1);
    if ca.w <= 1e-12 || cb.w <= 1e-12 {
        return None;
    }

    let sa = clip_to_screen_f64(ca, viewport);
    let sb = clip_to_screen_f64(cb, viewport);

    let seg_2d = sb - sa;
    let len_sq = seg_2d.length_squared();
    let s = if len_sq <= 1e-18 {
        0.0
    } else {
        ((cursor_px - sa).dot(seg_2d) / len_sq).clamp(0.0, 1.0)
    };

    let closest_px = sa.lerp(sb, s);
    let dist_px = closest_px.distance(cursor_px);
    if dist_px > max_radius_px {
        return None;
    }

    // Perspective-correct post-clip `t` recovery from post-clip `ca.w` / `cb.w`.
    let denom = (1.0 - s) * cb.w + s * ca.w;
    if denom.abs() <= 1e-18 {
        return None;
    }
    let t_clipped = ((s * ca.w) / denom).clamp(0.0, 1.0);
    let t_sec = t0 + t_clipped * (t1 - t0);
    let t_world = sec_t0 + t_sec * (sec_t1 - sec_t0);
    let pt_world = a_world.lerp(b_world, t_world);

    Some((pt_world, t_world, dist_px))
}

#[inline]
fn clip_to_screen_f64(clip: DVec4, viewport: ViewportRect) -> DVec2 {
    let ndc_x = clip.x / clip.w;
    let ndc_y = clip.y / clip.w;
    let x = viewport.x as f64 + (ndc_x * 0.5 + 0.5) * (viewport.width as f64);
    let y = viewport.y as f64 + (0.5 - ndc_y * 0.5) * (viewport.height as f64);
    DVec2::new(x, y)
}

#[inline]
fn clip_1d_linear(fa: f64, fb: f64, t0: &mut f64, t1: &mut f64) -> Option<()> {
    let f0 = fa + (fb - fa) * (*t0);
    let f1 = fa + (fb - fa) * (*t1);
    if f0 < 0.0 && f1 < 0.0 {
        return None;
    }
    if f0 >= 0.0 && f1 >= 0.0 {
        return Some(());
    }
    let denom = fb - fa;
    if denom.abs() <= 1e-24 {
        return None;
    }
    let t_cross = -fa / denom;
    if f0 < 0.0 {
        *t0 = t0.max(t_cross);
    } else {
        *t1 = t1.min(t_cross);
    }
    if *t0 <= *t1 { Some(()) } else { None }
}

fn clip_segment_by_planes_with_span(
    a: DVec3,
    b: DVec3,
    planes: &[ClipPlane64],
) -> Option<(DVec3, DVec3, f64, f64)> {
    let mut t0 = 0.0_f64;
    let mut t1 = 1.0_f64;
    for plane in planes {
        let fa = plane.signed_distance(a);
        let fb = plane.signed_distance(b);
        clip_1d_linear(fa, fb, &mut t0, &mut t1)?;
    }
    let _ = clip_segment_by_planes_f64; // ensure sibling helper remains aligned
    Some((a.lerp(b, t0), a.lerp(b, t1), t0, t1))
}
