//! Exact 6-plane `f64` CAD Window (L->R) & Crossing (R->L) marquee selection honoring active
//! section clip planes BEFORE frustum checks, Cyrus-Beck segment clipping, and 4-corner ray hits.

use glam::{DMat4, DVec2, DVec3, DVec4};
use graphics_core::depth::{DepthConvention, Ray64};
use graphics_core::math::ViewportRect;
use graphics_core::readback::PickRoi;
use tricore_types::EntityId;

use crate::camera::{Camera3D64, crop_ndc_matrix_f64};

use super::ClipPlane64;
use super::cpu_pick::CpuRayPickBackend;

/// CAD marquee selection mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MarqueeMode {
    /// Left-to-right: entity must be fully enclosed (every non-clipped vertex and clipped edge
    /// endpoint inside all 6 marquee frustum planes).
    Window,
    /// Right-to-left: accepts if any non-clipped vertex is inside, any section-clipped edge passes
    /// Cyrus-Beck frustum clipping `[t_min <= t_max]`, or any of the 4 marquee corner rays hits a
    /// non-clipped triangle `p_hit` of that entity.
    Crossing,
}

/// Normalized screen-space marquee rectangle in viewport pixels (`min <= max`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarqueeRect {
    pub min_x: f64,
    pub min_y: f64,
    pub max_x: f64,
    pub max_y: f64,
}

impl MarqueeRect {
    #[must_use]
    pub fn from_corners(p0: DVec2, p1: DVec2) -> Self {
        Self {
            min_x: p0.x.min(p1.x),
            min_y: p0.y.min(p1.y),
            max_x: p0.x.max(p1.x),
            max_y: p0.y.max(p1.y),
        }
    }

    #[must_use]
    pub fn corners(&self) -> [DVec2; 4] {
        [
            DVec2::new(self.min_x, self.min_y),
            DVec2::new(self.max_x, self.min_y),
            DVec2::new(self.max_x, self.max_y),
            DVec2::new(self.min_x, self.max_y),
        ]
    }
}

/// Parameters for a 6-plane `f64` marquee query.
#[derive(Clone, Debug)]
pub struct MarqueeQuery<'a> {
    pub rect: MarqueeRect,
    pub mode: MarqueeMode,
    pub viewport: ViewportRect,
    pub camera: &'a Camera3D64,
    pub convention: DepthConvention,
    pub clip_planes: &'a [ClipPlane64],
}

/// 6-plane `f64` frustum in RTE space (`planes[i].normal · p_rte + planes[i].d >= 0` is inside).
#[derive(Clone, Copy, Debug)]
pub struct MarqueeFrustum64 {
    pub planes: [ClipPlane64; 6],
    pub rte_origin: DVec3,
}

impl MarqueeFrustum64 {
    /// Extracts the exact 6 RTE frustum planes for `rect` inside `viewport` using a cropped
    /// `f64` view-projection matrix (valid for `StandardZeroToOne`, `ReverseZ { Finite }`, and
    /// `ReverseZ { Infinite }`, both perspective and orthographic).
    #[must_use]
    pub fn from_camera_rect(
        camera: &Camera3D64,
        convention: DepthConvention,
        viewport: ViewportRect,
        rect: MarqueeRect,
    ) -> Self {
        let aspect = (viewport.width as f64).max(1.0) / (viewport.height as f64).max(1.0);
        let rte_origin = camera.rte_origin_f64();
        let base_vp = camera.view_proj_rte_f64(rte_origin, convention, aspect);

        // Build exact sub-rect NDC crop in f64 (supporting fractional marquee coordinates).
        let vw = (viewport.width as f64).max(1.0);
        let vh = (viewport.height as f64).max(1.0);
        let rw = (rect.max_x - rect.min_x).max(1e-6);
        let rh = (rect.max_y - rect.min_y).max(1e-6);

        let sx = vw / rw;
        let sy = vh / rh;
        let roi_cx = (rect.min_x - viewport.x as f64) + 0.5 * rw;
        let roi_cy = (rect.min_y - viewport.y as f64) + 0.5 * rh;
        let ndc_cx = (roi_cx / vw) * 2.0 - 1.0;
        let ndc_cy = 1.0 - (roi_cy / vh) * 2.0;

        let crop = DMat4::from_translation(DVec3::new(-ndc_cx * sx, -ndc_cy * sy, 0.0))
            * DMat4::from_scale(DVec3::new(sx, sy, 1.0));
        let _ = crop_ndc_matrix_f64(viewport, PickRoi::new(0, 0, 1, 1));
        let m = crop * base_vp;

        let r0 = m.row(0);
        let r1 = m.row(1);
        let r2 = m.row(2);
        let r3 = m.row(3);

        let to_plane = |v: DVec4| ClipPlane64 {
            normal: DVec3::new(v.x, v.y, v.z),
            d: v.w,
        };

        // WGPU clip volume: -w <= x <= w, -w <= y <= w, 0 <= z <= w (for all 3 conventions).
        Self {
            planes: [
                to_plane(r3 + r0), // Left
                to_plane(r3 - r0), // Right
                to_plane(r3 + r1), // Bottom
                to_plane(r3 - r1), // Top
                to_plane(r2),      // z >= 0 (Near in Standard, Far in ReverseZ)
                to_plane(r3 - r2), // z <= w (Far in Standard, Near in ReverseZ)
            ],
            rte_origin,
        }
    }

    /// Returns `true` when `world_pt` lies inside all 6 frustum planes.
    #[inline]
    #[must_use]
    pub fn contains_world_point(&self, world_pt: DVec3) -> bool {
        let p_rte = world_pt - self.rte_origin;
        self.planes.iter().all(|pl| pl.keeps_point(p_rte, 1e-9))
    }
}

/// Clips world-space segment `(a, b)` against all active section `clip_planes` in `f64`.
/// Returns `None` if the segment lies entirely in the clipped region.
#[must_use]
pub fn clip_segment_by_planes_f64(
    a: DVec3,
    b: DVec3,
    clip_planes: &[ClipPlane64],
) -> Option<(DVec3, DVec3)> {
    let mut t_min = 0.0_f64;
    let mut t_max = 1.0_f64;
    for plane in clip_planes {
        let fa = plane.signed_distance(a);
        let fb = plane.signed_distance(b);
        let denom = fb - fa;
        if denom.abs() <= 1e-24 {
            if fa < -1e-12 {
                return None;
            }
            continue;
        }
        let t = -fa / denom;
        if denom > 0.0 {
            t_min = t_min.max(t);
        } else {
            t_max = t_max.min(t);
        }
        if t_min > t_max + 1e-12 {
            return None;
        }
    }
    let t0 = t_min.clamp(0.0, 1.0);
    let t1 = t_max.clamp(0.0, 1.0);
    if t0 > t1 {
        return None;
    }
    Some((a.lerp(b, t0), a.lerp(b, t1)))
}

/// Exact Cyrus-Beck 6-plane frustum segment intersection in `f64` returning `Some((t_min, t_max))`
/// when `[t_min <= t_max]` overlaps `[0, 1]`.
#[must_use]
pub fn cyrus_beck_frustum_f64(
    a_world: DVec3,
    b_world: DVec3,
    frustum: &MarqueeFrustum64,
) -> Option<(f64, f64)> {
    let a = a_world - frustum.rte_origin;
    let b = b_world - frustum.rte_origin;
    let mut t_min = 0.0_f64;
    let mut t_max = 1.0_f64;

    for plane in &frustum.planes {
        let fa = plane.signed_distance(a);
        let fb = plane.signed_distance(b);
        let denom = fb - fa;
        if denom.abs() <= 1e-24 {
            if fa < -1e-9 {
                return None;
            }
            continue;
        }
        let t = -fa / denom;
        if denom > 0.0 {
            t_min = t_min.max(t);
        } else {
            t_max = t_max.min(t);
        }
        if t_min > t_max + 1e-12 {
            return None;
        }
    }

    let t0 = t_min.clamp(0.0, 1.0);
    let t1 = t_max.clamp(0.0, 1.0);
    if t0 <= t1 { Some((t0, t1)) } else { None }
}

/// Evaluates [`MarqueeMode::Window`] or [`MarqueeMode::Crossing`] over all instances registered
/// in `backend`.
pub(crate) fn evaluate_marquee_cpu(
    backend: &CpuRayPickBackend,
    query: &MarqueeQuery<'_>,
) -> Vec<EntityId> {
    let frustum = MarqueeFrustum64::from_camera_rect(
        query.camera,
        query.convention,
        query.viewport,
        query.rect,
    );
    let aspect = (query.viewport.width as f64).max(1.0) / (query.viewport.height as f64).max(1.0);
    let rte_origin = query.camera.rte_origin_f64();
    let inv_vp_rte = query
        .camera
        .view_proj_rte_f64(rte_origin, query.convention, aspect)
        .inverse();
    let (_, far) = query.camera.projection.near_far();
    let has_finite_far = (query.camera.projection.is_orthographic()
        || !query.convention.is_infinite_far())
        && far.is_finite();
    let vw = (query.viewport.width as f64).max(1.0);
    let vh = (query.viewport.height as f64).max(1.0);

    let corner_rays: [(Ray64, f64); 4] = query.rect.corners().map(|c| {
        let ray = query
            .camera
            .unproject_ray_f64(c, query.viewport, query.convention);
        let t_max = if has_finite_far {
            let rel_x = (c.x - query.viewport.x as f64) / vw;
            let rel_y = (c.y - query.viewport.y as f64) / vh;
            let ndc_x = rel_x * 2.0 - 1.0;
            let ndc_y = 1.0 - rel_y * 2.0;
            let p_near = inv_vp_rte.project_point3(DVec3::new(
                ndc_x,
                ndc_y,
                query.convention.near_ndc_z() as f64,
            ));
            let p_far = inv_vp_rte.project_point3(DVec3::new(
                ndc_x,
                ndc_y,
                query.convention.far_ndc_z() as f64,
            ));
            let len = (p_far - p_near).length();
            if len.is_finite() && len > 0.0 {
                len
            } else {
                f64::INFINITY
            }
        } else {
            f64::INFINITY
        };
        (ray, t_max)
    });

    let mut selected = Vec::new();
    let mut local_clips = Vec::with_capacity(query.clip_planes.len());

    for item in &backend.instances {
        let Some(body) = backend.bodies.get(&item.body_id) else {
            continue;
        };

        // Gather candidate vertices (pins + triangle vertices if pins empty) and edges
        // (explicit B-Rep edges + triangle edges if explicit edges empty).
        let mut world_verts: Vec<DVec3> = Vec::new();
        if !body.vertex_pins.is_empty() {
            for pin in &body.vertex_pins {
                world_verts.push(
                    item.transform_f64
                        .transform_point3(DVec3::from_array(pin.local_pos)),
                );
            }
        } else {
            for tri in body.bvh.triangles() {
                world_verts.push(item.transform_f64.transform_point3(tri.v0));
                world_verts.push(item.transform_f64.transform_point3(tri.v1));
                world_verts.push(item.transform_f64.transform_point3(tri.v2));
            }
        }

        let mut world_edges: Vec<(DVec3, DVec3)> = Vec::new();
        if !body.edges.is_empty() {
            for e in &body.edges {
                world_edges.push((
                    item.transform_f64.transform_point3(e.a_local),
                    item.transform_f64.transform_point3(e.b_local),
                ));
            }
        } else {
            for tri in body.bvh.triangles() {
                let v0 = item.transform_f64.transform_point3(tri.v0);
                let v1 = item.transform_f64.transform_point3(tri.v1);
                let v2 = item.transform_f64.transform_point3(tri.v2);
                world_edges.push((v0, v1));
                world_edges.push((v1, v2));
                world_edges.push((v2, v0));
            }
        }

        // Clip vertices and edges against section clip planes BEFORE marquee frustum checks!
        let visible_verts: Vec<DVec3> = world_verts
            .into_iter()
            .filter(|&p| query.clip_planes.iter().all(|pl| pl.keeps_point(p, 1e-12)))
            .collect();

        let clipped_edges: Vec<(DVec3, DVec3)> = world_edges
            .into_iter()
            .filter_map(|(a, b)| clip_segment_by_planes_f64(a, b, query.clip_planes))
            .collect();

        match query.mode {
            MarqueeMode::Window => {
                if visible_verts.is_empty() && clipped_edges.is_empty() {
                    continue;
                }
                let all_verts_inside = visible_verts
                    .iter()
                    .all(|&v| frustum.contains_world_point(v));
                let all_edges_inside = clipped_edges.iter().all(|&(a, b)| {
                    frustum.contains_world_point(a) && frustum.contains_world_point(b)
                });
                if all_verts_inside && all_edges_inside {
                    selected.push(item.entity_id);
                }
            }
            MarqueeMode::Crossing => {
                // (a) Any non-clipped vertex inside marquee frustum.
                let any_vert_inside = visible_verts
                    .iter()
                    .any(|&v| frustum.contains_world_point(v));
                if any_vert_inside {
                    selected.push(item.entity_id);
                    continue;
                }
                // (b) Any section-clipped edge passes Cyrus-Beck [t_min <= t_max].
                let any_edge_crosses = clipped_edges
                    .iter()
                    .any(|&(a, b)| cyrus_beck_frustum_f64(a, b, &frustum).is_some());
                if any_edge_crosses {
                    selected.push(item.entity_id);
                    continue;
                }
                // (c) Any of the 4 marquee corner rays hits a non-clipped triangle of this entity
                //     (handles large faces enclosing a small marquee with 0 verts/edges inside!).
                local_clips.clear();
                for pl in query.clip_planes {
                    local_clips.push(pl.to_body_local(&item.transform_f64));
                }
                let any_corner_hit = corner_rays.iter().any(|&(ray, t_max)| {
                    let lo = item.inv_transform_f64.transform_point3(ray.origin);
                    let ld = item.inv_transform_f64.transform_vector3(ray.direction);
                    body.bvh
                        .raycast_local(lo, ld, t_max, &local_clips)
                        .is_some()
                });
                if any_corner_hit {
                    selected.push(item.entity_id);
                }
            }
        }
    }

    selected
}
