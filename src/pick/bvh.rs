//! Compact 64-byte `BvhNode64` 8-bin Surface Area Heuristic (SAH) Flat BVH in pure `f64`
//! (`glam 0.29` only, zero `unsafe`, zero `parry3d-f64`).
//!
//! Built once per geometric body in body-local `f64` space (zero per-instance BVH duplication).
//! Rays are transformed by inverse `DAffine3` without renormalizing `dir` so `t` stays in world
//! distance units, and every ray-triangle intersection point `p_hit` is tested directly against
//! body-local clip planes to cleanly handle triangles straddling a section plane.

use glam::DVec3;
use tricore_types::{Aabb3, DisplayBodyBatch, FaceFlags, SubElementId};

use super::ClipPlane64;

const NUM_BINS: usize = 8;
const MAX_LEAF_TRIS: usize = 4;
const TRAVERSAL_COST: f64 = 1.0;
const INTERSECT_COST: f64 = 1.5;

/// Single cache-line (64-byte exact) `f64` flat BVH node.
///
/// When `count > 0`, this node is a leaf indexing `triangles[left_or_first .. left_or_first + count]`.
/// When `count == 0`, this node is internal with left child `left_or_first` and right child `left_or_first + 1`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BvhNode64 {
    pub min: [f64; 3],
    pub max: [f64; 3],
    pub left_or_first: u32,
    pub count: u32,
    pub axis: u32,
    pub _pad: u32,
}

const _: () = assert!(std::mem::size_of::<BvhNode64>() == 64);

impl BvhNode64 {
    #[inline]
    #[must_use]
    pub const fn is_leaf(&self) -> bool {
        self.count > 0
    }

    #[inline]
    #[must_use]
    pub fn aabb(&self) -> Aabb3 {
        Aabb3 {
            min: self.min,
            max: self.max,
        }
    }
}

/// Body-local `f64` triangle record stored in [`BodyBvh64`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyTriangle {
    pub v0: DVec3,
    pub v1: DVec3,
    pub v2: DVec3,
    pub sub_local: u32,
    pub sub_id: SubElementId,
    pub face_flags: FaceFlags,
}

impl BodyTriangle {
    #[inline]
    #[must_use]
    pub fn centroid(&self) -> DVec3 {
        (self.v0 + self.v1 + self.v2) * (1.0 / 3.0)
    }

    #[inline]
    #[must_use]
    pub fn bounds(&self) -> Aabb3 {
        let min = self.v0.min(self.v1).min(self.v2);
        let max = self.v0.max(self.v1).max(self.v2);
        Aabb3::new(min.to_array(), max.to_array())
    }
}

/// Closest non-clipped triangle hit in body-local space (with `t` in world ray units when the
/// local ray direction was NOT renormalized).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalTriHit {
    pub t: f64,
    pub local_pos: DVec3,
    pub sub_local: u32,
    pub sub_id: SubElementId,
    pub tri_index: u32,
}

/// Flat 8-bin SAH `f64` BVH over a single body's local triangles.
#[derive(Clone, Debug)]
pub struct BodyBvh64 {
    nodes: Vec<BvhNode64>,
    triangles: Vec<BodyTriangle>,
    bounds: Aabb3,
}

impl BodyBvh64 {
    /// Builds an 8-bin SAH BVH directly from a validated [`DisplayBodyBatch`].
    #[must_use]
    pub fn from_display_body_batch(batch: &DisplayBodyBatch) -> Self {
        let mut tris = Vec::new();
        for span in &batch.face_spans {
            if span.flags.contains(FaceFlags::HIDDEN) {
                continue;
            }
            let Some(chunk) = batch.face_chunks.get(span.chunk_idx as usize) else {
                continue;
            };
            let start = span.first_index as usize;
            let end = (start + span.index_count as usize).min(chunk.indices.len());
            for tri in chunk.indices[start..end].as_chunks::<3>().0 {
                let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                if i0 < chunk.positions_f64.len()
                    && i1 < chunk.positions_f64.len()
                    && i2 < chunk.positions_f64.len()
                {
                    tris.push(BodyTriangle {
                        v0: DVec3::from_array(chunk.positions_f64[i0]),
                        v1: DVec3::from_array(chunk.positions_f64[i1]),
                        v2: DVec3::from_array(chunk.positions_f64[i2]),
                        sub_local: span.sub_local,
                        sub_id: span.sub_id,
                        face_flags: span.flags,
                    });
                }
            }
        }
        Self::build(tris)
    }

    /// Builds a flat 8-bin SAH `f64` BVH from `triangles`.
    #[must_use]
    pub fn build(mut triangles: Vec<BodyTriangle>) -> Self {
        if triangles.is_empty() {
            return Self {
                nodes: Vec::new(),
                triangles,
                bounds: Aabb3::EMPTY,
            };
        }

        let mut nodes = Vec::with_capacity(triangles.len() * 2);
        let root_bounds = compute_range_bounds(&triangles);
        nodes.push(BvhNode64 {
            min: root_bounds.min,
            max: root_bounds.max,
            left_or_first: 0,
            count: triangles.len() as u32,
            axis: 0,
            _pad: 0,
        });

        subdivide(&mut nodes, &mut triangles, 0);

        Self {
            nodes,
            triangles,
            bounds: root_bounds,
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.triangles.is_empty()
    }

    #[must_use]
    pub fn bounds(&self) -> Aabb3 {
        self.bounds
    }

    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }

    #[must_use]
    pub fn triangles(&self) -> &[BodyTriangle] {
        &self.triangles
    }

    /// Casts a body-local ray `(local_origin, local_dir)` up to `t_max`, testing every candidate
    /// intersection point `p_hit = local_origin + local_dir * t` against `local_clip_planes`
    /// BEFORE updating `t_best`.
    #[must_use]
    pub fn raycast_local(
        &self,
        local_origin: DVec3,
        local_dir: DVec3,
        t_max: f64,
        local_clip_planes: &[ClipPlane64],
    ) -> Option<LocalTriHit> {
        if self.nodes.is_empty() || t_max.is_nan() || t_max <= 0.0 {
            return None;
        }

        let inv_dir = DVec3::new(
            safe_inv(local_dir.x),
            safe_inv(local_dir.y),
            safe_inv(local_dir.z),
        );

        let mut best_t = t_max;
        let mut best_hit: Option<LocalTriHit> = None;

        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        if ray_aabb_slab(local_origin, inv_dir, &self.nodes[0], best_t).is_some() {
            stack[sp] = 0;
            sp += 1;
        }

        while sp > 0 {
            sp -= 1;
            let node_idx = stack[sp] as usize;
            let node = self.nodes[node_idx];

            if node.is_leaf() {
                let first = node.left_or_first as usize;
                let end = first + node.count as usize;
                for (offset, tri) in self.triangles[first..end].iter().enumerate() {
                    if let Some(t) = moller_trumbore_f64(local_origin, local_dir, tri, best_t) {
                        let p_hit = local_origin + local_dir * t;
                        if local_clip_planes
                            .iter()
                            .all(|pl| pl.keeps_point(p_hit, 1e-12))
                        {
                            best_t = t;
                            best_hit = Some(LocalTriHit {
                                t,
                                local_pos: p_hit,
                                sub_local: tri.sub_local,
                                sub_id: tri.sub_id,
                                tri_index: (first + offset) as u32,
                            });
                        }
                    }
                }
            } else {
                let left_idx = node.left_or_first as usize;
                let right_idx = left_idx + 1;
                let t_left = ray_aabb_slab(local_origin, inv_dir, &self.nodes[left_idx], best_t);
                let t_right = ray_aabb_slab(local_origin, inv_dir, &self.nodes[right_idx], best_t);

                match (t_left, t_right) {
                    (Some(tl), Some(tr)) => {
                        // Push farther child first so nearer child is popped first.
                        let (near_idx, far_idx) = if tl <= tr {
                            (left_idx as u32, right_idx as u32)
                        } else {
                            (right_idx as u32, left_idx as u32)
                        };
                        if sp + 2 <= stack.len() {
                            stack[sp] = far_idx;
                            stack[sp + 1] = near_idx;
                            sp += 2;
                        }
                    }
                    (Some(_), None) => {
                        if sp < stack.len() {
                            stack[sp] = left_idx as u32;
                            sp += 1;
                        }
                    }
                    (None, Some(_)) => {
                        if sp < stack.len() {
                            stack[sp] = right_idx as u32;
                            sp += 1;
                        }
                    }
                    (None, None) => {}
                }
            }
        }

        best_hit
    }
}

#[derive(Clone, Copy)]
struct SahBin {
    bounds: Aabb3,
    count: usize,
}

impl Default for SahBin {
    fn default() -> Self {
        Self {
            bounds: Aabb3::EMPTY,
            count: 0,
        }
    }
}

fn subdivide(nodes: &mut Vec<BvhNode64>, tris: &mut [BodyTriangle], node_idx: usize) {
    let first = nodes[node_idx].left_or_first as usize;
    let count = nodes[node_idx].count as usize;
    if count <= MAX_LEAF_TRIS {
        return;
    }

    let slice = &mut tris[first..first + count];
    let parent_area = surface_area(&nodes[node_idx].aabb());
    if parent_area <= 1e-24 {
        return;
    }

    let mut centroid_bounds = Aabb3::EMPTY;
    for t in slice.iter() {
        centroid_bounds.expand_point(t.centroid().to_array());
    }

    let leaf_cost = INTERSECT_COST * (count as f64);
    let mut best_cost = leaf_cost;
    let mut best_axis = 0usize;
    let mut best_split_pos = 0.0_f64;

    for axis in 0..3 {
        let c_min = centroid_bounds.min[axis];
        let c_max = centroid_bounds.max[axis];
        let extent = c_max - c_min;
        if extent <= 1e-18 {
            continue;
        }

        let mut bins = [SahBin::default(); NUM_BINS];
        let scale = (NUM_BINS as f64) / extent;
        for t in slice.iter() {
            let c = t.centroid()[axis];
            let bin_idx = (((c - c_min) * scale) as usize).min(NUM_BINS - 1);
            bins[bin_idx].count += 1;
            bins[bin_idx].bounds = bins[bin_idx].bounds.union(&t.bounds());
        }

        let mut left_area = [0.0_f64; NUM_BINS - 1];
        let mut left_count = [0usize; NUM_BINS - 1];
        let mut acc_bounds = Aabb3::EMPTY;
        let mut acc_count = 0usize;
        for i in 0..(NUM_BINS - 1) {
            acc_count += bins[i].count;
            acc_bounds = acc_bounds.union(&bins[i].bounds);
            left_count[i] = acc_count;
            left_area[i] = surface_area(&acc_bounds);
        }

        let mut right_bounds = Aabb3::EMPTY;
        let mut right_count = 0usize;
        for i in (0..(NUM_BINS - 1)).rev() {
            right_count += bins[i + 1].count;
            right_bounds = right_bounds.union(&bins[i + 1].bounds);
            if left_count[i] == 0 || right_count == 0 {
                continue;
            }
            let cost = TRAVERSAL_COST
                + INTERSECT_COST
                    * (left_area[i] * (left_count[i] as f64)
                        + surface_area(&right_bounds) * (right_count as f64))
                    / parent_area;
            if cost < best_cost {
                best_cost = cost;
                best_axis = axis;
                best_split_pos = c_min + extent * ((i + 1) as f64) / (NUM_BINS as f64);
            }
        }
    }

    if best_cost >= leaf_cost {
        return;
    }

    let mut i = 0usize;
    let mut j = slice.len();
    while i < j {
        if slice[i].centroid()[best_axis] < best_split_pos {
            i += 1;
        } else {
            j -= 1;
            slice.swap(i, j);
        }
    }
    let left_len = i;
    if left_len == 0 || left_len == count {
        return;
    }

    let left_bounds = compute_range_bounds(&slice[..left_len]);
    let right_bounds = compute_range_bounds(&slice[left_len..]);
    let left_child_idx = nodes.len() as u32;

    nodes[node_idx].left_or_first = left_child_idx;
    nodes[node_idx].count = 0;
    nodes[node_idx].axis = best_axis as u32;

    nodes.push(BvhNode64 {
        min: left_bounds.min,
        max: left_bounds.max,
        left_or_first: first as u32,
        count: left_len as u32,
        axis: 0,
        _pad: 0,
    });
    nodes.push(BvhNode64 {
        min: right_bounds.min,
        max: right_bounds.max,
        left_or_first: (first + left_len) as u32,
        count: (count - left_len) as u32,
        axis: 0,
        _pad: 0,
    });

    subdivide(nodes, tris, left_child_idx as usize);
    subdivide(nodes, tris, (left_child_idx + 1) as usize);
}

#[inline]
fn compute_range_bounds(tris: &[BodyTriangle]) -> Aabb3 {
    let mut acc = Aabb3::EMPTY;
    for t in tris {
        acc = acc.union(&t.bounds());
    }
    acc
}

#[inline]
fn surface_area(aabb: &Aabb3) -> f64 {
    if aabb.is_empty() {
        return 0.0;
    }
    let e = aabb.extent();
    2.0 * (e[0] * e[1] + e[1] * e[2] + e[2] * e[0])
}

#[inline]
fn safe_inv(v: f64) -> f64 {
    if v.abs() > 1e-30 {
        1.0 / v
    } else if v.is_sign_negative() {
        -1e30
    } else {
        1e30
    }
}

#[inline]
fn ray_aabb_slab(origin: DVec3, inv_dir: DVec3, node: &BvhNode64, t_max: f64) -> Option<f64> {
    let tx1 = (node.min[0] - origin.x) * inv_dir.x;
    let tx2 = (node.max[0] - origin.x) * inv_dir.x;
    let mut tmin = tx1.min(tx2);
    let mut tmax = tx1.max(tx2);

    let ty1 = (node.min[1] - origin.y) * inv_dir.y;
    let ty2 = (node.max[1] - origin.y) * inv_dir.y;
    tmin = tmin.max(ty1.min(ty2));
    tmax = tmax.min(ty1.max(ty2));

    let tz1 = (node.min[2] - origin.z) * inv_dir.z;
    let tz2 = (node.max[2] - origin.z) * inv_dir.z;
    tmin = tmin.max(tz1.min(tz2));
    tmax = tmax.min(tz1.max(tz2));

    if tmax >= tmin.max(0.0) && tmin < t_max {
        Some(tmin.max(0.0))
    } else {
        None
    }
}

/// Double-sided Möller-Trumbore `f64` ray-triangle intersection returning `t` in `[0, t_max)`.
#[inline]
fn moller_trumbore_f64(origin: DVec3, dir: DVec3, tri: &BodyTriangle, t_max: f64) -> Option<f64> {
    let e1 = tri.v1 - tri.v0;
    let e2 = tri.v2 - tri.v0;
    let pvec = dir.cross(e2);
    let det = e1.dot(pvec);
    if det.abs() <= 1e-18 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = origin - tri.v0;
    let u = tvec.dot(pvec) * inv_det;
    if !(-1e-12..=1.0 + 1e-12).contains(&u) {
        return None;
    }
    let qvec = tvec.cross(e1);
    let v = dir.dot(qvec) * inv_det;
    if v < -1e-12 || (u + v) > 1.0 + 1e-12 {
        return None;
    }
    let t = e2.dot(qvec) * inv_det;
    if t >= 0.0 && t < t_max { Some(t) } else { None }
}
