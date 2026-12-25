//! Merged per-chunk vertex/index GPU buffer pool (`ChunkVboPool`), sector-local `InstanceData`,
//! `1.5x` buffer growth, `Arc::ptr_eq` chunk caching, and `!supports_base_vertex` slice rebind.

use std::collections::HashMap;
use std::sync::{Arc, Weak};

use bytemuck::{Pod, Zeroable};
use glam::{DAffine3, Mat3, Vec3};
use graphics_core::caps::{DeviceCaps, DrawOffsetPolicy};
use graphics_core::rte::SectorOrigin64;
use graphics_core::wgpu;
use tricore_types::{EdgeSpan, FaceFlags, FaceTessChunk, SubElementId};

use super::arena::{DeferredDropQueue, MeshId, SlotMap};

/// WebGL2-safe 36-byte mesh vertex carrying flat per-vertex `sub_local` (zero `@builtin(primitive_index)`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct MeshVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub sub_local: u32,
}

const _: () = assert!(std::mem::size_of::<MeshVertex>() == 36);

impl MeshVertex {
    pub const STRIDE: u64 = std::mem::size_of::<Self>() as u64;

    pub const ATTRIBS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32x3,
        2 => Float32x2,
        3 => Uint32,
    ];

    #[must_use]
    pub fn buffer_layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: Self::STRIDE,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRIBS,
        }
    }
}

/// Bitflag indicating this instance has a mirrored transform (`det < 0.0`, routed to `FrontFace::Cw`).
pub const INSTANCE_FLAG_MIRRORED: u32 = 1 << 0;
/// Bitflag indicating this instance uses translucent shading.
pub const INSTANCE_FLAG_TRANSLUCENT: u32 = 1 << 1;
/// Bitflag indicating this instance is hidden.
pub const INSTANCE_FLAG_HIDDEN: u32 = 1 << 2;

/// Sector-local 128-byte GPU instance record (`<= 255 B` WebGL2 VB stride limit; 8 attributes).
///
/// Uploaded once when an instance is created or mutated — NEVER re-uploaded during camera orbit.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct InstanceData {
    pub model_0: [f32; 4],
    pub model_1: [f32; 4],
    pub model_2: [f32; 4],
    pub model_3: [f32; 4],
    pub normal_0: [f32; 4],
    pub normal_1: [f32; 4],
    pub normal_2: [f32; 4],
    /// `[sector_idx, instance_flags, instance_slot, material_idx]`
    pub meta: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<InstanceData>() == 128);

impl InstanceData {
    pub const STRIDE: u64 = std::mem::size_of::<Self>() as u64;

    pub const ATTRIBS: [wgpu::VertexAttribute; 8] = wgpu::vertex_attr_array![
        4 => Float32x4,
        5 => Float32x4,
        6 => Float32x4,
        7 => Float32x4,
        8 => Float32x4,
        9 => Float32x4,
        10 => Float32x4,
        11 => Uint32x4,
    ];

    #[must_use]
    pub fn buffer_layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: Self::STRIDE,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &Self::ATTRIBS,
        }
    }

    /// Builds a sector-local `InstanceData` from an `f64` world transform, precomputed `f64`
    /// inverse-transpose normal matrix, and owning [`SectorOrigin64`].
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn from_world_f64(
        world_transform: DAffine3,
        normal_matrix: Mat3,
        sector_origin: SectorOrigin64,
        sector_idx: u32,
        instance_flags: u32,
        instance_slot: u32,
        material_idx: u32,
    ) -> Self {
        let local_t: Vec3 = sector_origin.world_to_local_f32(world_transform.translation);
        let c0 = world_transform.matrix3.x_axis.as_vec3();
        let c1 = world_transform.matrix3.y_axis.as_vec3();
        let c2 = world_transform.matrix3.z_axis.as_vec3();
        let n0 = normal_matrix.x_axis;
        let n1 = normal_matrix.y_axis;
        let n2 = normal_matrix.z_axis;
        Self {
            model_0: [c0.x, c0.y, c0.z, 0.0],
            model_1: [c1.x, c1.y, c1.z, 0.0],
            model_2: [c2.x, c2.y, c2.z, 0.0],
            model_3: [local_t.x, local_t.y, local_t.z, 1.0],
            normal_0: [n0.x, n0.y, n0.z, 0.0],
            normal_1: [n1.x, n1.y, n1.z, 0.0],
            normal_2: [n2.x, n2.y, n2.z, 0.0],
            meta: [sector_idx, instance_flags, instance_slot, material_idx],
        }
    }
}

/// Per-frame GPU upload counters used to prove zero VBO/instance uploads during camera orbit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UploadMetrics {
    pub vertex_bytes_uploaded: u64,
    pub index_bytes_uploaded: u64,
    pub instance_bytes_uploaded: u64,
    pub uniform_bytes_uploaded: u64,
}

impl UploadMetrics {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.vertex_bytes_uploaded
            + self.index_bytes_uploaded
            + self.instance_bytes_uploaded
            + self.uniform_bytes_uploaded
    }
}

/// Pooled face span descriptor referencing merged index ranges in [`ChunkVboPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PooledFaceSpan {
    pub sub_id: SubElementId,
    pub sub_local: u32,
    pub first_index: u32,
    pub index_count: u32,
    pub material_slot: u32,
    pub shell_idx: u16,
    pub flags: FaceFlags,
}

/// Allocation metadata for a pooled mesh inside [`ChunkVboPool`].
#[derive(Clone, Debug)]
pub struct ChunkAllocation {
    pub vertex_offset: u32,
    pub vertex_count: u32,
    pub index_offset: u32,
    pub index_count: u32,
    pub local_centroid: [f32; 3],
    pub face_spans: Vec<PooledFaceSpan>,
    pub edge_spans: Vec<EdgeSpan>,
}

/// Computes the local-space AABB midpoint centroid of `vertices` (`[0, 0, 0]` when empty).
#[must_use]
pub fn compute_local_centroid(vertices: &[MeshVertex]) -> [f32; 3] {
    if vertices.is_empty() {
        return [0.0; 3];
    }
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for v in vertices {
        for axis in 0..3 {
            let p = v.position[axis];
            if p < min[axis] {
                min[axis] = p;
            }
            if p > max[axis] {
                max[axis] = p;
            }
        }
    }
    [
        0.5 * (min[0] + max[0]),
        0.5 * (min[1] + max[1]),
        0.5 * (min[2] + max[2]),
    ]
}

struct CachedChunkEntry {
    weak: Weak<FaceTessChunk>,
    revision: u64,
    vertex_offset: u32,
    vertex_count: u32,
    index_offset: u32,
    index_count: u32,
    local_centroid: [f32; 3],
}

/// Merged per-chunk vertex/index GPU buffer pool with `1.5x` growth and `Arc::ptr_eq` caching.
pub struct ChunkVboPool {
    cpu_vertices: Vec<MeshVertex>,
    cpu_indices: Vec<u32>,
    gpu_vertex_buf: Option<wgpu::Buffer>,
    gpu_index_buf: Option<wgpu::Buffer>,
    gpu_vertex_capacity: usize,
    gpu_index_capacity: usize,
    uploaded_vertex_count: usize,
    uploaded_index_count: usize,
    allocations: SlotMap<MeshId, ChunkAllocation>,
    chunk_cache: HashMap<usize, CachedChunkEntry>,
}

impl Default for ChunkVboPool {
    fn default() -> Self {
        Self::new()
    }
}

impl ChunkVboPool {
    #[must_use]
    pub fn new() -> Self {
        Self {
            cpu_vertices: Vec::new(),
            cpu_indices: Vec::new(),
            gpu_vertex_buf: None,
            gpu_index_buf: None,
            gpu_vertex_capacity: 0,
            gpu_index_capacity: 0,
            uploaded_vertex_count: 0,
            uploaded_index_count: 0,
            allocations: SlotMap::new(),
            chunk_cache: HashMap::new(),
        }
    }

    #[must_use]
    pub fn get(&self, id: MeshId) -> Option<&ChunkAllocation> {
        self.allocations.get(id)
    }

    #[must_use]
    pub fn mesh_count(&self) -> usize {
        self.allocations.len()
    }

    #[must_use]
    pub fn total_vertices(&self) -> usize {
        self.cpu_vertices.len()
    }

    #[must_use]
    pub fn total_indices(&self) -> usize {
        self.cpu_indices.len()
    }

    #[must_use]
    pub fn vertex_buffer(&self) -> Option<&wgpu::Buffer> {
        self.gpu_vertex_buf.as_ref()
    }

    #[must_use]
    pub fn index_buffer(&self) -> Option<&wgpu::Buffer> {
        self.gpu_index_buf.as_ref()
    }

    /// Removes a mesh handle from the generational arena (stale lookups safely return `None`).
    pub fn remove(&mut self, id: MeshId) -> Option<ChunkAllocation> {
        self.allocations.remove(id)
    }

    /// Appends raw vertices and indices (indices relative to `0..vertices.len()`) into the merged
    /// pool and returns a generational [`MeshId`].
    pub fn insert_raw(
        &mut self,
        vertices: &[MeshVertex],
        indices: &[u32],
        face_spans: Vec<PooledFaceSpan>,
        edge_spans: Vec<EdgeSpan>,
    ) -> MeshId {
        let vertex_offset = self.cpu_vertices.len() as u32;
        let index_offset = self.cpu_indices.len() as u32;
        self.cpu_vertices.extend_from_slice(vertices);
        self.cpu_indices.extend_from_slice(indices);
        let alloc = ChunkAllocation {
            vertex_offset,
            vertex_count: vertices.len() as u32,
            index_offset,
            index_count: indices.len() as u32,
            local_centroid: compute_local_centroid(vertices),
            face_spans,
            edge_spans,
        };
        self.allocations.insert(alloc)
    }

    /// Looks up a previously cached `Arc<FaceTessChunk>` via `Arc::ptr_eq` and matching revision.
    #[must_use]
    pub fn lookup_cached_chunk(
        &self,
        chunk: &Arc<FaceTessChunk>,
    ) -> Option<(u32, u32, u32, u32, [f32; 3])> {
        let key = Arc::as_ptr(chunk) as usize;
        let entry = self.chunk_cache.get(&key)?;
        let strong = entry.weak.upgrade()?;
        if Arc::ptr_eq(&strong, chunk) && entry.revision == chunk.revision {
            Some((
                entry.vertex_offset,
                entry.vertex_count,
                entry.index_offset,
                entry.index_count,
                entry.local_centroid,
            ))
        } else {
            None
        }
    }

    /// Appends vertices & indices for `chunk` and records an `Arc::ptr_eq` cache entry.
    pub fn cache_chunk_append(
        &mut self,
        chunk: &Arc<FaceTessChunk>,
        vertices: &[MeshVertex],
        indices: &[u32],
    ) -> (u32, u32, u32, u32, [f32; 3]) {
        let vertex_offset = self.cpu_vertices.len() as u32;
        let index_offset = self.cpu_indices.len() as u32;
        self.cpu_vertices.extend_from_slice(vertices);
        self.cpu_indices.extend_from_slice(indices);
        let vertex_count = vertices.len() as u32;
        let index_count = indices.len() as u32;
        let local_centroid = compute_local_centroid(vertices);
        self.chunk_cache.insert(
            Arc::as_ptr(chunk) as usize,
            CachedChunkEntry {
                weak: Arc::downgrade(chunk),
                revision: chunk.revision,
                vertex_offset,
                vertex_count,
                index_offset,
                index_count,
                local_centroid,
            },
        );
        (
            vertex_offset,
            vertex_count,
            index_offset,
            index_count,
            local_centroid,
        )
    }

    /// Registers a [`ChunkAllocation`] whose geometry was already appended or reused from cache.
    pub fn register_allocation(&mut self, alloc: ChunkAllocation) -> MeshId {
        self.allocations.insert(alloc)
    }

    /// Uploads only newly appended vertices/indices to GPU buffers (`1.5x` growth on overflow).
    ///
    /// Does zero work and uploads 0 bytes when no geometry was appended since the previous frame.
    pub fn sync_gpu(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        drop_queue: &mut DeferredDropQueue,
        metrics: &mut UploadMetrics,
    ) {
        if self.cpu_vertices.len() > self.uploaded_vertex_count {
            let needed = self.cpu_vertices.len();
            if self.gpu_vertex_buf.is_none() || needed > self.gpu_vertex_capacity {
                let new_cap = grow_capacity_1_5x(self.gpu_vertex_capacity, needed.max(256));
                let new_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("tricore_chunk_vbo_pool"),
                    size: (new_cap as u64) * MeshVertex::STRIDE,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                if let Some(old) = self.gpu_vertex_buf.replace(new_buf) {
                    drop_queue.push_buffer(old);
                }
                self.gpu_vertex_capacity = new_cap;
                self.uploaded_vertex_count = 0;
            }
            if let Some(buf) = &self.gpu_vertex_buf {
                let slice = &self.cpu_vertices[self.uploaded_vertex_count..];
                let bytes = bytemuck::cast_slice(slice);
                let offset = (self.uploaded_vertex_count as u64) * MeshVertex::STRIDE;
                queue.write_buffer(buf, offset, bytes);
                metrics.vertex_bytes_uploaded += bytes.len() as u64;
                self.uploaded_vertex_count = self.cpu_vertices.len();
            }
        }

        if self.cpu_indices.len() > self.uploaded_index_count {
            let needed = self.cpu_indices.len();
            if self.gpu_index_buf.is_none() || needed > self.gpu_index_capacity {
                let new_cap = grow_capacity_1_5x(self.gpu_index_capacity, needed.max(512));
                let new_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("tricore_chunk_ibo_pool"),
                    size: (new_cap as u64) * (std::mem::size_of::<u32>() as u64),
                    usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                if let Some(old) = self.gpu_index_buf.replace(new_buf) {
                    drop_queue.push_buffer(old);
                }
                self.gpu_index_capacity = new_cap;
                self.uploaded_index_count = 0;
            }
            if let Some(buf) = &self.gpu_index_buf {
                let slice = &self.cpu_indices[self.uploaded_index_count..];
                let bytes = bytemuck::cast_slice(slice);
                let offset =
                    (self.uploaded_index_count as u64) * (std::mem::size_of::<u32>() as u64);
                queue.write_buffer(buf, offset, bytes);
                metrics.index_bytes_uploaded += bytes.len() as u64;
                self.uploaded_index_count = self.cpu_indices.len();
            }
        }
    }

    /// Binds vertex, instance, and index buffers honoring [`DrawOffsetPolicy`] (`!supports_base_vertex`
    /// rebinds VB0 at byte offset `vertex_offset * stride` with `base_vertex = 0`;
    /// `!use_indirect_first_instance` rebinds VB1 at `first_instance * stride` with `0..instance_count`)
    /// and emits `draw_indexed`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_indexed_instanced<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        policy: DrawOffsetPolicy,
        instance_buf: &'a wgpu::Buffer,
        alloc: &ChunkAllocation,
        first_instance: u32,
        instance_count: u32,
    ) {
        if alloc.index_count == 0 || instance_count == 0 {
            return;
        }
        let (Some(vbo), Some(ibo)) = (&self.gpu_vertex_buf, &self.gpu_index_buf) else {
            return;
        };

        let base_vertex = if policy.use_base_vertex {
            pass.set_vertex_buffer(0, vbo.slice(..));
            alloc.vertex_offset as i32
        } else {
            let byte_offset = (alloc.vertex_offset as u64) * MeshVertex::STRIDE;
            pass.set_vertex_buffer(0, vbo.slice(byte_offset..));
            0
        };

        let instances = if policy.use_indirect_first_instance {
            pass.set_vertex_buffer(1, instance_buf.slice(..));
            first_instance..(first_instance + instance_count)
        } else {
            let byte_offset = (first_instance as u64) * InstanceData::STRIDE;
            pass.set_vertex_buffer(1, instance_buf.slice(byte_offset..));
            0..instance_count
        };

        pass.set_index_buffer(ibo.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(
            alloc.index_offset..(alloc.index_offset + alloc.index_count),
            base_vertex,
            instances,
        );
    }

    /// Convenience helper resolving [`DrawOffsetPolicy`] directly from [`DeviceCaps`].
    #[allow(clippy::too_many_arguments)]
    pub fn draw_indexed_with_caps<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        caps: &DeviceCaps,
        instance_buf: &'a wgpu::Buffer,
        alloc: &ChunkAllocation,
        first_instance: u32,
        instance_count: u32,
    ) {
        self.draw_indexed_instanced(
            pass,
            caps.draw_offset_policy(),
            instance_buf,
            alloc,
            first_instance,
            instance_count,
        );
    }
}

#[inline]
pub(crate) fn grow_capacity_1_5x(current: usize, needed: usize) -> usize {
    let mut cap = current.max(16);
    while cap < needed {
        cap = cap.saturating_add((cap / 2).max(16));
    }
    cap
}
