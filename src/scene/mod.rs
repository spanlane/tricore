//! Retained zero-ECS 3D scene arena combining generational handles, dirty-tree `f64` transforms,
//! two-level sector RTE, merged chunk VBOs, and static mirrored/translucent instance batches.

pub mod arena;
pub mod batch_ingest;
pub mod chunk_pool;
pub mod transform;

use std::collections::HashMap;

use glam::{DAffine3, DVec3};
use graphics_core::rte::{
    MAX_UNIFORM_SECTORS, SectorCoord, SectorOffsetUniform, SectorOrigin64, rebase_clip_plane_rte,
};
use graphics_core::wgpu;
use tricore_types::EntityId;

pub use arena::{
    CameraId, DeferredDropQueue, InstanceBatchId, LightId, MaterialId, MeshId, NodeId,
    SceneSendSync, SectorId, SlotKey, SlotMap,
};
pub use batch_ingest::{IngestedBody, ingest_display_body_batch, ingest_mesh3d};
pub use chunk_pool::{
    ChunkAllocation, ChunkVboPool, INSTANCE_FLAG_HIDDEN, INSTANCE_FLAG_MIRRORED,
    INSTANCE_FLAG_TRANSLUCENT, InstanceData, MeshVertex, PooledFaceSpan, UploadMetrics,
};
pub use transform::{SceneNode, TransformTree};

use crate::camera::Camera3D64;
use crate::pbr::lights::SceneLight;
use crate::pbr::material::StandardMaterial;
use crate::pick::ClipPlane64;

/// Maximum number of active RTE section clip planes in [`ClipPlanesUniform`].
pub const MAX_CLIP_PLANES: usize = 256;

/// WebGL2-safe `4_112 B` uniform buffer holding up to 256 RTE-rebased section clip planes.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ClipPlanesUniform {
    pub count: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
    pub planes: [[f32; 4]; MAX_CLIP_PLANES],
}

const _: () = assert!(std::mem::size_of::<ClipPlanesUniform>() == 4112);

impl Default for ClipPlanesUniform {
    fn default() -> Self {
        Self::new()
    }
}

impl ClipPlanesUniform {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            count: 0,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
            planes: [[0.0; 4]; MAX_CLIP_PLANES],
        }
    }

    /// Rebases `world_planes` (`n · p_world + d >= 0`) into RTE space around `rte_origin`.
    #[must_use]
    pub fn from_world_planes(world_planes: &[ClipPlane64], rte_origin: DVec3) -> Self {
        let mut out = Self::new();
        let n = world_planes.len().min(MAX_CLIP_PLANES);
        out.count = n as u32;
        for (dst, src) in out.planes.iter_mut().take(n).zip(world_planes.iter()) {
            *dst = rebase_clip_plane_rte(src.normal, src.d, rte_origin);
        }
        out
    }
}

/// Active spatial sector slot mapping `SectorCoord -> uniform_slot (0..255)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SectorRecord {
    pub coord: SectorCoord,
    pub origin: SectorOrigin64,
    pub uniform_slot: u32,
}

/// One placed renderable instance referencing a pooled [`MeshId`], [`MaterialId`], and [`NodeId`].
#[derive(Clone, Copy, Debug)]
pub struct SceneInstance {
    pub entity_id: EntityId,
    pub mesh_id: MeshId,
    pub material_id: MaterialId,
    pub node_id: NodeId,
    pub instance_slot: u32,
    pub translucent: bool,
    pub hidden: bool,
    pub mirrored: bool,
    pub sector_idx: u32,
    pub synced_world_rev: u64,
}

/// Contiguous draw batch slicing the static GPU instance buffer by `(mesh_id, material_id, translucent, mirrored)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrawBatchRange {
    pub mesh_id: MeshId,
    pub material_id: MaterialId,
    pub translucent: bool,
    pub mirrored: bool,
    pub first_instance: u32,
    pub instance_count: u32,
}

/// Retained 3D scene world owning generational arenas, dirty-tree `f64` transforms, merged chunk
/// VBOs, static sector-local instance buffers (0 bytes re-uploaded on camera orbit), and lights.
pub struct SceneWorld {
    pub transforms: TransformTree,
    pub chunks: ChunkVboPool,
    pub materials: SlotMap<MaterialId, StandardMaterial>,
    pub lights: SlotMap<LightId, SceneLight>,
    pub cameras: SlotMap<CameraId, Camera3D64>,
    pub sectors: SlotMap<SectorId, SectorRecord>,
    sector_lookup: HashMap<SectorCoord, SectorId>,
    instances: SlotMap<InstanceBatchId, SceneInstance>,
    next_instance_slot: u32,

    // Static GPU instance buffer (rebuilt ONLY when instances are added/removed/transformed)
    cpu_instances: Vec<InstanceData>,
    draw_batches: Vec<DrawBatchRange>,
    gpu_instance_buf: Option<wgpu::Buffer>,
    gpu_instance_capacity: usize,
    instances_dirty: bool,

    pub clip_planes: Vec<ClipPlane64>,
    pub scene_revision: u64,
    pub upload_metrics: UploadMetrics,
    pub drop_queue: DeferredDropQueue,
}

impl Default for SceneWorld {
    fn default() -> Self {
        Self::new()
    }
}

impl SceneWorld {
    #[must_use]
    pub fn new() -> Self {
        Self {
            transforms: TransformTree::new(),
            chunks: ChunkVboPool::new(),
            materials: SlotMap::new(),
            lights: SlotMap::new(),
            cameras: SlotMap::new(),
            sectors: SlotMap::new(),
            sector_lookup: HashMap::new(),
            instances: SlotMap::new(),
            next_instance_slot: 1, // 0 is reserved for sky in GPU ID picking
            cpu_instances: Vec::new(),
            draw_batches: Vec::new(),
            gpu_instance_buf: None,
            gpu_instance_capacity: 0,
            instances_dirty: false,
            clip_planes: Vec::new(),
            scene_revision: 1,
            upload_metrics: UploadMetrics::default(),
            drop_queue: DeferredDropQueue::new(),
        }
    }

    /// Registers or returns the active [`SectorId`] for `coord`.
    pub fn ensure_sector(&mut self, coord: SectorCoord) -> SectorId {
        if let Some(&id) = self.sector_lookup.get(&coord) {
            return id;
        }
        let uniform_slot = (self.sectors.len() % MAX_UNIFORM_SECTORS) as u32;
        let id = self.sectors.insert(SectorRecord {
            coord,
            origin: coord.origin(),
            uniform_slot,
        });
        self.sector_lookup.insert(coord, id);
        id
    }

    /// Builds the per-frame `4_096 B` [`SectorOffsetUniform`] for all active sectors relative to `rte_origin`.
    #[must_use]
    pub fn build_sector_offsets(&self, rte_origin: DVec3) -> SectorOffsetUniform {
        let mut uniform = SectorOffsetUniform::new();
        for (_, rec) in self.sectors.iter() {
            uniform.set(rec.uniform_slot as usize, rec.origin, rte_origin);
        }
        uniform
    }

    /// Adds a material to the generational arena.
    pub fn add_material(&mut self, material: StandardMaterial) -> MaterialId {
        self.bump_scene_revision();
        self.materials.insert(material)
    }

    /// Adds a light source to the generational arena.
    pub fn add_light(&mut self, light: SceneLight) -> LightId {
        self.bump_scene_revision();
        self.lights.insert(light)
    }

    /// Adds a camera to the generational arena.
    pub fn add_camera(&mut self, camera: Camera3D64) -> CameraId {
        self.cameras.insert(camera)
    }

    /// Adds a node to the `f64` transform hierarchy.
    pub fn add_node(&mut self, local_transform: DAffine3, parent: Option<NodeId>) -> NodeId {
        self.bump_scene_revision();
        self.transforms.insert(local_transform, parent)
    }

    /// Updates a node's local transform; returns `false` if stale.
    pub fn set_node_transform(&mut self, node_id: NodeId, local_transform: DAffine3) -> bool {
        if self
            .transforms
            .set_local_transform(node_id, local_transform)
        {
            self.bump_scene_revision();
            true
        } else {
            false
        }
    }

    /// Places a renderable instance linking `(entity_id, mesh_id, material_id, node_id)`.
    pub fn spawn_instance(
        &mut self,
        entity_id: EntityId,
        mesh_id: MeshId,
        material_id: MaterialId,
        node_id: NodeId,
    ) -> InstanceBatchId {
        let translucent = self
            .materials
            .get(material_id)
            .is_some_and(StandardMaterial::is_translucent);
        let instance_slot = self.next_instance_slot;
        self.next_instance_slot = self.next_instance_slot.saturating_add(1);
        self.instances_dirty = true;
        self.bump_scene_revision();
        self.instances.insert(SceneInstance {
            entity_id,
            mesh_id,
            material_id,
            node_id,
            instance_slot,
            translucent,
            hidden: false,
            mirrored: false,
            sector_idx: 0,
            synced_world_rev: 0,
        })
    }

    /// Removes an instance cleanly; stale handles are safe no-ops returning `None`.
    pub fn remove_instance(&mut self, id: InstanceBatchId) -> Option<SceneInstance> {
        let removed = self.instances.remove(id)?;
        self.instances_dirty = true;
        self.bump_scene_revision();
        Some(removed)
    }

    #[must_use]
    pub fn instance(&self, id: InstanceBatchId) -> Option<&SceneInstance> {
        self.instances.get(id)
    }

    #[must_use]
    pub fn instance_count(&self) -> usize {
        self.instances.len()
    }

    pub fn instances(&self) -> impl Iterator<Item = (InstanceBatchId, &SceneInstance)> {
        self.instances.iter()
    }

    #[must_use]
    pub fn draw_batches(&self) -> &[DrawBatchRange] {
        &self.draw_batches
    }

    #[must_use]
    pub fn instance_buffer(&self) -> Option<&wgpu::Buffer> {
        self.gpu_instance_buf.as_ref()
    }

    #[must_use]
    pub fn cpu_instances(&self) -> &[InstanceData] {
        &self.cpu_instances
    }

    pub fn set_clip_planes(&mut self, planes: Vec<ClipPlane64>) {
        self.clip_planes = planes;
        self.bump_scene_revision();
    }

    pub fn bump_scene_revision(&mut self) -> u64 {
        self.scene_revision = self.scene_revision.saturating_add(1);
        self.scene_revision
    }

    /// Propagates dirty `f64` transforms and syncs ONLY modified VBOs and static instance buffers.
    ///
    /// When no geometry or transforms changed (e.g. camera orbit frames), uploads **0 bytes**
    /// to vertex, index, and instance buffers.
    pub fn prepare_gpu(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> usize {
        let (propagated, updated_nodes) = self.transforms.propagate_dirty();
        if !updated_nodes.is_empty() {
            self.instances_dirty = true;
        }

        // Sync newly appended chunks (0 bytes if nothing appended).
        self.chunks.sync_gpu(
            device,
            queue,
            &mut self.drop_queue,
            &mut self.upload_metrics,
        );

        if self.instances_dirty {
            self.rebuild_and_upload_instances(device, queue);
            self.instances_dirty = false;
        }

        propagated
    }

    fn rebuild_and_upload_instances(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        // First ensure every live instance's node sector is registered.
        let mut needed_sectors = Vec::new();
        for (_, inst) in self.instances.iter() {
            if let Some(node) = self.transforms.get(inst.node_id) {
                needed_sectors.push(node.sector_coord);
            }
        }
        for coord in needed_sectors {
            let _ = self.ensure_sector(coord);
        }

        // Collect sortable draw keys grouping by (translucent, mirrored, mesh_id, material_id).
        struct PackedEntry {
            mesh_id: MeshId,
            material_id: MaterialId,
            translucent: bool,
            mirrored: bool,
            data: InstanceData,
        }

        let mut entries: Vec<PackedEntry> = Vec::with_capacity(self.instances.len());
        let sector_lookup = &self.sector_lookup;
        let sectors = &self.sectors;
        let transforms = &self.transforms;
        let materials = &self.materials;

        for (_, inst) in self.instances.iter_mut() {
            if inst.hidden {
                continue;
            }
            let Some(node) = transforms.get(inst.node_id) else {
                continue;
            };
            let Some(&sector_id) = sector_lookup.get(&node.sector_coord) else {
                continue;
            };
            let Some(sector_rec) = sectors.get(sector_id) else {
                continue;
            };
            inst.mirrored = node.mirrored;
            inst.sector_idx = sector_rec.uniform_slot;
            inst.synced_world_rev = node.world_revision;
            inst.translucent = materials
                .get(inst.material_id)
                .is_some_and(StandardMaterial::is_translucent);

            let mut flags = 0u32;
            if inst.mirrored {
                flags |= INSTANCE_FLAG_MIRRORED;
            }
            if inst.translucent {
                flags |= INSTANCE_FLAG_TRANSLUCENT;
            }
            let data = InstanceData::from_world_f64(
                node.world_transform,
                node.normal_matrix,
                sector_rec.origin,
                sector_rec.uniform_slot,
                flags,
                inst.instance_slot,
                inst.material_id.index,
            );
            entries.push(PackedEntry {
                mesh_id: inst.mesh_id,
                material_id: inst.material_id,
                translucent: inst.translucent,
                mirrored: inst.mirrored,
                data,
            });
        }

        entries.sort_by_key(|e| (e.translucent, e.mirrored, e.mesh_id, e.material_id));

        self.cpu_instances.clear();
        self.draw_batches.clear();
        for entry in entries {
            let idx = self.cpu_instances.len() as u32;
            self.cpu_instances.push(entry.data);
            if let Some(last) = self.draw_batches.last_mut()
                && last.mesh_id == entry.mesh_id
                && last.material_id == entry.material_id
                && last.translucent == entry.translucent
                && last.mirrored == entry.mirrored
            {
                last.instance_count += 1;
            } else {
                self.draw_batches.push(DrawBatchRange {
                    mesh_id: entry.mesh_id,
                    material_id: entry.material_id,
                    translucent: entry.translucent,
                    mirrored: entry.mirrored,
                    first_instance: idx,
                    instance_count: 1,
                });
            }
        }

        if self.cpu_instances.is_empty() {
            return;
        }
        let needed = self.cpu_instances.len();
        if self.gpu_instance_buf.is_none() || needed > self.gpu_instance_capacity {
            let new_cap =
                chunk_pool::grow_capacity_1_5x(self.gpu_instance_capacity, needed.max(64));
            let new_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tricore_static_instance_buffer"),
                size: (new_cap as u64) * InstanceData::STRIDE,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            if let Some(old) = self.gpu_instance_buf.replace(new_buf) {
                self.drop_queue.push_buffer(old);
            }
            self.gpu_instance_capacity = new_cap;
        }
        if let Some(buf) = &self.gpu_instance_buf {
            let bytes = bytemuck::cast_slice(&self.cpu_instances);
            queue.write_buffer(buf, 0, bytes);
            self.upload_metrics.instance_bytes_uploaded += bytes.len() as u64;
        }
    }

    /// Computes a world-space `f64` axis-aligned bounding box around all live instance origins.
    #[must_use]
    pub fn world_bounds_center(&self) -> DVec3 {
        let mut count = 0usize;
        let mut sum = DVec3::ZERO;
        for (_, inst) in self.instances.iter() {
            if let Some(node) = self.transforms.get(inst.node_id) {
                sum += node.world_transform.translation;
                count += 1;
            }
        }
        if count == 0 {
            DVec3::ZERO
        } else {
            sum / (count as f64)
        }
    }
}
