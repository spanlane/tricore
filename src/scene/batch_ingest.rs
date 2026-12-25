//! `tricore_types::DisplayBodyBatch` & legacy `Mesh3D` ingestion into [`ChunkVboPool`],
//! assigning flat per-vertex `sub_local` attributes and reusing unchanged `Arc<FaceTessChunk>`s.

use std::sync::Arc;

use tricore_types::{
    BatchValidationError, BodyId, DisplayBodyBatch, EdgeSpan, FaceFlags, FaceTessChunk, ShellMeta,
    SubElementId, VertexPin,
};

use crate::scene3d::Mesh3D;

use super::arena::MeshId;
use super::chunk_pool::{ChunkAllocation, ChunkVboPool, MeshVertex, PooledFaceSpan};

/// Result of ingesting a [`DisplayBodyBatch`] into [`ChunkVboPool`].
#[derive(Clone, Debug)]
pub struct IngestedBody {
    pub body_id: BodyId,
    pub mesh_ids: Vec<MeshId>,
    pub shells: Vec<ShellMeta>,
    pub edge_spans: Vec<EdgeSpan>,
    pub vertex_pins: Vec<VertexPin>,
    pub reused_chunks: usize,
    pub uploaded_chunks: usize,
    pub revision: u64,
}

/// Converts a legacy [`Mesh3D`] into pooled [`MeshVertex`] geometry (`sub_local = 1` per face
/// group or `sub_local = 0` for uniform mesh) and inserts it into `pool`.
pub fn ingest_mesh3d(pool: &mut ChunkVboPool, mesh: &Mesh3D, default_sub_local: u32) -> MeshId {
    let vertices: Vec<MeshVertex> = mesh
        .vertices
        .iter()
        .map(|v| MeshVertex {
            position: v.position,
            normal: v.normal,
            uv: v.uv,
            sub_local: default_sub_local,
        })
        .collect();
    let face_spans = if mesh.indices.is_empty() {
        Vec::new()
    } else {
        vec![PooledFaceSpan {
            sub_id: SubElementId::new(default_sub_local.max(1) as u64).unwrap_or(SubElementId(1)),
            sub_local: default_sub_local,
            first_index: 0,
            index_count: mesh.indices.len() as u32,
            material_slot: 0,
            shell_idx: 0,
            flags: FaceFlags::NONE,
        }]
    };
    pool.insert_raw(&vertices, &mesh.indices, face_spans, Vec::new())
}

/// Validates and ingests a [`DisplayBodyBatch`] into `pool`, preserving per-face `sub_local`
/// vertex attributes and skipping GPU re-upload for `Arc::ptr_eq`-unchanged `FaceTessChunk`s.
pub fn ingest_display_body_batch(
    pool: &mut ChunkVboPool,
    batch: &DisplayBodyBatch,
) -> Result<IngestedBody, BatchValidationError> {
    batch.validate()?;

    let mut mesh_ids = Vec::with_capacity(batch.face_chunks.len());
    let mut reused_chunks = 0usize;
    let mut uploaded_chunks = 0usize;

    for (chunk_idx, chunk) in batch.face_chunks.iter().enumerate() {
        let chunk_idx_u32 = chunk_idx as u32;
        let spans_for_chunk: Vec<_> = batch
            .face_spans
            .iter()
            .filter(|s| s.chunk_idx == chunk_idx_u32)
            .copied()
            .collect();

        if let Some((v_off, v_cnt, i_off, i_cnt, local_centroid)) = pool.lookup_cached_chunk(chunk)
        {
            reused_chunks += 1;
            let pooled_spans = build_pooled_spans(&spans_for_chunk, i_off);
            let alloc = ChunkAllocation {
                vertex_offset: v_off,
                vertex_count: v_cnt,
                index_offset: i_off,
                index_count: i_cnt,
                local_centroid,
                face_spans: pooled_spans,
                edge_spans: if chunk_idx == 0 {
                    batch.edge_spans.clone()
                } else {
                    Vec::new()
                },
            };
            mesh_ids.push(pool.register_allocation(alloc));
            continue;
        }

        let (vertices, indices, local_spans) =
            flatten_chunk_with_sub_local(chunk, &spans_for_chunk);
        let (v_off, v_cnt, i_off, i_cnt, local_centroid) =
            pool.cache_chunk_append(chunk, &vertices, &indices);
        uploaded_chunks += 1;

        let pooled_spans = local_spans
            .into_iter()
            .map(|mut s| {
                s.first_index += i_off;
                s
            })
            .collect();

        let alloc = ChunkAllocation {
            vertex_offset: v_off,
            vertex_count: v_cnt,
            index_offset: i_off,
            index_count: i_cnt,
            local_centroid,
            face_spans: pooled_spans,
            edge_spans: if chunk_idx == 0 {
                batch.edge_spans.clone()
            } else {
                Vec::new()
            },
        };
        mesh_ids.push(pool.register_allocation(alloc));
    }

    Ok(IngestedBody {
        body_id: batch.body_id,
        mesh_ids,
        shells: batch.shells.clone(),
        edge_spans: batch.edge_spans.clone(),
        vertex_pins: batch.vertex_pins.clone(),
        reused_chunks,
        uploaded_chunks,
        revision: batch.revision,
    })
}

fn build_pooled_spans(spans: &[tricore_types::FaceSpan], index_base: u32) -> Vec<PooledFaceSpan> {
    let mut cursor = index_base;
    spans
        .iter()
        .map(|s| {
            let out = PooledFaceSpan {
                sub_id: s.sub_id,
                sub_local: s.sub_local,
                first_index: cursor,
                index_count: s.index_count,
                material_slot: s.material_slot,
                shell_idx: s.shell_idx,
                flags: s.flags,
            };
            cursor += s.index_count;
            out
        })
        .collect()
}

/// Flattens a `FaceTessChunk` so every vertex carries the exact flat `sub_local` of its owning
/// `FaceSpan`, computing flat triangle normals when `chunk.normals` is empty.
fn flatten_chunk_with_sub_local(
    chunk: &Arc<FaceTessChunk>,
    spans: &[tricore_types::FaceSpan],
) -> (Vec<MeshVertex>, Vec<u32>, Vec<PooledFaceSpan>) {
    if spans.is_empty() {
        let vertices = build_unspanned_vertices(chunk, 0);
        return (vertices, chunk.indices.clone(), Vec::new());
    }

    let mut out_vertices = Vec::with_capacity(chunk.positions_f64.len());
    let mut out_indices = Vec::with_capacity(chunk.indices.len());
    let mut out_spans = Vec::with_capacity(spans.len());

    for span in spans {
        let first_out_index = out_indices.len() as u32;
        let start = span.first_index as usize;
        let end = start + span.index_count as usize;
        let mut remap: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();

        for tri in chunk.indices[start..end].as_chunks::<3>().0 {
            let (i0, i1, i2) = (tri[0], tri[1], tri[2]);
            let fallback_n = if chunk.normals.is_empty() {
                compute_face_normal_f32(
                    chunk.positions_f64[i0 as usize],
                    chunk.positions_f64[i1 as usize],
                    chunk.positions_f64[i2 as usize],
                )
            } else {
                [0.0, 1.0, 0.0]
            };

            for &orig_idx in &[i0, i1, i2] {
                let mapped = if chunk.normals.is_empty() {
                    let idx = out_vertices.len() as u32;
                    let p = chunk.positions_f64[orig_idx as usize];
                    let uv = chunk
                        .uvs
                        .get(orig_idx as usize)
                        .copied()
                        .unwrap_or([0.0, 0.0]);
                    out_vertices.push(MeshVertex {
                        position: [p[0] as f32, p[1] as f32, p[2] as f32],
                        normal: fallback_n,
                        uv,
                        sub_local: span.sub_local,
                    });
                    idx
                } else {
                    *remap.entry(orig_idx).or_insert_with(|| {
                        let idx = out_vertices.len() as u32;
                        let p = chunk.positions_f64[orig_idx as usize];
                        let n = chunk.normals[orig_idx as usize];
                        let uv = chunk
                            .uvs
                            .get(orig_idx as usize)
                            .copied()
                            .unwrap_or([0.0, 0.0]);
                        out_vertices.push(MeshVertex {
                            position: [p[0] as f32, p[1] as f32, p[2] as f32],
                            normal: n,
                            uv,
                            sub_local: span.sub_local,
                        });
                        idx
                    })
                };
                out_indices.push(mapped);
            }
        }

        out_spans.push(PooledFaceSpan {
            sub_id: span.sub_id,
            sub_local: span.sub_local,
            first_index: first_out_index,
            index_count: span.index_count,
            material_slot: span.material_slot,
            shell_idx: span.shell_idx,
            flags: span.flags,
        });
    }

    (out_vertices, out_indices, out_spans)
}

fn build_unspanned_vertices(chunk: &FaceTessChunk, sub_local: u32) -> Vec<MeshVertex> {
    chunk
        .positions_f64
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let n = chunk.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]);
            let uv = chunk.uvs.get(i).copied().unwrap_or([0.0, 0.0]);
            MeshVertex {
                position: [p[0] as f32, p[1] as f32, p[2] as f32],
                normal: n,
                uv,
                sub_local,
            }
        })
        .collect()
}

fn compute_face_normal_f32(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3]) -> [f32; 3] {
    let a = glam::DVec3::from_array(p0);
    let b = glam::DVec3::from_array(p1);
    let c = glam::DVec3::from_array(p2);
    let n = (b - a).cross(c - a).normalize_or_zero();
    if n.length_squared() > 0.0 {
        [n.x as f32, n.y as f32, n.z as f32]
    } else {
        [0.0, 1.0, 0.0]
    }
}
