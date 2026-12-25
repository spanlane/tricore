//! Hierarchical `f64` transform tree with upward dirty-bitset propagation, `mirrored` detection
//! (`det3 < 0`), and `f64` inverse-transpose 3x3 normal matrix computation.

use glam::{DAffine3, DMat3, DQuat, DVec3, Mat3};
use graphics_core::rte::{SectorCoord, normal_matrix_from_affine_f64};

use super::arena::{NodeId, SectorId, SlotMap};

/// Hierarchical scene node storing local and propagated world `f64` affine transforms.
#[derive(Clone, Debug)]
pub struct SceneNode {
    pub parent: Option<NodeId>,
    pub children: Vec<NodeId>,
    pub local_transform: DAffine3,
    pub world_transform: DAffine3,
    pub normal_matrix: Mat3,
    pub mirrored: bool,
    pub sector_coord: SectorCoord,
    pub sector_id: Option<SectorId>,
    pub dirty_self: bool,
    pub dirty_descendant: bool,
    pub world_revision: u64,
}

impl SceneNode {
    #[must_use]
    pub fn new(local_transform: DAffine3, parent: Option<NodeId>) -> Self {
        let linear = DMat3::from_cols(
            local_transform.matrix3.x_axis,
            local_transform.matrix3.y_axis,
            local_transform.matrix3.z_axis,
        );
        let mirrored = linear.determinant() < 0.0;
        let normal_matrix = normal_matrix_from_affine_f64(linear);
        let sector_coord = SectorCoord::from_world_f64(local_transform.translation);
        Self {
            parent,
            children: Vec::new(),
            local_transform,
            world_transform: local_transform,
            normal_matrix,
            mirrored,
            sector_coord,
            sector_id: None,
            dirty_self: true,
            dirty_descendant: false,
            world_revision: 1,
        }
    }
}

/// Retained `f64` scene graph with upward dirty flags so clean subtrees are completely skipped.
#[derive(Default)]
pub struct TransformTree {
    nodes: SlotMap<NodeId, SceneNode>,
    roots: Vec<NodeId>,
    dirty_roots_bitset: Vec<u64>,
    revision_counter: u64,
}

impl TransformTree {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Inserts a new node with `local_transform` under optional `parent` and marks it dirty.
    pub fn insert(&mut self, local_transform: DAffine3, parent: Option<NodeId>) -> NodeId {
        let valid_parent = parent.filter(|&p| self.nodes.contains_key(p));
        let node = SceneNode::new(local_transform, valid_parent);
        let id = self.nodes.insert(node);
        if let Some(p) = valid_parent {
            if let Some(parent_node) = self.nodes.get_mut(p) {
                parent_node.children.push(id);
            }
        } else {
            self.roots.push(id);
        }
        self.mark_dirty(id);
        id
    }

    /// Convenience helper constructing a TRS `DAffine3` node in `f64`.
    pub fn insert_trs(
        &mut self,
        translation: DVec3,
        rotation: DQuat,
        scale: DVec3,
        parent: Option<NodeId>,
    ) -> NodeId {
        let local = DAffine3::from_scale_rotation_translation(scale, rotation, translation);
        self.insert(local, parent)
    }

    #[must_use]
    pub fn get(&self, id: NodeId) -> Option<&SceneNode> {
        self.nodes.get(id)
    }

    /// Updates a node's local `f64` transform and propagates upward dirty markers only along its
    /// ancestor chain. Returns `false` if `id` is stale.
    pub fn set_local_transform(&mut self, id: NodeId, local_transform: DAffine3) -> bool {
        let Some(node) = self.nodes.get_mut(id) else {
            return false;
        };
        node.local_transform = local_transform;
        self.mark_dirty(id);
        true
    }

    /// Removes a node cleanly, detaching it from its parent and re-parenting its children to root.
    pub fn remove(&mut self, id: NodeId) -> Option<SceneNode> {
        let removed = self.nodes.remove(id)?;
        if let Some(p) = removed.parent {
            if let Some(parent_node) = self.nodes.get_mut(p) {
                parent_node.children.retain(|&c| c != id);
            }
        } else {
            self.roots.retain(|&r| r != id);
        }
        for &child in &removed.children {
            if let Some(child_node) = self.nodes.get_mut(child) {
                child_node.parent = None;
                self.roots.push(child);
            }
            self.mark_dirty(child);
        }
        Some(removed)
    }

    /// Marks `id` dirty and sets upward `dirty_descendant` flags along its ancestor path,
    /// recording the root bit in `dirty_roots_bitset`.
    pub fn mark_dirty(&mut self, id: NodeId) {
        let Some(node) = self.nodes.get_mut(id) else {
            return;
        };
        node.dirty_self = true;
        let mut current = id;
        let mut parent_opt = node.parent;
        while let Some(parent_id) = parent_opt {
            let Some(parent_node) = self.nodes.get_mut(parent_id) else {
                break;
            };
            let already_marked = parent_node.dirty_descendant;
            parent_node.dirty_descendant = true;
            current = parent_id;
            parent_opt = parent_node.parent;
            if already_marked {
                break;
            }
        }
        if parent_opt.is_none() {
            self.set_root_dirty_bit(current);
        }
    }

    fn set_root_dirty_bit(&mut self, root_id: NodeId) {
        let bit_idx = root_id.index as usize;
        let word = bit_idx / 64;
        if self.dirty_roots_bitset.len() <= word {
            self.dirty_roots_bitset.resize(word + 1, 0);
        }
        self.dirty_roots_bitset[word] |= 1u64 << (bit_idx % 64);
    }

    /// Propagates world `DAffine3`, `mirrored = det3 < 0`, `f64` inverse-transpose 3x3 normal
    /// matrix, and snapped [`SectorCoord`] strictly across dirty subtrees.
    ///
    /// Returns `(propagated_node_count, updated_node_ids)`.
    pub fn propagate_dirty(&mut self) -> (usize, Vec<NodeId>) {
        if self.dirty_roots_bitset.iter().all(|&w| w == 0) {
            return (0, Vec::new());
        }
        let mut updated = Vec::new();
        let mut stack: Vec<(NodeId, DAffine3, bool)> = Vec::new();

        for &root_id in &self.roots {
            let bit_idx = root_id.index as usize;
            let word = bit_idx / 64;
            let root_bit = self
                .dirty_roots_bitset
                .get(word)
                .is_some_and(|w| (*w & (1u64 << (bit_idx % 64))) != 0);
            if !root_bit {
                continue;
            }
            if let Some(root) = self.nodes.get(root_id)
                && (root.dirty_self || root.dirty_descendant)
            {
                stack.push((root_id, DAffine3::IDENTITY, false));
            }
        }
        self.dirty_roots_bitset.fill(0);

        let mut propagated = 0usize;
        while let Some((node_id, parent_world, ancestor_changed)) = stack.pop() {
            let Some(node) = self.nodes.get_mut(node_id) else {
                continue;
            };
            let needs_update = ancestor_changed || node.dirty_self;
            let traverse_children = needs_update || node.dirty_descendant;

            if needs_update {
                let world = parent_world * node.local_transform;
                let linear = DMat3::from_cols(
                    world.matrix3.x_axis,
                    world.matrix3.y_axis,
                    world.matrix3.z_axis,
                );
                node.world_transform = world;
                node.mirrored = linear.determinant() < 0.0;
                node.normal_matrix = normal_matrix_from_affine_f64(linear);
                node.sector_coord = SectorCoord::from_world_f64(world.translation);
                self.revision_counter = self.revision_counter.saturating_add(1);
                node.world_revision = self.revision_counter;
                propagated += 1;
                updated.push(node_id);
            }

            node.dirty_self = false;
            node.dirty_descendant = false;

            if traverse_children {
                let world_for_children = node.world_transform;
                let children = node.children.clone();
                for child_id in children {
                    if let Some(child) = self.nodes.get(child_id)
                        && (needs_update || child.dirty_self || child.dirty_descendant)
                    {
                        stack.push((child_id, world_for_children, needs_update));
                    }
                }
            }
        }

        (propagated, updated)
    }

    /// Iterates over all live `(NodeId, &SceneNode)` entries.
    pub fn iter(&self) -> impl Iterator<Item = (NodeId, &SceneNode)> {
        self.nodes.iter()
    }
}
