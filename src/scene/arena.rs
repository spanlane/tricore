//! Generational `SlotMap` arena, typed scene handles (`u32` index + `u32` generation),
//! target-gated `Send + Sync` bounds, and deterministic frame-end VRAM reclamation.

use std::marker::PhantomData;

use graphics_core::wgpu;

/// Target-gated thread-safety bound: `Send + Sync` on native targets, unconstrained on `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
pub trait SceneSendSync: Send + Sync {}
#[cfg(not(target_arch = "wasm32"))]
impl<T: Send + Sync + ?Sized> SceneSendSync for T {}

/// Target-gated thread-safety bound: unconstrained on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub trait SceneSendSync {}
#[cfg(target_arch = "wasm32")]
impl<T: ?Sized> SceneSendSync for T {}

/// Trait implemented by generational handle keys stored in [`SlotMap`].
pub trait SlotKey: Copy + Eq + std::hash::Hash {
    fn from_raw(index: u32, generation: u32) -> Self;
    fn index(self) -> u32;
    fn generation(self) -> u32;
}

macro_rules! define_slot_key {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[repr(C)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name {
            pub index: u32,
            pub generation: u32,
        }

        impl $name {
            /// Sentinel invalid handle (`generation == 0` is never allocated).
            pub const INVALID: Self = Self {
                index: u32::MAX,
                generation: 0,
            };

            #[must_use]
            pub const fn new(index: u32, generation: u32) -> Self {
                Self { index, generation }
            }

            #[must_use]
            pub const fn is_valid(self) -> bool {
                self.generation != 0
            }
        }

        impl Default for $name {
            fn default() -> Self {
                Self::INVALID
            }
        }

        impl SlotKey for $name {
            #[inline]
            fn from_raw(index: u32, generation: u32) -> Self {
                Self { index, generation }
            }

            #[inline]
            fn index(self) -> u32 {
                self.index
            }

            #[inline]
            fn generation(self) -> u32 {
                self.generation
            }
        }
    };
}

define_slot_key!(
    /// Generational handle to a pooled 3D mesh allocation in [`crate::scene::ChunkVboPool`].
    MeshId
);
define_slot_key!(
    /// Generational handle to a PBR [`crate::pbr::StandardMaterial`].
    MaterialId
);
define_slot_key!(
    /// Generational handle to a hierarchical `f64` transform node.
    NodeId
);
define_slot_key!(
    /// Generational handle to a static sector-local instance batch.
    InstanceBatchId
);
define_slot_key!(
    /// Generational handle to a scene light source.
    LightId
);
define_slot_key!(
    /// Generational handle to a registered scene camera.
    CameraId
);
define_slot_key!(
    /// Generational handle to an active spatial RTE sector.
    SectorId
);

struct SlotEntry<T> {
    generation: u32,
    value: Option<T>,
}

/// Zero-unsafe generational slot map with `O(1)` lookup, freelist reuse, and stale-handle rejection.
pub struct SlotMap<K: SlotKey, T> {
    slots: Vec<SlotEntry<T>>,
    free_list: Vec<u32>,
    len: usize,
    _marker: PhantomData<K>,
}

impl<K: SlotKey, T> Default for SlotMap<K, T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: SlotKey, T> SlotMap<K, T> {
    #[must_use]
    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            free_list: Vec::new(),
            len: 0,
            _marker: PhantomData,
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Inserts `value` and returns a fresh generational handle.
    pub fn insert(&mut self, value: T) -> K {
        self.len += 1;
        if let Some(idx) = self.free_list.pop() {
            let slot = &mut self.slots[idx as usize];
            debug_assert!(slot.value.is_none());
            slot.value = Some(value);
            return K::from_raw(idx, slot.generation);
        }
        let idx = self.slots.len() as u32;
        self.slots.push(SlotEntry {
            generation: 1,
            value: Some(value),
        });
        K::from_raw(idx, 1)
    }

    /// Returns `true` when `key` points to a live entry with matching generation.
    #[must_use]
    pub fn contains_key(&self, key: K) -> bool {
        self.get(key).is_some()
    }

    /// Looks up a live entry by generational handle, returning `None` for stale or invalid keys.
    #[must_use]
    pub fn get(&self, key: K) -> Option<&T> {
        if key.generation() == 0 {
            return None;
        }
        let slot = self.slots.get(key.index() as usize)?;
        if slot.generation == key.generation() {
            slot.value.as_ref()
        } else {
            None
        }
    }

    /// Mutably looks up a live entry by generational handle, returning `None` for stale keys.
    #[must_use]
    pub fn get_mut(&mut self, key: K) -> Option<&mut T> {
        if key.generation() == 0 {
            return None;
        }
        let slot = self.slots.get_mut(key.index() as usize)?;
        if slot.generation == key.generation() {
            slot.value.as_mut()
        } else {
            None
        }
    }

    /// Removes the entry if `key` is live, increments the slot's generation (skipping `0`),
    /// and pushes the slot index onto the freelist. Stale keys safely return `None`.
    pub fn remove(&mut self, key: K) -> Option<T> {
        if key.generation() == 0 {
            return None;
        }
        let slot = self.slots.get_mut(key.index() as usize)?;
        if slot.generation != key.generation() {
            return None;
        }
        let removed = slot.value.take()?;
        let next_gen = slot.generation.wrapping_add(1);
        slot.generation = if next_gen == 0 { 1 } else { next_gen };
        self.free_list.push(key.index());
        self.len -= 1;
        Some(removed)
    }

    /// Iterates over all live `(key, &value)` pairs.
    pub fn iter(&self) -> impl Iterator<Item = (K, &T)> {
        self.slots.iter().enumerate().filter_map(|(i, slot)| {
            slot.value
                .as_ref()
                .map(|v| (K::from_raw(i as u32, slot.generation), v))
        })
    }

    /// Iterates mutably over all live `(key, &mut value)` pairs.
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (K, &mut T)> {
        self.slots.iter_mut().enumerate().filter_map(|(i, slot)| {
            let generation = slot.generation;
            slot.value
                .as_mut()
                .map(|v| (K::from_raw(i as u32, generation), v))
        })
    }

    /// Clears all entries and resets freelists.
    pub fn clear(&mut self) {
        self.slots.clear();
        self.free_list.clear();
        self.len = 0;
    }
}

/// Deterministic frame-end GPU resource drop queue to avoid destroying buffers/textures
/// while in-flight command buffers may still reference them.
#[derive(Default)]
pub struct DeferredDropQueue {
    buffers: Vec<wgpu::Buffer>,
    textures: Vec<wgpu::Texture>,
    bind_groups: Vec<wgpu::BindGroup>,
}

impl DeferredDropQueue {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_buffer(&mut self, buffer: wgpu::Buffer) {
        self.buffers.push(buffer);
    }

    pub fn push_texture(&mut self, texture: wgpu::Texture) {
        self.textures.push(texture);
    }

    pub fn push_bind_group(&mut self, bg: wgpu::BindGroup) {
        self.bind_groups.push(bg);
    }

    #[must_use]
    pub fn pending_count(&self) -> usize {
        self.buffers.len() + self.textures.len() + self.bind_groups.len()
    }

    /// Releases all queued GPU resources deterministically at frame end.
    pub fn flush(&mut self) -> usize {
        let count = self.pending_count();
        self.bind_groups.clear();
        self.textures.clear();
        self.buffers.clear();
        count
    }
}

#[cfg(not(target_arch = "wasm32"))]
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<MeshId>();
    assert_send_sync::<MaterialId>();
    assert_send_sync::<NodeId>();
    assert_send_sync::<InstanceBatchId>();
    assert_send_sync::<LightId>();
    assert_send_sync::<CameraId>();
    assert_send_sync::<SectorId>();
    assert_send_sync::<SlotMap<NodeId, u64>>();
};
