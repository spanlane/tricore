<p align="center">
  <img src="https://raw.githubusercontent.com/spanlane/tricore/main/assets/icon.svg" alt="tricore logo" width="160" height="160" />
</p>

<h1 align="center">tricore</h1>

<p align="center">
  <strong>Host-agnostic WGPU 3D graphics core for any Rust UI/graphics framework, offscreen plugin hosts, and headless pipelines.</strong>
</p>

<p align="center">
  <a href="https://crates.io/crates/tricore"><img src="https://img.shields.io/crates/v/tricore.svg" alt="Crates.io" /></a>
  <a href="https://docs.rs/tricore"><img src="https://docs.rs/tricore/badge.svg" alt="docs.rs" /></a>
  <a href="https://github.com/spanlane/tricore/blob/main/LICENSE-MIT"><img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg" alt="License" /></a>
</p>

---

> **Status:** Early-stage crate. The current release establishes the shared crate boundary and foundational types. The renderer surface and API are expected to evolve as `trioxus` and other hosts adopt the core.

## What `tricore` Is

`tricore` is a host-agnostic WGPU graphics runtime built on top of [`graphics-core`](https://github.com/spanlane/graphics-core). It separates reusable rendering primitives from UI and host-integration crates.

It is designed to support:

- Any Rust UI, GUI, or graphics framework via shared `wgpu::Device`/`wgpu::Queue` adoption or offscreen render targets (e.g., Dioxus via [`trioxus`](https://github.com/spanlane/trioxus), `winit`, `egui`, or custom host shells)
- Embedded native/CAD host plugins and C/C++ viewport overlays
- Standalone and headless render, simulation, and testing pipelines

`tricore` intentionally does **not** own UI mounting, DOM integration, widget policy, or host/plugin lifecycle code.

## Modules & `graphics-core` Foundation

`tricore` re-exports [`graphics-core`](https://github.com/spanlane/graphics-core) (`graphics_core`, `wgpu`, `glam`, and its core modules) and extends it with 3D camera and scene primitives:

| Module | Source | Role |
|---|---|---|
| `renderer` | `graphics-core` | Shared `GpuContext` for adopted or headless `wgpu::Device` / `wgpu::Queue` ownership |
| `targets` | `graphics-core` | Render target dimensions and offscreen color/depth target allocation |
| `readback` | `graphics-core` | GPU-to-CPU readback staging buffers for color and depth textures |
| `math` | `graphics-core` | Host-neutral viewport math (`ViewportRect`, `Ray3D`, `viewport_to_world_2d`, `world_to_viewport_2d`) |
| `handles` | `graphics-core` | Lightweight camera and float buffer handle state |
| `batch2d` | `graphics-core` | GPU instance layouts for 2D lines, cubic Beziers, grids, and proxy quads |
| `pipelines` | `graphics-core` | Reusable WGPU pipelines (`DynamicGpuBuffer`, `alpha_blit`, `composite_finalize`, `gizmo2d`, `preview3d`) |
| `camera` | `tricore` | 2D, 3D, and raw-matrix camera definitions |
| `scene3d` | `tricore` | Foundational mesh, material, and transform data structures (`Mesh3D`) |

## Quick Start

Add `tricore` to your `Cargo.toml`:

```toml
[dependencies]
tricore = "0.1"
```

```rust
use tricore::{
    glam::vec2,
    viewport_to_world_2d,
    Camera2D,
    Mesh3D,
    ViewportRect,
};

fn main() {
    let camera = Camera2D::default();
    let viewport = ViewportRect::new(0.0, 0.0, 800.0, 600.0);

    let world_pt = viewport_to_world_2d(
        vec2(400.0, 300.0),
        viewport,
        camera.view_proj_matrix(800.0, 600.0).inverse(),
    );

    let cube = Mesh3D::unit_cube();
    assert_eq!(cube.indices.len(), 36);
    println!("Viewport center maps to {world_pt:?}");
}
```

## Relationship to Sibling Crates

- [`graphics-core`](https://github.com/spanlane/graphics-core): Low-level WGPU substrate, offscreen targets, readback, and reusable pipelines.
- [`trioxus`](https://github.com/spanlane/trioxus): Dioxus-facing canvas and embedding facade consuming `tricore`.

## License

Dual-licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](https://github.com/spanlane/tricore/blob/main/LICENSE-APACHE) or <http://www.apache.org/licenses/LICENSE-2.0>)
- MIT License ([LICENSE-MIT](https://github.com/spanlane/tricore/blob/main/LICENSE-MIT) or <http://opensource.org/licenses/MIT>)

at your option.
