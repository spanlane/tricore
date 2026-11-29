use std::any::TypeId;

#[test]
fn tricore_facade_reexports_resolve_without_collision() {
    // Crate & dependency identity
    assert_eq!(
        TypeId::of::<tricore::wgpu::TextureFormat>(),
        TypeId::of::<tricore::graphics_core::wgpu::TextureFormat>()
    );
    assert_eq!(
        TypeId::of::<tricore::glam::Mat4>(),
        TypeId::of::<tricore::graphics_core::glam::Mat4>()
    );
    assert!(!tricore::VERSION.is_empty());
    assert!(!tricore::graphics_core::VERSION.is_empty());

    // Camera module: Camera2D + RawCamera from graphics_core, Camera3D local to tricore
    let cam2d = tricore::camera::Camera2D::default();
    let cam2d_flat = tricore::Camera2D::default();
    assert_eq!(cam2d, cam2d_flat);
    assert_eq!(
        TypeId::of::<tricore::camera::Camera2D>(),
        TypeId::of::<tricore::graphics_core::camera::Camera2D>()
    );

    let raw = tricore::camera::RawCamera::new(
        tricore::glam::Mat4::IDENTITY,
        tricore::glam::Mat4::IDENTITY,
    );
    assert_eq!(raw.view_proj_matrix(), tricore::glam::Mat4::IDENTITY);
    assert_eq!(
        TypeId::of::<tricore::camera::RawCamera>(),
        TypeId::of::<tricore::graphics_core::camera::RawCamera>()
    );

    let cam3d = tricore::camera::Camera3D::default();
    let cam3d_flat = tricore::Camera3D::default();
    assert_eq!(cam3d, cam3d_flat);
    assert!(cam3d.view_proj_matrix(16.0 / 9.0).is_finite());

    // Math module
    let vp = tricore::math::ViewportRect::new(0.0, 0.0, 800.0, 600.0);
    let vp_flat = tricore::ViewportRect::new(0.0, 0.0, 800.0, 600.0);
    assert_eq!(vp, vp_flat);

    // Scene3D module
    let cube = tricore::scene3d::Mesh3D::unit_cube();
    assert_eq!(cube.vertices.len(), 24);
    assert_eq!(cube.indices.len(), 36);

    // Pipelines & flat re-exports
    let depth_mode = tricore::pipelines::Preview3dDepthMode::default();
    let depth_mode_flat = tricore::Preview3dDepthMode::default();
    assert_eq!(depth_mode, depth_mode_flat);

    let alpha_mode = tricore::OutputAlphaMode::Straight;
    assert_eq!(
        alpha_mode,
        tricore::graphics_core::OutputAlphaMode::Straight
    );
}
