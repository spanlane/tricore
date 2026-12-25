//! Camera abstractions for 2D viewports, 3D scenes (`f32` compat & `f64` RTE),
//! cropped pick projections, and external host matrix injection.

use glam::{DMat4, DVec2, DVec3, Mat4, Vec3};
use graphics_core::depth::{DepthConvention, Ray64, viewport_to_ray64};
use graphics_core::math::ViewportRect;
use graphics_core::readback::PickRoi;
use graphics_core::rte::RteOriginSelector;

pub use graphics_core::camera::*;

/// Double-precision 3D projection parameters decoupled from [`DepthConvention`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Projection3D {
    /// Perspective projection (`fov_y` in radians, positive `near`, `far > near`).
    Perspective { fov_y: f64, near: f64, far: f64 },
    /// Orthographic projection centered vertically with `[-half_height, +half_height]`.
    /// Supports signed `near` (e.g. `near = -500.0, far = 500.0`) for section/CAD views.
    Orthographic {
        half_height: f64,
        near: f64,
        far: f64,
    },
}

impl Default for Projection3D {
    fn default() -> Self {
        Self::Perspective {
            fov_y: 45.0_f64.to_radians(),
            near: 0.1,
            far: 10_000.0,
        }
    }
}

impl Projection3D {
    /// Returns `true` when this projection is orthographic.
    #[must_use]
    pub const fn is_orthographic(self) -> bool {
        matches!(self, Self::Orthographic { .. })
    }

    /// Returns `(near, far)` clip distances.
    #[must_use]
    pub const fn near_far(self) -> (f64, f64) {
        match self {
            Self::Perspective { near, far, .. } | Self::Orthographic { near, far, .. } => {
                (near, far)
            }
        }
    }

    /// Builds the `f64` projection matrix for `convention` and `aspect` (`width / height`).
    #[must_use]
    pub fn matrix_f64(self, convention: DepthConvention, aspect: f64) -> DMat4 {
        let safe_aspect = if aspect.is_finite() && aspect > 1e-6 {
            aspect
        } else {
            1.0
        };
        match self {
            Self::Perspective { fov_y, near, far } => {
                convention.perspective_rh_f64(fov_y, safe_aspect, near, far)
            }
            Self::Orthographic {
                half_height,
                near,
                far,
            } => {
                let hh = half_height.abs().max(1e-6);
                let hw = hh * safe_aspect;
                convention.orthographic_rh_f64(-hw, hw, -hh, hh, near, far)
            }
        }
    }
}

/// Double-precision (`f64`) 3D camera supporting Relative-to-Eye (RTE) rendering at planetary
/// coordinates (`±1e12 m`) and decoupled [`DepthConvention`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera3D64 {
    pub eye_f64: DVec3,
    pub target_f64: DVec3,
    pub up_f64: DVec3,
    pub projection: Projection3D,
    pub depth_convention: DepthConvention,
    pub revision: u64,
}

impl Default for Camera3D64 {
    fn default() -> Self {
        Self {
            eye_f64: DVec3::new(0.0, 5.0, 10.0),
            target_f64: DVec3::ZERO,
            up_f64: DVec3::Y,
            projection: Projection3D::default(),
            depth_convention: DepthConvention::StandardZeroToOne,
            revision: 1,
        }
    }
}

impl Camera3D64 {
    /// Creates a perspective `f64` camera looking from `eye_f64` toward `target_f64`.
    #[must_use]
    pub fn new_perspective(
        eye_f64: DVec3,
        target_f64: DVec3,
        up_f64: DVec3,
        fov_y: f64,
        near: f64,
        far: f64,
    ) -> Self {
        Self {
            eye_f64,
            target_f64,
            up_f64,
            projection: Projection3D::Perspective { fov_y, near, far },
            depth_convention: DepthConvention::StandardZeroToOne,
            revision: 1,
        }
    }

    /// Creates an orthographic `f64` camera supporting signed `near` for section views.
    #[must_use]
    pub fn new_orthographic(
        eye_f64: DVec3,
        target_f64: DVec3,
        up_f64: DVec3,
        half_height: f64,
        near: f64,
        far: f64,
    ) -> Self {
        Self {
            eye_f64,
            target_f64,
            up_f64,
            projection: Projection3D::Orthographic {
                half_height,
                near,
                far,
            },
            depth_convention: DepthConvention::StandardZeroToOne,
            revision: 1,
        }
    }

    /// Returns the canonical per-frame `f64` RTE origin: `eye_f64` for perspective views
    /// (`view_rte` translation = 0) and `target_f64` (orbit pivot) for orthographic views.
    #[must_use]
    pub fn rte_origin_f64(&self) -> DVec3 {
        RteOriginSelector::for_projection(self.projection.is_orthographic())
            .select(self.eye_f64, self.target_f64)
    }

    /// Pure rotation view matrix in `f64` (zero translation; camera located at RTE origin).
    #[must_use]
    pub fn view_rot_f64(&self) -> DMat4 {
        let forward = (self.target_f64 - self.eye_f64).normalize_or_zero();
        let dir = if forward.length_squared() > 0.0 {
            forward
        } else {
            -DVec3::Z
        };
        DMat4::look_to_rh(DVec3::ZERO, dir, self.up_f64)
    }

    /// Relative-to-Eye view matrix in `f64` centered on `rte_origin`.
    #[must_use]
    pub fn view_rte_f64(&self, rte_origin: DVec3) -> DMat4 {
        let eye_rte = self.eye_f64 - rte_origin;
        let target_rte = self.target_f64 - rte_origin;
        if (target_rte - eye_rte).length_squared() <= 1e-24 {
            return DMat4::from_translation(-eye_rte);
        }
        DMat4::look_at_rh(eye_rte, target_rte, self.up_f64)
    }

    /// Projection matrix in `f64` for `convention` and `aspect`.
    #[must_use]
    pub fn proj_f64(&self, convention: DepthConvention, aspect: f64) -> DMat4 {
        self.projection.matrix_f64(convention, aspect)
    }

    /// Combined Relative-to-Eye view-projection matrix in `f64`.
    #[must_use]
    pub fn view_proj_rte_f64(
        &self,
        rte_origin: DVec3,
        convention: DepthConvention,
        aspect: f64,
    ) -> DMat4 {
        self.proj_f64(convention, aspect) * self.view_rte_f64(rte_origin)
    }

    /// Computes a cropped `f64` view-projection matrix mapping `roi` inside `viewport` onto NDC
    /// `[-1, 1] x [-1, 1]` while preserving exact depth values (used by `GpuIdPickBackend`).
    #[must_use]
    pub fn cropped_view_proj_rte_f64(
        &self,
        rte_origin: DVec3,
        convention: DepthConvention,
        viewport: ViewportRect,
        roi: PickRoi,
    ) -> DMat4 {
        let aspect = (viewport.width as f64).max(1.0) / (viewport.height as f64).max(1.0);
        let base_vp = self.view_proj_rte_f64(rte_origin, convention, aspect);
        crop_ndc_matrix_f64(viewport, roi) * base_vp
    }

    /// Unprojects a viewport pixel coordinate into a world-space [`Ray64`] in full `f64` precision.
    #[must_use]
    pub fn unproject_ray_f64(
        &self,
        viewport_pt: DVec2,
        viewport: ViewportRect,
        convention: DepthConvention,
    ) -> Ray64 {
        let aspect = (viewport.width as f64).max(1.0) / (viewport.height as f64).max(1.0);
        let rte_origin = self.rte_origin_f64();
        let vp_rte = self.view_proj_rte_f64(rte_origin, convention, aspect);
        let inv_vp_rte = vp_rte.inverse();
        viewport_to_ray64(viewport_pt, viewport, inv_vp_rte, rte_origin, convention)
    }

    /// Bumps the monotonic camera revision counter (invalidating in-flight pick tickets).
    pub fn bump_revision(&mut self) -> u64 {
        self.revision = self.revision.saturating_add(1);
        self.revision
    }
}

/// Computes the `f64` NDC crop transform mapping sub-rectangle `roi` within `viewport` to full NDC
/// `[-1, 1] x [-1, 1]` without modifying NDC `z` or clip `w`.
#[must_use]
pub fn crop_ndc_matrix_f64(viewport: ViewportRect, roi: PickRoi) -> DMat4 {
    let vw = (viewport.width as f64).max(1.0);
    let vh = (viewport.height as f64).max(1.0);
    let rw = (roi.width as f64).max(1.0);
    let rh = (roi.height as f64).max(1.0);

    let sx = vw / rw;
    let sy = vh / rh;

    let roi_cx = (roi.x as f64 - viewport.x as f64) + 0.5 * rw;
    let roi_cy = (roi.y as f64 - viewport.y as f64) + 0.5 * rh;

    let ndc_cx = (roi_cx / vw) * 2.0 - 1.0;
    let ndc_cy = 1.0 - (roi_cy / vh) * 2.0;

    DMat4::from_translation(DVec3::new(-ndc_cx * sx, -ndc_cy * sy, 0.0))
        * DMat4::from_scale(DVec3::new(sx, sy, 1.0))
}

/// 3D perspective camera for 3D viewports and orbit/flying controls (`f32` facade-compatible).
///
/// Upgraded with full `f64` RTE projection and unprojection helpers via [`Camera3D64`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera3D {
    pub position: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    pub fov_y_rad: f32,
    pub near: f32,
    pub far: f32,
}

impl Default for Camera3D {
    fn default() -> Self {
        Self {
            position: Vec3::new(0.0, 5.0, 10.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_rad: 45.0_f32.to_radians(),
            near: 0.1,
            far: 1000.0,
        }
    }
}

impl Camera3D {
    pub fn new(position: Vec3, target: Vec3) -> Self {
        Self {
            position,
            target,
            ..Default::default()
        }
    }

    pub fn view_matrix(&self) -> Mat4 {
        Mat4::look_at_rh(self.position, self.target, self.up)
    }

    pub fn proj_matrix(&self, aspect: f32) -> Mat4 {
        Mat4::perspective_rh(self.fov_y_rad, aspect, self.near, self.far)
    }

    pub fn view_proj_matrix(&self, aspect: f32) -> Mat4 {
        self.proj_matrix(aspect) * self.view_matrix()
    }

    /// Promotes this `f32` camera into a full `f64` [`Camera3D64`].
    #[must_use]
    pub fn to_camera64(&self, convention: DepthConvention) -> Camera3D64 {
        Camera3D64 {
            eye_f64: self.position.as_dvec3(),
            target_f64: self.target.as_dvec3(),
            up_f64: self.up.as_dvec3(),
            projection: Projection3D::Perspective {
                fov_y: self.fov_y_rad as f64,
                near: self.near as f64,
                far: self.far as f64,
            },
            depth_convention: convention,
            revision: 1,
        }
    }

    /// Pure rotation view matrix in `f64`.
    #[must_use]
    pub fn view_rot_f64(&self) -> DMat4 {
        self.to_camera64(DepthConvention::StandardZeroToOne)
            .view_rot_f64()
    }

    /// Combined RTE view-projection matrix in `f64`.
    #[must_use]
    pub fn view_proj_rte_f64(
        &self,
        rte_origin: DVec3,
        convention: DepthConvention,
        aspect: f64,
    ) -> DMat4 {
        self.to_camera64(convention)
            .view_proj_rte_f64(rte_origin, convention, aspect)
    }

    /// Unprojects a viewport pixel coordinate into a world-space [`Ray64`] in `f64`.
    #[must_use]
    pub fn unproject_ray_f64(
        &self,
        viewport_pt: DVec2,
        viewport: ViewportRect,
        convention: DepthConvention,
    ) -> Ray64 {
        self.to_camera64(convention)
            .unproject_ray_f64(viewport_pt, viewport, convention)
    }
}
