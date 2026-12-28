//! Per-instance AABB frustum culling for the instanced render pipelines.
//!
//! Wraps Bevy's [`Aabb`] and [`Frustum`] primitives so instanced batches reuse
//! Bevy's frustum extraction and zero-allocation oriented-box intersection tests.

use bevy::camera::primitives::{Aabb, Frustum, MeshAabb};
use bevy::math::{Affine3A, Mat3A, Mat4, Vec3, Vec3A};
use bevy::shape::{HalfSpace, ViewFrustum};

use crate::batch::InstanceTransform;

/// Axis-aligned bounding box defined by center and half-extents.
#[derive(Debug, Clone, Copy)]
pub struct AABB {
    /// Center of the bounding box.
    pub center: Vec3,
    /// Half-extents (distance from center to each face).
    pub half_extents: Vec3,
}

impl AABB {
    /// Create an AABB from min/max corners.
    pub fn from_min_max(min: Vec3, max: Vec3) -> Self {
        let aabb = Aabb::from_min_max(min, max);
        Self {
            center: aabb.center.into(),
            half_extents: aabb.half_extents.into(),
        }
    }

    /// Create an AABB from a mesh's vertex positions via Bevy's [`MeshAabb::get_aabb`].
    pub fn from_mesh(mesh: &bevy::render::mesh::Mesh) -> Option<Self> {
        let aabb = mesh.get_aabb()?;
        Some(Self {
            center: aabb.center.into(),
            half_extents: aabb.half_extents.into(),
        })
    }

    #[inline]
    fn to_bevy(self) -> Aabb {
        Aabb {
            center: Vec3A::from(self.center),
            half_extents: Vec3A::from(self.half_extents),
        }
    }

    /// Transform this AABB by a matrix, returning a conservative enclosing AABB
    /// without heap allocations.
    pub fn transform(&self, matrix: &Mat4) -> Self {
        let linear_abs = Mat3A::from_cols(
            Vec3A::from_vec4(matrix.x_axis).abs(),
            Vec3A::from_vec4(matrix.y_axis).abs(),
            Vec3A::from_vec4(matrix.z_axis).abs(),
        );
        let center = matrix.transform_point3(self.center);
        let half_extents: Vec3 = (linear_abs * Vec3A::from(self.half_extents)).into();
        Self {
            center,
            half_extents,
        }
    }
}

/// A single frustum plane: `abc.dot(p) + d >= 0` for points inside the frustum.
#[derive(Debug, Clone, Copy)]
pub struct FrustumPlane {
    /// Unit normal vector pointing into the frustum.
    pub abc: Vec3,
    /// Signed distance from origin.
    pub d: f32,
}

impl FrustumPlane {
    /// Test if a point is inside (or on the boundary of) this plane.
    #[inline]
    pub fn contains_point(&self, point: &Vec3) -> bool {
        self.abc.dot(*point) + self.d >= 0.0
    }

    /// Test if an AABB is inside (or intersecting) this plane.
    #[inline]
    pub fn contains_aabb(&self, aabb: &AABB) -> bool {
        let r = self.abc.abs().dot(aabb.half_extents);
        self.abc.dot(aabb.center) + self.d + r >= 0.0
    }
}

/// Six frustum planes backed by Bevy's [`Frustum`].
#[derive(Debug, Clone)]
pub struct FrustumPlanes {
    frustum: Frustum,
    /// Exposed plane normals and distances matching `frustum.half_spaces`.
    pub planes: [FrustumPlane; 6],
}

impl FrustumPlanes {
    /// Extract frustum planes from a view-projection matrix (`clip_from_world`).
    pub fn from_view_projection(vp: &Mat4) -> Self {
        let mut frustum = Frustum(ViewFrustum::from_clip_from_world(vp));
        // Orient any plane facing away from the clip center inward so both
        // standard and reverse-Z projections work consistently.
        let det = vp.determinant();
        if det.is_finite() && det.abs() > 1e-12 {
            let inside = vp.inverse().project_point3(Vec3::new(0.0, 0.0, 0.5));
            let inside_a = Vec3A::from(inside);
            for hs in &mut frustum.half_spaces {
                let n = hs.normal();
                if n.length_squared() > 0.0 && n.dot(inside_a) + hs.d() < 0.0 {
                    *hs = HalfSpace::new(-hs.normal_d());
                }
            }
        }
        let planes = frustum.half_spaces.map(|hs| {
            let v = hs.normal_d();
            let len = v.truncate().length();
            if len > 0.0 {
                FrustumPlane {
                    abc: v.truncate() / len,
                    d: v.w / len,
                }
            } else {
                FrustumPlane {
                    abc: Vec3::ZERO,
                    d: 1.0,
                }
            }
        });
        Self { frustum, planes }
    }

    /// Test if an AABB intersects the frustum (is inside all 6 planes).
    #[inline]
    pub fn contains_aabb(&self, aabb: &AABB) -> bool {
        self.planes.iter().all(|p| p.contains_aabb(aabb))
    }

    /// Test if a point is inside the frustum.
    #[inline]
    pub fn contains_point(&self, point: &Vec3) -> bool {
        self.planes.iter().all(|p| p.contains_point(point))
    }

    #[inline]
    fn intersects_instance(&self, base_aabb: &Aabb, transform: &InstanceTransform) -> bool {
        let affine = Affine3A::from_cols(
            Vec3A::from_vec4(transform.col0),
            Vec3A::from_vec4(transform.col1),
            Vec3A::from_vec4(transform.col2),
            Vec3A::from_vec4(transform.col3),
        );
        self.frustum.intersects_obb(base_aabb, &affine, true, true)
    }
}

/// Count how many instances intersect `frustum` without allocating.
pub fn count_visible_instances(
    frustum: &FrustumPlanes,
    base_aabb: &AABB,
    transforms: &[InstanceTransform],
) -> usize {
    let aabb = base_aabb.to_bevy();
    transforms
        .iter()
        .filter(|t| frustum.intersects_instance(&aabb, t))
        .count()
}

/// Cull instances against a frustum, returning indices of visible instances.
pub fn cull_instances(
    frustum: &FrustumPlanes,
    base_aabb: &AABB,
    transforms: &[InstanceTransform],
) -> Vec<u32> {
    let aabb = base_aabb.to_bevy();
    let mut visible = Vec::with_capacity(transforms.len());
    for (i, transform) in transforms.iter().enumerate() {
        if frustum.intersects_instance(&aabb, transform) {
            visible.push(i as u32);
        }
    }
    visible
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::math::{Quat, proj};

    fn perspective_vp(fov: f32, aspect: f32, near: f32, far: f32, cam_z: f32) -> Mat4 {
        let proj = proj::perspective(fov, aspect, near, far);
        let view = Mat4::from_translation(Vec3::new(0.0, 0.0, -cam_z));
        proj * view
    }

    fn trs(x: f32, y: f32, z: f32) -> InstanceTransform {
        InstanceTransform::from_trs(Vec3::new(x, y, z), Quat::IDENTITY, Vec3::ONE)
    }

    #[test]
    fn aabb_from_min_max() {
        let aabb = AABB::from_min_max(Vec3::new(-1.0, -2.0, -3.0), Vec3::new(1.0, 2.0, 3.0));
        assert!((aabb.center - Vec3::ZERO).length() < 1e-5);
        assert!((aabb.half_extents - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-5);
    }

    #[test]
    fn aabb_transform_identity_and_translation() {
        let aabb = AABB::from_min_max(Vec3::new(-1.0, -1.0, -1.0), Vec3::new(1.0, 1.0, 1.0));
        let id = aabb.transform(&Mat4::IDENTITY);
        assert!((id.center - aabb.center).length() < 1e-5);
        assert!((id.half_extents - aabb.half_extents).length() < 1e-5);

        let moved = aabb.transform(&Mat4::from_translation(Vec3::new(5.0, 0.0, 0.0)));
        assert!((moved.center - Vec3::new(5.0, 0.0, 0.0)).length() < 1e-5);
        assert!((moved.half_extents - Vec3::new(1.0, 1.0, 1.0)).length() < 1e-5);
    }

    #[test]
    fn frustum_plane_contains_point_and_aabb() {
        let plane = FrustumPlane {
            abc: Vec3::new(0.0, 0.0, 1.0),
            d: 5.0,
        };
        assert!(plane.contains_point(&Vec3::ZERO));
        assert!(plane.contains_point(&Vec3::new(0.0, 0.0, -4.0)));
        assert!(!plane.contains_point(&Vec3::new(0.0, 0.0, -6.0)));

        let inside = AABB::from_min_max(Vec3::splat(-1.0), Vec3::splat(1.0));
        assert!(plane.contains_aabb(&inside));

        let outside = AABB::from_min_max(Vec3::new(-1.0, -1.0, -10.0), Vec3::new(1.0, 1.0, -6.0));
        assert!(!plane.contains_aabb(&outside));
    }

    #[test]
    fn frustum_planes_from_perspective_and_infinite_reverse_z() {
        let vp = perspective_vp(1.0, 16.0 / 9.0, 0.1, 100.0, 5.0);
        let frustum = FrustumPlanes::from_view_projection(&vp);
        assert!(frustum.contains_point(&Vec3::ZERO));
        assert!(!frustum.contains_point(&Vec3::new(0.0, 0.0, 10.0)));

        let rev_proj = proj::perspective_infinite_reverse(1.0, 16.0 / 9.0, 0.1);
        let rev_vp = rev_proj * Mat4::from_translation(Vec3::new(0.0, 0.0, -5.0));
        let rev_frustum = FrustumPlanes::from_view_projection(&rev_vp);
        assert!(rev_frustum.contains_point(&Vec3::ZERO));
        assert!(!rev_frustum.contains_point(&Vec3::new(0.0, 0.0, 10.0)));
    }

    #[test]
    fn cull_and_count_agree_across_projections() {
        let base_aabb = AABB::from_min_max(Vec3::splat(-0.2), Vec3::splat(0.2));
        let transforms = vec![
            trs(0.0, 0.0, 0.0),
            trs(1.0, 0.0, 0.0),
            trs(-1.0, 0.0, 0.0),
            trs(50.0, 0.0, 0.0),
            trs(0.0, 0.0, 20.0), // behind camera
        ];

        for vp in [
            perspective_vp(1.0, 1.0, 0.1, 100.0, 5.0),
            proj::perspective_infinite_reverse(1.0, 1.0, 0.1)
                * Mat4::from_translation(Vec3::new(0.0, 0.0, -5.0)),
            proj::orthographic(-5.0, 5.0, -5.0, 5.0, 0.1, 100.0)
                * Mat4::from_translation(Vec3::new(0.0, 0.0, -5.0)),
        ] {
            let frustum = FrustumPlanes::from_view_projection(&vp);
            let visible = cull_instances(&frustum, &base_aabb, &transforms);
            let count = count_visible_instances(&frustum, &base_aabb, &transforms);
            assert_eq!(visible.len(), count);
            assert_eq!(visible, vec![0, 1, 2]);
        }
    }

    #[test]
    fn cull_instances_empty() {
        let frustum = FrustumPlanes::from_view_projection(&Mat4::IDENTITY);
        let base_aabb = AABB::from_min_max(Vec3::ZERO, Vec3::ONE);
        assert!(cull_instances(&frustum, &base_aabb, &[]).is_empty());
        assert_eq!(count_visible_instances(&frustum, &base_aabb, &[]), 0);
    }
}
