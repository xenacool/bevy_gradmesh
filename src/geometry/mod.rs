//! Mesh builders behind the extruded-polygon, polygon-with-holes, lathe and
//! compound shapes.
//!
//! These are plain functions over vertex data; [`Shape`](crate::Shape) wraps them.

mod extrude;
mod heightfield;
mod sweep;
mod triangulate;
mod types;

#[cfg(test)]
pub(crate) mod test_support;
#[cfg(test)]
mod tests;

pub(crate) use extrude::{
    bezier_2d_points, de_casteljau_points, lathe_mesh, merge_meshes, merge_meshes_with_spans,
    polygon_mesh, polyline_2d_mesh, ribbon_2d_mesh,
};
pub(crate) use heightfield::{heightfield_bounds, heightfield_check, heightfield_mesh};
pub(crate) use sweep::sweep_mesh;
pub(crate) use triangulate::signed_area;
pub use types::{
    HeightfieldBorder, HoleEdge, PartSpan, ShapeBounds, ShapeDetail, SweepFrame, SweepOpening,
    SweepOptions,
};

use bevy::math::{Vec2, Vec3};
use bevy::mesh::Indices;
use bevy::render::mesh::{Mesh, PrimitiveTopology};
use bevy_asset::RenderAssetUsages;

/// Corners sharper than this (cosine of the angle between adjacent edge
/// normals) get a hard edge instead of smooth shading.
pub(super) const SMOOTH_COS: f32 = 0.82;
pub(super) const WHITE: [f32; 4] = [1.0; 4];

#[derive(Default)]
pub(super) struct MeshBuilder {
    pub(super) positions: Vec<Vec3>,
    pub(super) normals: Vec<Vec3>,
    pub(super) uvs: Vec<Vec2>,
    pub(super) colors: Vec<[f32; 4]>,
    pub(super) indices: Vec<u32>,
}

impl MeshBuilder {
    pub(super) fn push(&mut self, p: Vec3, n: Vec3, uv: Vec2, color: [f32; 4]) -> u32 {
        let i = self.positions.len() as u32;
        self.positions.push(p);
        self.normals.push(n);
        self.uvs.push(uv);
        self.colors.push(color);
        i
    }

    pub(super) fn tri(&mut self, a: u32, b: u32, c: u32) {
        self.indices.extend_from_slice(&[a, b, c]);
    }

    pub(super) fn into_mesh(self, with_colors: bool) -> Mesh {
        let mut mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        );
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, self.positions);
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, self.normals);
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, self.uvs);
        if with_colors {
            mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, self.colors);
        }
        mesh.insert_indices(Indices::U32(self.indices));
        mesh
    }
}
