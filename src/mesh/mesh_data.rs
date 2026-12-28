//! Pure-Rust mesh interchange buffer for converting plain `glam` vertex/index
//! slices into [`Mesh`] assets compatible with `GradMeshMaterial`,
//! `GradMeshMaterial2d`, `InstancedRenderPlugin`, and `StandaloneRenderPlugin`.

use std::fmt;

use bevy::asset::RenderAssetUsages;
use bevy::math::{Vec2, Vec3, Vec4};
use bevy::mesh::{Indices, PrimitiveTopology, VertexAttributeValues};
use bevy::render::mesh::Mesh;

use crate::mesh::mesh_utils::{apply_box_projected_uvs, compute_analytic_tangents};

/// Validation or conversion failure when bridging [`MeshData`] and Bevy [`Mesh`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MeshDataError {
    /// The source mesh does not use [`PrimitiveTopology::TriangleList`].
    InvalidTopology(PrimitiveTopology),
    /// The source mesh has no `Float32x3` [`Mesh::ATTRIBUTE_POSITION`] buffer.
    MissingPositions,
    /// A vertex attribute buffer length does not match `positions.len()`.
    AttributeLengthMismatch {
        attribute: &'static str,
        expected: usize,
        actual: usize,
    },
    /// An index references a vertex past `positions.len()`.
    IndexOutOfBounds { index: u32, vertex_count: usize },
    /// Triangle index buffer length is not a multiple of 3.
    UnalignedIndices { len: usize },
    /// A vertex position contains `NaN` or infinite components.
    NonFinitePosition { index: usize },
}

impl fmt::Display for MeshDataError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTopology(topo) => {
                write!(f, "expected TriangleList topology, got {topo:?}")
            }
            Self::MissingPositions => write!(f, "mesh is missing Float32x3 ATTRIBUTE_POSITION"),
            Self::AttributeLengthMismatch {
                attribute,
                expected,
                actual,
            } => write!(
                f,
                "attribute `{attribute}` length {actual} does not match vertex count {expected}"
            ),
            Self::IndexOutOfBounds {
                index,
                vertex_count,
            } => write!(
                f,
                "triangle index {index} is out of bounds for {vertex_count} vertices"
            ),
            Self::UnalignedIndices { len } => {
                write!(f, "triangle index count {len} is not a multiple of 3")
            }
            Self::NonFinitePosition { index } => {
                write!(f, "vertex position at index {index} is not finite")
            }
        }
    }
}

impl std::error::Error for MeshDataError {}

/// Pure-Rust triangle mesh interchange buffer.
///
/// External geometry crates can populate [`MeshData`] from plain `glam` slices
/// and call [`MeshData::to_bevy_mesh`] (or [`MeshData::try_to_bevy_mesh`]) to
/// produce a Bevy [`Mesh`] with `ATTRIBUTE_POSITION`, `ATTRIBUTE_NORMAL`,
/// `ATTRIBUTE_UV_0`, `ATTRIBUTE_TANGENT`, and optional `ATTRIBUTE_COLOR`.
///
/// When `normals`, `uvs`, or `tangents` are omitted, conversion synthesizes
/// area-weighted vertex normals, upright box-projected UVs via
/// [`apply_box_projected_uvs`], and analytic tangents via
/// [`compute_analytic_tangents`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MeshData {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub uvs: Vec<Vec2>,
    pub tangents: Option<Vec<Vec4>>,
    pub colors: Option<Vec<[f32; 4]>>,
    pub indices: Vec<u32>,
}

impl MeshData {
    /// Creates a minimal [`MeshData`] from positions and triangle indices.
    ///
    /// Normals, UVs, and tangents are synthesized automatically during conversion.
    #[must_use]
    pub fn new(positions: Vec<Vec3>, indices: Vec<u32>) -> Self {
        Self {
            positions,
            normals: Vec::new(),
            uvs: Vec::new(),
            tangents: None,
            colors: None,
            indices,
        }
    }

    /// Constructs [`MeshData`] by copying plain `glam` slices.
    ///
    /// Pass empty slices for `normals` or `uvs` to have them synthesized on conversion.
    #[must_use]
    pub fn from_slices(
        positions: &[Vec3],
        normals: &[Vec3],
        uvs: &[Vec2],
        indices: &[u32],
    ) -> Self {
        Self {
            positions: positions.to_vec(),
            normals: normals.to_vec(),
            uvs: uvs.to_vec(),
            tangents: None,
            colors: None,
            indices: indices.to_vec(),
        }
    }

    /// Sets per-vertex normals.
    #[must_use]
    pub fn with_normals(mut self, normals: Vec<Vec3>) -> Self {
        self.normals = normals;
        self
    }

    /// Sets per-vertex UV coordinates (`ATTRIBUTE_UV_0`).
    #[must_use]
    pub fn with_uvs(mut self, uvs: Vec<Vec2>) -> Self {
        self.uvs = uvs;
        self
    }

    /// Sets per-vertex tangents (`ATTRIBUTE_TANGENT`, XYZ tangent + W handedness).
    #[must_use]
    pub fn with_tangents(mut self, tangents: Vec<Vec4>) -> Self {
        self.tangents = Some(tangents);
        self
    }

    /// Sets per-vertex linear RGBA colors (`ATTRIBUTE_COLOR`).
    #[must_use]
    pub fn with_colors(mut self, colors: Vec<[f32; 4]>) -> Self {
        self.colors = Some(colors);
        self
    }

    /// Validates vertex finiteness, attribute length parity, and triangle indices.
    pub fn validate(&self) -> Result<(), MeshDataError> {
        let count = self.positions.len();
        let check_len = |attribute, actual| {
            (actual == count).then_some(()).ok_or(
                MeshDataError::AttributeLengthMismatch {
                    attribute,
                    expected: count,
                    actual,
                },
            )
        };
        if let Some(index) = self.positions.iter().position(|p| !p.is_finite()) {
            return Err(MeshDataError::NonFinitePosition { index });
        }
        if !self.normals.is_empty() {
            check_len("normals", self.normals.len())?;
        }
        if !self.uvs.is_empty() {
            check_len("uvs", self.uvs.len())?;
        }
        if let Some(ref tangents) = self.tangents {
            check_len("tangents", tangents.len())?;
        }
        if let Some(ref colors) = self.colors {
            check_len("colors", colors.len())?;
        }
        if !self.indices.len().is_multiple_of(3) {
            return Err(MeshDataError::UnalignedIndices {
                len: self.indices.len(),
            });
        }
        if let Some(&index) = self.indices.iter().find(|&&i| (i as usize) >= count) {
            return Err(MeshDataError::IndexOutOfBounds {
                index,
                vertex_count: count,
            });
        }
        Ok(())
    }

    /// Validates this buffer and converts it into a Bevy [`Mesh`].
    pub fn try_to_bevy_mesh(&self) -> Result<Mesh, MeshDataError> {
        self.validate()?;
        Ok(self.to_bevy_mesh())
    }

    /// Converts this buffer into a Bevy [`Mesh`] with attributes expected by
    /// `GradMeshMaterial`, `GradMeshMaterial2d`, `InstancedRenderPlugin`, and
    /// `StandaloneRenderPlugin`.
    ///
    /// Missing `normals` are computed as area-weighted smooth normals; missing `uvs`
    /// are generated with [`apply_box_projected_uvs`]; missing `tangents` (or tangents
    /// invalidated by UV seam splitting) are generated with [`compute_analytic_tangents`].
    #[must_use]
    pub fn to_bevy_mesh(&self) -> Mesh {
        let mut mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        );

        let vert_count = self.positions.len();
        let raw_positions: Vec<[f32; 3]> = self.positions.iter().map(Vec3::to_array).collect();
        let raw_normals: Vec<[f32; 3]> = if self.normals.len() == vert_count {
            self.normals.iter().map(Vec3::to_array).collect()
        } else {
            compute_area_weighted_normals(&self.positions, &self.indices)
        };

        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, raw_positions);
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, raw_normals);

        if let Some(ref colors) = self.colors
            && colors.len() == vert_count
        {
            mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors.clone());
        }

        if !self.indices.is_empty() {
            mesh.insert_indices(Indices::U32(self.indices.clone()));
        }

        if vert_count == 0 {
            mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, Vec::<[f32; 2]>::new());
            mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, Vec::<[f32; 4]>::new());
            return mesh;
        }

        if self.uvs.len() == vert_count {
            let raw_uvs: Vec<[f32; 2]> = self.uvs.iter().map(Vec2::to_array).collect();
            mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, raw_uvs);
        } else {
            apply_box_projected_uvs(&mut mesh, 1.0, Vec3::ONE);
        }

        if let Some(ref tangents) = self.tangents
            && tangents.len() == mesh.count_vertices()
        {
            let raw_tangents: Vec<[f32; 4]> = tangents.iter().map(Vec4::to_array).collect();
            mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, raw_tangents);
        } else {
            compute_analytic_tangents(&mut mesh, Vec3::ONE);
        }

        mesh
    }

    /// Extracts a [`MeshData`] snapshot from a Bevy `TriangleList` [`Mesh`].
    pub fn from_bevy_mesh(mesh: &Mesh) -> Result<Self, MeshDataError> {
        let topology = mesh.primitive_topology();
        if topology != PrimitiveTopology::TriangleList {
            return Err(MeshDataError::InvalidTopology(topology));
        }

        let Some(VertexAttributeValues::Float32x3(raw_positions)) =
            mesh.attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            return Err(MeshDataError::MissingPositions);
        };
        let count = raw_positions.len();
        let positions: Vec<Vec3> = raw_positions.iter().copied().map(Vec3::from_array).collect();

        let normals = match mesh.attribute(Mesh::ATTRIBUTE_NORMAL) {
            Some(VertexAttributeValues::Float32x3(raw)) if raw.len() == count => {
                raw.iter().copied().map(Vec3::from_array).collect()
            }
            _ => Vec::new(),
        };

        let uvs = match mesh.attribute(Mesh::ATTRIBUTE_UV_0) {
            Some(VertexAttributeValues::Float32x2(raw)) if raw.len() == count => {
                raw.iter().copied().map(Vec2::from_array).collect()
            }
            _ => Vec::new(),
        };

        let tangents = match mesh.attribute(Mesh::ATTRIBUTE_TANGENT) {
            Some(VertexAttributeValues::Float32x4(raw)) if raw.len() == count => {
                Some(raw.iter().copied().map(Vec4::from_array).collect())
            }
            _ => None,
        };

        let colors = match mesh.attribute(Mesh::ATTRIBUTE_COLOR) {
            Some(VertexAttributeValues::Float32x4(raw)) if raw.len() == count => Some(raw.clone()),
            _ => None,
        };

        let indices: Vec<u32> = match mesh.indices() {
            Some(Indices::U32(idx)) => idx.clone(),
            Some(Indices::U16(idx)) => idx.iter().map(|&i| u32::from(i)).collect(),
            None => {
                let tri_verts = (count / 3) * 3;
                (0..tri_verts)
                    .map(|i| u32::try_from(i).unwrap_or(u32::MAX))
                    .collect()
            }
        };

        if !indices.len().is_multiple_of(3) {
            return Err(MeshDataError::UnalignedIndices { len: indices.len() });
        }
        for &index in &indices {
            if (index as usize) >= count {
                return Err(MeshDataError::IndexOutOfBounds {
                    index,
                    vertex_count: count,
                });
            }
        }

        Ok(Self {
            positions,
            normals,
            uvs,
            tangents,
            colors,
            indices,
        })
    }
}

impl TryFrom<&Mesh> for MeshData {
    type Error = MeshDataError;

    fn try_from(mesh: &Mesh) -> Result<Self, Self::Error> {
        Self::from_bevy_mesh(mesh)
    }
}

fn compute_area_weighted_normals(positions: &[Vec3], indices: &[u32]) -> Vec<[f32; 3]> {
    let count = positions.len();
    let mut accum = vec![Vec3::ZERO; count];

    let mut add_tri = |i0: usize, i1: usize, i2: usize| {
        if i0 >= count || i1 >= count || i2 >= count {
            return;
        }
        let cross = (positions[i1] - positions[i0]).cross(positions[i2] - positions[i0]);
        if cross.is_finite() {
            accum[i0] += cross;
            accum[i1] += cross;
            accum[i2] += cross;
        }
    };

    if indices.is_empty() {
        for base in (0..count).step_by(3) {
            if base + 2 < count {
                add_tri(base, base + 1, base + 2);
            }
        }
    } else {
        for &[i0, i1, i2] in indices.as_chunks::<3>().0 {
            add_tri(i0 as usize, i1 as usize, i2 as usize);
        }
    }

    accum
        .into_iter()
        .map(|n| {
            let unit = if n.is_finite() && n.length_squared() > 1e-12 {
                n.normalize()
            } else {
                Vec3::Y
            };
            unit.to_array()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_quad_data() -> MeshData {
        MeshData::from_slices(
            &[
                Vec3::new(-0.5, -0.5, 0.0),
                Vec3::new(0.5, -0.5, 0.0),
                Vec3::new(0.5, 0.5, 0.0),
                Vec3::new(-0.5, 0.5, 0.0),
            ],
            &[Vec3::Z; 4],
            &[
                Vec2::new(0.0, 1.0),
                Vec2::new(1.0, 1.0),
                Vec2::new(1.0, 0.0),
                Vec2::new(0.0, 0.0),
            ],
            &[0, 1, 2, 0, 2, 3],
        )
    }

    #[test]
    fn round_trip_preserves_explicit_attributes() {
        let tangents = vec![Vec4::new(1.0, 0.0, 0.0, 1.0); 4];
        let colors = vec![
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
        ];
        let data = unit_quad_data()
            .with_tangents(tangents)
            .with_colors(colors);

        let mesh = data.try_to_bevy_mesh().expect("valid quad should convert");
        let recovered = MeshData::try_from(&mesh).expect("valid mesh should round-trip");
        assert_eq!(recovered, data);
    }

    #[test]
    fn omitted_normals_uvs_and_tangents_are_synthesized() {
        let data = MeshData::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ],
            vec![0, 1, 2],
        );

        let mesh = data.try_to_bevy_mesh().expect("minimal triangle converts");
        assert_eq!(mesh.count_vertices(), 3);
        assert!(mesh.attribute(Mesh::ATTRIBUTE_POSITION).is_some());
        assert!(mesh.attribute(Mesh::ATTRIBUTE_NORMAL).is_some());
        assert!(mesh.attribute(Mesh::ATTRIBUTE_UV_0).is_some());
        assert!(mesh.attribute(Mesh::ATTRIBUTE_TANGENT).is_some());
        assert!(mesh.attribute(Mesh::ATTRIBUTE_COLOR).is_none());

        let recovered = MeshData::try_from(&mesh).unwrap();
        for n in &recovered.normals {
            assert!((*n - Vec3::Z).length() < 1e-5);
        }
        assert_eq!(recovered.uvs.len(), 3);
        assert_eq!(recovered.tangents.as_ref().map(Vec::len), Some(3));
    }

    #[test]
    fn empty_mesh_data_converts_without_panicking() {
        let data = MeshData::default();
        let mesh = data.try_to_bevy_mesh().expect("empty mesh is valid");
        assert_eq!(mesh.count_vertices(), 0);
        assert!(mesh.attribute(Mesh::ATTRIBUTE_POSITION).is_some());
        assert!(mesh.attribute(Mesh::ATTRIBUTE_NORMAL).is_some());
        assert!(mesh.attribute(Mesh::ATTRIBUTE_UV_0).is_some());
        assert!(mesh.attribute(Mesh::ATTRIBUTE_TANGENT).is_some());

        let recovered = MeshData::try_from(&mesh).unwrap();
        assert!(recovered.positions.is_empty());
        assert!(recovered.indices.is_empty());
    }

    #[test]
    fn degenerate_triangle_gets_finite_unit_normals_and_tangents() {
        let data = MeshData::new(
            vec![Vec3::ZERO, Vec3::new(1.0, 0.0, 0.0), Vec3::new(2.0, 0.0, 0.0)],
            vec![0, 1, 2],
        );
        let mesh = data.try_to_bevy_mesh().unwrap();
        let recovered = MeshData::try_from(&mesh).unwrap();
        for n in &recovered.normals {
            assert!(n.is_finite());
            assert!((n.length() - 1.0).abs() < 1e-5);
        }
        for t in recovered.tangents.unwrap() {
            assert!(t.is_finite());
        }
    }

    #[test]
    fn validation_rejects_malformed_inputs() {
        let bad_normals = MeshData::new(vec![Vec3::ZERO; 3], vec![0, 1, 2])
            .with_normals(vec![Vec3::Y; 2]);
        assert!(matches!(
            bad_normals.try_to_bevy_mesh(),
            Err(MeshDataError::AttributeLengthMismatch {
                attribute: "normals",
                expected: 3,
                actual: 2
            })
        ));

        let bad_indices = MeshData::new(vec![Vec3::ZERO; 3], vec![0, 1]);
        assert_eq!(
            bad_indices.try_to_bevy_mesh().unwrap_err(),
            MeshDataError::UnalignedIndices { len: 2 }
        );

        let oob = MeshData::new(vec![Vec3::ZERO; 3], vec![0, 1, 3]);
        assert_eq!(
            oob.try_to_bevy_mesh().unwrap_err(),
            MeshDataError::IndexOutOfBounds {
                index: 3,
                vertex_count: 3
            }
        );

        let nan_pos = MeshData::new(vec![Vec3::new(f32::NAN, 0.0, 0.0)], vec![]);
        assert_eq!(
            nan_pos.try_to_bevy_mesh().unwrap_err(),
            MeshDataError::NonFinitePosition { index: 0 }
        );
    }

    #[test]
    fn from_bevy_mesh_rejects_non_triangle_list_and_handles_u16_indices() {
        let line_mesh = Mesh::new(
            PrimitiveTopology::LineList,
            RenderAssetUsages::default(),
        );
        assert_eq!(
            MeshData::try_from(&line_mesh).unwrap_err(),
            MeshDataError::InvalidTopology(PrimitiveTopology::LineList)
        );

        let mut u16_mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        );
        u16_mesh.insert_attribute(
            Mesh::ATTRIBUTE_POSITION,
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        );
        u16_mesh.insert_indices(Indices::U16(vec![0, 1, 2]));
        let extracted = MeshData::try_from(&u16_mesh).unwrap();
        assert_eq!(extracted.indices, vec![0, 1, 2]);
    }

    #[cfg(not(target_arch = "wasm32"))]
    mod prop_tests {
        use super::*;
        use proptest::prelude::*;

        fn arb_finite_vec3() -> impl Strategy<Value = Vec3> {
            (-100.0f32..100.0, -100.0f32..100.0, -100.0f32..100.0)
                .prop_map(|(x, y, z)| Vec3::new(x, y, z))
        }

        fn arb_mesh_data() -> impl Strategy<Value = MeshData> {
            prop::collection::vec(arb_finite_vec3(), 3..24).prop_flat_map(|positions| {
                let n = positions.len();
                let tri_count = 1..=16usize;
                let indices = prop::collection::vec(
                    (0..n as u32, 0..n as u32, 0..n as u32),
                    tri_count,
                )
                .prop_map(|tris| tris.into_iter().flat_map(|(a, b, c)| [a, b, c]).collect());

                (Just(positions), indices, any::<bool>(), any::<bool>()).prop_map(
                    |(positions, indices, with_uvs, with_colors)| {
                        let len = positions.len();
                        let mut data = MeshData::new(positions, indices);
                        if with_uvs {
                            data.uvs = (0..len)
                                .map(|i| Vec2::new(i as f32 * 0.1, i as f32 * 0.2))
                                .collect();
                        }
                        if with_colors {
                            data.colors = Some(vec![[0.25, 0.5, 0.75, 1.0]; len]);
                        }
                        data
                    },
                )
            })
        }

        proptest! {
            #[test]
            fn valid_mesh_data_always_produces_aligned_complete_bevy_mesh(data in arb_mesh_data()) {
                let mesh = data.try_to_bevy_mesh().expect("generated data is valid");
                let vcount = mesh.count_vertices();
                let extracted = MeshData::try_from(&mesh).expect("converted mesh must round-trip");

                prop_assert_eq!(extracted.positions.len(), vcount);
                prop_assert_eq!(extracted.normals.len(), vcount);
                prop_assert_eq!(extracted.uvs.len(), vcount);
                prop_assert_eq!(extracted.tangents.as_ref().map(Vec::len), Some(vcount));
                prop_assert_eq!(extracted.colors.is_some(), data.colors.is_some());
                if let Some(ref c) = extracted.colors {
                    prop_assert_eq!(c.len(), vcount);
                }
                for n in &extracted.normals {
                    prop_assert!(n.is_finite());
                }
                for t in extracted.tangents.as_ref().unwrap() {
                    prop_assert!(t.is_finite());
                }
            }
        }
    }
}
