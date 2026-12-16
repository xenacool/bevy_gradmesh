//! Opt-in, zero-extra-dependency mesh utilities for metric UVs and analytic tangents.
//!
//! These helpers work on any Bevy [`Mesh`] (including meshes built by [`Shape::build`](crate::Shape::build))
//! under both `--features pbr` and `--no-default-features`, without requiring `bevy_mesh/mikktspace`.

use bevy::math::{Vec2, Vec3};
use bevy::mesh::{Indices, VertexAttributeValues};
use bevy::render::mesh::Mesh;

/// Sanitizes a per-axis scale vector so every component is finite and strictly positive.
fn sanitize_scale(scale: Vec3) -> Vec3 {
    let clean = |v: f32| {
        if v.is_finite() && v.abs() > 1e-6 {
            v.abs()
        } else {
            1.0
        }
    };
    Vec3::new(clean(scale.x), clean(scale.y), clean(scale.z))
}

/// Replaces `Mesh::ATTRIBUTE_UV_0` with metric box-projected (triplanar) UVs.
///
/// Each vertex position is scaled by `scale` (use [`Vec3::ONE`] for unscaled meshes, or
/// the entity's `Transform::scale` when scaling a unit primitive non-uniformly) and
/// projected onto the plane perpendicular to its dominant normal axis so that `1.0` UV
/// unit equals `tile_size` physical units on every face.
///
/// If `tile_size` is non-positive or non-finite it falls back to `1.0`. If the mesh has
/// no `ATTRIBUTE_POSITION` (`Float32x3`) this is a no-op.
pub fn apply_box_projected_uvs(mesh: &mut Mesh, tile_size: f32, scale: Vec3) {
    let tile = if tile_size.is_finite() && tile_size > 1e-6 {
        tile_size
    } else {
        1.0
    };
    let s = sanitize_scale(scale);

    let Some(VertexAttributeValues::Float32x3(positions)) =
        mesh.attribute(Mesh::ATTRIBUTE_POSITION)
    else {
        return;
    };
    let positions = positions.clone();

    let normals: Option<Vec<[f32; 3]>> = match mesh.attribute(Mesh::ATTRIBUTE_NORMAL) {
        Some(VertexAttributeValues::Float32x3(n)) => Some(n.clone()),
        _ => None,
    };

    let inv_tile = 1.0 / tile;
    let mut uvs = Vec::with_capacity(positions.len());

    for (i, pos) in positions.iter().enumerate() {
        let wp = Vec3::new(pos[0] * s.x, pos[1] * s.y, pos[2] * s.z);
        let raw_n = normals
            .as_ref()
            .and_then(|ns| ns.get(i))
            .map_or(Vec3::Y, |n| Vec3::from_array(*n));
        let wn = Vec3::new(raw_n.x / s.x, raw_n.y / s.y, raw_n.z / s.z).normalize_or(Vec3::Y);
        let an = wn.abs();

        let (u, v) = if an.x >= an.y && an.x >= an.z {
            let u = if wn.x >= 0.0 { -wp.z } else { wp.z };
            (u, wp.y)
        } else if an.y >= an.x && an.y >= an.z {
            let v = if wn.y >= 0.0 { wp.z } else { -wp.z };
            (wp.x, v)
        } else {
            let u = if wn.z >= 0.0 { wp.x } else { -wp.x };
            (u, wp.y)
        };

        uvs.push([u * inv_tile, v * inv_tile]);
    }

    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
}

/// Computes finite, unit-length orthonormal tangents (`Mesh::ATTRIBUTE_TANGENT`, `[f32; 4]`)
/// without requiring `mikktspace`.
///
/// When `ATTRIBUTE_POSITION`, `ATTRIBUTE_UV_0`, and triangle indices are present, tangents
/// are aligned to UV derivatives (in `scale`-compensated space) and Gram-Schmidt
/// orthogonalized against each vertex normal with handedness `w ∈ {-1.0, +1.0}`.
/// At degenerate UV seams or spherical poles where the UV derivative vanishes, a smooth
/// analytic orthonormal tangent perpendicular to the vertex normal is used so every vertex
/// is guaranteed finite, unit-length, and orthogonal (`|t.xyz · n| < 1e-4`).
///
/// If the mesh has no `ATTRIBUTE_NORMAL` (`Float32x3`) this is a no-op.
pub fn compute_analytic_tangents(mesh: &mut Mesh, scale: Vec3) {
    let s = sanitize_scale(scale);

    let Some(VertexAttributeValues::Float32x3(normals_raw)) =
        mesh.attribute(Mesh::ATTRIBUTE_NORMAL)
    else {
        return;
    };
    let normals: Vec<Vec3> = normals_raw
        .iter()
        .map(|n| {
            let v = Vec3::from_array(*n);
            if v.is_finite() {
                v.normalize_or(Vec3::Y)
            } else {
                Vec3::Y
            }
        })
        .collect();
    let count = normals.len();

    let mut tan1 = vec![Vec3::ZERO; count];
    let mut tan2 = vec![Vec3::ZERO; count];

    if let (
        Some(VertexAttributeValues::Float32x3(positions)),
        Some(VertexAttributeValues::Float32x2(uvs)),
    ) = (
        mesh.attribute(Mesh::ATTRIBUTE_POSITION),
        mesh.attribute(Mesh::ATTRIBUTE_UV_0),
    ) && positions.len() == count
        && uvs.len() == count
    {
        let mut accumulate = |i0: usize, i1: usize, i2: usize| {
            if i0 >= count || i1 >= count || i2 >= count {
                return;
            }
            let p0 = Vec3::from_array(positions[i0]) * s;
            let p1 = Vec3::from_array(positions[i1]) * s;
            let p2 = Vec3::from_array(positions[i2]) * s;
            let uv0 = Vec2::from_array(uvs[i0]);
            let uv1 = Vec2::from_array(uvs[i1]);
            let uv2 = Vec2::from_array(uvs[i2]);

            let e1 = p1 - p0;
            let e2 = p2 - p0;
            let d1 = uv1 - uv0;
            let d2 = uv2 - uv0;

            let det = d1.x * d2.y - d2.x * d1.y;
            if !det.is_finite() || det.abs() <= 1e-10 {
                return;
            }
            let r = 1.0 / det;
            let sdir = (e1 * d2.y - e2 * d1.y) * r;
            let tdir = (e2 * d1.x - e1 * d2.x) * r;
            if !sdir.is_finite() || !tdir.is_finite() {
                return;
            }
            // Convert scaled-space tangent directions back to local mesh space.
            let sdir_local = sdir / s;
            let tdir_local = tdir / s;
            for idx in [i0, i1, i2] {
                tan1[idx] += sdir_local;
                tan2[idx] += tdir_local;
            }
        };

        match mesh.indices() {
            Some(Indices::U32(idx)) => {
                for tri in idx.chunks_exact(3) {
                    accumulate(tri[0] as usize, tri[1] as usize, tri[2] as usize);
                }
            }
            Some(Indices::U16(idx)) => {
                for tri in idx.chunks_exact(3) {
                    accumulate(tri[0] as usize, tri[1] as usize, tri[2] as usize);
                }
            }
            None => {
                for base in (0..count).step_by(3) {
                    if base + 2 < count {
                        accumulate(base, base + 1, base + 2);
                    }
                }
            }
        }
    }

    let mut tangents = Vec::with_capacity(count);
    for i in 0..count {
        let n = normals[i];
        let t_raw = tan1[i];
        let ortho = t_raw - n * n.dot(t_raw);
        let (t, w) = if ortho.is_finite() && ortho.length_squared() > 1e-10 {
            let t = ortho.normalize();
            let handed = if n.cross(t).dot(tan2[i]) < 0.0 {
                -1.0_f32
            } else {
                1.0_f32
            };
            (t, handed)
        } else {
            // Smooth analytic fallback perpendicular to `n` (handles spherical poles & missing UVs).
            let ref_axis = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
            let t = ref_axis.cross(n).normalize();
            (t, 1.0_f32)
        };
        tangents.push([t.x, t.y, t.z, w]);
    }

    mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, tangents);
}

/// Subdivides triangles whose longest edge exceeds `max_edge_len` by longest-edge
/// midpoint bisection, interpolating positions, normals, UVs, and vertex colors.
///
/// Stops once every edge is `<= max_edge_len` or the triangle count reaches `max_triangles`.
/// Existing primitive triangulation is unchanged unless callers invoke this helper.
pub fn subdivide_mesh(mesh: &mut Mesh, max_edge_len: f32, max_triangles: usize) {
    if !max_edge_len.is_finite() || max_edge_len <= 1e-6 || max_triangles == 0 {
        return;
    }
    let Some(VertexAttributeValues::Float32x3(pos_raw)) =
        mesh.attribute(Mesh::ATTRIBUTE_POSITION)
    else {
        return;
    };
    let mut positions: Vec<Vec3> = pos_raw.iter().map(|p| Vec3::from_array(*p)).collect();
    let mut normals: Option<Vec<Vec3>> = match mesh.attribute(Mesh::ATTRIBUTE_NORMAL) {
        Some(VertexAttributeValues::Float32x3(v)) if v.len() == positions.len() => {
            Some(v.iter().map(|n| Vec3::from_array(*n)).collect())
        }
        _ => None,
    };
    let mut uvs: Option<Vec<Vec2>> = match mesh.attribute(Mesh::ATTRIBUTE_UV_0) {
        Some(VertexAttributeValues::Float32x2(v)) if v.len() == positions.len() => {
            Some(v.iter().map(|u| Vec2::from_array(*u)).collect())
        }
        _ => None,
    };
    let mut colors: Option<Vec<[f32; 4]>> = match mesh.attribute(Mesh::ATTRIBUTE_COLOR) {
        Some(VertexAttributeValues::Float32x4(v)) if v.len() == positions.len() => Some(v.clone()),
        _ => None,
    };

    let mut tris: Vec<[u32; 3]> = match mesh.indices() {
        Some(Indices::U32(idx)) => idx.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect(),
        Some(Indices::U16(idx)) => idx
            .chunks_exact(3)
            .map(|c| [u32::from(c[0]), u32::from(c[1]), u32::from(c[2])])
            .collect(),
        None => (0..positions.len() as u32)
            .collect::<Vec<_>>()
            .chunks_exact(3)
            .map(|c| [c[0], c[1], c[2]])
            .collect(),
    };

    let max_len_sq = max_edge_len * max_edge_len;
    let mut work = Vec::with_capacity(tris.len());

    loop {
        let mut split_any = false;
        work.clear();
        let mut budget = max_triangles.saturating_sub(tris.len());

        for &[i0, i1, i2] in &tris {
            if budget == 0 {
                work.push([i0, i1, i2]);
                continue;
            }
            let p0 = positions[i0 as usize];
            let p1 = positions[i1 as usize];
            let p2 = positions[i2 as usize];
            let d01 = p0.distance_squared(p1);
            let d12 = p1.distance_squared(p2);
            let d20 = p2.distance_squared(p0);
            let longest = d01.max(d12).max(d20);
            if longest <= max_len_sq {
                work.push([i0, i1, i2]);
                continue;
            }
            let (a, b, c) = if d01 >= d12 && d01 >= d20 {
                (i0, i1, i2)
            } else if d12 >= d01 && d12 >= d20 {
                (i1, i2, i0)
            } else {
                (i2, i0, i1)
            };
            let m = positions.len() as u32;
            positions.push(positions[a as usize].lerp(positions[b as usize], 0.5));
            if let Some(ref mut ns) = normals {
                let n = ns[a as usize].lerp(ns[b as usize], 0.5).normalize_or(ns[a as usize]);
                ns.push(n);
            }
            if let Some(ref mut us) = uvs {
                us.push(us[a as usize].lerp(us[b as usize], 0.5));
            }
            if let Some(ref mut cs) = colors {
                let ca = cs[a as usize];
                let cb = cs[b as usize];
                cs.push([
                    0.5 * (ca[0] + cb[0]),
                    0.5 * (ca[1] + cb[1]),
                    0.5 * (ca[2] + cb[2]),
                    0.5 * (ca[3] + cb[3]),
                ]);
            }
            work.push([a, m, c]);
            work.push([m, b, c]);
            budget -= 1;
            split_any = true;
        }

        std::mem::swap(&mut tris, &mut work);
        if !split_any || tris.len() >= max_triangles {
            break;
        }
    }

    mesh.insert_attribute(
        Mesh::ATTRIBUTE_POSITION,
        positions.iter().map(Vec3::to_array).collect::<Vec<_>>(),
    );
    if let Some(ns) = normals {
        mesh.insert_attribute(
            Mesh::ATTRIBUTE_NORMAL,
            ns.iter().map(Vec3::to_array).collect::<Vec<_>>(),
        );
    }
    if let Some(us) = uvs {
        mesh.insert_attribute(
            Mesh::ATTRIBUTE_UV_0,
            us.iter().map(Vec2::to_array).collect::<Vec<_>>(),
        );
    }
    if let Some(cs) = colors {
        mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, cs);
    }
    let flat_indices: Vec<u32> = tris.into_iter().flatten().collect();
    mesh.insert_indices(Indices::U32(flat_indices));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Shape, ShapeDetail};

    #[test]
    fn box_projected_uvs_have_uniform_texel_density_on_non_cubic_box() {
        let size = Vec3::new(2.0, 0.02, 0.5);
        let tile_size = 0.25;
        let mut mesh = Shape::cuboid(size, 0.0, ShapeDetail::Minimal).build();
        apply_box_projected_uvs(&mut mesh, tile_size, Vec3::ONE);

        let VertexAttributeValues::Float32x3(positions) =
            mesh.attribute(Mesh::ATTRIBUTE_POSITION).unwrap()
        else {
            panic!("expected Float32x3 positions");
        };
        let VertexAttributeValues::Float32x2(uvs) = mesh.attribute(Mesh::ATTRIBUTE_UV_0).unwrap()
        else {
            panic!("expected Float32x2 UVs");
        };

        // Check every face (4 vertices per face in build_simple_box) has exact 1/tile_size UV density.
        for face in 0..6 {
            let base = face * 4;
            for &(a, b) in &[(0, 1), (1, 2), (2, 3), (3, 0)] {
                let dp = (Vec3::from_array(positions[base + b])
                    - Vec3::from_array(positions[base + a]))
                .length();
                let duv = (Vec2::from_array(uvs[base + b]) - Vec2::from_array(uvs[base + a]))
                    .length();
                let density = duv / dp;
                assert!(
                    (density - 1.0 / tile_size).abs() < 1e-4,
                    "face {face} edge ({a},{b}): expected texel density {}, got {density}",
                    1.0 / tile_size
                );
            }
        }
    }

    #[test]
    fn box_projected_uvs_respect_non_uniform_scale() {
        let scale = Vec3::new(2.0, 0.02, 0.5);
        let tile_size = 0.5;
        let mut mesh = Shape::cuboid(Vec3::ONE, 0.0, ShapeDetail::Minimal).build();
        apply_box_projected_uvs(&mut mesh, tile_size, scale);

        let VertexAttributeValues::Float32x3(positions) =
            mesh.attribute(Mesh::ATTRIBUTE_POSITION).unwrap()
        else {
            panic!("expected positions");
        };
        let VertexAttributeValues::Float32x2(uvs) = mesh.attribute(Mesh::ATTRIBUTE_UV_0).unwrap()
        else {
            panic!("expected UVs");
        };

        for face in 0..6 {
            let base = face * 4;
            for &(a, b) in &[(0, 1), (1, 2)] {
                let dp = ((Vec3::from_array(positions[base + b])
                    - Vec3::from_array(positions[base + a]))
                    * scale)
                    .length();
                let duv = (Vec2::from_array(uvs[base + b]) - Vec2::from_array(uvs[base + a]))
                    .length();
                let density = duv / dp;
                assert!(
                    (density - 1.0 / tile_size).abs() < 1e-4,
                    "scaled face {face}: expected density {}, got {density}",
                    1.0 / tile_size
                );
            }
        }
    }

    #[test]
    fn analytic_tangents_are_finite_unit_and_orthogonal_including_sphere_poles() {
        let shapes = [
            Shape::sphere(1.0, ShapeDetail::High),
            Shape::torus(1.0, 0.3, 0.0, std::f32::consts::TAU, ShapeDetail::Medium),
            Shape::cuboid(Vec3::new(2.0, 0.02, 0.5), 0.3, ShapeDetail::Medium),
            Shape::cylinder(0.5, 2.0, ShapeDetail::Medium),
        ];

        for shape in shapes {
            let mut mesh = shape.build();
            apply_box_projected_uvs(&mut mesh, 0.5, Vec3::ONE);
            compute_analytic_tangents(&mut mesh, Vec3::new(2.0, 0.5, 1.0));

            let VertexAttributeValues::Float32x3(normals) =
                mesh.attribute(Mesh::ATTRIBUTE_NORMAL).unwrap()
            else {
                panic!("expected normals");
            };
            let VertexAttributeValues::Float32x4(tangents) =
                mesh.attribute(Mesh::ATTRIBUTE_TANGENT).unwrap()
            else {
                panic!("expected tangents");
            };

            assert_eq!(normals.len(), tangents.len());
            for (i, (n_arr, t_arr)) in normals.iter().zip(tangents.iter()).enumerate() {
                let n = Vec3::from_array(*n_arr).normalize();
                let t = Vec3::new(t_arr[0], t_arr[1], t_arr[2]);
                let w = t_arr[3];
                assert!(
                    t.is_finite() && w.is_finite(),
                    "vertex {i}: non-finite tangent {t_arr:?}"
                );
                assert!(
                    (t.length() - 1.0).abs() < 1e-4,
                    "vertex {i}: non-unit tangent length {}",
                    t.length()
                );
                assert!(
                    t.dot(n).abs() < 1e-4,
                    "vertex {i}: tangent not orthogonal to normal (dot={})",
                    t.dot(n)
                );
                assert!(
                    (w - 1.0).abs() < 1e-6 || (w + 1.0).abs() < 1e-6,
                    "vertex {i}: handedness w={w} not in {{-1, +1}}"
                );
            }
        }
    }

    #[test]
    fn subdivide_mesh_respects_max_edge_len_and_conserves_area() {
        let mut mesh = Shape::cuboid(Vec3::new(2.0, 1.0, 1.0), 0.0, ShapeDetail::Minimal).build();
        let area_of = |m: &Mesh| -> f32 {
            let VertexAttributeValues::Float32x3(pos) =
                m.attribute(Mesh::ATTRIBUTE_POSITION).unwrap()
            else {
                panic!("expected positions");
            };
            let Some(Indices::U32(idx)) = m.indices() else {
                panic!("expected u32 indices");
            };
            idx.chunks_exact(3)
                .map(|t| {
                    let a = Vec3::from_array(pos[t[0] as usize]);
                    let b = Vec3::from_array(pos[t[1] as usize]);
                    let c = Vec3::from_array(pos[t[2] as usize]);
                    0.5 * (b - a).cross(c - a).length()
                })
                .sum()
        };
        let before_area = area_of(&mesh);
        subdivide_mesh(&mut mesh, 0.5, 4096);
        let after_area = area_of(&mesh);
        assert!(
            (before_area - after_area).abs() < 1e-3,
            "surface area changed: before={before_area}, after={after_area}"
        );

        let VertexAttributeValues::Float32x3(pos) =
            mesh.attribute(Mesh::ATTRIBUTE_POSITION).unwrap()
        else {
            panic!("expected positions");
        };
        let VertexAttributeValues::Float32x3(nrm) =
            mesh.attribute(Mesh::ATTRIBUTE_NORMAL).unwrap()
        else {
            panic!("expected normals");
        };
        let Some(Indices::U32(idx)) = mesh.indices() else {
            panic!("expected u32 indices");
        };
        for tri in idx.chunks_exact(3) {
            let a = Vec3::from_array(pos[tri[0] as usize]);
            let b = Vec3::from_array(pos[tri[1] as usize]);
            let c = Vec3::from_array(pos[tri[2] as usize]);
            for len in [a.distance(b), b.distance(c), c.distance(a)] {
                assert!(len <= 0.5 + 1e-4, "edge {len} exceeded max_edge_len 0.5");
            }
        }
        for n in nrm {
            let len = Vec3::from_array(*n).length();
            assert!((len - 1.0).abs() < 1e-4, "non-unit normal {len}");
        }
    }
}
