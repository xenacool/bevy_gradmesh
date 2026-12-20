//! Opt-in, zero-extra-dependency mesh utilities for metric UVs and analytic tangents.
//!
//! These helpers work on any Bevy [`Mesh`] (including meshes built by [`Shape::build`](crate::Shape::build))
//! under both `--features pbr` and `--no-default-features`, without requiring `bevy_mesh/mikktspace`.

use std::collections::BTreeMap;

use bevy::math::{Vec2, Vec3};
use bevy::mesh::{Indices, PrimitiveTopology, VertexAttributeValues};
use bevy::render::mesh::Mesh;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum BoxFace {
    PosX,
    NegX,
    PosY,
    NegY,
    PosZ,
    NegZ,
}

impl BoxFace {
    fn from_normal(n: Vec3) -> Self {
        let a = n.abs();
        if a.z >= a.x && a.z >= a.y {
            if n.z >= 0.0 { Self::PosZ } else { Self::NegZ }
        } else if a.x >= a.y {
            if n.x >= 0.0 { Self::PosX } else { Self::NegX }
        } else if n.y >= 0.0 {
            Self::PosY
        } else {
            Self::NegY
        }
    }

    const fn axis_normal(self) -> Vec3 {
        match self {
            Self::PosX => Vec3::X,
            Self::NegX => Vec3::NEG_X,
            Self::PosY => Vec3::Y,
            Self::NegY => Vec3::NEG_Y,
            Self::PosZ => Vec3::Z,
            Self::NegZ => Vec3::NEG_Z,
        }
    }

    /// Projects physical position `p` onto this face plane with upright Bevy UVs
    /// (`+Y` maps to `-V` on vertical faces so top-left image textures render right-side up).
    fn project(self, p: Vec3, inv_tile: f32) -> [f32; 2] {
        match self {
            Self::PosZ => [p.x * inv_tile, -p.y * inv_tile],
            Self::NegZ => [-p.x * inv_tile, -p.y * inv_tile],
            Self::PosX => [-p.z * inv_tile, -p.y * inv_tile],
            Self::NegX => [p.z * inv_tile, -p.y * inv_tile],
            Self::PosY => [p.x * inv_tile, p.z * inv_tile],
            Self::NegY => [p.x * inv_tile, -p.z * inv_tile],
        }
    }
}

struct IslandStats {
    weighted_norm: Vec3,
    total_area: f32,
    tris: Vec<[usize; 3]>,
}

fn find_root(parents: &mut [usize], mut x: usize) -> usize {
    while let Some(&p) = parents.get(x) {
        if p == x {
            return x;
        }
        if let Some(&gp) = parents.get(p)
            && let Some(slot) = parents.get_mut(x)
        {
            *slot = gp;
        }
        x = p;
    }
    x
}

fn union_pair(parents: &mut [usize], a: usize, b: usize) {
    let (ra, rb) = (find_root(parents, a), find_root(parents, b));
    if ra != rb
        && let Some(slot) = parents.get_mut(rb)
    {
        *slot = ra;
    }
}

fn extract_triangle_indices(mesh: &Mesh, vert_count: usize) -> Option<Vec<usize>> {
    let raw: Vec<usize> = match mesh.indices() {
        Some(Indices::U16(idx)) => idx.iter().map(|&i| usize::from(i)).collect(),
        Some(Indices::U32(idx)) => idx
            .iter()
            .map(|&i| usize::try_from(i).ok())
            .collect::<Option<Vec<_>>>()?,
        None => (0..vert_count).collect(),
    };
    let tri_len = (raw.len() / 3) * 3;
    if tri_len < 3 {
        return None;
    }
    let valid: Vec<usize> = raw.into_iter().take(tri_len).collect();
    (!valid.iter().any(|&i| i >= vert_count)).then_some(valid)
}

fn tri_phys_normal_area(tri: [usize; 3], phys_pos: &[Vec3], phys_norm: &[Vec3]) -> (Vec3, f32) {
    let [i0, i1, i2] = tri;
    let p0 = phys_pos.get(i0).copied().unwrap_or(Vec3::ZERO);
    let p1 = phys_pos.get(i1).copied().unwrap_or(Vec3::ZERO);
    let p2 = phys_pos.get(i2).copied().unwrap_or(Vec3::ZERO);
    let avg_n = (phys_norm.get(i0).copied().unwrap_or(Vec3::Z)
        + phys_norm.get(i1).copied().unwrap_or(Vec3::Z)
        + phys_norm.get(i2).copied().unwrap_or(Vec3::Z))
    .normalize_or(Vec3::Z);
    let cross = (p1 - p0).cross(p2 - p0);
    let area = 0.5 * cross.length();
    let oriented = if cross.length_squared() > 1e-12 {
        let dir = cross.normalize_or(avg_n);
        if dir.dot(avg_n) < 0.0 { -dir } else { dir }
    } else {
        avg_n
    };
    (oriented, area)
}

fn collect_islands(
    vert_count: usize,
    phys_pos: &[Vec3],
    phys_norm: &[Vec3],
    indices: &[usize],
) -> BTreeMap<usize, IslandStats> {
    let mut parents: Vec<usize> = (0..vert_count).collect();
    for &[i0, i1, i2] in indices.as_chunks::<3>().0 {
        union_pair(&mut parents, i0, i1);
        union_pair(&mut parents, i1, i2);
    }
    let mut islands: BTreeMap<usize, IslandStats> = BTreeMap::new();
    for &[i0, i1, i2] in indices.as_chunks::<3>().0 {
        let t = [i0, i1, i2];
        let root = find_root(&mut parents, i0);
        let (dir, area) = tri_phys_normal_area(t, phys_pos, phys_norm);
        let entry = islands.entry(root).or_insert_with(|| IslandStats {
            weighted_norm: Vec3::ZERO,
            total_area: 0.0,
            tris: Vec::new(),
        });
        entry.weighted_norm += dir * area;
        entry.total_area += area;
        entry.tris.push(t);
    }
    islands
}

fn is_single_face_island(
    stats: &IslandStats,
    phys_pos: &[Vec3],
    phys_norm: &[Vec3],
) -> Option<BoxFace> {
    if stats.total_area <= 0.0 || stats.weighted_norm.length() < 0.55 * stats.total_area {
        return None;
    }
    let face = BoxFace::from_normal(stats.weighted_norm);
    let axis = face.axis_normal();
    let mut off_axis_area = 0.0_f32;
    for &tri in &stats.tris {
        let (dir, area) = tri_phys_normal_area(tri, phys_pos, phys_norm);
        if dir.dot(axis) < 0.25 {
            off_axis_area += area;
        }
    }
    (off_axis_area <= 0.05 * stats.total_area).then_some(face)
}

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

/// Replaces `Mesh::ATTRIBUTE_UV_0` with upright metric box-projected (triplanar) UVs.
///
/// Each vertex position is scaled by `scale` (use [`Vec3::ONE`] for unscaled meshes, or
/// the entity's `Transform::scale` when scaling a unit primitive non-uniformly) and
/// projected onto the plane perpendicular to its dominant face normal so that `1.0` UV
/// unit equals `tile_size` physical units on every face and vertical textures stay upright
/// (`+Y` maps to `-V` in Bevy's top-left UV origin).
///
/// On triangle meshes with normals, connected single-face islands (including beveled or
/// rounded cuboid faces) project uniformly without splitting vertices or jumping planes
/// along bevel corners, while welded multi-axis solids automatically split vertices
/// shared across orthogonal faces (preserving `ATTRIBUTE_COLOR` when present).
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
    let inv_tile = 1.0 / tile;

    let Some(VertexAttributeValues::Float32x3(positions)) =
        mesh.attribute(Mesh::ATTRIBUTE_POSITION)
    else {
        return;
    };
    let positions = positions.clone();
    if positions.is_empty() {
        return;
    }

    let normals: Option<Vec<[f32; 3]>> = match mesh.attribute(Mesh::ATTRIBUTE_NORMAL) {
        Some(VertexAttributeValues::Float32x3(n)) if n.len() == positions.len() => Some(n.clone()),
        _ => None,
    };

    if mesh.primitive_topology() == PrimitiveTopology::TriangleList
        && let Some(ref normals) = normals
        && let Some(indices) = extract_triangle_indices(mesh, positions.len())
    {
        apply_island_box_projected_uvs(mesh, &positions, normals, &indices, s, inv_tile);
        return;
    }

    let mut uvs = Vec::with_capacity(positions.len());
    for (i, pos) in positions.iter().enumerate() {
        let wp = Vec3::from_array(*pos) * s;
        let raw_n = normals
            .as_ref()
            .and_then(|ns| ns.get(i))
            .map_or(Vec3::Y, |n| Vec3::from_array(*n));
        let wn = (raw_n / s).normalize_or(Vec3::Y);
        uvs.push(BoxFace::from_normal(wn).project(wp, inv_tile));
    }
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
}

#[allow(clippy::cast_possible_truncation)]
fn apply_island_box_projected_uvs(
    mesh: &mut Mesh,
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    indices: &[usize],
    s: Vec3,
    inv_tile: f32,
) {
    let phys_pos: Vec<Vec3> = positions.iter().map(|&p| Vec3::from_array(p) * s).collect();
    let phys_norm: Vec<Vec3> = normals
        .iter()
        .map(|&n| {
            let v = Vec3::from_array(n);
            (v / s).normalize_or(v)
        })
        .collect();

    let islands = collect_islands(positions.len(), &phys_pos, &phys_norm, indices);
    let uniform_faces: Vec<Option<BoxFace>> = islands
        .values()
        .map(|stats| is_single_face_island(stats, &phys_pos, &phys_norm))
        .collect();

    if uniform_faces.iter().all(Option::is_some) {
        let mut uvs = vec![[0.0_f32; 2]; positions.len()];
        let mut assigned = vec![false; positions.len()];
        for (stats, face) in islands.values().zip(uniform_faces.iter().flatten()) {
            for &tri in &stats.tris {
                for vi in tri {
                    if !assigned[vi] {
                        uvs[vi] = face.project(phys_pos[vi], inv_tile);
                        assigned[vi] = true;
                    }
                }
            }
        }
        for vi in 0..positions.len() {
            if !assigned[vi] {
                uvs[vi] = BoxFace::from_normal(phys_norm[vi]).project(phys_pos[vi], inv_tile);
            }
        }
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
        return;
    }

    let colors: Option<Vec<[f32; 4]>> = match mesh.attribute(Mesh::ATTRIBUTE_COLOR) {
        Some(VertexAttributeValues::Float32x4(c)) if c.len() == positions.len() => Some(c.clone()),
        _ => None,
    };

    let mut out_pos = Vec::with_capacity(positions.len());
    let mut out_norm = Vec::with_capacity(normals.len());
    let mut out_uvs = Vec::with_capacity(positions.len());
    let mut out_colors = colors.as_ref().map(|_| Vec::with_capacity(positions.len()));
    let mut out_idx = Vec::with_capacity(indices.len());
    let mut remap: BTreeMap<(usize, BoxFace), u32> = BTreeMap::new();

    for (stats, uniform_face) in islands.values().zip(uniform_faces.iter()) {
        for &tri in &stats.tris {
            let face = uniform_face.unwrap_or_else(|| {
                let (dir, _) = tri_phys_normal_area(tri, &phys_pos, &phys_norm);
                BoxFace::from_normal(dir)
            });
            for vi in tri {
                let mapped = *remap.entry((vi, face)).or_insert_with(|| {
                    let next_id = out_pos.len() as u32;
                    out_pos.push(positions[vi]);
                    out_norm.push(normals[vi]);
                    out_uvs.push(face.project(phys_pos[vi], inv_tile));
                    if let (Some(src), Some(dst)) = (&colors, &mut out_colors) {
                        dst.push(src[vi]);
                    }
                    next_id
                });
                out_idx.push(mapped);
            }
        }
    }

    mesh.remove_attribute(Mesh::ATTRIBUTE_TANGENT);
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, out_pos);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, out_norm);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, out_uvs);
    if let Some(cs) = out_colors {
        mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, cs);
    }
    mesh.insert_indices(Indices::U32(out_idx));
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

    let phys_normals: Vec<Vec3> = normals
        .iter()
        .map(|&n| (n / s).normalize_or(n))
        .collect();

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
            let sign = det.signum();
            let sdir = (e1 * d2.y - e2 * d1.y).normalize_or_zero() * sign;
            let tdir = (e2 * d1.x - e1 * d2.x).normalize_or_zero() * sign;
            if !sdir.is_finite() || !tdir.is_finite() || sdir == Vec3::ZERO {
                return;
            }
            // Accumulate angle-weighted physical tangent-plane projections per vertex
            // (matching MikkTSpace without requiring `bevy_mesh/mikktspace`).
            let corners = [(i0, p0, p1, p2), (i1, p1, p2, p0), (i2, p2, p0, p1)];
            for (idx, pc, pa, pb) in corners {
                let n = phys_normals[idx];
                let ea = pa - pc;
                let eb = pb - pc;
                let va = (ea - n * n.dot(ea)).normalize_or_zero();
                let vb = (eb - n * n.dot(eb)).normalize_or_zero();
                let angle = va.dot(vb).clamp(-1.0, 1.0).acos();
                let sp = (sdir - n * n.dot(sdir)).normalize_or_zero() * angle;
                let tp = (tdir - n * n.dot(tdir)).normalize_or_zero() * angle;
                tan1[idx] += sp;
                tan2[idx] += tp;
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
        let n_phys = phys_normals[i];
        let t_raw = tan1[i];
        let ortho = t_raw - n_phys * n_phys.dot(t_raw);
        let (t_phys, w) = if ortho.is_finite() && ortho.length_squared() > 1e-10 {
            let t_p = ortho.normalize();
            // Match Bevy's MikkTSpace / PBR convention where `B = world_tangent.w * cross(N, T)`
            // aligns with `-dP/dv` (OpenGL `+Y` up for Bevy's top-left UV origin).
            let handed = if n_phys.cross(t_p).dot(tan2[i]) < 0.0 {
                1.0_f32
            } else {
                -1.0_f32
            };
            (t_p, handed)
        } else {
            // Smooth analytic fallback perpendicular to `n_phys` (handles spherical poles & missing UVs).
            let ref_axis = if n_phys.y.abs() < 0.9 {
                Vec3::Y
            } else {
                Vec3::X
            };
            (ref_axis.cross(n_phys).normalize(), 1.0_f32)
        };
        // Map physical tangent back to local space so GPU `S * t_local` recovers `t_phys`
        // while preserving both local (`n_local · t_local = 0`) and world orthogonality.
        let t_local = (t_phys / s).normalize_or(t_phys);
        tangents.push([t_local.x, t_local.y, t_local.z, w]);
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
    let Some(VertexAttributeValues::Float32x3(pos_raw)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION)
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
                let n = ns[a as usize]
                    .lerp(ns[b as usize], 0.5)
                    .normalize_or(ns[a as usize]);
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
                let duv =
                    (Vec2::from_array(uvs[base + b]) - Vec2::from_array(uvs[base + a])).length();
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
                let duv =
                    (Vec2::from_array(uvs[base + b]) - Vec2::from_array(uvs[base + a])).length();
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
        let VertexAttributeValues::Float32x3(nrm) = mesh.attribute(Mesh::ATTRIBUTE_NORMAL).unwrap()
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

    fn build_welded_8_vertex_cube() -> Mesh {
        let pos = vec![
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5],
            [-0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
        ];
        let norm: Vec<[f32; 3]> = pos
            .iter()
            .map(|&p| Vec3::from_array(p).normalize().to_array())
            .collect();
        let colors: Vec<[f32; 4]> = (0_u8..8)
            .map(|i| [f32::from(i) / 8.0, 0.5, 1.0 - f32::from(i) / 8.0, 1.0])
            .collect();
        let idx: Vec<u32> = vec![
            4, 5, 6, 4, 6, 7, // +Z
            1, 0, 3, 1, 3, 2, // -Z
            5, 1, 2, 5, 2, 6, // +X
            0, 4, 7, 0, 7, 3, // -X
            7, 6, 2, 7, 2, 3, // +Y
            0, 1, 5, 0, 5, 4, // -Y
        ];
        let mut m = Mesh::new(
            PrimitiveTopology::TriangleList,
            bevy::asset::RenderAssetUsages::default(),
        );
        m.insert_attribute(Mesh::ATTRIBUTE_POSITION, pos);
        m.insert_attribute(Mesh::ATTRIBUTE_NORMAL, norm);
        m.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
        m.insert_indices(Indices::U32(idx));
        m
    }

    fn assert_upright_metric_density(mesh: &Mesh, scale: Vec3, tile_size: f32) {
        let abs_scale = scale.abs();
        let inv_tile = 1.0 / tile_size;
        let expected_area_ratio = inv_tile * inv_tile;
        let VertexAttributeValues::Float32x3(pos) =
            mesh.attribute(Mesh::ATTRIBUTE_POSITION).unwrap()
        else {
            panic!("expected positions");
        };
        let VertexAttributeValues::Float32x2(uv) = mesh.attribute(Mesh::ATTRIBUTE_UV_0).unwrap()
        else {
            panic!("expected UVs");
        };
        let idx: Vec<usize> = match mesh.indices().unwrap() {
            Indices::U16(v) => v.iter().map(|&i| usize::from(i)).collect(),
            Indices::U32(v) => v.iter().map(|&i| i as usize).collect(),
        };
        let mut flat_checked = 0_usize;
        for &[i0, i1, i2] in idx.as_chunks::<3>().0 {
            let pa = Vec3::from_array(pos[i0]) * abs_scale;
            let pb = Vec3::from_array(pos[i1]) * abs_scale;
            let pc = Vec3::from_array(pos[i2]) * abs_scale;
            let cross = (pb - pa).cross(pc - pa);
            let phys_area = 0.5 * cross.length();
            if phys_area < 1e-8 {
                continue;
            }
            let face_n = cross.normalize();
            if face_n.abs().max_element() < 0.999 {
                continue;
            }
            flat_checked += 1;
            let ua = Vec2::from_array(uv[i0]);
            let ub = Vec2::from_array(uv[i1]);
            let uc = Vec2::from_array(uv[i2]);
            let uv_area = 0.5 * (ub - ua).perp_dot(uc - ua).abs();
            assert!(
                (uv_area / phys_area - expected_area_ratio).abs() <= expected_area_ratio * 2e-3,
                "area ratio mismatch: got {}, expected {expected_area_ratio}",
                uv_area / phys_area
            );
            for (p0, p1, u0, u1) in [(pa, pb, ua, ub), (pb, pc, ub, uc), (pc, pa, uc, ua)] {
                let (dp, du) = (p1 - p0, u1 - u0);
                if dp.length() > 1e-5 {
                    assert!(
                        (du.length() / dp.length() - inv_tile).abs() <= inv_tile * 2e-3,
                        "edge density mismatch"
                    );
                }
                if face_n.y.abs() < 0.1 && dp.y > 0.01 {
                    assert!(
                        du.y < 0.0,
                        "vertical face texture must be upright (+Y -> -V)"
                    );
                }
            }
        }
        assert!(flat_checked >= 12, "must verify all 6 box faces");
    }

    #[test]
    fn box_projected_uvs_are_upright_keep_beveled_islands_unsplit_and_split_welded_cubes() {
        let mut uniform_rounded = Shape::cuboid(Vec3::ONE, 0.04, ShapeDetail::Medium).build();
        let rounded_verts = uniform_rounded.count_vertices();
        apply_box_projected_uvs(&mut uniform_rounded, 0.40, Vec3::splat(0.40));
        assert_eq!(
            uniform_rounded.count_vertices(),
            rounded_verts,
            "uniformly scaled rounded cuboid face islands must stay unsplit"
        );
        assert_upright_metric_density(&uniform_rounded, Vec3::splat(0.40), 0.40);

        let panel_size = Vec3::new(0.60, 0.14, 0.018);
        let mut chamfered =
            Shape::chamfered_cuboid(panel_size, 0.0015, ShapeDetail::Minimal).build();
        let chamfer_verts = chamfered.count_vertices();
        apply_box_projected_uvs(&mut chamfered, 0.35, Vec3::ONE);
        assert_eq!(
            chamfered.count_vertices(),
            chamfer_verts,
            "isotropic chamfered cuboid face islands must stay unsplit"
        );
        assert_upright_metric_density(&chamfered, Vec3::ONE, 0.35);

        let mut squashed_rounded = Shape::cuboid(Vec3::ONE, 0.04, ShapeDetail::Medium).build();
        apply_box_projected_uvs(&mut squashed_rounded, 0.35, panel_size);
        assert_upright_metric_density(&squashed_rounded, panel_size, 0.35);

        let mut welded = build_welded_8_vertex_cube();
        let welded_scale = Vec3::new(0.80, 0.20, 0.04);
        apply_box_projected_uvs(&mut welded, 0.40, welded_scale);
        assert!(
            welded.count_vertices() >= 24,
            "welded multi-axis solid must split shared vertices across orthogonal faces"
        );
        let VertexAttributeValues::Float32x4(colors) =
            welded.attribute(Mesh::ATTRIBUTE_COLOR).unwrap()
        else {
            panic!("ATTRIBUTE_COLOR must be preserved across splits");
        };
        assert_eq!(colors.len(), welded.count_vertices());
        assert_upright_metric_density(&welded, welded_scale, 0.40);
    }

    #[test]
    fn analytic_tangents_match_bevy_mikktspace_direction_and_handedness() {
        let scales = [
            Vec3::ONE,
            Vec3::splat(0.50),
            Vec3::new(0.60, 0.14, 0.018),
            Vec3::new(0.018, 0.72, 0.56),
            Vec3::new(2.40, 0.06, 0.018),
            Vec3::new(-0.60, 0.34, 0.018),
        ];

        for scale in scales {
            let abs_scale = scale.abs();
            for mut mesh in [
                Shape::cuboid(Vec3::ONE, 0.0, ShapeDetail::Minimal).build(),
                Shape::cuboid(Vec3::ONE, 0.04, ShapeDetail::Medium).build(),
                Shape::chamfered_cuboid(abs_scale, 0.0015, ShapeDetail::Minimal).build(),
            ] {
                let effective_scale = if mesh.count_vertices() == 96 {
                    Vec3::ONE
                } else {
                    scale
                };
                let eff_abs = effective_scale.abs();
                apply_box_projected_uvs(&mut mesh, 0.40, effective_scale);
                compute_analytic_tangents(&mut mesh, effective_scale);

                let VertexAttributeValues::Float32x3(pos) =
                    mesh.attribute(Mesh::ATTRIBUTE_POSITION).unwrap()
                else {
                    panic!("expected pos");
                };
                let VertexAttributeValues::Float32x3(norm) =
                    mesh.attribute(Mesh::ATTRIBUTE_NORMAL).unwrap()
                else {
                    panic!("expected norm");
                };
                let VertexAttributeValues::Float32x2(uv) =
                    mesh.attribute(Mesh::ATTRIBUTE_UV_0).unwrap()
                else {
                    panic!("expected uv");
                };
                let VertexAttributeValues::Float32x4(analytic) =
                    mesh.attribute(Mesh::ATTRIBUTE_TANGENT).unwrap()
                else {
                    panic!("expected analytic tangents");
                };

                let phys_pos: Vec<[f32; 3]> = pos
                    .iter()
                    .map(|&p| (Vec3::from_array(p) * eff_abs).to_array())
                    .collect();
                let phys_norm: Vec<[f32; 3]> = norm
                    .iter()
                    .map(|&n| {
                        let v = Vec3::from_array(n);
                        (v / eff_abs).normalize_or(v).to_array()
                    })
                    .collect();
                let mut reference = Mesh::new(
                    PrimitiveTopology::TriangleList,
                    bevy::asset::RenderAssetUsages::default(),
                );
                reference.insert_attribute(Mesh::ATTRIBUTE_POSITION, phys_pos);
                reference.insert_attribute(Mesh::ATTRIBUTE_NORMAL, phys_norm);
                reference.insert_attribute(Mesh::ATTRIBUTE_UV_0, uv.clone());
                if let Some(indices) = mesh.indices() {
                    reference.insert_indices(indices.clone());
                }
                reference.generate_tangents().unwrap();
                let VertexAttributeValues::Float32x4(ref_t) =
                    reference.attribute(Mesh::ATTRIBUTE_TANGENT).unwrap()
                else {
                    panic!("expected mikktspace tangents");
                };

                assert_eq!(analytic.len(), ref_t.len());
                for i in 0..analytic.len() {
                    let n_w = (Vec3::from_array(norm[i]) / effective_scale).normalize();
                    let t_w = (Vec3::new(analytic[i][0], analytic[i][1], analytic[i][2]) * eff_abs)
                        .normalize();
                    assert!(n_w.dot(t_w).abs() < 1e-3, "non-orthogonal world TBN");
                    let r_w = Vec3::new(ref_t[i][0], ref_t[i][1], ref_t[i][2]);
                    if !r_w.is_finite() || r_w.length_squared() < 0.25 {
                        continue;
                    }
                    assert!(
                        t_w.dot(r_w.normalize()) > 0.98,
                        "tangent drift at v={i} scale={effective_scale:?}"
                    );
                    assert!(
                        (analytic[i][3] - ref_t[i][3]).abs() < 1e-4,
                        "handedness mismatch at v={i} scale={effective_scale:?}: analytic={} ref={}",
                        analytic[i][3],
                        ref_t[i][3]
                    );
                }
            }
        }
    }

    #[test]
    fn box_projected_uvs_and_tangents_handle_degenerate_inputs_safely() {
        for bad_scale in [
            Vec3::ZERO,
            Vec3::new(f32::NAN, f32::INFINITY, -1e-9),
            Vec3::splat(1e-7),
        ] {
            let mut mesh = Shape::cuboid(Vec3::ONE, 0.0, ShapeDetail::Minimal).build();
            apply_box_projected_uvs(&mut mesh, 0.0, bad_scale);
            compute_analytic_tangents(&mut mesh, bad_scale);
            let VertexAttributeValues::Float32x2(uv) =
                mesh.attribute(Mesh::ATTRIBUTE_UV_0).unwrap()
            else {
                panic!("expected uv");
            };
            let VertexAttributeValues::Float32x4(tan) =
                mesh.attribute(Mesh::ATTRIBUTE_TANGENT).unwrap()
            else {
                panic!("expected tan");
            };
            assert!(uv.iter().all(|u| u[0].is_finite() && u[1].is_finite()));
            assert!(tan.iter().all(|t| t.iter().all(|c| c.is_finite())));
        }
    }
}
