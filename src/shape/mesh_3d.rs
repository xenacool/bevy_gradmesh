use super::mesh_2d::build_mesh;
use super::*;
use bevy::math::{Vec2, Vec3};
use bevy::render::mesh::Mesh;
use std::f32::consts::PI;

// --- Mesh builders ---

pub(super) fn build_sphere(radius: f32, detail: ShapeDetail) -> Mesh {
    let segments = detail.segments() as usize;
    let mut vertices = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    for lat in 0..=segments {
        let theta = lat as f32 * PI / segments as f32;
        let sin_theta = theta.sin();
        let cos_theta = theta.cos();

        for lon in 0..=segments {
            let phi = lon as f32 * 2.0 * PI / segments as f32;
            let sin_phi = phi.sin();
            let cos_phi = phi.cos();

            let nx = cos_phi * sin_theta;
            let ny = cos_theta;
            let nz = sin_phi * sin_theta;

            vertices.push(Vec3::new(nx, ny, nz) * radius);
            normals.push(Vec3::new(nx, ny, nz));
            uvs.push(Vec2::new(
                lon as f32 / segments as f32,
                lat as f32 / segments as f32,
            ));
        }
    }

    for lat in 0..segments {
        for lon in 0..segments {
            let first = lat * (segments + 1) + lon;
            let second = first + segments + 1;
            indices.extend_from_slice(&[first as u32, (first + 1) as u32, second as u32]);
            indices.extend_from_slice(&[second as u32, (first + 1) as u32, (second + 1) as u32]);
        }
    }

    build_mesh(vertices, normals, uvs, indices)
}

pub(super) fn build_ellipsoid(size: Vec3, detail: ShapeDetail) -> Mesh {
    let segments = detail.segments() as usize;
    let mut vertices = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    let half = size / 2.0;

    for lat in 0..=segments {
        let theta = lat as f32 * PI / segments as f32;
        let sin_theta = theta.sin();
        let cos_theta = theta.cos();

        for lon in 0..=segments {
            let phi = lon as f32 * 2.0 * PI / segments as f32;
            let sin_phi = phi.sin();
            let cos_phi = phi.cos();

            let nx = cos_phi * sin_theta;
            let ny = cos_theta;
            let nz = sin_phi * sin_theta;

            vertices.push(Vec3::new(nx * half.x, ny * half.y, nz * half.z));
            // Normalize ellipsoid normal
            let len = (nx * nx / (half.x * half.x)
                + ny * ny / (half.y * half.y)
                + nz * nz / (half.z * half.z))
                .sqrt();
            normals.push(
                Vec3::new(
                    nx / (half.x * half.x * len),
                    ny / (half.y * half.y * len),
                    nz / (half.z * half.z * len),
                )
                .normalize(),
            );
            uvs.push(Vec2::new(
                lon as f32 / segments as f32,
                lat as f32 / segments as f32,
            ));
        }
    }

    for lat in 0..segments {
        for lon in 0..segments {
            let first = lat * (segments + 1) + lon;
            let second = first + segments + 1;
            indices.extend_from_slice(&[first as u32, (first + 1) as u32, second as u32]);
            indices.extend_from_slice(&[second as u32, (first + 1) as u32, (second + 1) as u32]);
        }
    }

    build_mesh(vertices, normals, uvs, indices)
}

pub(super) fn build_cuboid(size: Vec3, roundness: f32, detail: ShapeDetail) -> Mesh {
    // For simplicity, use Bevy's rounded box approach: generate a box with chamfered edges
    // when roundness > 0. For roundness = 0, generate a simple box.
    let r = if roundness.is_finite() {
        roundness.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if r <= 0.0 {
        build_simple_box(size)
    } else {
        // Rounded cuboid: subdivide each face based on detail and roundness in f32
        let segments = ((detail.segments() as f32) * r).round().max(2.0) as usize;
        build_rounded_box(size, r, segments)
    }
}

pub(super) fn build_simple_box(size: Vec3) -> Mesh {
    let (hx, hy, hz) = (size.x / 2.0, size.y / 2.0, size.z / 2.0);

    // 24 vertices (one per face corner, no sharing for correct normals)
    let vertices: [Vec3; 24] = [
        // Front face
        Vec3::new(-hx, -hy, hz),
        Vec3::new(hx, -hy, hz),
        Vec3::new(hx, hy, hz),
        Vec3::new(-hx, hy, hz),
        // Back face
        Vec3::new(hx, -hy, -hz),
        Vec3::new(-hx, -hy, -hz),
        Vec3::new(-hx, hy, -hz),
        Vec3::new(hx, hy, -hz),
        // Top face
        Vec3::new(-hx, hy, -hz),
        Vec3::new(-hx, hy, hz),
        Vec3::new(hx, hy, hz),
        Vec3::new(hx, hy, -hz),
        // Bottom face
        Vec3::new(-hx, -hy, hz),
        Vec3::new(hx, -hy, hz),
        Vec3::new(hx, -hy, -hz),
        Vec3::new(-hx, -hy, -hz),
        // Right face
        Vec3::new(hx, -hy, -hz),
        Vec3::new(hx, -hy, hz),
        Vec3::new(hx, hy, hz),
        Vec3::new(hx, hy, -hz),
        // Left face
        Vec3::new(-hx, -hy, hz),
        Vec3::new(-hx, -hy, -hz),
        Vec3::new(-hx, hy, -hz),
        Vec3::new(-hx, hy, hz),
    ];

    let normals: [Vec3; 6] = [
        Vec3::new(0.0, 0.0, 1.0),  // Front
        Vec3::new(0.0, 0.0, -1.0), // Back
        Vec3::new(0.0, 1.0, 0.0),  // Top
        Vec3::new(0.0, -1.0, 0.0), // Bottom
        Vec3::new(1.0, 0.0, 0.0),  // Right
        Vec3::new(-1.0, 0.0, 0.0), // Left
    ];

    let mut all_normals = Vec::new();
    for face in 0..6 {
        for _ in 0..4 {
            all_normals.push(normals[face]);
        }
    }

    let uvs: [Vec2; 24] = std::array::from_fn(|i| match i % 4 {
        0 => Vec2::new(0.0, 0.0),
        1 => Vec2::new(1.0, 0.0),
        2 => Vec2::new(1.0, 1.0),
        _ => Vec2::new(0.0, 1.0),
    });

    // All triangles use CCW winding when viewed from outside the box.
    // Bottom, Right, and Left faces need reversed winding for outward normals.
    let indices: [u32; 36] = [
        0, 1, 2, 2, 3, 0, // Front (+Z)
        4, 5, 6, 6, 7, 4, // Back (-Z)
        8, 9, 10, 10, 11, 8, // Top (+Y)
        12, 14, 13, 14, 12, 15, // Bottom (-Y) - reversed winding
        16, 18, 17, 18, 16, 19, // Right (+X) - reversed winding
        20, 22, 21, 22, 20, 23, // Left (-X) - reversed winding
    ];

    build_mesh(
        vertices.to_vec(),
        all_normals,
        uvs.to_vec(),
        indices.to_vec(),
    )
}

pub(super) fn push_oriented_quad(
    vertices: &mut Vec<Vec3>,
    normals: &mut Vec<Vec3>,
    uvs: &mut Vec<Vec2>,
    indices: &mut Vec<u32>,
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    p3: Vec3,
    normal: Vec3,
) {
    let base = vertices.len() as u32;
    vertices.extend_from_slice(&[p0, p1, p2, p3]);
    normals.extend_from_slice(&[normal; 4]);
    uvs.extend_from_slice(&[
        Vec2::new(0.0, 0.0),
        Vec2::new(1.0, 0.0),
        Vec2::new(1.0, 1.0),
        Vec2::new(0.0, 1.0),
    ]);
    if (p1 - p0).cross(p2 - p0).dot(normal) >= 0.0 {
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    } else {
        indices.extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
    }
}

pub(super) fn build_box_frame(size: Vec3, thickness: f32) -> Mesh {
    let abs_size = size.abs();
    let min_dim = abs_size.min_element();
    if min_dim <= 1e-6 || !thickness.is_finite() || thickness <= 0.0 {
        return build_simple_box(abs_size.max(Vec3::splat(1e-6)));
    }
    let t = thickness.min(min_dim * 0.5);
    if t >= min_dim * 0.5 - 1e-6 {
        return build_simple_box(abs_size);
    }

    let (hx, hy, hz) = (abs_size.x * 0.5, abs_size.y * 0.5, abs_size.z * 0.5);
    let (ix, iy, iz) = (hx - t, hy - t, hz - t);

    // 72 quads = 288 vertices, 432 indices (genus-5 watertight manifold, zero T-junctions).
    let mut vertices = Vec::with_capacity(288);
    let mut normals = Vec::with_capacity(288);
    let mut uvs = Vec::with_capacity(288);
    let mut indices = Vec::with_capacity(432);

    // Each outer face: (normal, u_axis, v_axis, h_n, i_n, h_u, i_u, h_v, i_v)
    let faces = [
        (Vec3::Z, Vec3::X, Vec3::Y, hz, iz, hx, ix, hy, iy),
        (-Vec3::Z, -Vec3::X, Vec3::Y, hz, iz, hx, ix, hy, iy),
        (Vec3::X, -Vec3::Z, Vec3::Y, hx, ix, hz, iz, hy, iy),
        (-Vec3::X, Vec3::Z, Vec3::Y, hx, ix, hz, iz, hy, iy),
        (Vec3::Y, Vec3::X, -Vec3::Z, hy, iy, hx, ix, hz, iz),
        (-Vec3::Y, Vec3::X, Vec3::Z, hy, iy, hx, ix, hz, iz),
    ];

    for (n, u_ax, v_ax, h_n, i_n, h_u, i_u, h_v, i_v) in faces {
        let us = [-h_u, -i_u, i_u, h_u];
        let vs = [-h_v, -i_v, i_v, h_v];
        let plane = n * h_n;

        // 8 outer quads around the center opening (omitting the center cell ru==1 && rv==1).
        for rv in 0..3 {
            for ru in 0..3 {
                if ru == 1 && rv == 1 {
                    continue;
                }
                let p0 = plane + u_ax * us[ru] + v_ax * vs[rv];
                let p1 = plane + u_ax * us[ru + 1] + v_ax * vs[rv];
                let p2 = plane + u_ax * us[ru + 1] + v_ax * vs[rv + 1];
                let p3 = plane + u_ax * us[ru] + v_ax * vs[rv + 1];
                push_oriented_quad(&mut vertices, &mut normals, &mut uvs, &mut indices, p0, p1, p2, p3, n);
            }
        }

        // 4 inner tunnel walls around the opening, extending inward from h_n to i_n.
        let inner = n * i_n;
        // +u inner wall (outward normal points toward -u_ax, into the opening)
        push_oriented_quad(
            &mut vertices,
            &mut normals,
            &mut uvs,
            &mut indices,
            plane + u_ax * i_u + v_ax * (-i_v),
            inner + u_ax * i_u + v_ax * (-i_v),
            inner + u_ax * i_u + v_ax * i_v,
            plane + u_ax * i_u + v_ax * i_v,
            -u_ax,
        );
        // -u inner wall (outward normal points toward +u_ax)
        push_oriented_quad(
            &mut vertices,
            &mut normals,
            &mut uvs,
            &mut indices,
            inner + u_ax * (-i_u) + v_ax * (-i_v),
            plane + u_ax * (-i_u) + v_ax * (-i_v),
            plane + u_ax * (-i_u) + v_ax * i_v,
            inner + u_ax * (-i_u) + v_ax * i_v,
            u_ax,
        );
        // +v inner wall (outward normal points toward -v_ax)
        push_oriented_quad(
            &mut vertices,
            &mut normals,
            &mut uvs,
            &mut indices,
            plane + u_ax * (-i_u) + v_ax * i_v,
            plane + u_ax * i_u + v_ax * i_v,
            inner + u_ax * i_u + v_ax * i_v,
            inner + u_ax * (-i_u) + v_ax * i_v,
            -v_ax,
        );
        // -v inner wall (outward normal points toward +v_ax)
        push_oriented_quad(
            &mut vertices,
            &mut normals,
            &mut uvs,
            &mut indices,
            inner + u_ax * (-i_u) + v_ax * (-i_v),
            inner + u_ax * i_u + v_ax * (-i_v),
            plane + u_ax * i_u + v_ax * (-i_v),
            plane + u_ax * (-i_u) + v_ax * (-i_v),
            v_ax,
        );
    }

    build_mesh(vertices, normals, uvs, indices)
}

pub(super) fn build_rounded_box(size: Vec3, roundness: f32, segments: usize) -> Mesh {
    // Rounded cuboid using a fillet-based rounding algorithm.
    //
    // Each face is generated as a grid where the edge coordinates concentrate
    // vertices in the fillet regions. Each vertex starts at a cube corner position,
    // then is rounded by clamping toward the face center and placing the result on
    // an elliptical arc from the clamped center to the original corner.
    //
    // The radii are capped at 0.25 per axis (MAXIMUM_NORMALIZED_FILLET_RADIUS) so
    // fillets never overlap. At roundness=0.0 the box is sharp; at roundness=1.0
    // each corner is rounded with radius 0.25 of the unit box.
    //
    // Algorithm (per vertex):
    //   1. Compute cube_point = axis_u * u + axis_v * v + normal * 0.5
    //   2. Clamp cube_point to [-0.5+rx, 0.5-rx] etc. -> center
    //   3. direction = normalize((cube_point - center) / radii)
    //   4. position = center + radii * direction
    //   5. normal = normalize(direction / radii)
    //
    // This produces true spherical/elliptical fillets at edges and corners while
    // preserving flat face centers.

    const MAXIMUM_NORMALIZED_FILLET_RADIUS: f32 = 0.25;
    let r = roundness.clamp(0.0, 1.0);

    // Compute a uniform physical fillet radius capped at 0.25 of the shortest axis,
    // then convert to per-axis normalized radii in unit-box space ([-0.5, 0.5]^3)
    // so non-cubic cuboids keep isotropic physical bevels on every edge.
    let safe_size = size.abs().max(Vec3::splat(1e-6));
    let min_dim = safe_size.min_element();
    let max_dim = safe_size.max_element();
    let physical_radius = (r * 0.5).min(MAXIMUM_NORMALIZED_FILLET_RADIUS) * min_dim;
    if physical_radius <= 1e-6 * max_dim {
        return build_simple_box(size);
    }
    let radii = (Vec3::splat(physical_radius) / safe_size)
        .min(Vec3::splat(MAXIMUM_NORMALIZED_FILLET_RADIUS));

    // Divisions per fillet edge (how many subdivisions in each rounded corner region).
    // Derived from the segment count.
    let divisions = (segments / 2).max(1);

    let mut vertices = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    // Define the 6 faces:
    // (axis_u, axis_v, normal) where normal points outward from the face.
    let faces: [(Vec3, Vec3, Vec3); 6] = [
        // Back face (-Z)
        (Vec3::X, Vec3::Y, Vec3::new(0.0, 0.0, -1.0)),
        // Front face (+Z)
        (Vec3::new(-1.0, 0.0, 0.0), Vec3::Y, Vec3::Z),
        // Left face (-X)
        (
            Vec3::Z,
            Vec3::new(0.0, -1.0, 0.0),
            Vec3::new(-1.0, 0.0, 0.0),
        ),
        // Right face (+X)
        (
            Vec3::new(0.0, 0.0, -1.0),
            Vec3::new(0.0, -1.0, 0.0),
            Vec3::X,
        ),
        // Bottom face (-Y)
        (
            Vec3::X,
            Vec3::new(0.0, 0.0, -1.0),
            Vec3::new(0.0, -1.0, 0.0),
        ),
        // Top face (+Y)
        (
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, -1.0),
            Vec3::Y,
        ),
    ];

    for &(axis_u, axis_v, normal) in faces.iter() {
        let radius_u = axis_value(&axis_u, &radii);
        let radius_v = axis_value(&axis_v, &radii);

        let edge_vertices = divisions * 2 + 2;
        let base_idx = vertices.len() as u32;

        // Generate grid vertices for this face
        for row in 0..edge_vertices {
            let v = rounded_box_edge_coordinate(row, radius_v, divisions);
            for column in 0..edge_vertices {
                let u = rounded_box_edge_coordinate(column, radius_u, divisions);

                // Cube point on the unit box face (before rounding)
                let cube_point = axis_u * u + axis_v * v + normal * 0.5;

                // Apply rounding: clamp toward center, then place on elliptical arc
                let (pos, norm) = rounded_box_round_point(&cube_point, &radii, &normal);

                // Scale from unit box to actual size and transform the surface normal
                // by the inverse scale (since scaling p -> S*p maps normals n -> S^-T * n).
                let scaled_pos = pos * size;
                let safe_size = size.abs().max(Vec3::splat(1e-6));
                let scaled_norm = (norm / safe_size).normalize_or(normal);

                vertices.push(scaled_pos);
                normals.push(scaled_norm);
                uvs.push(Vec2::new(u + 0.5, v + 0.5));
            }
        }

        // Generate indices for this face.
        // Triangle order: idx, idx+edge_vertices, idx+1
        // and idx+1, idx+edge_vertices, idx+edge_vertices+1.
        // In Bevy's right-handed coordinate system, this produces CCW winding
        // for all faces (axis_v x axis_u points in the face normal direction).
        for row in 0..edge_vertices - 1 {
            for column in 0..edge_vertices - 1 {
                let idx = base_idx + row as u32 * edge_vertices as u32 + column as u32;
                indices.extend_from_slice(&[
                    idx,
                    idx + edge_vertices as u32,
                    idx + 1,
                    idx + 1,
                    idx + edge_vertices as u32,
                    idx + edge_vertices as u32 + 1,
                ]);
            }
        }
    }

    build_mesh(vertices, normals, uvs, indices)
}

/// Extract the radii component corresponding to the given axis.
/// Picks the x, y, or z component based on which axis component is nonzero.
pub(super) fn axis_value(axis: &Vec3, values: &Vec3) -> f32 {
    if axis.x.abs() > 0.5 {
        values.x
    } else if axis.y.abs() > 0.5 {
        values.y
    } else {
        values.z
    }
}

/// Compute the coordinate along one edge of a rounded box face.
///
/// The edge has `divisions*2+2` vertices distributed across three regions:
/// - First `divisions+1` steps (index 0..=divisions): fillet from -0.5 to -0.5 + radius
/// - Remaining steps (index divisions+1..=2*divisions+1): flat region + second fillet
///   from 0.5 - radius to 0.5
///
/// Maps a grid index to a coordinate along a rounded edge, concentrating
pub(super) fn rounded_box_edge_coordinate(index: usize, radius: f32, divisions: usize) -> f32 {
    if index <= divisions {
        // Fillet region: from -0.5 to -0.5 + radius
        -0.5 + radius * (index as f32) / (divisions as f32)
    } else {
        // Flat region + second fillet: from 0.5 - radius to 0.5
        0.5 + radius * ((index as f32) - (divisions as f32) * 2.0 - 1.0) / (divisions as f32)
    }
}

/// Round a point on a unit cube face by clamping toward center and placing on an
/// elliptical arc. Returns (position, normal).
///
/// Computes the rounded position and normal for a vertex on a rounded box face.
/// When the point is in the flat region (cube_point == center after clamping),
/// the face_normal parameter provides the fallback normal.
pub(super) fn rounded_box_round_point(cube_point: &Vec3, radii: &Vec3, face_normal: &Vec3) -> (Vec3, Vec3) {
    // If radii is zero, no rounding: return the cube point with the face normal.
    let epsilon = 1e-10;
    if radii.x < epsilon && radii.y < epsilon && radii.z < epsilon {
        return (*cube_point, *face_normal);
    }

    // Clamp the cube point toward the center, leaving room for the fillet radius.
    let center = Vec3::new(
        cube_point.x.clamp(-0.5 + radii.x, 0.5 - radii.x),
        cube_point.y.clamp(-0.5 + radii.y, 0.5 - radii.y),
        cube_point.z.clamp(-0.5 + radii.z, 0.5 - radii.z),
    );

    // Direction from clamped center to the original cube point, normalized by radii.
    // This gives a point on the unit sphere in radii-scaled space.
    let offset = Vec3::new(
        (cube_point.x - center.x) / radii.x,
        (cube_point.y - center.y) / radii.y,
        (cube_point.z - center.z) / radii.z,
    );
    let direction = offset.normalize_or(*face_normal);

    // Position on the elliptical arc: center + radii * direction
    let position = Vec3::new(
        center.x + radii.x * direction.x,
        center.y + radii.y * direction.y,
        center.z + radii.z * direction.z,
    );

    // Normal: normalize(direction / radii). For uniform radii this equals direction.
    // When in the flat region (direction == face_normal fallback), use the face normal.
    let normal = Vec3::new(
        direction.x / radii.x,
        direction.y / radii.y,
        direction.z / radii.z,
    )
    .normalize_or(*face_normal);

    (position, normal)
}

pub(super) fn build_cylinder(spec: PolyPrismSpec) -> Mesh {
    let (radius, height, detail) = (spec.radius, spec.height, spec.detail);
    let segments = detail.segments() as usize;
    let mut vertices = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    let half_h = height / 2.0;

    // Side vertices
    for i in 0..=segments {
        let angle = i as f32 * 2.0 * PI / segments as f32;
        let cos_a = angle.cos();
        let sin_a = angle.sin();

        // Top ring
        vertices.push(Vec3::new(cos_a * radius, half_h, sin_a * radius));
        normals.push(Vec3::new(cos_a, 0.0, sin_a));
        uvs.push(Vec2::new(i as f32 / segments as f32, 1.0));

        // Bottom ring
        vertices.push(Vec3::new(cos_a * radius, -half_h, sin_a * radius));
        normals.push(Vec3::new(cos_a, 0.0, sin_a));
        uvs.push(Vec2::new(i as f32 / segments as f32, 0.0));
    }

    let _side_base = 0;
    // Side indices
    for i in 0..segments {
        let a = i * 2;
        let b = a + 1;
        let c = a + 2;
        let d = a + 3;
        indices.extend_from_slice(&[a as u32, c as u32, b as u32, b as u32, c as u32, d as u32]);
    }

    // Top cap
    let top_center = vertices.len() as u32;
    vertices.push(Vec3::new(0.0, half_h, 0.0));
    normals.push(Vec3::new(0.0, 1.0, 0.0));
    uvs.push(Vec2::new(0.5, 0.5));

    for i in 0..=segments {
        let angle = i as f32 * 2.0 * PI / segments as f32;
        vertices.push(Vec3::new(
            angle.cos() * radius,
            half_h,
            angle.sin() * radius,
        ));
        normals.push(Vec3::new(0.0, 1.0, 0.0));
        uvs.push(Vec2::new(0.5 + angle.cos() * 0.5, 0.5 + angle.sin() * 0.5));
    }

    for i in 0..segments {
        indices.extend_from_slice(&[
            top_center,
            top_center + 2 + i as u32,
            top_center + 1 + i as u32,
        ]);
    }

    // Bottom cap
    let bottom_center = vertices.len() as u32;
    vertices.push(Vec3::new(0.0, -half_h, 0.0));
    normals.push(Vec3::new(0.0, -1.0, 0.0));
    uvs.push(Vec2::new(0.5, 0.5));

    for i in 0..=segments {
        let angle = i as f32 * 2.0 * PI / segments as f32;
        vertices.push(Vec3::new(
            angle.cos() * radius,
            -half_h,
            angle.sin() * radius,
        ));
        normals.push(Vec3::new(0.0, -1.0, 0.0));
        uvs.push(Vec2::new(0.5 + angle.cos() * 0.5, 0.5 + angle.sin() * 0.5));
    }

    for i in 0..segments {
        indices.extend_from_slice(&[
            bottom_center,
            bottom_center + 1 + i as u32,
            bottom_center + 2 + i as u32,
        ]);
    }

    build_mesh(vertices, normals, uvs, indices)
}

pub(super) fn build_cone(spec: PolyPrismSpec) -> Mesh {
    let (radius, height, detail) = (spec.radius, spec.height, spec.detail);
    let segments = detail.segments() as usize;
    let mut vertices = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    let half_h = height / 2.0;

    // Compute the side normal: the cone side slopes inward from base to apex.
    // The normal points outward, perpendicular to the side surface.
    // Slope angle: from apex (0, half_h) to base edge (radius, -half_h)
    // The side vector is (radius, -height), so the outward normal is (height, radius) normalized
    let side_nx = height;
    let side_ny = radius;
    let side_len = (side_nx * side_nx + side_ny * side_ny).sqrt().max(1e-6);
    let side_nx = side_nx / side_len;
    let side_ny = side_ny / side_len;

    // Apex
    vertices.push(Vec3::new(0.0, half_h, 0.0));
    normals.push(Vec3::new(0.0, 1.0, 0.0));
    uvs.push(Vec2::new(0.5, 1.0));

    // Base ring
    for i in 0..=segments {
        let angle = i as f32 * 2.0 * PI / segments as f32;
        let cos_a = angle.cos();
        let sin_a = angle.sin();
        vertices.push(Vec3::new(cos_a * radius, -half_h, sin_a * radius));

        // Side normal: rotate the side normal around Y axis by the vertex angle
        normals.push(Vec3::new(cos_a * side_nx, side_ny, sin_a * side_nx).normalize());

        uvs.push(Vec2::new(i as f32 / segments as f32, 0.0));
    }

    // Side triangles
    for i in 0..segments {
        indices.extend_from_slice(&[0, 2 + i as u32, 1 + i as u32]);
    }

    // Base cap
    let base_center = vertices.len() as u32;
    vertices.push(Vec3::new(0.0, -half_h, 0.0));
    normals.push(Vec3::new(0.0, -1.0, 0.0));
    uvs.push(Vec2::new(0.5, 0.5));

    for i in 0..=segments {
        let angle = i as f32 * 2.0 * PI / segments as f32;
        vertices.push(Vec3::new(
            angle.cos() * radius,
            -half_h,
            angle.sin() * radius,
        ));
        normals.push(Vec3::new(0.0, -1.0, 0.0));
        uvs.push(Vec2::new(0.5 + angle.cos() * 0.5, 0.5 + angle.sin() * 0.5));
    }

    for i in 0..segments {
        indices.extend_from_slice(&[
            base_center,
            base_center + 1 + i as u32,
            base_center + 2 + i as u32,
        ]);
    }

    build_mesh(vertices, normals, uvs, indices)
}

pub(super) fn build_capsule(spec: PolyPrismSpec) -> Mesh {
    let (radius, height, detail) = (spec.radius, spec.height, spec.detail);
    let segments = detail.segments() as usize;
    let mut vertices = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    let cylinder_height = (height - radius * 2.0).max(0.0);
    let half_cyl = cylinder_height / 2.0;

    // Generate capsule by stacking: top hemisphere + cylinder + bottom hemisphere
    // Use equal angular steps for smooth transitions
    let lat_segments = (segments / 2).max(1); // half for each hemisphere

    let ring_verts = segments + 1;

    // Top hemisphere (from pole down to equator)
    // lat=0 is the pole, lat=lat_segments is the equator at y=half_cyl
    for lat in 0..=lat_segments {
        let theta = lat as f32 * PI / 2.0 / lat_segments as f32;
        let sin_theta = theta.sin();
        let cos_theta = theta.cos();

        for lon in 0..=segments {
            let phi = lon as f32 * 2.0 * PI / segments as f32;
            let sin_phi = phi.sin();
            let cos_phi = phi.cos();

            let nx = cos_phi * sin_theta;
            let ny = cos_theta;
            let nz = sin_phi * sin_theta;

            let y = half_cyl + radius * ny;
            vertices.push(Vec3::new(nx * radius, y, nz * radius));
            normals.push(Vec3::new(nx, ny, nz));
            uvs.push(Vec2::new(
                lon as f32 / segments as f32,
                1.0 - lat as f32 / (lat_segments as f32 * 2.0 + 1.0),
            ));
        }
    }

    // Cylinder middle section - two rings: top ring first, then bottom ring
    let cyl_top_start = vertices.len() / ring_verts;
    for lon in 0..=segments {
        let phi = lon as f32 * 2.0 * PI / segments as f32;
        let cos_phi = phi.cos();
        let sin_phi = phi.sin();

        vertices.push(Vec3::new(cos_phi * radius, half_cyl, sin_phi * radius));
        normals.push(Vec3::new(cos_phi, 0.0, sin_phi));
        uvs.push(Vec2::new(lon as f32 / segments as f32, 0.5));
    }
    for lon in 0..=segments {
        let phi = lon as f32 * 2.0 * PI / segments as f32;
        let cos_phi = phi.cos();
        let sin_phi = phi.sin();

        vertices.push(Vec3::new(cos_phi * radius, -half_cyl, sin_phi * radius));
        normals.push(Vec3::new(cos_phi, 0.0, sin_phi));
        uvs.push(Vec2::new(lon as f32 / segments as f32, 0.4));
    }

    // Bottom hemisphere (from equator down to pole)
    // lat=0 is the equator at y=-half_cyl, lat=lat_segments is the pole
    let bottom_start = vertices.len() / ring_verts;
    for lat in 0..=lat_segments {
        let theta = PI / 2.0 + lat as f32 * PI / 2.0 / lat_segments as f32;
        let sin_theta = theta.sin();
        let cos_theta = theta.cos();

        for lon in 0..=segments {
            let phi = lon as f32 * 2.0 * PI / segments as f32;
            let sin_phi = phi.sin();
            let cos_phi = phi.cos();

            let nx = cos_phi * sin_theta;
            let ny = cos_theta;
            let nz = sin_phi * sin_theta;

            let y = -half_cyl + radius * ny;
            vertices.push(Vec3::new(nx * radius, y, nz * radius));
            normals.push(Vec3::new(nx, ny, nz));
            uvs.push(Vec2::new(
                lon as f32 / segments as f32,
                lat as f32 / (lat_segments as f32 * 2.0 + 1.0),
            ));
        }
    }

    // Build indices for all sections

    // Top hemisphere indices
    for lat in 0..lat_segments {
        for lon in 0..segments {
            let a = lat * ring_verts + lon;
            let b = a + ring_verts;
            indices.extend_from_slice(&[a as u32, (a + 1) as u32, b as u32]);
            indices.extend_from_slice(&[b as u32, (a + 1) as u32, (b + 1) as u32]);
        }
    }

    // Cylinder indices - connects top ring to bottom ring
    let cyl_bot_start = (cyl_top_start + 1) * ring_verts;
    for lon in 0..segments {
        let a = cyl_top_start * ring_verts + lon;
        let b = cyl_bot_start + lon;
        let c = cyl_bot_start + lon + 1;
        let d = cyl_top_start * ring_verts + lon + 1;
        indices.extend_from_slice(&[a as u32, d as u32, b as u32]);
        indices.extend_from_slice(&[b as u32, d as u32, c as u32]);
    }

    // Bottom hemisphere indices
    for lat in 0..lat_segments {
        for lon in 0..segments {
            let a = bottom_start * ring_verts + lat * ring_verts + lon;
            let b = a + ring_verts;
            indices.extend_from_slice(&[a as u32, (a + 1) as u32, b as u32]);
            indices.extend_from_slice(&[b as u32, (a + 1) as u32, (b + 1) as u32]);
        }
    }

    build_mesh(vertices, normals, uvs, indices)
}

pub(super) fn build_hemisphere(radius: f32, capped: bool, detail: ShapeDetail) -> Mesh {
    let segments = detail.segments() as usize;
    let mut vertices = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    // Generate upper half of sphere (theta from 0 to PI/2)
    let lat_segments = segments / 2;

    for lat in 0..=lat_segments {
        let theta = lat as f32 * PI / 2.0 / lat_segments as f32;
        let sin_theta = theta.sin();
        let cos_theta = theta.cos();

        for lon in 0..=segments {
            let phi = lon as f32 * 2.0 * PI / segments as f32;
            let sin_phi = phi.sin();
            let cos_phi = phi.cos();

            let nx = cos_phi * sin_theta;
            let ny = cos_theta;
            let nz = sin_phi * sin_theta;

            vertices.push(Vec3::new(nx * radius, ny * radius, nz * radius));
            normals.push(Vec3::new(nx, ny, nz));
            uvs.push(Vec2::new(
                lon as f32 / segments as f32,
                lat as f32 / lat_segments as f32,
            ));
        }
    }

    let ring_verts = segments + 1;
    for lat in 0..lat_segments {
        for lon in 0..segments {
            let a = lat * ring_verts + lon;
            let b = a + ring_verts;
            indices.extend_from_slice(&[a as u32, (a + 1) as u32, b as u32]);
            indices.extend_from_slice(&[b as u32, (a + 1) as u32, (b + 1) as u32]);
        }
    }

    // Flat cap
    if capped {
        let cap_center = vertices.len() as u32;
        vertices.push(Vec3::ZERO);
        normals.push(Vec3::new(0.0, -1.0, 0.0));
        uvs.push(Vec2::new(0.5, 0.5));

        for i in 0..=segments {
            let angle = i as f32 * 2.0 * PI / segments as f32;
            vertices.push(Vec3::new(angle.cos() * radius, 0.0, angle.sin() * radius));
            normals.push(Vec3::new(0.0, -1.0, 0.0));
            uvs.push(Vec2::new(0.5 + angle.cos() * 0.5, 0.5 + angle.sin() * 0.5));
        }

        for i in 0..segments {
            indices.extend_from_slice(&[
                cap_center,
                cap_center + 1 + i as u32,
                cap_center + 2 + i as u32,
            ]);
        }
    }

    build_mesh(vertices, normals, uvs, indices)
}

pub(super) fn build_torus(radius: f32, thickness: f32, start: f32, span: f32, detail: ShapeDetail) -> Mesh {
    let major_segments = detail.segments() as usize;
    let minor_segments = (detail.segments() / 2).max(4) as usize;
    let mut vertices = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    let _end = start + span;

    for i in 0..=major_segments {
        let u = i as f32 / major_segments as f32;
        let theta = start + u * span;
        let cos_theta = theta.cos();
        let sin_theta = theta.sin();

        for j in 0..=minor_segments {
            let v = j as f32 / minor_segments as f32;
            let phi = v * 2.0 * PI;
            let cos_phi = phi.cos();
            let sin_phi = phi.sin();

            let x = (radius + thickness * cos_phi) * cos_theta;
            let y = thickness * sin_phi;
            let z = (radius + thickness * cos_phi) * sin_theta;

            vertices.push(Vec3::new(x, y, z));
            normals.push(Vec3::new(cos_phi * cos_theta, sin_phi, cos_phi * sin_theta));
            uvs.push(Vec2::new(u, v));
        }
    }

    let ring_verts = minor_segments + 1;
    for i in 0..major_segments {
        for j in 0..minor_segments {
            let a = i * ring_verts + j;
            let b = a + ring_verts;
            indices.extend_from_slice(&[a as u32, (a + 1) as u32, b as u32]);
            indices.extend_from_slice(&[b as u32, (a + 1) as u32, (b + 1) as u32]);
        }
    }

    // Cap the tube ends when the arc is partial (span < TAU)
    if span < std::f32::consts::TAU - 1e-6 {
        let sign = if span >= 0.0 { 1.0 } else { -1.0 };

        // Start cap - outward normal opposes the initial sweep tangent (-sin, 0, cos) * sign
        let start_center = vertices.len() as u32;
        let cos_start = start.cos();
        let sin_start = start.sin();
        let center_pos = Vec3::new(radius * cos_start, 0.0, radius * sin_start);
        let start_normal = Vec3::new(sin_start * sign, 0.0, -cos_start * sign);
        vertices.push(center_pos);
        normals.push(start_normal);
        uvs.push(Vec2::new(0.5, 0.5));

        for j in 0..=minor_segments {
            let phi = j as f32 * 2.0 * PI / minor_segments as f32;
            let (sin_p, cos_p) = phi.sin_cos();
            vertices.push(Vec3::new(
                (radius + thickness * cos_p) * cos_start,
                thickness * sin_p,
                (radius + thickness * cos_p) * sin_start,
            ));
            normals.push(start_normal);
            uvs.push(Vec2::new(0.5 + cos_p * 0.5, 0.5 + sin_p * 0.5));
        }

        for j in 0..minor_segments as u32 {
            if span >= 0.0 {
                indices.extend_from_slice(&[
                    start_center,
                    start_center + 2 + j,
                    start_center + 1 + j,
                ]);
            } else {
                indices.extend_from_slice(&[
                    start_center,
                    start_center + 1 + j,
                    start_center + 2 + j,
                ]);
            }
        }

        // End cap - outward normal matches the final sweep tangent (-sin, 0, cos) * sign
        let end_center = vertices.len() as u32;
        let cos_end = (start + span).cos();
        let sin_end = (start + span).sin();
        let end_center_pos = Vec3::new(radius * cos_end, 0.0, radius * sin_end);
        let end_normal = Vec3::new(-sin_end * sign, 0.0, cos_end * sign);
        vertices.push(end_center_pos);
        normals.push(end_normal);
        uvs.push(Vec2::new(0.5, 0.5));

        for j in 0..=minor_segments {
            let phi = j as f32 * 2.0 * PI / minor_segments as f32;
            let (sin_p, cos_p) = phi.sin_cos();
            vertices.push(Vec3::new(
                (radius + thickness * cos_p) * cos_end,
                thickness * sin_p,
                (radius + thickness * cos_p) * sin_end,
            ));
            normals.push(end_normal);
            uvs.push(Vec2::new(0.5 + cos_p * 0.5, 0.5 + sin_p * 0.5));
        }

        for j in 0..minor_segments as u32 {
            if span >= 0.0 {
                indices.extend_from_slice(&[
                    end_center,
                    end_center + 1 + j,
                    end_center + 2 + j,
                ]);
            } else {
                indices.extend_from_slice(&[
                    end_center,
                    end_center + 2 + j,
                    end_center + 1 + j,
                ]);
            }
        }
    }

    build_mesh(vertices, normals, uvs, indices)
}

/// Sweeps a rounded profile around a regular polygon (or a circle when
/// `smooth`), producing the inscribed solid "core xor ball of radius `rho`".
///
/// `core` lists the profile's corner points as `(apothem radius, y)` from the
/// bottom axis point to the top axis point, counter-clockwise in the (r, y)
/// half plane. Every corner of the core becomes an arc of the final profile
/// and, for polygons, every vertical polygon corner becomes an arc too, so
/// the surface is smooth where edges used to be sharp.
pub(super) fn build_rounded_loft(
    sides: usize,
    smooth: bool,
    core: &[(f32, f32)],
    rho: f32,
    detail: ShapeDetail,
) -> Mesh {
    use std::f32::consts::TAU;

    let arc_steps = bevel_steps(detail) as usize;
    let cos_half = if smooth {
        1.0
    } else {
        (PI / sides as f32).cos()
    };

    // Drop coincident neighbours so degenerate cores (full roundness) work.
    let mut pts: Vec<(f32, f32)> = Vec::with_capacity(core.len());
    for &p in core {
        if pts
            .last()
            .is_none_or(|q| (q.0 - p.0).hypot(q.1 - p.1) > 1e-5)
        {
            pts.push(p);
        }
    }
    let edge_normals: Vec<(f32, f32)> = pts
        .windows(2)
        .map(|w| {
            let (dx, dy) = (w[1].0 - w[0].0, w[1].1 - w[0].1);
            let len = dx.hypot(dy);
            (dy / len, -dx / len)
        })
        .collect();

    // Profile: (circumradius, y, normal radial, normal y) bottom to top.
    let mut profile: Vec<(f32, f32, f32, f32)> = Vec::new();
    for (k, &(x, y)) in pts.iter().enumerate() {
        let n_in = if k == 0 {
            (0.0, -1.0)
        } else {
            edge_normals[k - 1]
        };
        let n_out = if k + 1 == pts.len() {
            (0.0, 1.0)
        } else {
            edge_normals[k]
        };
        let a_in = n_in.1.atan2(n_in.0);
        let a_out = n_out.1.atan2(n_out.0);
        let mut delta = (a_out - a_in).rem_euclid(TAU);
        if delta > TAU - 1e-4 {
            delta = 0.0;
        }
        let steps = if delta < 1e-4 {
            0
        } else {
            ((delta / (PI * 0.5)) * arc_steps as f32).ceil().max(1.0) as usize
        };
        for s in 0..=steps {
            let a = a_in + delta * s as f32 / steps.max(1) as f32;
            profile.push((x / cos_half, y, a.cos().max(0.0), a.sin()));
        }
    }

    // Ring layout: (corner angle, normal angle, u).
    let mut ring: Vec<(f32, f32)> = Vec::new();
    if smooth {
        for i in 0..sides {
            let a = i as f32 * TAU / sides as f32;
            ring.push((a, a));
        }
    } else {
        let half = PI / sides as f32;
        for i in 0..sides {
            let a = i as f32 * TAU / sides as f32;
            for j in 0..=arc_steps {
                ring.push((a, a - half + 2.0 * half * j as f32 / arc_steps as f32));
            }
        }
    }
    let ring_len = ring.len();
    let seam = ring[0];
    ring.push(seam);

    let mut vertices = Vec::with_capacity(profile.len() * ring.len());
    let mut normals = Vec::with_capacity(vertices.capacity());
    let mut uvs = Vec::with_capacity(vertices.capacity());
    let (mut y_min, mut y_max) = (f32::MAX, f32::MIN);
    for &(_, y, _, ny) in &profile {
        y_min = y_min.min(y + rho * ny);
        y_max = y_max.max(y + rho * ny);
    }
    let y_span = (y_max - y_min).max(1e-6);
    for &(c, y, nr, ny) in &profile {
        for (e, &(a, theta)) in ring.iter().enumerate() {
            let (ct, st) = (theta.cos(), theta.sin());
            let pos = Vec3::new(
                c * a.cos() + rho * nr * ct,
                y + rho * ny,
                c * a.sin() + rho * nr * st,
            );
            vertices.push(pos);
            normals.push(Vec3::new(nr * ct, ny, nr * st).normalize_or(Vec3::Y));
            uvs.push(Vec2::new(
                e as f32 / ring_len as f32,
                (pos.y - y_min) / y_span,
            ));
        }
    }

    let stride = ring.len();
    let mut indices: Vec<u32> = Vec::new();
    // Slivers whose area is float noise (collapsed rings at the poles) are
    // dropped; the threshold scales with the size of the solid.
    let reach = profile.iter().fold(y_span, |m, p| m.max(p.0 + rho));
    let min_area_sq = 1e-10 * reach.powi(4);
    let mut push_tri = |a: usize, b: usize, c: usize| {
        let area = (vertices[b] - vertices[a])
            .cross(vertices[c] - vertices[a])
            .length_squared();
        if area > min_area_sq {
            indices.extend_from_slice(&[a as u32, b as u32, c as u32]);
        }
    };
    for k in 0..profile.len().saturating_sub(1) {
        for e in 0..stride - 1 {
            let lo = k * stride + e;
            let hi = (k + 1) * stride + e;
            push_tri(hi, hi + 1, lo);
            push_tri(lo, hi + 1, lo + 1);
        }
    }

    build_mesh(vertices, normals, uvs, indices)
}

/// Core of a rounded tapering solid (cone or pyramid) in apothem space: the
/// profile triangle with its base and sloped side moved inwards by `rho`.
/// Returns `(core, rho)`.
pub(super) fn tapered_core(apothem: f32, height: f32, roundness: f32) -> (Vec<(f32, f32)>, f32) {
    let s = apothem.hypot(height);
    let rho_max = height * apothem / (apothem + s);
    let rho = roundness.clamp(0.0, 1.0) * rho_max;
    let half = height / 2.0;
    let base_x = (apothem - rho * (s + apothem) / height).max(0.0);
    let apex_y = (half - rho * s / apothem).max(-half + rho);
    (
        vec![(0.0, -half + rho), (base_x, -half + rho), (0.0, apex_y)],
        rho,
    )
}

#[derive(Clone, Copy)]
pub(super) struct PolyPrismSpec {
    pub(super) sides: u32,
    pub(super) radius: f32,
    pub(super) height: f32,
    pub(super) roundness: f32,
    pub(super) detail: ShapeDetail,
}

pub(super) fn build_rounded_cone(spec: PolyPrismSpec) -> Mesh {
    let (core, rho) = tapered_core(spec.radius, spec.height, spec.roundness);
    build_rounded_loft(spec.detail.segments() as usize, true, &core, rho, spec.detail)
}

pub(super) fn build_rounded_pyramid(spec: PolyPrismSpec) -> Mesh {
    let sides = spec.sides.max(3) as usize;
    let apothem = spec.radius * (PI / sides as f32).cos();
    let (core, rho) = tapered_core(apothem, spec.height, spec.roundness);
    build_rounded_loft(sides, false, &core, rho, spec.detail)
}

pub(super) fn build_rounded_prism(spec: PolyPrismSpec) -> Mesh {
    let sides = spec.sides.max(3) as usize;
    let apothem = spec.radius * (PI / sides as f32).cos();
    let half = spec.height / 2.0;
    let rho = spec.roundness.clamp(0.0, 1.0) * apothem.min(half);
    let (cx, cy) = ((apothem - rho).max(0.0), (half - rho).max(0.0));
    let core = [(0.0, -cy), (cx, -cy), (cx, cy), (0.0, cy)];
    build_rounded_loft(sides, false, &core, rho, spec.detail)
}

pub(super) fn build_regular_prism(spec: PolyPrismSpec) -> Mesh {
    if spec.roundness > 0.0 {
        return build_rounded_prism(spec);
    }
    let sides = spec.sides.max(3) as usize;
    let radius = spec.radius;
    let height = spec.height;
    let mut vertices = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    let half_h = height / 2.0;

    // Side vertices
    for i in 0..=sides {
        let angle = i as f32 * 2.0 * PI / sides as f32;
        let cos_a = angle.cos();
        let sin_a = angle.sin();

        // Top
        vertices.push(Vec3::new(cos_a * radius, half_h, sin_a * radius));
        let normal = Vec3::new(cos_a, 0.0, sin_a);
        normals.push(normal);
        uvs.push(Vec2::new(i as f32 / sides as f32, 1.0));

        // Bottom
        vertices.push(Vec3::new(cos_a * radius, -half_h, sin_a * radius));
        normals.push(normal);
        uvs.push(Vec2::new(i as f32 / sides as f32, 0.0));
    }

    // Side indices
    for i in 0..sides {
        let a = (i * 2) as u32;
        let b = a + 1;
        let c = a + 2;
        let d = a + 3;
        indices.extend_from_slice(&[a as u32, c as u32, b as u32, b as u32, c as u32, d as u32]);
    }

    // Top cap
    let top_center = vertices.len() as u32;
    vertices.push(Vec3::new(0.0, half_h, 0.0));
    normals.push(Vec3::new(0.0, 1.0, 0.0));
    uvs.push(Vec2::new(0.5, 0.5));

    for i in 0..=sides {
        let angle = i as f32 * 2.0 * PI / sides as f32;
        vertices.push(Vec3::new(
            angle.cos() * radius,
            half_h,
            angle.sin() * radius,
        ));
        normals.push(Vec3::new(0.0, 1.0, 0.0));
        uvs.push(Vec2::new(0.5 + angle.cos() * 0.5, 0.5 + angle.sin() * 0.5));
    }

    for i in 0..sides {
        indices.extend_from_slice(&[
            top_center,
            top_center + 2 + i as u32,
            top_center + 1 + i as u32,
        ]);
    }

    // Bottom cap
    let bottom_center = vertices.len() as u32;
    vertices.push(Vec3::new(0.0, -half_h, 0.0));
    normals.push(Vec3::new(0.0, -1.0, 0.0));
    uvs.push(Vec2::new(0.5, 0.5));

    for i in 0..=sides {
        let angle = i as f32 * 2.0 * PI / sides as f32;
        vertices.push(Vec3::new(
            angle.cos() * radius,
            -half_h,
            angle.sin() * radius,
        ));
        normals.push(Vec3::new(0.0, -1.0, 0.0));
        uvs.push(Vec2::new(0.5 + angle.cos() * 0.5, 0.5 + angle.sin() * 0.5));
    }

    for i in 0..sides {
        indices.extend_from_slice(&[
            bottom_center,
            bottom_center + 1 + i as u32,
            bottom_center + 2 + i as u32,
        ]);
    }

    build_mesh(vertices, normals, uvs, indices)
}

pub(super) fn build_pyramid(spec: PolyPrismSpec) -> Mesh {
    let (sides, radius, height) = (spec.sides, spec.radius, spec.height);
    let sides = sides.max(3) as usize;
    let mut vertices = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    let half_h = height / 2.0;
    let apex = Vec3::new(0.0, half_h, 0.0);

    // Each side face gets its own 3 vertices (apex + 2 base corners) so normals
    // don't bleed between adjacent faces. This produces hard edges between faces.
    for i in 0..sides {
        let base_i = i as f32 * 2.0 * PI / sides as f32;
        let base_next = (i + 1) as f32 * 2.0 * PI / sides as f32;

        let base_i_pos = Vec3::new(base_i.cos() * radius, -half_h, base_i.sin() * radius);
        let base_next_pos = Vec3::new(base_next.cos() * radius, -half_h, base_next.sin() * radius);

        // Compute outward face normal from cross product of two edges
        let edge1 = base_i_pos - apex;
        let edge2 = base_next_pos - apex;
        let face_normal = edge2.cross(edge1).normalize_or(Vec3::Y);

        let base_idx = vertices.len() as u32;

        // Apex vertex for this face
        vertices.push(apex);
        normals.push(face_normal);
        uvs.push(Vec2::new(0.5, 1.0));

        // Base corner 1
        vertices.push(base_i_pos);
        normals.push(face_normal);
        uvs.push(Vec2::new(i as f32 / sides as f32, 0.0));

        // Base corner 2
        vertices.push(base_next_pos);
        normals.push(face_normal);
        uvs.push(Vec2::new((i + 1) as f32 / sides as f32, 0.0));

        // Outward CCW triangle: apex, base_next, base_i
        indices.extend_from_slice(&[base_idx, base_idx + 2, base_idx + 1]);
    }

    // Base cap - separate vertices with downward normal
    let base_center = vertices.len() as u32;
    vertices.push(Vec3::new(0.0, -half_h, 0.0));
    normals.push(Vec3::new(0.0, -1.0, 0.0));
    uvs.push(Vec2::new(0.5, 0.5));

    for i in 0..=sides {
        let angle = i as f32 * 2.0 * PI / sides as f32;
        vertices.push(Vec3::new(
            angle.cos() * radius,
            -half_h,
            angle.sin() * radius,
        ));
        normals.push(Vec3::new(0.0, -1.0, 0.0));
        uvs.push(Vec2::new(0.5 + angle.cos() * 0.5, 0.5 + angle.sin() * 0.5));
    }

    for i in 0..sides {
        indices.extend_from_slice(&[
            base_center,
            base_center + 1 + i as u32,
            base_center + 2 + i as u32,
        ]);
    }

    build_mesh(vertices, normals, uvs, indices)
}

