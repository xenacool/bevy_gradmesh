use super::extrude::read_f32x3;
use super::extrude::*;
use super::triangulate::*;
use super::*;
use bevy::color::Color;
use bevy::math::{Vec2, Vec3};
use bevy::mesh::{Indices, VertexAttributeValues};
use bevy::render::mesh::Mesh;
use bevy::transform::components::Transform;
use std::f32::consts::TAU;

#[cfg(test)]
mod tests {
    use super::test_support::*;
    use super::*;

    fn square(half: f32) -> Vec<Vec2> {
        vec![
            Vec2::new(-half, -half),
            Vec2::new(half, -half),
            Vec2::new(half, half),
            Vec2::new(-half, half),
        ]
    }

    fn tri_area(points: &[Vec2], indices: &[u32]) -> f32 {
        indices
            .chunks_exact(3)
            .map(|t| {
                let (a, b, c) = (points[t[0] as usize], points[t[1] as usize], points[t[2] as usize]);
                (b - a).perp_dot(c - a) * 0.5
            })
            .sum()
    }

    fn mesh_positions(mesh: &Mesh) -> Vec<Vec3> {
        read_f32x3(mesh, Mesh::ATTRIBUTE_POSITION).unwrap()
    }

    fn mesh_indices(mesh: &Mesh) -> Vec<u32> {
        match mesh.indices().unwrap() {
            Indices::U32(v) => v.clone(),
            Indices::U16(v) => v.iter().map(|&i| u32::from(i)).collect(),
        }
    }

    #[test]
    fn triangulation_covers_polygon_area() {
        let outer = square(2.0);
        let t = triangulate_with_holes(&outer, &[]);
        assert!((tri_area(&t.points, &t.indices) - 16.0).abs() < 1e-4);
    }

    #[test]
    fn triangulation_subtracts_a_hole() {
        let outer = square(2.0);
        let mut hole = square(0.5);
        hole.reverse();
        let t = triangulate_with_holes(&outer, &[&hole]);
        assert!((tri_area(&t.points, &t.indices) - 15.0).abs() < 1e-4, "{}", tri_area(&t.points, &t.indices));
        assert!(t.indices.iter().all(|&i| (i as usize) < t.points.len()));
    }

    #[test]
    fn triangulation_handles_two_holes_and_concave_outline() {
        let outer = vec![
            Vec2::new(-3.0, -2.0),
            Vec2::new(3.0, -2.0),
            Vec2::new(3.0, 2.0),
            Vec2::new(0.0, 0.5),
            Vec2::new(-3.0, 2.0),
        ];
        let mut h1: Vec<Vec2> = square(0.4).iter().map(|p| *p + Vec2::new(-1.5, -0.8)).collect();
        let mut h2: Vec<Vec2> = square(0.4).iter().map(|p| *p + Vec2::new(1.5, -0.8)).collect();
        h1.reverse();
        h2.reverse();
        let t = triangulate_with_holes(&outer, &[&h1, &h2]);
        let expected = signed_area(&outer) - 2.0 * 0.64;
        assert!((tri_area(&t.points, &t.indices) - expected).abs() < 1e-3);
    }

    #[test]
    fn near_collinear_outlines_triangulate_exactly() {
        for outline in [
            jigsaw_piece(20, 1e-5),
            jigsaw_piece(30, 1e-4),
            staircase(15, 1e-5),
            comb(12, 1e-5),
        ] {
            let mesh = polygon_mesh(&outline, None, &[], 0.0, 0.0, 1);
            assert_faithful_fill(&outline, &mesh);
        }
    }

    #[test]
    fn near_collinear_stress_across_scales_and_jitter() {
        for scale in [1e-2f32, 1.0, 1e3] {
            for jitter in [0.0f32, 1e-6, 1e-5, 1e-4, 1e-3] {
                for pieces in [3usize, 8, 20, 45] {
                    let outlines = [
                        jigsaw_piece(pieces, jitter),
                        staircase(pieces, jitter),
                        comb(pieces, jitter),
                    ];
                    for outline in outlines {
                        let size = outline.iter().fold(0.0f32, |m, p| m.max(p.max_element()));
                        let scaled: Vec<Vec2> = outline.iter().map(|p| *p * (scale / size)).collect();
                        let mesh = polygon_mesh(&scaled, None, &[], 0.0, 0.0, 1);
                        assert_faithful_fill(&scaled, &mesh);
                    }
                }
            }
        }
    }

    /// Deterministic pseudo-random numbers in `0..1`.
    fn lcg(state: &mut u64) -> f32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*state >> 40) as f32) / (1u64 << 24) as f32
    }

    #[test]
    fn random_star_outlines_with_collinear_runs_fill_exactly() {
        let mut state = 0x5eed_u64;
        for case in 0..400 {
            let corners = 3 + (lcg(&mut state) * 20.0) as usize;
            let pieces = 1 + (lcg(&mut state) * 12.0) as usize;
            let jitter = [0.0f32, 1e-6, 1e-5, 1e-4][case % 4];
            let scale = [0.05f32, 1.0, 250.0][case % 3];
            let mut angles: Vec<f32> = (0..corners).map(|_| lcg(&mut state) * TAU).collect();
            angles.sort_by(f32::total_cmp);
            angles.dedup_by(|a, b| (*a - *b).abs() < 0.05);
            if angles.len() < 3 || angles.windows(2).any(|w| w[1] - w[0] > 3.0) {
                continue;
            }
            if TAU - (angles[angles.len() - 1] - angles[0]) > 3.0 {
                continue;
            }
            let hull: Vec<Vec2> = angles
                .iter()
                .map(|a| Vec2::from_angle(*a) * (0.15 + 0.85 * lcg(&mut state)) * scale)
                .collect();
            let outline = subdivide(&hull, pieces, jitter);
            let mesh = polygon_mesh(&outline, None, &[], 0.0, 0.0, 1);
            assert_faithful_fill(&outline, &mesh);
        }
    }

    #[test]
    fn thin_real_spike_is_kept() {
        let outline: Vec<Vec2> = [
            (0.0, 0.0),
            (10.0, 0.0),
            (10.0, 10.0),
            (5.01, 10.0),
            (5.0, 20.0),
            (4.99, 10.0),
            (0.0, 10.0),
        ]
        .iter()
        .map(|&(x, y)| Vec2::new(x, y))
        .collect();
        let mesh = polygon_mesh(&outline, None, &[], 0.0, 0.0, 1);
        assert_faithful_fill(&outline, &mesh);
    }

    #[test]
    fn flat_polygon_faces_plus_z() {
        let mesh = polygon_mesh(&square(1.0), None, &[], 0.0, 0.0, 3);
        let pos = mesh_positions(&mesh);
        assert!(pos.iter().all(|p| p.z == 0.0));
        let idx = mesh_indices(&mesh);
        assert_eq!(idx.len(), 6);
        for t in idx.chunks_exact(3) {
            let n = (pos[t[1] as usize] - pos[t[0] as usize]).cross(pos[t[2] as usize] - pos[t[0] as usize]);
            assert!(n.z > 0.0);
        }
    }

    #[test]
    fn polygon_winding_is_normalised() {
        let mut cw = square(1.0);
        cw.reverse();
        let mesh = polygon_mesh(&cw, None, &[], 0.0, 0.0, 3);
        let pos = mesh_positions(&mesh);
        let idx = mesh_indices(&mesh);
        let n = (pos[idx[1] as usize] - pos[idx[0] as usize]).cross(pos[idx[2] as usize] - pos[idx[0] as usize]);
        assert!(n.z > 0.0);
    }

    #[test]
    fn extrusion_spans_depth_and_normals_point_outward() {
        let mesh = polygon_mesh(&square(1.0), None, &[], 0.5, 0.0, 3);
        let pos = mesh_positions(&mesh);
        let (min_z, max_z) = pos.iter().fold((f32::MAX, f32::MIN), |(a, b), p| (a.min(p.z), b.max(p.z)));
        assert!((min_z + 0.25).abs() < 1e-6 && (max_z - 0.25).abs() < 1e-6);
        // Every triangle's geometric normal agrees with its vertex normals.
        let normals = read_f32x3(&mesh, Mesh::ATTRIBUTE_NORMAL).unwrap();
        for t in mesh_indices(&mesh).chunks_exact(3) {
            let g = (pos[t[1] as usize] - pos[t[0] as usize]).cross(pos[t[2] as usize] - pos[t[0] as usize]);
            if g.length() > 1e-9 {
                assert!(g.dot(normals[t[0] as usize]) > 0.0, "inward triangle {t:?}");
            }
        }
    }

    #[test]
    fn rounded_extrusion_has_bevel_normals() {
        let mesh = polygon_mesh(&square(1.0), None, &[], 0.5, 1.0, 4);
        let normals = read_f32x3(&mesh, Mesh::ATTRIBUTE_NORMAL).unwrap();
        assert!(normals.iter().any(|n| n.z > 0.1 && n.z < 0.9));
        let pos = mesh_positions(&mesh);
        for t in mesh_indices(&mesh).chunks_exact(3) {
            let g = (pos[t[1] as usize] - pos[t[0] as usize]).cross(pos[t[2] as usize] - pos[t[0] as usize]);
            if g.length() > 1e-9 {
                assert!(g.dot(normals[t[0] as usize]) > 0.0);
            }
        }
    }

    #[test]
    fn extrusion_with_hole_has_inner_wall_facing_the_hole() {
        let mut hole = square(0.25);
        hole.reverse();
        let mesh = polygon_mesh(&square(1.0), None, &[hole], 0.4, 0.0, 3);
        let pos = mesh_positions(&mesh);
        let normals = read_f32x3(&mesh, Mesh::ATTRIBUTE_NORMAL).unwrap();
        // Inner-wall vertices sit on the hole boundary and point towards the axis.
        let inner: Vec<usize> = (0..pos.len())
            .filter(|&i| normals[i].z.abs() < 1e-6 && pos[i].truncate().abs().max_element() < 0.3)
            .collect();
        assert!(!inner.is_empty());
        for i in inner {
            assert!(normals[i].truncate().dot(pos[i].truncate()) < 0.0);
        }
    }

    #[test]
    fn coloured_polygon_keeps_vertex_colors() {
        let colors = vec![[1.0, 0.0, 0.0, 1.0]; 4];
        let mesh = polygon_mesh(&square(1.0), Some(&colors), &[], 0.3, 0.5, 2);
        assert!(mesh.attribute(Mesh::ATTRIBUTE_COLOR).is_some());
        let plain = polygon_mesh(&square(1.0), None, &[], 0.3, 0.5, 2);
        assert!(plain.attribute(Mesh::ATTRIBUTE_COLOR).is_none());
    }

    #[test]
    fn degenerate_polygon_gives_empty_mesh() {
        let mesh = polygon_mesh(&[Vec2::ZERO, Vec2::X], None, &[], 1.0, 0.0, 2);
        assert!(mesh_positions(&mesh).is_empty());
    }

    #[test]
    fn lathe_builds_closed_surface_with_outward_normals() {
        let profile = [Vec2::new(1.0, 0.0), Vec2::new(1.0, 2.0)];
        let mesh = lathe_mesh(&profile, 12);
        let pos = mesh_positions(&mesh);
        let normals = read_f32x3(&mesh, Mesh::ATTRIBUTE_NORMAL).unwrap();
        for t in mesh_indices(&mesh).chunks_exact(3) {
            let g = (pos[t[1] as usize] - pos[t[0] as usize]).cross(pos[t[2] as usize] - pos[t[0] as usize]);
            if g.length() > 1e-9 {
                assert!(g.dot(normals[t[0] as usize]) > 0.0, "inward lathe triangle {t:?}");
            }
        }
        // Side wall plus two caps: normals include +Y and -Y.
        assert!(normals.iter().any(|n| n.y > 0.99));
        assert!(normals.iter().any(|n| n.y < -0.99));
    }

    #[test]
    fn lathe_accepts_top_to_bottom_profiles() {
        let down = lathe_mesh(&[Vec2::new(0.5, 2.0), Vec2::new(1.0, 0.0)], 8);
        let up = lathe_mesh(&[Vec2::new(1.0, 0.0), Vec2::new(0.5, 2.0)], 8);
        assert_eq!(mesh_positions(&down), mesh_positions(&up));
    }

    #[test]
    fn lathe_on_axis_needs_no_cap() {
        let cone = lathe_mesh(&[Vec2::new(1.0, 0.0), Vec2::new(0.0, 1.0)], 8);
        let normals = read_f32x3(&cone, Mesh::ATTRIBUTE_NORMAL).unwrap();
        assert!(normals.iter().any(|n| n.y < -0.99)); // bottom cap
        assert!(!normals.iter().any(|n| n.y > 0.99)); // apex, no top cap
    }

    #[test]
    fn merge_applies_transform_and_tint() {
        let a = polygon_mesh(&square(1.0), None, &[], 0.0, 0.0, 1);
        let b = polygon_mesh(&square(1.0), None, &[], 0.0, 0.0, 1);
        let merged = merge_meshes(&[
            (a, Transform::IDENTITY, None),
            (
                b,
                Transform::from_xyz(0.0, 0.0, 5.0).with_scale(Vec3::splat(2.0)),
                Some(Color::srgb(1.0, 0.0, 0.0)),
            ),
        ]);
        let pos = mesh_positions(&merged);
        assert_eq!(pos.len(), 8);
        assert_eq!(pos[4].z, 5.0);
        assert!((pos[4].x.abs() - 2.0).abs() < 1e-6);
        let Some(VertexAttributeValues::Float32x4(colors)) = merged.attribute(Mesh::ATTRIBUTE_COLOR) else {
            panic!("expected colours");
        };
        assert_eq!(colors[0], WHITE);
        assert!(colors[4][0] > 0.99 && colors[4][1] < 1e-6);
        assert_eq!(mesh_indices(&merged).len(), 12);
    }

    #[test]
    fn merge_mirrored_part_keeps_facing() {
        let a = polygon_mesh(&square(1.0), None, &[], 0.0, 0.0, 1);
        let merged = merge_meshes(&[(a, Transform::from_scale(Vec3::new(-1.0, 1.0, 1.0)), None)]);
        let pos = mesh_positions(&merged);
        let idx = mesh_indices(&merged);
        let g = (pos[idx[1] as usize] - pos[idx[0] as usize]).cross(pos[idx[2] as usize] - pos[idx[0] as usize]);
        assert!(g.z > 0.0);
    }

    fn mesh_area_z(mesh: &Mesh) -> f32 {
        let pos = mesh_positions(mesh);
        mesh_indices(mesh)
            .chunks_exact(3)
            .map(|t| {
                (pos[t[1] as usize] - pos[t[0] as usize])
                    .cross(pos[t[2] as usize] - pos[t[0] as usize])
                    .z
                    * 0.5
            })
            .sum()
    }

    #[test]
    fn polyline_2d_has_length_times_thickness_area_and_faces_up() {
        let mesh = polyline_2d_mesh(&[Vec2::ZERO, Vec2::new(3.0, 0.0), Vec2::new(6.0, 0.0)], 0.5, false);
        assert!((mesh_area_z(&mesh) - 3.0).abs() < 1e-5, "{}", mesh_area_z(&mesh));
        let pos = mesh_positions(&mesh);
        assert!(pos.iter().all(|p| p.z == 0.0 && p.y.abs() <= 0.25 + 1e-6));
        let normals = read_f32x3(&mesh, Mesh::ATTRIBUTE_NORMAL).unwrap();
        assert!(normals.iter().all(|n| *n == Vec3::Z));
    }

    #[test]
    fn polyline_2d_closed_loop_and_degenerate_input() {
        let square = polyline_2d_mesh(&square(1.0), 0.2, true);
        // Perimeter 8 x thickness 0.2 (mitred corners keep the width).
        assert!((mesh_area_z(&square) - 1.6).abs() < 1e-3, "{}", mesh_area_z(&square));
        assert!(mesh_positions(&polyline_2d_mesh(&[Vec2::ZERO], 1.0, false)).is_empty());
        assert!(mesh_positions(&polyline_2d_mesh(&[Vec2::ONE, Vec2::ONE], 1.0, false)).is_empty());
    }

    #[test]
    fn polyline_2d_uvs_run_along_and_across() {
        let mesh = polyline_2d_mesh(&[Vec2::ZERO, Vec2::new(2.0, 0.0)], 1.0, false);
        let Some(VertexAttributeValues::Float32x2(uv)) = mesh.attribute(Mesh::ATTRIBUTE_UV_0) else {
            panic!("uv");
        };
        let pos = mesh_positions(&mesh);
        for (p, uv) in pos.iter().zip(uv) {
            assert!((uv[0] - p.x / 2.0).abs() < 1e-6);
            assert!((uv[1] - (p.y + 0.5)).abs() < 1e-6);
        }
    }

    #[test]
    fn bezier_2d_points_hit_the_endpoints() {
        let pts = bezier_2d_points(&[Vec2::ZERO, Vec2::new(1.0, 2.0), Vec2::new(2.0, 0.0)], 8);
        assert_eq!(pts.len(), 9);
        assert_eq!(pts[0], Vec2::ZERO);
        assert!((pts[8] - Vec2::new(2.0, 0.0)).length() < 1e-6);
        assert!((pts[4] - Vec2::new(1.0, 1.0)).length() < 1e-6);
        assert!(bezier_2d_points(&[Vec2::ZERO], 4).is_empty());
    }
}

#[cfg(test)]
mod proptest_tests {
    use super::test_support::*;
    use super::*;
    use proptest::prelude::*;

    /// Generates a simple star-shaped polygon: sorted angles from a center,
    /// with random radii.  Always produces a non-self-intersecting outline.
    fn star_polygon(vertices: usize, scale: f32) -> Vec<Vec2> {
        let v = vertices.max(3);
        let mut angles: Vec<f32> = (0..v).map(|i| i as f32 / v as f32 * std::f32::consts::TAU).collect();
        // Add slight jitter to angles so they're not perfectly uniform.
        for a in &mut angles {
            *a += (*a * 7.31).sin() * 0.05;
        }
        angles.sort_by(f32::total_cmp);
        angles.dedup_by(|a, b| (*a - *b).abs() < 0.02);
        if angles.len() < 3 {
            return vec![Vec2::ZERO, Vec2::X, Vec2::Y];
        }
        // Radii vary between 0.2 and 1.0 of scale, creating concave shapes.
        angles.iter()
            .map(|a| {
                let r = (0.2 + 0.8 * (a * 13.7).sin().abs()) * scale;
                Vec2::from_angle(*a) * r
            })
            .collect()
    }

    proptest! {
        #[test]
        /// Triangulation area matches the polygon's signed area.
        fn triangulation_area_matches_shoelace(
            vertices in 3usize..100,
            scale in 0.01f32..1000.0f32,
        ) {
            let outline = star_polygon(vertices, scale);
            if signed_area(&outline).abs() < 1e-10 {
                return Ok(());
            }
            let mesh = polygon_mesh(&outline, None, &[], 0.0, 0.0, 1);
            let pos = read_f32x3(&mesh, Mesh::ATTRIBUTE_POSITION);
            if pos.is_none() || pos.as_ref().unwrap().is_empty() {
                return Ok(());
            }
            let pos = pos.unwrap();
            let idx = match mesh.indices() {
                Some(Indices::U32(v)) => v.clone(),
                Some(Indices::U16(v)) => v.iter().map(|&i| u32::from(i)).collect(),
                None => return Ok(()),
            };
            let tri_area: f64 = idx.chunks_exact(3)
                .map(|t| {
                    let (a, b, c) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
                    f64::from((b.truncate() - a.truncate()).perp_dot(c.truncate() - a.truncate()) * 0.5)
                })
                .sum();
            let expected = signed_area(&outline).abs() as f64;
            prop_assert!(
                (tri_area - expected).abs() <= 1e-3 * expected,
                "area mismatch: triangles {} vs polygon {} ({} vertices, scale {})",
                tri_area, expected, vertices, scale
            );
        }
    }

    proptest! {
        #[test]
        /// Reversing winding order produces the same triangulation area.
        fn winding_reversal_preserves_area(
            vertices in 3usize..60,
            scale in 0.1f32..500.0f32,
        ) {
            let mut outline = star_polygon(vertices, scale);
            if signed_area(&outline).abs() < 1e-10 {
                return Ok(());
            }
            let mesh_ccw = polygon_mesh(&outline, None, &[], 0.0, 0.0, 1);
            outline.reverse();
            let mesh_cw = polygon_mesh(&outline, None, &[], 0.0, 0.0, 1);

            let area = |m: &Mesh| -> Option<f64> {
                let pos = read_f32x3(m, Mesh::ATTRIBUTE_POSITION)?;
                if pos.is_empty() { return None; }
                let idx = match m.indices() {
                    Some(Indices::U32(v)) => v.clone(),
                    Some(Indices::U16(v)) => v.iter().map(|&i| u32::from(i)).collect(),
                    None => return None,
                };
                Some(idx.chunks_exact(3)
                    .map(|t| {
                        let (a, b, c) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
                        f64::from((b.truncate() - a.truncate()).perp_dot(c.truncate() - a.truncate()) * 0.5)
                    })
                    .sum())
            };

            let a1 = area(&mesh_ccw);
            let a2 = area(&mesh_cw);
            prop_assert!(
                a1.is_some() && a2.is_some() && (a1.unwrap() - a2.unwrap()).abs() < 1e-6 * a1.unwrap().abs().max(1.0),
                "winding reversal changed area: CCW {:?} vs CW {:?} ({} vertices)",
                a1, a2, vertices
            );
        }
    }

    proptest! {
        #[test]
        /// All triangle indices are within bounds and triangles are CCW.
        fn triangle_indices_valid_and_ccw(
            vertices in 3usize..80,
            scale in 0.01f32..1000.0f32,
        ) {
            let outline = star_polygon(vertices, scale);
            if signed_area(&outline).abs() < 1e-10 {
                return Ok(());
            }
            let mesh = polygon_mesh(&outline, None, &[], 0.0, 0.0, 1);
            let pos = match read_f32x3(&mesh, Mesh::ATTRIBUTE_POSITION) {
                Some(p) if !p.is_empty() => p,
                _ => return Ok(()),
            };
            let idx = match mesh.indices() {
                Some(Indices::U32(v)) => v.clone(),
                Some(Indices::U16(v)) => v.iter().map(|&i| u32::from(i)).collect(),
                None => return Ok(()),
            };

            let n = pos.len();
            prop_assert!(idx.iter().all(|&i| (i as usize) < n),
                "index out of range: {} vertices, max index {}", n, idx.iter().map(|&i| i as usize).fold(0, usize::max));

            // All triangles must be CCW (positive area).
            for (i, t) in idx.chunks_exact(3).enumerate() {
                let (a, b, c) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
                let area = (b.truncate() - a.truncate()).perp_dot(c.truncate() - a.truncate()) * 0.5;
                prop_assert!(area > 0.0,
                    "triangle {} is not CCW (area {}): vertices {} scale {}",
                    i, area, vertices, scale);
            }
        }
    }

    proptest! {
        #[test]
        /// Scaling a polygon scales triangulation area by the square of the factor.
        fn scale_invariance_of_area(
            vertices in 3usize..40,
            base_scale in 0.1f32..10.0f32,
            factor in 0.1f32..100.0f32,
        ) {
            let outline = star_polygon(vertices, base_scale);
            if signed_area(&outline).abs() < 1e-10 {
                return Ok(());
            }
            let scaled: Vec<Vec2> = outline.iter().map(|p| *p * factor).collect();

            let area = |m: &Mesh| -> Option<f64> {
                let pos = read_f32x3(m, Mesh::ATTRIBUTE_POSITION)?;
                if pos.is_empty() { return None; }
                let idx = match m.indices() {
                    Some(Indices::U32(v)) => v.clone(),
                    Some(Indices::U16(v)) => v.iter().map(|&i| u32::from(i)).collect(),
                    None => return None,
                };
                Some(idx.chunks_exact(3)
                    .map(|t| {
                        let (a, b, c) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
                        f64::from((b.truncate() - a.truncate()).perp_dot(c.truncate() - a.truncate()) * 0.5)
                    })
                    .sum())
            };

            let a1 = area(&polygon_mesh(&outline, None, &[], 0.0, 0.0, 1));
            let a2 = area(&polygon_mesh(&scaled, None, &[], 0.0, 0.0, 1));

            // The actual check: a2 should equal a1 * factor^2
            if let (Some(a1), Some(a2)) = (a1, a2) {
                let expected = a1 * (factor as f64).powi(2);
                prop_assert!(
                    (a2 - expected).abs() <= 1e-3 * expected.max(1.0),
                    "scale invariance: got {} expected {} (factor {})",
                    a2, expected, factor
                );
            }
        }
    }

    proptest! {
        #[test]
        /// Near-collinear subdivision of a star polygon still triangulates correctly.
        fn near_collinear_subdivision_preserves_area(
            vertices in 3usize..30,
            pieces in 1usize..20,
            jitter in 0.0f32..1e-3f32,
            scale in 0.1f32..100.0f32,
        ) {
            let hull = star_polygon(vertices, scale);
            if signed_area(&hull).abs() < 1e-10 {
                return Ok(());
            }
            let outline = subdivide(&hull, pieces, jitter);
            let mesh = polygon_mesh(&outline, None, &[], 0.0, 0.0, 1);
            assert_faithful_fill(&outline, &mesh);
        }
    }

    proptest! {
        #[test]
        /// Triangulation with a single hole subtracts the hole area.
        fn hole_subtraction(
            outer_vertices in 3usize..20,
            outer_scale in 5.0f32..20.0f32,
            hole_fraction in 0.05f32..0.15f32,
        ) {
            let outer = star_polygon(outer_vertices, outer_scale);
            let outer_area = signed_area(&outer).abs();
            if outer_area < 1e-6 {
                return Ok(());
            }
            // Find the minimum distance from center to any vertex to ensure
            // the hole is fully inside the outer polygon.
            let center = outer.iter().fold(Vec2::ZERO, |s, p| s + p) / outer.len() as f32;
            let min_dist = outer.iter()
                .map(|p| (p - center).length())
                .fold(f32::MAX, f32::min);
            // Use a hole small enough to fit inside the inner radius.
            let hole_radius = min_dist * hole_fraction;
            let mut hole: Vec<Vec2> = (0..4)
                .map(|i| {
                    let a = i as f32 / 4.0 * std::f32::consts::TAU;
                    center + Vec2::from_angle(a) * hole_radius
                })
                .collect();
            hole.reverse(); // CW for hole

            let t = triangulate_with_holes(&outer, &[&hole]);
            let tri_area: f32 = t.indices.chunks_exact(3)
                .map(|tri| {
                    let (a, b, c) = (t.points[tri[0] as usize], t.points[tri[1] as usize], t.points[tri[2] as usize]);
                    (b - a).perp_dot(c - a) * 0.5
                })
                .sum();
            // Diamond with diagonal 2*r has area 2*r^2.
            let hole_area = 2.0 * hole_radius * hole_radius;
            let expected = outer_area - hole_area;
            prop_assert!(
                (tri_area - expected).abs() < 1e-2 * expected.abs().max(1.0),
                "hole subtraction: got {} expected {} (outer {} hole {})",
                tri_area, expected, outer_area, hole_area
            );
        }
    }
}

#[cfg(test)]
mod manifold_tests {
    use super::super::extrude::{polygon_mesh, read_f32x3};
    use super::super::triangulate::signed_area;
    use bevy::math::{DVec3, Vec2};
    use bevy::mesh::{Indices, Mesh};
    use proptest::prelude::*;
    use std::collections::{HashMap, HashSet};
    use std::f32::consts::TAU;

    fn rect_cw(x0: f32, y0: f32, x1: f32, y1: f32) -> Vec<Vec2> {
        vec![
            Vec2::new(x0, y0),
            Vec2::new(x0, y1),
            Vec2::new(x1, y1),
            Vec2::new(x1, y0),
        ]
    }

    fn regular_ngon_cw(center: Vec2, radius: f32, sides: usize, phase: f32) -> Vec<Vec2> {
        (0..sides)
            .map(|i| {
                let a = phase - (i as f32 / sides as f32) * TAU;
                center + Vec2::new(a.cos(), a.sin()) * radius
            })
            .collect()
    }

    /// Asserts that `mesh` is a closed, outward-wound 2-manifold with:
    /// - every welded directed half-edge having count 1 and opposite twin count 1
    /// - every triangle having strictly positive area
    /// - signed volume matching `expected_volume`
    /// - welded Euler characteristic `V - E + F = 2 * (1 - expected_genus)`
    fn assert_watertight_manifold(mesh: &Mesh, expected_volume: f64, expected_genus: usize) {
        let positions = read_f32x3(mesh, Mesh::ATTRIBUTE_POSITION).expect("mesh has positions");
        let indices: Vec<usize> = match mesh.indices().expect("mesh has indices") {
            Indices::U32(v) => v.iter().map(|&i| i as usize).collect(),
            Indices::U16(v) => v.iter().map(|&i| i as usize).collect(),
        };
        assert!(!indices.is_empty() && indices.len() % 3 == 0, "empty or non-triangle index buffer");

        let quant = |p: bevy::math::Vec3| {
            (
                (p.x * 10_000.0).round() as i64,
                (p.y * 10_000.0).round() as i64,
                (p.z * 10_000.0).round() as i64,
            )
        };

        let mut vertices = HashSet::new();
        let mut directed: HashMap<((i64, i64, i64), (i64, i64, i64)), usize> = HashMap::new();
        let mut signed_vol6 = 0.0f64;

        for (ti, tri) in indices.chunks_exact(3).enumerate() {
            let (p0, p1, p2) = (positions[tri[0]], positions[tri[1]], positions[tri[2]]);
            let (a, b, c) = (
                DVec3::new(f64::from(p0.x), f64::from(p0.y), f64::from(p0.z)),
                DVec3::new(f64::from(p1.x), f64::from(p1.y), f64::from(p1.z)),
                DVec3::new(f64::from(p2.x), f64::from(p2.y), f64::from(p2.z)),
            );
            let cross = (b - a).cross(c - a);
            let area2 = cross.length();
            assert!(area2 > 0.0, "triangle {ti} has non-positive area ({area2})");
            signed_vol6 += a.dot(b.cross(c));

            let q = [quant(p0), quant(p1), quant(p2)];
            for v in q {
                vertices.insert(v);
            }
            for e in [(q[0], q[1]), (q[1], q[2]), (q[2], q[0])] {
                *directed.entry(e).or_insert(0) += 1;
            }
        }

        let unpaired = directed
            .iter()
            .filter(|&(&(u, v), &c)| c != 1 || directed.get(&(v, u)).copied() != Some(1))
            .count();
        assert_eq!(unpaired, 0, "mesh has {unpaired} unpaired or non-manifold half-edges");

        let volume = signed_vol6 / 6.0;
        let tol = 1e-3 * expected_volume.abs().max(1e-3);
        assert!(
            (volume - expected_volume).abs() <= tol,
            "signed volume {volume} differs from expected {expected_volume} (tol {tol})"
        );

        let v = vertices.len() as isize;
        let e = (directed.len() / 2) as isize;
        let f = (indices.len() / 3) as isize;
        let euler = v - e + f;
        let expected_euler = 2 - 2 * expected_genus as isize;
        assert_eq!(
            euler, expected_euler,
            "Euler characteristic V({v}) - E({e}) + F({f}) = {euler}, expected {expected_euler} for genus {expected_genus}"
        );
    }

    fn expected_volume(outer: &[Vec2], holes: &[Vec<Vec2>], depth: f32) -> f64 {
        let outer_area = f64::from(signed_area(outer).abs());
        let hole_area: f64 = holes.iter().map(|h| f64::from(signed_area(h).abs())).sum();
        (outer_area - hole_area) * f64::from(depth)
    }

    #[test]
    fn issue_35_collinear_outer_and_hole_vertices_are_watertight() {
        // Collinear midpoint on outer ring, 0 holes.
        let collinear_outer = vec![
            Vec2::new(-0.5, -0.5),
            Vec2::new(0.0, -0.5),
            Vec2::new(0.5, -0.5),
            Vec2::new(0.5, 0.0),
            Vec2::new(0.5, 0.5),
            Vec2::new(-0.5, 0.5),
        ];
        let mesh = polygon_mesh(&collinear_outer, None, &[], 1.0, 0.0, 1);
        assert_watertight_manifold(&mesh, expected_volume(&collinear_outer, &[], 1.0), 0);

        // Collinear vertices on both outer ring and hole ring.
        let collinear_hole = vec![
            Vec2::new(-0.2, -0.2),
            Vec2::new(-0.2, 0.0),
            Vec2::new(-0.2, 0.2),
            Vec2::new(0.0, 0.2),
            Vec2::new(0.2, 0.2),
            Vec2::new(0.2, -0.2),
        ];
        let mesh_with_hole =
            polygon_mesh(&collinear_outer, None, std::slice::from_ref(&collinear_hole), 1.5, 0.0, 1);
        assert_watertight_manifold(
            &mesh_with_hole,
            expected_volume(&collinear_outer, &[collinear_hole], 1.5),
            1,
        );
    }

    #[test]
    fn issue_35_aligned_rows_and_grids_of_holes_are_watertight() {
        let unit_square = vec![
            Vec2::new(-0.5, -0.5),
            Vec2::new(0.5, -0.5),
            Vec2::new(0.5, 0.5),
            Vec2::new(-0.5, 0.5),
        ];

        // 2 aligned rectangular holes sharing y_min/y_max.
        let two_aligned = vec![
            rect_cw(-0.35, -0.25, -0.05, 0.25),
            rect_cw(0.05, -0.25, 0.35, 0.25),
        ];
        let mesh = polygon_mesh(&unit_square, None, &two_aligned, 1.0, 0.0, 1);
        assert_watertight_manifold(&mesh, expected_volume(&unit_square, &two_aligned, 1.0), 2);

        // 10-slot horizontal row of aligned rectangular holes.
        let wide_plate = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(11.0, 0.0),
            Vec2::new(11.0, 2.0),
            Vec2::new(0.0, 2.0),
        ];
        let ten_slots: Vec<Vec<Vec2>> = (0..10)
            .map(|i| {
                let x0 = 0.5 + i as f32;
                rect_cw(x0, 0.4, x0 + 0.6, 1.6)
            })
            .collect();
        let mesh_row = polygon_mesh(&wide_plate, None, &ten_slots, 0.5, 0.0, 1);
        assert_watertight_manifold(
            &mesh_row,
            expected_volume(&wide_plate, &ten_slots, 0.5),
            10,
        );

        // 8x5 grid of 16-gon holes (40 holes).
        let grid_plate = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(9.0, 0.0),
            Vec2::new(9.0, 6.0),
            Vec2::new(0.0, 6.0),
        ];
        let mut grid_holes = Vec::with_capacity(40);
        for row in 0..5 {
            for col in 0..8 {
                let center = Vec2::new(1.0 + col as f32, 1.0 + row as f32);
                grid_holes.push(regular_ngon_cw(center, 0.3, 16, 0.0));
            }
        }
        let mesh_grid = polygon_mesh(&grid_plate, None, &grid_holes, 0.4, 0.0, 1);
        assert_watertight_manifold(
            &mesh_grid,
            expected_volume(&grid_plate, &grid_holes, 0.4),
            grid_holes.len(),
        );
    }

    #[test]
    fn issue_35_shared_anchor_both_orderings_are_watertight() {
        let diamond = vec![
            Vec2::new(-1.0, 0.0),
            Vec2::new(0.0, -1.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(0.0, 1.0),
        ];
        let hole_lower = vec![
            Vec2::new(0.4, -0.25),
            Vec2::new(0.6, -0.25),
            Vec2::new(0.5, -0.35),
        ];
        let hole_upper = vec![
            Vec2::new(0.35, 0.25),
            Vec2::new(0.45, 0.35),
            Vec2::new(0.55, 0.25),
        ];
        let hole_mid = vec![
            Vec2::new(0.2, -0.05),
            Vec2::new(0.2, 0.05),
            Vec2::new(0.45, 0.0),
        ];

        for holes in [
            vec![hole_lower.clone(), hole_upper.clone()],
            vec![hole_upper.clone(), hole_lower.clone()],
            vec![hole_lower, hole_mid, hole_upper],
        ] {
            let mesh = polygon_mesh(&diamond, None, &holes, 1.0, 0.0, 1);
            assert_watertight_manifold(&mesh, expected_volume(&diamond, &holes, 1.0), holes.len());
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        /// Randomized strictly interior multi-hole extrusions satisfy 2-manifold
        /// half-edge pairing, signed volume, and Euler characteristic V - E + F = 2 - 2g.
        fn proptest_extruded_multi_hole_watertight_manifold(
            cols in 1usize..=3,
            rows in 1usize..=2,
            collinear_extra in 0usize..=2,
            sides in prop::collection::vec(3usize..=8, 6),
            radii in prop::collection::vec(0.15f32..0.34f32, 6),
            phases in prop::collection::vec(0.0f32..TAU, 6),
            jitter_x in prop::collection::vec(-0.08f32..0.08f32, 6),
            jitter_y in prop::collection::vec(-0.08f32..0.08f32, 6),
            depth in 0.2f32..2.5f32,
        ) {
            let w = cols as f32 + 1.0;
            let h = rows as f32 + 1.0;
            let mut outer = vec![Vec2::new(0.0, 0.0)];
            for k in 1..=collinear_extra {
                outer.push(Vec2::new(w * k as f32 / (collinear_extra + 1) as f32, 0.0));
            }
            outer.push(Vec2::new(w, 0.0));
            outer.push(Vec2::new(w, h));
            outer.push(Vec2::new(0.0, h));

            let mut holes = Vec::with_capacity(cols * rows);
            let mut idx = 0;
            for r in 0..rows {
                for c in 0..cols {
                    let cx = 1.0 + c as f32 + jitter_x[idx];
                    let cy = 1.0 + r as f32 + jitter_y[idx];
                    holes.push(regular_ngon_cw(
                        Vec2::new(cx, cy),
                        radii[idx],
                        sides[idx],
                        phases[idx],
                    ));
                    idx += 1;
                }
            }

            let mesh = polygon_mesh(&outer, None, &holes, depth, 0.0, 1);
            assert_watertight_manifold(&mesh, expected_volume(&outer, &holes, depth), holes.len());
        }
    }

    #[test]
    fn dense_500_vertex_25_hole_polygon_triangulates_watertight() {
        // 500-vertex circular outer ring + 5x5 grid of 25 circular holes (12 vertices each = 800 total vertices).
        let outer: Vec<Vec2> = (0..500)
            .map(|i| {
                let a = std::f32::consts::TAU * i as f32 / 500.0;
                Vec2::new(a.cos(), a.sin()) * 20.0
            })
            .collect();
        let mut holes = Vec::with_capacity(25);
        for row in -2_i32..=2 {
            for col in -2_i32..=2 {
                let center = Vec2::new(col as f32 * 5.0, row as f32 * 5.0);
                holes.push(regular_ngon_cw(center, 1.4, 12, 0.1));
            }
        }
        let mesh = polygon_mesh(&outer, None, &holes, 1.0, 0.0, 1);
        assert_watertight_manifold(&mesh, expected_volume(&outer, &holes, 1.0), holes.len());
    }
}
