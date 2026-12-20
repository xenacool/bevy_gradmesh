use super::mesh_2d::*;
use super::*;
use bevy::color::Color;
use bevy::math::{Vec2, Vec3};
use bevy::render::mesh::Mesh;
use std::f32::consts::PI;

#[cfg(test)]
mod opening_tests {
    use super::*;
    use bevy::mesh::{Indices, VertexAttributeValues};
    use std::collections::HashMap;

    fn positions(mesh: &Mesh) -> Vec<Vec3> {
        match mesh.attribute(Mesh::ATTRIBUTE_POSITION) {
            Some(VertexAttributeValues::Float32x3(p)) => {
                p.iter().map(|p| Vec3::from_array(*p)).collect()
            }
            _ => Vec::new(),
        }
    }

    fn normals(mesh: &Mesh) -> Vec<Vec3> {
        match mesh.attribute(Mesh::ATTRIBUTE_NORMAL) {
            Some(VertexAttributeValues::Float32x3(p)) => {
                p.iter().map(|p| Vec3::from_array(*p)).collect()
            }
            _ => Vec::new(),
        }
    }

    fn indices(mesh: &Mesh) -> Vec<u32> {
        match mesh.indices() {
            Some(Indices::U32(v)) => v.clone(),
            Some(Indices::U16(v)) => v.iter().map(|&i| u32::from(i)).collect(),
            None => Vec::new(),
        }
    }

    /// A 0.4 thick, 2 high wall section.
    fn wall() -> Vec<Vec2> {
        vec![
            Vec2::new(-0.2, 0.0),
            Vec2::new(0.2, 0.0),
            Vec2::new(0.2, 2.0),
            Vec2::new(-0.2, 2.0),
        ]
    }

    fn straight() -> Vec<Vec3> {
        vec![Vec3::ZERO, Vec3::new(10.0, 0.0, 0.0)]
    }

    fn with(openings: Vec<SweepOpening>) -> SweepOptions {
        SweepOptions {
            openings,
            ..SweepOptions::default()
        }
    }

    fn build(path: Vec<Vec3>, options: SweepOptions) -> Mesh {
        Shape::sweep(wall(), path, options).build()
    }

    /// Open boundary edges after welding vertices by position; 0 means a closed,
    /// consistently wound surface.
    fn boundary_edges(mesh: &Mesh) -> usize {
        let key = |p: Vec3| {
            [
                (p.x * 1000.0).round() as i64,
                (p.y * 1000.0).round() as i64,
                (p.z * 1000.0).round() as i64,
            ]
        };
        let p = positions(mesh);
        let mut edges: HashMap<([i64; 3], [i64; 3]), i32> = HashMap::new();
        for t in indices(mesh).chunks_exact(3) {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                let (ka, kb) = (key(p[a as usize]), key(p[b as usize]));
                if ka == kb {
                    continue;
                }
                let (lo, hi, dir) = if ka < kb { (ka, kb, 1) } else { (kb, ka, -1) };
                *edges.entry((lo, hi)).or_default() += dir;
            }
        }
        edges.values().filter(|&&v| v != 0).count()
    }

    /// Number of triangles a ray crosses.
    fn ray_hits(mesh: &Mesh, origin: Vec3, dir: Vec3) -> usize {
        let p = positions(mesh);
        indices(mesh)
            .chunks_exact(3)
            .filter(|t| {
                let (a, b, c) = (p[t[0] as usize], p[t[1] as usize], p[t[2] as usize]);
                let (e1, e2) = (b - a, c - a);
                let h = dir.cross(e2);
                let det = e1.dot(h);
                if det.abs() < 1e-9 {
                    return false;
                }
                let f = 1.0 / det;
                let s = origin - a;
                let u = f * s.dot(h);
                if !(0.0..=1.0).contains(&u) {
                    return false;
                }
                let q = s.cross(e1);
                let v = f * dir.dot(q);
                if v < 0.0 || u + v > 1.0 {
                    return false;
                }
                f * e2.dot(q) > 1e-6
            })
            .count()
    }

    /// Rays are nudged off round numbers so they never run along the shared
    /// diagonal of two triangles.
    fn through(mesh: &Mesh, x: f32, y: f32) -> usize {
        ray_hits(mesh, Vec3::new(x + 0.0137, y + 0.0071, -5.0), Vec3::Z)
    }

    #[test]
    fn a_window_is_a_real_hole() {
        let plain = build(straight(), SweepOptions::default());
        let holed = build(
            straight(),
            with(vec![SweepOpening::rect(0.4..0.6, 0.8, 1.4)]),
        );
        // Solid wall: the ray crosses both faces. Through the window: nothing.
        assert_eq!(through(&plain, 5.0, 1.1), 2);
        assert_eq!(through(&holed, 5.0, 1.1), 0);
        // Beside and above the window the wall is still there.
        assert_eq!(through(&holed, 3.0, 1.1), 2);
        assert_eq!(through(&holed, 5.0, 1.7), 2);
        assert_eq!(through(&holed, 5.0, 0.4), 2);
        assert!(indices(&holed).len() > indices(&plain).len());
    }

    #[test]
    fn a_window_leaves_a_watertight_surface() {
        let holed = build(
            straight(),
            with(vec![SweepOpening::rect(0.4..0.6, 0.8, 1.4)]),
        );
        assert_eq!(boundary_edges(&holed), 0);
    }

    #[test]
    fn a_window_has_reveal_faces_on_the_inside() {
        let holed = build(
            straight(),
            with(vec![SweepOpening::rect(0.4..0.6, 0.8, 1.4)]),
        );
        let (p, n) = (positions(&holed), normals(&holed));
        let in_hole = |v: Vec3| (4.0..=6.0).contains(&v.x) && (0.79..=1.41).contains(&v.y);
        // Sill faces up at the bottom, lintel faces down at the top, jambs face
        // along the wall into the hole.
        let facing = |dir: Vec3, y: Option<f32>, x: Option<f32>| {
            indices(&holed).chunks_exact(3).any(|t| {
                let c = (p[t[0] as usize] + p[t[1] as usize] + p[t[2] as usize]) / 3.0;
                let avg = (n[t[0] as usize] + n[t[1] as usize] + n[t[2] as usize]).normalize();
                in_hole(c)
                    && avg.dot(dir) > 0.99
                    && y.is_none_or(|y| (c.y - y).abs() < 1e-3)
                    && x.is_none_or(|x| (c.x - x).abs() < 1e-3)
            })
        };
        assert!(facing(Vec3::Y, Some(0.8), None), "no sill");
        assert!(facing(Vec3::NEG_Y, Some(1.4), None), "no lintel");
        assert!(facing(Vec3::X, None, Some(4.0)), "no left jamb");
        assert!(facing(Vec3::NEG_X, None, Some(6.0)), "no right jamb");
    }

    #[test]
    fn a_gate_cuts_the_bottom_open() {
        let gate = build(
            straight(),
            with(vec![SweepOpening::rect(0.4..0.6, 0.0, 1.4)]),
        );
        assert_eq!(boundary_edges(&gate), 0);
        // Through the gate, up to the lintel, nothing blocks the ray; the wall
        // above it is solid.
        assert_eq!(through(&gate, 5.0, 0.1), 0);
        assert_eq!(through(&gate, 5.0, 1.3), 0);
        assert_eq!(through(&gate, 5.0, 1.7), 2);
        assert_eq!(through(&gate, 3.0, 0.1), 2);
        // No floor remains between the jambs: a ray dropped from inside the gate
        // leaves the wall, while beside the gate it hits the wall's bottom face.
        let down = ray_hits(&gate, Vec3::new(5.0137, 1.0, 0.0071), Vec3::NEG_Y);
        assert_eq!(down, 0, "the gate has no bottom face");
        let down_beside = ray_hits(&gate, Vec3::new(3.0137, 1.0, 0.0071), Vec3::NEG_Y);
        assert_eq!(down_beside, 1, "the solid wall keeps its bottom face");
    }

    #[test]
    fn an_arched_gate_is_watertight_and_open() {
        let gate = build(
            straight(),
            with(vec![SweepOpening::arch(0.35..0.65, 0.0, 1.0, 1.7, 8)]),
        );
        assert_eq!(boundary_edges(&gate), 0);
        assert_eq!(through(&gate, 5.0, 0.5), 0);
        assert_eq!(through(&gate, 5.0, 1.5), 0);
        assert_eq!(through(&gate, 5.0, 1.9), 2);
        // Near the arch's shoulder the wall closes in.
        assert_eq!(through(&gate, 3.6, 1.6), 2);
    }

    #[test]
    fn openings_follow_a_bend() {
        let path = vec![
            Vec3::ZERO,
            Vec3::new(5.0, 0.0, 0.0),
            Vec3::new(5.0, 0.0, 5.0),
            Vec3::new(10.0, 0.0, 5.0),
        ];
        let options = with(vec![
            SweepOpening::arch(0.1..0.3, 0.0, 1.0, 1.6, 6),
            SweepOpening::rect(0.45..0.55, 0.6, 1.2),
            SweepOpening::rect(0.7..0.9, 0.6, 1.2),
        ]);
        let mesh = build(path, options);
        assert_eq!(boundary_edges(&mesh), 0);
        let (p, n) = (positions(&mesh), normals(&mesh));
        for t in indices(&mesh).chunks_exact(3) {
            let (a, b, c) = (t[0] as usize, t[1] as usize, t[2] as usize);
            let face = (p[b] - p[a]).cross(p[c] - p[a]);
            if face.length() < 1e-6 {
                continue;
            }
            assert!(
                face.dot(n[a] + n[b] + n[c]) > 0.0,
                "triangle {t:?} faces against its normals"
            );
        }
    }

    #[test]
    fn openings_on_a_closed_loop_stay_watertight() {
        let path: Vec<Vec3> = (0..8)
            .map(|i| {
                let a = i as f32 / 8.0 * std::f32::consts::TAU;
                Vec3::new(a.cos() * 5.0, 0.0, a.sin() * 5.0)
            })
            .collect();
        let options = SweepOptions {
            closed: true,
            openings: vec![
                SweepOpening::arch(0.2..0.3, 0.0, 1.0, 1.6, 6),
                SweepOpening::rect(0.6..0.7, 0.6, 1.2),
            ],
            ..SweepOptions::default()
        };
        let mesh = build(path, options);
        assert_eq!(boundary_edges(&mesh), 0);
    }

    #[test]
    fn overlapping_and_invalid_openings_are_ignored() {
        let first = SweepOpening::rect(0.3..0.5, 0.5, 1.5);
        let alone = build(straight(), with(vec![first.clone()]));
        let overlapping = build(
            straight(),
            with(vec![first.clone(), SweepOpening::rect(0.4..0.6, 0.2, 1.0)]),
        );
        assert_eq!(positions(&overlapping), positions(&alone));
        let invalid = build(
            straight(),
            with(vec![
                first,
                SweepOpening {
                    t: 0.7..0.8,
                    outline: vec![Vec2::ZERO, Vec2::X],
                },
                SweepOpening::rect(0.9..0.9, 0.5, 1.0),
            ]),
        );
        assert_eq!(positions(&invalid), positions(&alone));
    }

    #[test]
    fn openings_change_identity() {
        let a = Shape::sweep(wall(), straight(), SweepOptions::default());
        let b = Shape::sweep(
            wall(),
            straight(),
            with(vec![SweepOpening::rect(0.4..0.6, 0.8, 1.4)]),
        );
        let c = Shape::sweep(
            wall(),
            straight(),
            with(vec![SweepOpening::rect(0.4..0.6, 0.8, 1.4)]),
        );
        assert_ne!(a, b);
        assert_eq!(b, c);
    }

    #[test]
    fn an_opening_at_the_path_end_is_kept_inside() {
        let mesh = build(
            straight(),
            with(vec![SweepOpening::rect(0.0..0.2, 0.0, 1.4)]),
        );
        assert_eq!(boundary_edges(&mesh), 0);
        assert!(positions(&mesh).iter().all(|p| p.is_finite()));
        assert_eq!(through(&mesh, 1.0, 0.5), 0);
    }

    // --- Catmull-Rom 3D convenience constructor tests ---

    #[test]
    fn catmull_rom_3d_closed_produces_mesh() {
        let pts = vec![
            Vec3::ZERO,
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 2.0),
            Vec3::new(0.0, 0.0, 2.0),
        ];
        let shape = Shape::catmull_rom_3d(pts, 0.1, true, 8, ShapeDetail::Medium);
        let mesh = shape.build();
        assert!(
            mesh.get_vertex_buffer_size() > 0,
            "Closed Catmull-Rom spline must produce vertices"
        );
    }

    #[test]
    fn catmull_rom_3d_open_produces_mesh() {
        let pts = vec![
            Vec3::ZERO,
            Vec3::new(1.0, 0.5, 0.0),
            Vec3::new(2.0, 0.0, 1.0),
            Vec3::new(3.0, 0.5, 0.0),
        ];
        let shape = Shape::catmull_rom_3d(pts, 0.1, false, 8, ShapeDetail::Medium);
        let mesh = shape.build();
        assert!(
            mesh.get_vertex_buffer_size() > 0,
            "Open Catmull-Rom spline must produce vertices"
        );
    }

    #[test]
    fn catmull_rom_3d_too_few_points_empty() {
        // Closed needs 3, open needs 2
        let shape_closed = Shape::catmull_rom_3d(vec![Vec3::ZERO, Vec3::X], 0.1, true, 8, ShapeDetail::Medium);
        let mesh_closed = shape_closed.build();
        assert!(
            mesh_closed.get_vertex_buffer_size() == 0,
            "Closed Catmull-Rom with 2 points should be empty"
        );
        let shape_open = Shape::catmull_rom_3d(vec![Vec3::ZERO], 0.1, false, 8, ShapeDetail::Medium);
        let mesh_open = shape_open.build();
        assert!(
            mesh_open.get_vertex_buffer_size() == 0,
            "Open Catmull-Rom with 1 point should be empty"
        );
    }

    #[test]
    fn catmull_rom_3d_equality() {
        let pts = vec![Vec3::ZERO, Vec3::X, Vec3::new(1.0, 0.0, 1.0), Vec3::Z];
        let a = Shape::catmull_rom_3d(pts.clone(), 0.1, true, 8, ShapeDetail::Medium);
        let b = Shape::catmull_rom_3d(pts, 0.1, true, 8, ShapeDetail::Medium);
        assert_eq!(a, b, "Identical Catmull-Rom shapes should be equal");
    }

    // --- Torus detail tests ---

    #[test]
    fn torus_detail_affects_vertices() {
        let low = Shape::torus(1.0, 0.3, 0.0, std::f32::consts::TAU, ShapeDetail::Low).build();
        let high = Shape::torus(1.0, 0.3, 0.0, std::f32::consts::TAU, ShapeDetail::High).build();
        assert!(
            high.get_vertex_buffer_size() > low.get_vertex_buffer_size(),
            "Higher detail torus should have more vertices"
        );
    }

    // --- Polyline2D segments test ---

    #[test]
    fn polyline_2d_segments_param() {
        let pts = vec![Vec2::ZERO, Vec2::X, Vec2::new(1.0, 1.0)];
        let shape = Shape::polyline_2d(pts, 0.1, false, 8);
        let mesh = shape.build();
        assert!(mesh.get_vertex_buffer_size() > 0, "Polyline2D must produce vertices");
    }

    // --- Bezier2D segments test ---

    #[test]
    fn bezier_2d_segments_param() {
        let pts = vec![Vec2::ZERO, Vec2::new(1.0, 2.0), Vec2::new(2.0, 0.0)];
        let shape = Shape::bezier_2d(pts, 0.1, 16);
        let mesh = shape.build();
        assert!(mesh.get_vertex_buffer_size() > 0, "Bezier2D must produce vertices");
    }

    // --- Extruded polygon with options test ---

    #[test]
    fn extruded_polygon_with_options_holes_and_colors() {
        let outer = vec![
            Vec2::new(-1.0, -1.0),
            Vec2::new(1.0, -1.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(-1.0, 1.0),
        ];
        let holes = vec![vec![
            Vec2::new(-0.3, -0.3),
            Vec2::new(0.3, -0.3),
            Vec2::new(0.3, 0.3),
            Vec2::new(-0.3, 0.3),
        ]];
        let colors = Some(vec![[1.0, 0.0, 0.0, 1.0]; 4]);
        let shape = Shape::extruded_polygon_with_options(outer, holes, colors, 0.5, 0.0, ShapeDetail::Medium);
        let mesh = shape.build();
        assert!(mesh.get_vertex_buffer_size() > 0, "Extruded polygon with options must produce vertices");
    }

    // --- Sweep alias tests ---

    #[test]
    fn sweep_path_alias_matches_sweep() {
        let profile = vec![Vec2::new(-0.5, 0.0), Vec2::new(0.5, 0.0), Vec2::new(0.0, 1.0)];
        let path = vec![Vec3::ZERO, Vec3::X, Vec3::new(1.0, 0.0, 1.0)];
        let opts = SweepOptions::default();
        let a = Shape::sweep(profile.clone(), path.clone(), opts.clone());
        let b = Shape::sweep_path(profile, path, opts);
        assert_eq!(a, b, "sweep_path should produce identical shape to sweep");
    }

    #[test]
    fn sweep_with_frames_alias_matches_sweep_frames() {
        let profile = vec![Vec2::new(-0.5, 0.0), Vec2::new(0.5, 0.0), Vec2::new(0.0, 1.0)];
        let frames = [
            SweepFrame::new(Vec3::ZERO, Vec3::Z, Vec3::Y),
            SweepFrame::new(Vec3::X, Vec3::Z, Vec3::Y),
        ];
        let opts = SweepOptions::default();
        let a = Shape::sweep_frames(profile.clone(), &frames, opts.clone());
        let b = Shape::sweep_with_frames(profile, &frames, opts);
        assert_eq!(a, b, "sweep_with_frames should produce identical shape to sweep_frames");
    }
}

#[cfg(test)]
mod closed_3d_winding_tests {
    use super::*;
    use bevy::math::DVec3;
    use bevy::render::mesh::{Indices, VertexAttributeValues};
    use proptest::prelude::*;
    use std::f32::consts::TAU;

    fn extract_mesh_data(mesh: &Mesh) -> (Vec<Vec3>, Vec<Vec3>, Vec<u32>) {
        let positions = match mesh.attribute(Mesh::ATTRIBUTE_POSITION) {
            Some(VertexAttributeValues::Float32x3(v)) => {
                v.iter().map(|p| Vec3::from_array(*p)).collect()
            }
            other => panic!("expected Float32x3 positions, got {other:?}"),
        };
        let normals = match mesh.attribute(Mesh::ATTRIBUTE_NORMAL) {
            Some(VertexAttributeValues::Float32x3(v)) => {
                v.iter().map(|n| Vec3::from_array(*n)).collect()
            }
            other => panic!("expected Float32x3 normals, got {other:?}"),
        };
        let indices = match mesh.indices() {
            Some(Indices::U32(i)) => i.clone(),
            Some(Indices::U16(i)) => i.iter().map(|&x| u32::from(x)).collect(),
            None => panic!("expected indexed mesh"),
        };
        (positions, normals, indices)
    }

    /// Asserts that a closed 3D mesh has:
    /// 1. Finite positions and finite unit-length vertex normals.
    /// 2. Positive signed volume: `(1/6) * sum(p0 . (p1 x p2)) > 0`.
    /// 3. Zero net surface area vector (`sum((p1 - p0) x (p2 - p0)) ~= 0`), proving
    ///    all caps/sides close without missing or backward-wound faces.
    /// 4. Outward winding-normal agreement (`((p1 - p0) x (p2 - p0)) . (n0 + n1 + n2) > 0`)
    ///    on every non-degenerate triangle.
    fn assert_closed_outward(shape: &Shape, label: &str) -> f64 {
        let mesh = shape.build();
        let (positions, normals, indices) = extract_mesh_data(&mesh);
        assert!(!positions.is_empty(), "{label}: empty vertices");
        assert_eq!(positions.len(), normals.len(), "{label}: normal count mismatch");
        assert_eq!(indices.len() % 3, 0, "{label}: non-triangle index count");
        assert!(!indices.is_empty(), "{label}: empty indices");

        for (i, p) in positions.iter().enumerate() {
            assert!(p.is_finite(), "{label}: non-finite position at vertex {i}: {p:?}");
        }
        for (i, n) in normals.iter().enumerate() {
            assert!(n.is_finite(), "{label}: non-finite normal at vertex {i}: {n:?}");
            let len = n.length();
            assert!(
                (len - 1.0).abs() < 1e-3,
                "{label}: non-unit normal at vertex {i}: {n:?} (len={len})"
            );
        }

        let bounds = mesh_bounds(&mesh);
        let scale = bounds.size().max_element().max(1e-3);
        let degen_area_sq = f64::from(scale).powi(4) * 1e-14;

        let mut signed_vol_6 = 0.0_f64;
        let mut area_vector_sum = DVec3::ZERO;
        let mut total_area_2 = 0.0_f64;
        let mut non_degenerate = 0usize;
        let mut backward = 0usize;

        for tri in indices.chunks_exact(3) {
            let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let a = positions[ia].as_dvec3();
            let b = positions[ib].as_dvec3();
            let c = positions[ic].as_dvec3();

            let cross = (b - a).cross(c - a);
            signed_vol_6 += a.dot(cross);
            area_vector_sum += cross;
            let len_sq = cross.length_squared();
            total_area_2 += len_sq.sqrt();

            if len_sq <= degen_area_sq {
                continue;
            }
            non_degenerate += 1;

            let n_sum = (normals[ia] + normals[ib] + normals[ic]).as_dvec3();
            if cross.dot(n_sum) <= 0.0 {
                backward += 1;
            }
        }

        let signed_volume = signed_vol_6 / 6.0;
        assert!(non_degenerate > 0, "{label}: all triangles degenerate");
        assert_eq!(
            backward, 0,
            "{label}: {backward}/{non_degenerate} triangles wound opposite vertex normals"
        );
        assert!(
            signed_volume > 0.0,
            "{label}: expected positive signed volume, got {signed_volume}"
        );
        // Divergence theorem check: closed orientable polyhedra sum oriented face normals to 0.
        // Rounded lofts intentionally cull collapsed-edge/pole 1-ULP slivers via
        // `min_area_sq = 1e-10 * reach^4`, whose relative area scales with aspect ratio.
        let is_rounded_loft = matches!(
            shape.kind,
            ShapeKind::Cone { roundness, .. }
                | ShapeKind::Pyramid { roundness, .. }
                | ShapeKind::RegularPrism { roundness, .. }
                if roundness > 0.0
        );
        let min_dim = bounds.size().min_element().max(1e-3);
        let aspect = f64::from((scale / min_dim).max(1.0));
        let max_residual = if is_rounded_loft { 1e-3 * aspect } else { 1e-5 };
        let closure_residual = area_vector_sum.length() / total_area_2.max(1e-12);
        assert!(
            closure_residual < max_residual,
            "{label}: open or inconsistently wound boundary (residual={closure_residual}, sum={area_vector_sum:?})"
        );

        signed_volume
    }

    #[test]
    fn all_closed_3d_primitives_have_positive_volume_and_outward_winding() {
        let details = [
            ShapeDetail::Minimal,
            ShapeDetail::Low,
            ShapeDetail::Medium,
            ShapeDetail::High,
            ShapeDetail::Extreme,
        ];

        for detail in details {
            let cases: Vec<(&str, Shape)> = vec![
                ("cuboid_sharp", Shape::cuboid(Vec3::new(1.2, 0.8, 1.5), 0.0, detail)),
                ("cuboid_rounded", Shape::cuboid(Vec3::new(1.2, 0.8, 1.5), 0.4, detail)),
                ("cuboid_full_round", Shape::cuboid(Vec3::splat(1.0), 1.0, detail)),
                ("sphere", Shape::sphere(1.0, detail)),
                ("ellipsoid", Shape::ellipsoid(Vec3::new(1.0, 1.6, 2.2), detail)),
                ("cylinder", Shape::cylinder(0.8, 2.0, detail)),
                ("tapered_cylinder", Shape::tapered_cylinder(0.4, 0.9, 1.8, detail)),
                ("tapered_cylinder_inverted", Shape::tapered_cylinder(0.9, 0.4, 1.8, detail)),
                ("tapered_cylinder_equal", Shape::tapered_cylinder(0.7, 0.7, 1.5, detail)),
                ("capsule_tall", Shape::capsule(0.4, 2.0, detail)),
                ("capsule_sphere_limit", Shape::capsule(0.5, 0.8, detail)),
                ("hemisphere_capped", Shape::hemisphere(1.0, true, detail)),
                ("cone", Shape::cone(0.9, 1.8, detail)),
                ("rounded_cone", Shape::rounded_cone(0.9, 1.8, 0.5, detail)),
                ("pyramid_3", Shape::pyramid(3, 1.0, 1.5, detail)),
                ("pyramid_4", Shape::pyramid(4, 1.0, 1.5, detail)),
                ("pyramid_6", Shape::pyramid(6, 1.0, 1.5, detail)),
                ("rounded_pyramid_3", Shape::rounded_pyramid(3, 1.0, 1.5, 0.4, detail)),
                ("rounded_pyramid_4", Shape::rounded_pyramid(4, 1.0, 1.5, 0.4, detail)),
                ("regular_prism_3", Shape::regular_prism(3, 1.0, 1.5, 0.0, detail)),
                ("regular_prism_4", Shape::regular_prism(4, 1.0, 1.5, 0.0, detail)),
                ("regular_prism_6", Shape::regular_prism(6, 1.0, 1.5, 0.0, detail)),
                ("rounded_prism_3", Shape::regular_prism(3, 1.0, 1.5, 0.4, detail)),
                ("rounded_prism_6", Shape::regular_prism(6, 1.0, 1.5, 0.4, detail)),
                ("torus_full", Shape::torus(1.2, 0.35, 0.0, TAU, detail)),
                ("torus_half", Shape::torus(1.2, 0.35, 0.25, PI, detail)),
                (
                    "extruded_polygon_sharp",
                    Shape::extruded_polygon(
                        vec![
                            Vec2::new(-1.0, -0.8),
                            Vec2::new(1.0, -0.8),
                            Vec2::new(0.8, 0.9),
                            Vec2::new(-0.7, 1.0),
                        ],
                        0.6,
                        0.0,
                        detail,
                    ),
                ),
                (
                    "extruded_polygon_beveled_holed",
                    Shape::extruded_polygon_with_options(
                        vec![
                            Vec2::new(-1.0, -1.0),
                            Vec2::new(1.0, -1.0),
                            Vec2::new(1.0, 1.0),
                            Vec2::new(-1.0, 1.0),
                        ],
                        vec![vec![
                            Vec2::new(-0.3, -0.3),
                            Vec2::new(0.3, -0.3),
                            Vec2::new(0.3, 0.3),
                            Vec2::new(-0.3, 0.3),
                        ]],
                        None,
                        0.6,
                        0.35,
                        detail,
                    ),
                ),
            ];

            for (name, shape) in &cases {
                assert_closed_outward(shape, &format!("{name}@{detail:?}"));
            }
        }
    }

    #[test]
    fn analytical_volumes_match_discretized_closed_primitives() {
        let d = ShapeDetail::Extreme;

        // Exact polyhedral volumes (discretization-exact for flat-faced polyhedra):
        let box_v = assert_closed_outward(&Shape::cuboid(Vec3::new(2.0, 3.0, 4.0), 0.0, d), "box");
        assert!((box_v - 24.0).abs() < 1e-4, "box volume {box_v}");

        // Square prism inscribed in radius r=1 (side = sqrt(2), base area = 2, height = 3 -> V = 6)
        let prism_v = assert_closed_outward(&Shape::regular_prism(4, 1.0, 3.0, 0.0, d), "prism4");
        assert!((prism_v - 6.0).abs() < 1e-4, "prism4 volume {prism_v}");

        // Square pyramid inscribed in radius r=1 (base area = 2, height = 3 -> V = 2)
        let pyr_v = assert_closed_outward(&Shape::pyramid(4, 1.0, 3.0, d), "pyramid4");
        assert!((pyr_v - 2.0).abs() < 1e-4, "pyramid4 volume {pyr_v}");

        // Curved solids approach their analytical volume from below at Extreme (32 segments):
        let sphere_exact = 4.0 / 3.0 * f64::from(PI);
        let sphere_v = assert_closed_outward(&Shape::sphere(1.0, d), "sphere");
        assert!(sphere_v > sphere_exact * 0.97 && sphere_v <= sphere_exact * 1.001, "{sphere_v}");

        let cyl_exact = f64::from(PI) * 2.0;
        let cyl_v = assert_closed_outward(&Shape::cylinder(1.0, 2.0, d), "cylinder");
        assert!(cyl_v > cyl_exact * 0.98 && cyl_v <= cyl_exact * 1.001, "{cyl_v}");

        let cone_exact = f64::from(PI) * 2.0 / 3.0;
        let cone_v = assert_closed_outward(&Shape::cone(1.0, 2.0, d), "cone");
        assert!(cone_v > cone_exact * 0.98 && cone_v <= cone_exact * 1.001, "{cone_v}");
    }

    proptest! {
        #[test]
        fn proptest_closed_primitives_positive_volume_and_outward_normals(
            sides in 3u32..=12,
            r1 in 0.15f32..3.0,
            r2 in 0.15f32..3.0,
            h in 0.15f32..4.0,
            roundness in prop::sample::select(vec![0.0f32, 0.25, 0.6, 1.0]),
            detail_idx in 0usize..5,
        ) {
            let detail = [
                ShapeDetail::Minimal,
                ShapeDetail::Low,
                ShapeDetail::Medium,
                ShapeDetail::High,
                ShapeDetail::Extreme,
            ][detail_idx];

            let pyr = Shape::rounded_pyramid(sides, r1, h, roundness, detail);
            assert_closed_outward(&pyr, "proptest_pyramid");

            let prism = Shape::regular_prism(sides, r1, h, roundness, detail);
            assert_closed_outward(&prism, "proptest_prism");

            let cone = Shape::rounded_cone(r1, h, roundness, detail);
            assert_closed_outward(&cone, "proptest_cone");

            let frustum = Shape::tapered_cylinder(r1, r2, h, detail);
            assert_closed_outward(&frustum, "proptest_tapered_cylinder");

            let major = r1 + r2 + 0.05;
            let minor = r1.min(r2) * 0.8;
            let torus = Shape::torus(major, minor, 0.0, TAU, detail);
            assert_closed_outward(&torus, "proptest_torus");
        }
    }

    #[test]
    fn cuboid_sharp_uvs_are_non_inverted_and_monotonic() {
        let mesh = Shape::cuboid(Vec3::new(2.0, 1.0, 0.5), 0.0, ShapeDetail::Minimal).build();
        let VertexAttributeValues::Float32x2(uvs) = mesh.attribute(Mesh::ATTRIBUTE_UV_0).unwrap()
        else {
            panic!("expected UVs");
        };
        assert_eq!(uvs.len(), 24);
        for face in 0..6 {
            let base = face * 4;
            assert_eq!(uvs[base], [0.0, 0.0], "face {face} BL");
            assert_eq!(uvs[base + 1], [1.0, 0.0], "face {face} BR");
            assert_eq!(uvs[base + 2], [1.0, 1.0], "face {face} TR");
            assert_eq!(uvs[base + 3], [0.0, 1.0], "face {face} TL");
        }
    }

    #[test]
    fn cuboid_roundness_detail_increases_subdivisions() {
        let minimal = Shape::cuboid(Vec3::ONE, 0.5, ShapeDetail::Minimal).build();
        let high = Shape::cuboid(Vec3::ONE, 0.5, ShapeDetail::High).build();
        assert!(
            high.count_vertices() > minimal.count_vertices(),
            "High ({}) should have more vertices than Minimal ({})",
            high.count_vertices(),
            minimal.count_vertices()
        );
    }

    #[test]
    fn chamfered_cuboid_has_uniform_physical_bevel_on_non_cubic_sizes() {
        let size = Vec3::new(2.0, 0.8, 0.2);
        let radius = 0.04;
        let shape = Shape::chamfered_cuboid(size, radius, ShapeDetail::High);
        assert_closed_outward(&shape, "chamfered_cuboid_non_cubic");
        let mesh = shape.build();
        let VertexAttributeValues::Float32x3(positions) =
            mesh.attribute(Mesh::ATTRIBUTE_POSITION).unwrap()
        else {
            panic!("expected positions");
        };
        // On the +Z face (z == 0.1), the flat interior region spans
        // [-hx + radius, hx - radius] x [-hy + radius, hy - radius] = [-0.96, 0.96] x [-0.36, 0.36].
        let mut max_flat_x = 0.0_f32;
        let mut max_flat_y = 0.0_f32;
        for p in positions {
            if (p[2] - size.z * 0.5).abs() < 1e-4 {
                max_flat_x = max_flat_x.max(p[0].abs());
                max_flat_y = max_flat_y.max(p[1].abs());
            }
        }
        let bevel_x = size.x * 0.5 - max_flat_x;
        let bevel_y = size.y * 0.5 - max_flat_y;
        assert!(
            (bevel_x - radius).abs() < 2e-3,
            "expected X bevel ~{radius}, got {bevel_x}"
        );
        assert!(
            (bevel_y - radius).abs() < 2e-3,
            "expected Y bevel ~{radius}, got {bevel_y}"
        );
    }

    #[test]
    fn box_frame_is_watertight_outward_wound_and_bounded() {
        use std::collections::{HashMap, HashSet};
        use std::hash::{Hash, Hasher};

        let size = Vec3::new(2.4, 1.2, 0.8);
        let thickness = 0.1;
        let shape = Shape::box_frame(size, thickness);
        assert_closed_outward(&shape, "box_frame");

        // Bounds match size / 2.
        let b = shape.bounds();
        assert!((b.min + size * 0.5).length() < 1e-5);
        assert!((b.max - size * 0.5).length() < 1e-5);

        // Eq + Hash consistency.
        let same = Shape::box_frame(size, thickness);
        let diff = Shape::box_frame(size, thickness * 1.5);
        assert_eq!(shape, same);
        assert_ne!(shape, diff);
        let hash_of = |s: &Shape| {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            s.hash(&mut h);
            h.finish()
        };
        assert_eq!(hash_of(&shape), hash_of(&same));

        // Watertight manifold check: every directed edge (by quantized 3D position) has an exact opposite twin.
        let mesh = shape.build();
        let VertexAttributeValues::Float32x3(positions) =
            mesh.attribute(Mesh::ATTRIBUTE_POSITION).unwrap()
        else {
            panic!("expected positions");
        };
        let Some(Indices::U32(indices)) = mesh.indices() else {
            panic!("expected u32 indices");
        };
        let quant = |p: [f32; 3]| (
            (p[0] * 10000.0).round() as i64,
            (p[1] * 10000.0).round() as i64,
            (p[2] * 10000.0).round() as i64,
        );
        let mut directed_edges: HashMap<((i64, i64, i64), (i64, i64, i64)), usize> = HashMap::new();
        for tri in indices.chunks_exact(3) {
            let q = [
                quant(positions[tri[0] as usize]),
                quant(positions[tri[1] as usize]),
                quant(positions[tri[2] as usize]),
            ];
            for e in [(q[0], q[1]), (q[1], q[2]), (q[2], q[0])] {
                *directed_edges.entry(e).or_insert(0) += 1;
            }
        }
        let mut seen = HashSet::new();
        for (&(a, b), &count) in &directed_edges {
            assert_eq!(count, 1, "edge ({a:?} -> {b:?}) appeared {count} times");
            assert_eq!(
                directed_edges.get(&(b, a)),
                Some(&1),
                "edge ({a:?} -> {b:?}) is missing opposite twin"
            );
            seen.insert((a.min(b), a.max(b)));
        }
        assert!(!seen.is_empty());
    }

    #[test]
    fn heightfield_with_colors_populates_vertex_colors_with_and_without_holes() {
        use std::hash::{Hash, Hasher};

        let size = UVec2::new(3, 3);
        let heights: Arc<[f32]> = vec![0.0, 0.2, 0.4, 0.1, 0.5, 0.3, 0.0, 0.1, 0.2].into();
        let per_vertex: Vec<Color> = (0..9)
            .map(|i| Color::srgba(i as f32 / 8.0, 0.5, 1.0 - i as f32 / 8.0, 0.8))
            .collect();
        let opts = HeightfieldOptions::default().with_colors(per_vertex.clone());

        // Clone + PartialEq + Hash on HeightfieldOptions
        let opts_clone = opts.clone();
        assert_eq!(opts, opts_clone);
        let hash_opts = |o: &HeightfieldOptions| {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            o.hash(&mut h);
            h.finish()
        };
        assert_eq!(hash_opts(&opts), hash_opts(&opts_clone));

        let mesh = Shape::heightfield_with_options(heights.clone(), size, Vec2::new(4.0, 4.0), opts)
            .build();
        let Some(VertexAttributeValues::Float32x4(cols)) = mesh.attribute(Mesh::ATTRIBUTE_COLOR)
        else {
            panic!("expected ATTRIBUTE_COLOR on colored heightfield");
        };
        assert_eq!(cols.len(), mesh.count_vertices());

        // Per-cell colors + rounded holes
        let per_cell = vec![
            Color::srgb(1.0, 0.0, 0.0),
            Color::srgb(0.0, 1.0, 0.0),
            Color::srgb(0.0, 0.0, 1.0),
            Color::srgb(1.0, 1.0, 0.0),
        ];
        let cut_opts = HeightfieldOptions::default()
            .with_holes(vec![true, false, false, false])
            .with_hole_edge(HoleEdge::Rounded)
            .with_colors(per_cell);
        let cut_mesh =
            Shape::heightfield_with_options(heights.clone(), size, Vec2::new(4.0, 4.0), cut_opts)
                .build();
        let Some(VertexAttributeValues::Float32x4(cut_cols)) =
            cut_mesh.attribute(Mesh::ATTRIBUTE_COLOR)
        else {
            panic!("expected ATTRIBUTE_COLOR on cut heightfield");
        };
        assert_eq!(cut_cols.len(), cut_mesh.count_vertices());

        // Mismatched length does not panic and omits ATTRIBUTE_COLOR.
        let bad_opts = HeightfieldOptions::default().with_colors(vec![Color::WHITE; 2]);
        let bad_mesh =
            Shape::heightfield_with_options(heights, size, Vec2::new(4.0, 4.0), bad_opts).build();
        assert!(bad_mesh.attribute(Mesh::ATTRIBUTE_COLOR).is_none());
    }

    #[test]
    fn ribbon_2d_clamps_acute_miters_and_has_monotonic_arc_length_uvs() {
        let pts = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(2.0, 0.0),
            Vec2::new(0.1, 0.05), // sharp hairpin turn
        ];
        let widths = vec![0.4, 0.2, 0.0];
        let shape = Shape::ribbon_2d_with_miter(pts, widths, false, 2.0);
        assert!(shape.as_flat().is_ok());
        let mesh = shape.build();
        let VertexAttributeValues::Float32x3(pos) =
            mesh.attribute(Mesh::ATTRIBUTE_POSITION).unwrap()
        else {
            panic!("expected positions");
        };
        let VertexAttributeValues::Float32x2(uvs) = mesh.attribute(Mesh::ATTRIBUTE_UV_0).unwrap()
        else {
            panic!("expected UVs");
        };
        assert_eq!(pos.len(), 6);
        for p in pos {
            assert!(p[0].is_finite() && p[1].is_finite() && p[2].is_finite());
        }
        // Hairpin corner at (2.0, 0.0) with width 0.2 and miter_limit 2.0 -> max offset <= 0.2.
        let corner = Vec2::new(2.0, 0.0);
        for &idx in &[2usize, 3usize] {
            let dist = Vec2::new(pos[idx][0], pos[idx][1]).distance(corner);
            assert!(dist <= 0.2 + 1e-4, "miter offset {dist} exceeded limit 0.2");
        }
        // Monotonic v along path: 0 -> mid -> 1.
        assert!((uvs[0][1] - 0.0).abs() < 1e-5);
        assert!(uvs[2][1] > uvs[0][1] && uvs[4][1] > uvs[2][1]);
        assert!((uvs[4][1] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn compound_spans_anchors_and_coplanar_separation() {
        let p0 = ShapePart::new(Shape::cuboid(Vec3::new(1.0, 2.0, 1.0), 0.0, ShapeDetail::Minimal))
            .with_anchor(Anchor::Base);
        let p1 = ShapePart::new(Shape::cuboid(Vec3::new(1.0, 2.0, 1.0), 0.0, ShapeDetail::Minimal))
            .with_anchor(Anchor::Base);
        let (mesh, spans) = Shape::build_compound_with_parts(&[p0, p1], Some(1e-3));
        assert_eq!(spans.len(), 2);
        assert_eq!(spans[0].vertices.start, 0);
        assert_eq!(spans[0].vertices.end, spans[1].vertices.start);
        assert_eq!(spans[1].vertices.end, mesh.count_vertices());
        // Anchor::Base places part 0 min.y at 0.0 and max.y at 2.0.
        assert!(spans[0].bounds.min.y.abs() < 1e-5);
        assert!((spans[0].bounds.max.y - 2.0).abs() < 1e-5);
        // Coplanar separation nudges overlapping part 1 faces outward by >= 1e-3.
        assert!(spans[1].bounds.max.y > spans[0].bounds.max.y + 5e-4);
    }

    #[test]
    fn architectural_presets_are_outward_wound_and_bounded() {
        let stairs = Shape::staircase(2.0, 1.5, 3.0, 5);
        assert_closed_outward(&stairs, "staircase");
        let sb = stairs.bounds();
        assert!((sb.size() - Vec3::new(2.0, 1.5, 3.0)).length() < 1e-4);

        let ramp = Shape::beveled_ramp(2.0, 1.2, 2.5, 0.08);
        assert_closed_outward(&ramp, "beveled_ramp");

        let wall = Shape::wall_with_openings(
            4.0,
            2.5,
            0.3,
            &[
                WallOpening::Rect {
                    center: Vec2::new(-0.9, 0.1),
                    size: Vec2::new(0.8, 1.0),
                },
                WallOpening::Arch {
                    center: Vec2::new(0.9, -0.35),
                    width: 0.9,
                    height: 1.5,
                    segments: 12,
                },
            ],
        );
        assert_closed_outward(&wall, "wall_with_openings");
        let wb = wall.bounds();
        assert!((wb.size() - Vec3::new(4.0, 2.5, 0.3)).length() < 1e-4);
    }
}
