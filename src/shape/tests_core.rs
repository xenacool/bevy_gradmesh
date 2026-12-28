use super::lerp::{morph_rings, signed_area};
use super::mesh_2d::*;
use super::*;
use bevy::color::Color;
use bevy::math::{Vec2, Vec3};
use bevy::render::mesh::Mesh;
use bevy::transform::components::Transform;
use std::f32::consts::PI;

#[cfg(test)]
mod lerp_tests {
    use super::*;

    const D: ShapeDetail = ShapeDetail::Medium;

    #[test]
    fn endpoints_are_exact() {
        let a = Shape::sphere(1.0, D);
        let b = Shape::sphere(3.0, D);
        assert_eq!(a.lerp(&b, 0.0), a);
        assert_eq!(a.lerp(&b, 1.0), b);
        assert_eq!(a.lerp(&b, f32::NAN), a);
        assert_eq!(a.lerp(&b, 5.0), b);
    }

    #[test]
    fn same_kind_interpolates_parameters() {
        let a = Shape::cuboid(Vec3::new(1.0, 2.0, 3.0), 0.0, D);
        let b = Shape::cuboid(Vec3::new(3.0, 6.0, 5.0), 0.5, D);
        assert_eq!(
            a.lerp(&b, 0.5),
            Shape::cuboid(Vec3::new(2.0, 4.0, 4.0), 0.25, D)
        );
        let c = Shape::cylinder(1.0, 2.0, D);
        let d = Shape::cylinder(3.0, 6.0, D);
        assert_eq!(c.lerp(&d, 0.5), Shape::cylinder(2.0, 4.0, D));
    }

    #[test]
    fn counts_and_detail_snap_to_nearer_endpoint() {
        let a = Shape::regular_prism(4, 1.0, 1.0, 0.0, ShapeDetail::Low);
        let b = Shape::regular_prism(8, 3.0, 1.0, 0.0, ShapeDetail::High);
        assert_eq!(
            a.lerp(&b, 0.25),
            Shape::regular_prism(4, 1.5, 1.0, 0.0, ShapeDetail::Low)
        );
        assert_eq!(
            a.lerp(&b, 0.75),
            Shape::regular_prism(8, 2.5, 1.0, 0.0, ShapeDetail::High)
        );
    }

    #[test]
    fn different_flat_kinds_morph_as_outlines() {
        let polygon = Shape::polygon(5, 2.0, D);
        let star = Shape::star(5, 2.0, 1.0, D);
        assert_eq!(polygon.lerp(&star, 0.0), polygon);
        assert_eq!(polygon.lerp(&star, 1.0), star);
        let mid = polygon.lerp(&star, 0.5);
        assert!(matches!(mid.kind, ShapeKind::ArbitraryPolygon { .. }));
        assert!(!mid.build().attribute(Mesh::ATTRIBUTE_POSITION).unwrap().is_empty());
        // The middle sits between the ends: smaller than the star's tips, wider
        // than the star's dents.
        let b = mid.bounds();
        assert!(b.size().x > 2.0 && b.size().x <= 4.0 + 1e-4);
        // A rectangle turns into a disc, which takes its segment count from the detail.
        let rect = Shape::rectangle(Vec2::new(4.0, 2.0), D);
        let disc = Shape::disc(1.0, ShapeDetail::Low);
        let mid = rect.lerp(&disc, 0.5);
        match &mid.kind {
            ShapeKind::ArbitraryPolygon { vertices, .. } => assert!(vertices.len() >= 12),
            other => panic!("unexpected {other:?}"),
        }
        // Rings now morph as outlines (outer edge only).
        let ring = Shape::ring(2.0, 1.0, D);
        let mid = star.lerp(&ring, 0.5);
        assert!(matches!(mid.kind, ShapeKind::ArbitraryPolygon { .. }));
        // Solids still snap.
        let sphere = Shape::sphere(1.0, D);
        assert_eq!(star.lerp(&sphere, 0.4), star);
        assert_eq!(star.lerp(&sphere, 0.6), sphere);
    }

    #[test]
    fn different_kinds_yield_nearer_shape() {
        let a = Shape::sphere(1.0, D);
        let b = Shape::disc(1.0, D);
        assert_eq!(a.lerp(&b, 0.4), a);
        assert_eq!(a.lerp(&b, 0.6), b);
    }

    #[test]
    fn point_lists_blend_only_when_same_length() {
        let a = Shape::polyline3d(vec![Vec3::ZERO, Vec3::X], 0.1, false, 8, D);
        let b = Shape::polyline3d(vec![Vec3::Y, Vec3::X + Vec3::Y], 0.3, false, 8, D);
        let mid = a.lerp(&b, 0.5);
        assert_eq!(
            mid,
            Shape::polyline3d(
                vec![Vec3::Y * 0.5, Vec3::X + Vec3::Y * 0.5],
                0.2,
                false,
                8,
                D
            )
        );
        let c = Shape::polyline3d(vec![Vec3::ZERO, Vec3::X, Vec3::Z], 0.1, false, 8, D);
        assert_eq!(a.lerp(&c, 0.4), a);
        assert_eq!(a.lerp(&c, 0.6), c);
    }

    #[test]
    fn star_blend_keeps_point_count_of_nearer_end() {
        let a = Shape::star(5, 1.0, 0.4, D);
        let b = Shape::star(7, 2.0, 0.8, D);
        assert_eq!(a.lerp(&b, 0.25), Shape::star(5, 1.25, 0.5, D));
    }

    #[test]
    fn rim_can_morph_into_filled_shape() {
        // A disc rim can cross-morph into a rectangle
        let rim = Shape::disc_rim(1.0, 0.3, D);
        let rect = Shape::rectangle(Vec2::splat(2.6), D);
        let mid = rim.lerp(&rect, 0.5);
        assert!(matches!(mid.kind, ShapeKind::ArbitraryPolygon { .. }));
        let mesh = mid.build();
        assert!(mesh.get_vertex_buffer_size() > 0);

        // A ring can cross-morph into a disc
        let ring = Shape::ring(2.0, 1.0, D);
        let disc = Shape::disc(2.0, D);
        let mid = ring.lerp(&disc, 0.5);
        assert!(matches!(mid.kind, ShapeKind::ArbitraryPolygon { .. }));
    }

    #[test]
    fn wedge_can_morph_into_disc() {
        let wedge = Shape::wedge(2.0, std::f32::consts::PI, D);
        let disc = Shape::disc(2.0, D);
        let mid = wedge.lerp(&disc, 0.5);
        assert!(matches!(mid.kind, ShapeKind::ArbitraryPolygon { .. }));
        let mesh = mid.build();
        assert!(mesh.get_vertex_buffer_size() > 0);
    }

    /// Verifies that ExtrudedPolygon lerp handles missing colors consistently
    /// regardless of vertex count: missing colors are treated as white, matching
    /// the `morph_rings` behavior.
    #[test]
    fn extruded_polygon_color_blending() {
        let outer = vec![
            Vec2::new(-1.0, -1.0),
            Vec2::new( 1.0, -1.0),
            Vec2::new( 1.0,  1.0),
            Vec2::new(-1.0,  1.0),
        ];
        let colors: Vec<[f32; 4]> = outer.iter().map(|_| [1.0, 0.0, 0.0, 1.0]).collect();

        // Same vertex count: one has colors, the other doesn't.
        // Missing colors are treated as white, so the blend succeeds.
        let with_color = Shape::extruded_polygon_with_options(
            outer.clone(), vec![], Some(colors.clone()),
            1.0, 0.0, D,
        );
        let no_color = Shape::extruded_polygon_with_options(
            outer.clone(), vec![], None,
            1.0, 0.0, D,
        );
        let mid = with_color.lerp(&no_color, 0.5);
        // The blend now succeeds: colors are blended towards white.
        match &mid.kind {
            ShapeKind::ExtrudedPolygon { outer: b_outer, colors: b_colors, .. } => {
                assert_eq!(b_outer.len(), 4, "same-count lerp keeps vertex count");
                let blended_colors = b_colors.as_ref().expect("colors should be present when blending with white");
                assert_eq!(blended_colors.len(), 4);
                // Red [1,0,0,1] blended with white [1,1,1,1] at t=0.5 → [1, 0.5, 0.5, 1]
                for c in blended_colors {
                    assert!((c[0] - 1.0).abs() < 0.01, "red channel should stay at 1.0");
                    assert!((c[1] - 0.5).abs() < 0.01, "green channel should blend to 0.5");
                    assert!((c[2] - 0.5).abs() < 0.01, "blue channel should blend to 0.5");
                }
            }
            other => panic!("expected ExtrudedPolygon, got {other:?}"),
        }

        // Reverse direction: no color → with color
        let mid2 = no_color.lerp(&with_color, 0.5);
        match &mid2.kind {
            ShapeKind::ExtrudedPolygon { colors: b_colors, .. } => {
                let blended_colors = b_colors.as_ref().expect("colors should be present");
                // White blended with red at t=0.5 → [1, 0.5, 0.5, 1]
                for c in blended_colors {
                    assert!((c[0] - 1.0).abs() < 0.01);
                    assert!((c[1] - 0.5).abs() < 0.01);
                    assert!((c[2] - 0.5).abs() < 0.01);
                }
            }
            other => panic!("expected ExtrudedPolygon, got {other:?}"),
        }

        // Different vertex count: morph_rings treats missing colors as white,
        // so the blend succeeds.
        let outer_5 = vec![
            Vec2::new(0.0, -1.0),
            Vec2::new( 0.95, -0.31),
            Vec2::new( 0.59,  0.81),
            Vec2::new(-0.59,  0.81),
            Vec2::new(-0.95, -0.31),
        ];
        let no_color_5 = Shape::extruded_polygon_with_options(
            outer_5.clone(), vec![], None,
            1.0, 0.0, D,
        );
        let blended = with_color.lerp(&no_color_5, 0.5);
        match &blended.kind {
            ShapeKind::ExtrudedPolygon { outer: b_outer, colors: b_colors, .. } => {
                assert_eq!(b_outer.len(), 5, "morph_rings grows to the larger count");
                assert!(b_colors.is_some(), "missing colors are treated as white, so colors should be present");
            }
            other => panic!("expected ExtrudedPolygon, got {other:?}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(shape: &Shape) -> FlatShape<'_> {
        shape.as_flat().unwrap()
    }

    #[test]
    fn solids_are_not_flat() {
        let d = ShapeDetail::Medium;
        assert_eq!(Shape::sphere(1.0, d).as_flat().unwrap_err(), NotFlat);
        let mixed = Shape::compound(vec![
            ShapePart::new(Shape::disc(1.0, d)),
            ShapePart::new(Shape::sphere(1.0, d)),
        ]);
        assert!(mixed.as_flat().is_err());
        let flat_parts = Shape::compound(vec![ShapePart::new(Shape::disc(1.0, d))]);
        assert!(flat_parts.as_flat().is_ok());
    }

    #[test]
    fn sdf_2d_maps_flat_shapes() {
        let d = ShapeDetail::Medium;
        let rect = Shape::rectangle(Vec2::new(40.0, 20.0), d);
        assert_eq!(flat(&rect).sdf_2d().unwrap().size(), Vec2::new(40.0, 20.0));
        let disc = Shape::disc(10.0, d);
        assert_eq!(flat(&disc).sdf_2d().unwrap().size(), Vec2::splat(20.0));
        let rim = Shape::disc_rim(10.0, 3.0, d);
        assert_eq!(flat(&rim).sdf_2d().unwrap().uniform.shape.y, 3.0);
        let ring = Shape::ring(10.0, 6.0, d);
        let ring = flat(&ring).sdf_2d().unwrap();
        assert_eq!(ring.uniform.shape.y, 4.0);
        assert_eq!(ring.size(), Vec2::splat(20.0));
        let wedge = Shape::wedge(10.0, 1.5, d);
        let wedge = flat(&wedge).sdf_2d().unwrap();
        assert_eq!(wedge.uniform.shape.z, 0.0);
        assert_eq!(wedge.uniform.shape.w, 1.5);
        for shape in [
            Shape::ellipse(Vec2::new(8.0, 4.0), d),
            Shape::polygon(6, 10.0, d),
            Shape::star(5, 10.0, 4.0, d),
        ] {
            assert!(flat(&shape).sdf_2d().is_ok());
        }
    }

    #[test]
    fn sdf_2d_polygon_rim_matches_mesh_thickness() {
        let shape = Shape::polygon_rim(6, 10.0, 2.0, ShapeDetail::Medium);
        let rim = flat(&shape).sdf_2d().unwrap();
        let expected = 2.0 * (PI / 6.0).cos();
        assert!((rim.uniform.shape.y - expected).abs() < 1e-5);
    }

    #[test]
    fn sdf_2d_arbitrary_polygon_errors_say_why() {
        let d = ShapeDetail::Medium;
        let triangle = vec![Vec2::ZERO, Vec2::new(4.0, 0.0), Vec2::new(0.0, 4.0)];
        let shape = Shape::arbitrary_polygon(triangle, d);
        assert!(flat(&shape).sdf_2d().is_ok());
        let many: Vec<Vec2> = (0..17).map(|i| Vec2::new(i as f32, (i * i) as f32)).collect();
        let shape = Shape::arbitrary_polygon(many, d);
        assert_eq!(
            flat(&shape).sdf_2d().unwrap_err(),
            SdfConvertError::Polygon(crate::SdfPolygonError::TooManyVertices(17))
        );
        let shape = Shape::arbitrary_polygon(vec![Vec2::ZERO, Vec2::X], d);
        assert_eq!(
            flat(&shape).sdf_2d().unwrap_err(),
            SdfConvertError::Polygon(crate::SdfPolygonError::TooFewVertices(2))
        );
    }

    #[test]
    fn sdf_2d_rejects_what_it_cannot_draw_with_a_reason() {
        let d = ShapeDetail::Medium;
        for shape in [
            Shape::disc(0.0, d),
            Shape::disc(f32::NAN, d),
            Shape::ring(5.0, 5.0, d),
            Shape::wedge(5.0, 0.0, d),
            Shape::disc_rim(5.0, f32::INFINITY, d),
        ] {
            assert_eq!(flat(&shape).sdf_2d().unwrap_err(), SdfConvertError::Degenerate);
        }
        let compound = Shape::compound(vec![ShapePart::new(Shape::disc(1.0, d))]);
        assert_eq!(flat(&compound).sdf_2d().unwrap_err(), SdfConvertError::Unsupported);
    }

    #[test]
    fn sphere_has_valid_topology() {
        let mesh = Shape::sphere(1.0, ShapeDetail::Medium).build();
        assert!(
            mesh.get_vertex_buffer_size() > 0,
            "Sphere must have vertices"
        );
        assert!(mesh.indices().is_some(), "Sphere must have indices");
    }

    #[test]
    fn capsule_generates_mesh() {
        let mesh = Shape::capsule(0.5, 2.0, ShapeDetail::Medium).build();
        assert!(
            mesh.get_vertex_buffer_size() > 0,
            "Capsule must have vertices"
        );
    }

    #[test]
    fn torus_generates_mesh() {
        let full = Shape::torus(1.0, 0.3, 0.0, std::f32::consts::TAU, ShapeDetail::Medium).build();
        assert!(
            full.get_vertex_buffer_size() > 0,
            "Torus must have vertices"
        );
    }

    #[test]
    fn hemisphere_capped_has_cap() {
        let capped = Shape::hemisphere(1.0, true, ShapeDetail::Medium).build();
        let uncapped = Shape::hemisphere(1.0, false, ShapeDetail::Medium).build();
        assert!(
            capped.get_vertex_buffer_size() > uncapped.get_vertex_buffer_size(),
            "Capped hemisphere should have more vertices"
        );
    }

    #[test]
    fn detail_levels_increase_vertices() {
        let low = Shape::sphere(1.0, ShapeDetail::Low).build();
        let high = Shape::sphere(1.0, ShapeDetail::High).build();
        assert!(
            high.get_vertex_buffer_size() > low.get_vertex_buffer_size(),
            "Higher detail should have more vertices"
        );
    }

    #[test]
    fn all_primitives_generate_meshes() {
        let primitives = [
            Shape::sphere(1.0, ShapeDetail::Medium),
            Shape::ellipsoid(Vec3::ONE, ShapeDetail::Medium),
            Shape::cuboid(Vec3::ONE, 0.0, ShapeDetail::Medium),
            Shape::cuboid(Vec3::ONE, 0.5, ShapeDetail::Medium),
            Shape::cylinder(0.5, 1.0, ShapeDetail::Medium),
            Shape::cone(0.5, 1.0, ShapeDetail::Medium),
            Shape::capsule(0.3, 1.0, ShapeDetail::Medium),
            Shape::hemisphere(0.5, true, ShapeDetail::Medium),
            Shape::torus(0.5, 0.2, 0.0, std::f32::consts::TAU, ShapeDetail::Medium),
            Shape::regular_prism(6, 0.5, 1.0, 0.0, ShapeDetail::Medium),
            Shape::pyramid(4, 0.5, 1.0, ShapeDetail::Medium),
        ];
        for prim in primitives {
            let mesh = prim.build();
            assert!(
                mesh.get_vertex_buffer_size() > 0,
                "Primitive must generate vertices"
            );
        }
    }

    #[test]
    fn rounded_cuboid_has_more_vertices_than_simple() {
        let simple = Shape::cuboid(Vec3::ONE, 0.0, ShapeDetail::Medium).build();
        let rounded = Shape::cuboid(Vec3::ONE, 0.5, ShapeDetail::Medium).build();
        assert!(
            rounded.get_vertex_buffer_size() > simple.get_vertex_buffer_size(),
            "Rounded cuboid should have more vertices than simple box"
        );
    }

    #[test]
    fn rounded_cuboid_has_smooth_normals() {
        let mesh = Shape::cuboid(Vec3::ONE, 0.8, ShapeDetail::High).build();
        let normals_data = mesh
            .attribute(Mesh::ATTRIBUTE_NORMAL)
            .expect("Missing normals");
        let normals: Vec<[f32; 3]> = match normals_data {
            bevy::render::mesh::VertexAttributeValues::Float32x3(v) => v.clone(),
            _ => panic!("Expected Float32x3 normals"),
        };
        // Check that normals are not all axis-aligned (which would indicate no rounding).
        // With the rounding algorithm, smooth normals appear at corners and edges where the
        // fillet curves. Flat face centers retain axis-aligned normals. We check that
        // a significant fraction of normals have at least two nonzero components,
        // indicating the fillet regions are generating smooth normals.
        let non_axis_aligned = normals
            .iter()
            .filter(|n| {
                let abs = [n[0].abs(), n[1].abs(), n[2].abs()];
                // Count how many components are significant (> 0.1)
                let significant = abs.iter().filter(|&&a| a > 0.1).count();
                // Non-axis-aligned normals have at least 2 significant components
                // and are not dominated by a single component
                significant >= 2 && abs[0].max(abs[1]).max(abs[2]) < 0.99
            })
            .count();
        assert!(
            non_axis_aligned > normals.len() / 8,
            "Rounded cuboid should have non-axis-aligned normals in fillet regions, got {} of {}",
            non_axis_aligned,
            normals.len()
        );
    }

    #[test]
    fn disc_rim_has_hole() {
        let solid = Shape::disc(1.0, ShapeDetail::Medium).build();
        let rim = Shape::disc_rim(1.0, 0.3, ShapeDetail::Medium).build();
        // Rim should have more vertices (outer + inner ring) than solid (center + ring)
        assert!(
            rim.get_vertex_buffer_size() > solid.get_vertex_buffer_size(),
            "Disc rim should have more vertices than solid disc"
        );
    }

    #[test]
    fn polygon_sides_match() {
        for sides in 3..=8 {
            let mesh = Shape::polygon(sides, 1.0, ShapeDetail::Medium).build();
            let verts = mesh.count_vertices();
            // Center + sides + 1 (closing vertex) = sides + 2
            assert_eq!(
                verts as usize,
                (sides + 2) as usize,
                "{}-sided polygon should have {} vertices",
                sides,
                sides + 2
            );
        }
    }

    #[test]
    fn all_2d_shapes_generate_meshes() {
        let shapes = [
            Shape::rectangle(Vec2::new(2.0, 1.0), ShapeDetail::Medium),
            Shape::rectangle_rim(Vec2::new(2.0, 1.0), 0.2, ShapeDetail::Medium),
            Shape::disc(1.0, ShapeDetail::Medium),
            Shape::disc_rim(1.0, 0.3, ShapeDetail::Medium),
            Shape::polygon(6, 1.0, ShapeDetail::Medium),
            Shape::polygon_rim(6, 1.0, 0.3, ShapeDetail::Medium),
            Shape::ellipse(Vec2::new(1.5, 1.0), ShapeDetail::Medium),
            Shape::ellipse_rim(Vec2::new(1.5, 1.0), 0.2, ShapeDetail::Medium),
        ];
        for shape in shapes {
            let mesh = shape.build();
            assert!(mesh.count_vertices() > 0, "2D shape must generate vertices");
        }
    }

    #[test]
    fn rounded_cuboid_roundness_affects_geometry() {
        let low_round = Shape::cuboid(Vec3::ONE, 0.1, ShapeDetail::Medium).build();
        let high_round = Shape::cuboid(Vec3::ONE, 0.9, ShapeDetail::Medium).build();

        let low_verts: Vec<[f32; 3]> = match low_round
            .attribute(Mesh::ATTRIBUTE_POSITION)
            .expect("Missing positions")
        {
            bevy::render::mesh::VertexAttributeValues::Float32x3(v) => v.clone(),
            _ => panic!("Expected Float32x3 positions"),
        };
        let high_verts: Vec<[f32; 3]> = match high_round
            .attribute(Mesh::ATTRIBUTE_POSITION)
            .expect("Missing positions")
        {
            bevy::render::mesh::VertexAttributeValues::Float32x3(v) => v.clone(),
            _ => panic!("Expected Float32x3 positions"),
        };

        // Higher roundness should pull vertices more toward the center
        let low_avg_dist: f32 = low_verts
            .iter()
            .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
            .sum::<f32>()
            / low_verts.len() as f32;
        let high_avg_dist: f32 = high_verts
            .iter()
            .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
            .sum::<f32>()
            / high_verts.len() as f32;
        assert!(
            high_avg_dist < low_avg_dist,
            "Higher roundness should pull vertices closer to center: low={:.3}, high={:.3}",
            low_avg_dist,
            high_avg_dist
        );
    }

    #[test]
    fn torus_arc_has_end_caps() {
        // Partial torus should have more vertices than full torus due to end cap centers
        let full = Shape::torus(1.0, 0.3, 0.0, std::f32::consts::TAU, ShapeDetail::Medium).build();
        let partial = Shape::torus(1.0, 0.3, 0.0, std::f32::consts::PI, ShapeDetail::Medium).build();
        assert!(
            partial.count_vertices() > full.count_vertices(),
            "Partial torus should have end cap vertices: full={}, partial={}",
            full.count_vertices(),
            partial.count_vertices()
        );
    }

    #[test]
    fn torus_full_has_no_end_caps() {
        // Full torus (span = TAU) should not have end caps
        let full = Shape::torus(1.0, 0.3, 0.0, std::f32::consts::TAU, ShapeDetail::Medium).build();
        let segments = ShapeDetail::Medium.segments() as usize;
        let minor = (segments / 2).max(4);
        // Full torus: (major+1) * (minor+1) vertices, no caps
        let expected = (segments + 1) * (minor + 1);
        assert_eq!(
            full.count_vertices() as usize,
            expected,
            "Full torus should have exactly {} vertices, got {}",
            expected,
            full.count_vertices()
        );
    }

    #[test]
    fn pyramid_faces_have_uniform_normals() {
        // Each face should have 3 vertices with identical normals (no bleeding)
        let mesh = Shape::pyramid(3, 1.0, 1.0, ShapeDetail::Medium).build();
        let normals_data = mesh
            .attribute(Mesh::ATTRIBUTE_NORMAL)
            .expect("Missing normals");
        let normals: Vec<[f32; 3]> = match normals_data {
            bevy::render::mesh::VertexAttributeValues::Float32x3(v) => v.clone(),
            _ => panic!("Expected Float32x3 normals"),
        };
        let indices = mesh.indices().expect("Missing indices");
        let idx = match indices {
            bevy::render::mesh::Indices::U32(i) => i.clone(),
            _ => panic!("Expected U32 indices"),
        };

        // Group vertices by triangle and check each triangle has uniform normals
        let mut uniform_triangles = 0;
        let mut total_triangles = 0;
        for chunk in idx.chunks(3) {
            total_triangles += 1;
            let i0 = chunk[0] as usize;
            let i1 = chunk[1] as usize;
            let i2 = chunk[2] as usize;
            let n0 = &normals[i0];
            let n1 = &normals[i1];
            let n2 = &normals[i2];
            let same = |a: &[f32; 3], b: &[f32; 3]| {
                (a[0] - b[0]).abs() < 1e-6
                    && (a[1] - b[1]).abs() < 1e-6
                    && (a[2] - b[2]).abs() < 1e-6
            };
            if same(n0, n1) && same(n1, n2) {
                uniform_triangles += 1;
            }
        }
        assert_eq!(
            uniform_triangles, total_triangles,
            "All pyramid triangles should have uniform normals (no shared-vertex bleeding), got {} of {}",
            uniform_triangles, total_triangles
        );
    }

    #[test]
    fn pyramid_vertex_count_matches_faces() {
        // N-sided pyramid: N faces * 3 vertices + base center + (N+1) base ring vertices
        for sides in 3..=6 {
            let mesh = Shape::pyramid(sides, 1.0, 1.0, ShapeDetail::Medium).build();
            let expected = (sides as usize) * 3 + 1 + (sides as usize + 1);
            assert_eq!(
                mesh.count_vertices() as usize,
                expected,
                "{}-sided pyramid should have {} vertices",
                sides,
                expected
            );
        }
    }

    #[test]
    fn rounded_cuboid_all_triangles_face_outward() {
        // Check that every triangle's geometric normal (computed from vertex positions)
        // points outward (away from the mesh center). Inverted triangles would cause
        // a "folded" visual artifact due to backface culling or incorrect lighting.
        for roundness in [0.0, 0.25, 0.5, 0.8, 1.0] {
            let mesh = Shape::cuboid(Vec3::ONE, roundness, ShapeDetail::High).build();
            let positions_data = mesh
                .attribute(Mesh::ATTRIBUTE_POSITION)
                .expect("Missing positions");
            let positions: Vec<[f32; 3]> = match positions_data {
                bevy::render::mesh::VertexAttributeValues::Float32x3(v) => v.clone(),
                _ => panic!("Expected Float32x3 positions"),
            };
            let indices = mesh.indices().expect("Missing indices");
            let idx = match indices {
                bevy::render::mesh::Indices::U32(i) => i.clone(),
                _ => panic!("Expected U32 indices"),
            };

            let mut inward_count = 0;
            let mut total = 0;
            for chunk in idx.chunks(3) {
                let a = positions[chunk[0] as usize];
                let b = positions[chunk[1] as usize];
                let c = positions[chunk[2] as usize];

                // Centroid of the triangle
                let cx = (a[0] + b[0] + c[0]) / 3.0;
                let cy = (a[1] + b[1] + c[1]) / 3.0;
                let cz = (a[2] + b[2] + c[2]) / 3.0;

                // Edge vectors
                let e1x = b[0] - a[0];
                let e1y = b[1] - a[1];
                let e1z = b[2] - a[2];
                let e2x = c[0] - a[0];
                let e2y = c[1] - a[1];
                let e2z = c[2] - a[2];

                // Cross product (geometric face normal)
                let nx = e1y * e2z - e1z * e2y;
                let ny = e1z * e2x - e1x * e2z;
                let nz = e1x * e2y - e1y * e2x;
                let len = (nx * nx + ny * ny + nz * nz).sqrt();
                if len < 1e-12 {
                    continue; // degenerate triangle
                }
                let nx = nx / len;
                let ny = ny / len;
                let nz = nz / len;

                // Vector from centroid to origin (inward direction)
                let to_origin_len = (cx * cx + cy * cy + cz * cz).sqrt();
                if to_origin_len < 1e-12 {
                    continue; // centroid at origin, skip
                }
                let tox = -cx / to_origin_len;
                let toy = -cy / to_origin_len;
                let toz = -cz / to_origin_len;

                // If face normal points toward the origin, it's inward-facing
                let dot = nx * tox + ny * toy + nz * toz;
                total += 1;
                if dot > 0.0 {
                    inward_count += 1;
                }
            }

            assert_eq!(
                inward_count, 0,
                "Rounded cuboid (roundness={}) has {} inward-facing triangles out of {}",
                roundness, inward_count, total
            );
        }
    }

    #[test]
    fn rounded_cuboid_no_degenerate_triangles() {
        // Check that no triangles are degenerate (near-zero area)
        for roundness in [0.0, 0.5, 1.0] {
            let mesh = Shape::cuboid(Vec3::ONE, roundness, ShapeDetail::High).build();
            let positions_data = mesh
                .attribute(Mesh::ATTRIBUTE_POSITION)
                .expect("Missing positions");
            let positions: Vec<[f32; 3]> = match positions_data {
                bevy::render::mesh::VertexAttributeValues::Float32x3(v) => v.clone(),
                _ => panic!("Expected Float32x3 positions"),
            };
            let indices = mesh.indices().expect("Missing indices");
            let idx = match indices {
                bevy::render::mesh::Indices::U32(i) => i.clone(),
                _ => panic!("Expected U32 indices"),
            };

            let mut degenerate = 0;
            let mut total = 0;
            for chunk in idx.chunks(3) {
                let a = positions[chunk[0] as usize];
                let b = positions[chunk[1] as usize];
                let c = positions[chunk[2] as usize];

                let e1x = b[0] - a[0];
                let e1y = b[1] - a[1];
                let e1z = b[2] - a[2];
                let e2x = c[0] - a[0];
                let e2y = c[1] - a[1];
                let e2z = c[2] - a[2];

                let nx = e1y * e2z - e1z * e2y;
                let ny = e1z * e2x - e1x * e2z;
                let nz = e1x * e2y - e1y * e2x;
                let area = (nx * nx + ny * ny + nz * nz).sqrt() / 2.0;

                total += 1;
                if area < 1e-8 {
                    degenerate += 1;
                }
            }

            assert_eq!(
                degenerate, 0,
                "Rounded cuboid (roundness={}) has {} degenerate triangles out of {}",
                roundness, degenerate, total
            );
        }
    }

    #[test]
    fn arbitrary_polygon_convex() {
        // A simple convex pentagon
        let vertices = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(2.0, 0.0),
            Vec2::new(2.0, 2.0),
            Vec2::new(1.0, 3.0),
            Vec2::new(0.0, 2.0),
        ];
        let mesh = Shape::arbitrary_polygon(vertices, ShapeDetail::Medium).build();
        let vertex_count = mesh.count_vertices();
        assert_eq!(vertex_count, 5, "Should have 5 vertices");
        let indices = mesh.indices().expect("Should have indices");
        let idx = match indices {
            bevy::render::mesh::Indices::U32(i) => i.clone(),
            _ => panic!("Expected U32 indices"),
        };
        // 5 vertices -> 3 triangles -> 9 indices
        assert_eq!(idx.len(), 9, "Should have 9 indices (3 triangles)");
    }

    #[test]
    fn arbitrary_polygon_triangle() {
        let vertices = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(0.5, 1.0),
        ];
        let mesh = Shape::arbitrary_polygon(vertices, ShapeDetail::Medium).build();
        assert_eq!(mesh.count_vertices(), 3);
        let indices = mesh.indices().expect("Should have indices");
        let idx = match indices {
            bevy::render::mesh::Indices::U32(i) => i.clone(),
            _ => panic!("Expected U32 indices"),
        };
        assert_eq!(idx.len(), 3, "Triangle should have 3 indices");
    }

    #[test]
    fn arbitrary_polygon_empty() {
        // Fewer than 3 vertices should produce an empty mesh
        let vertices = vec![Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0)];
        let mesh = Shape::arbitrary_polygon(vertices, ShapeDetail::Medium).build();
        assert_eq!(mesh.count_vertices(), 0);
    }

    #[test]
    fn arbitrary_polygon_colored() {
        let vertices = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(0.5, 1.0),
        ];
        let colors = vec![
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
        ];
        let mesh = Shape::arbitrary_polygon_colored(vertices, colors, ShapeDetail::Medium).build();
        assert_eq!(mesh.count_vertices(), 3);
        assert!(
            mesh.attribute(Mesh::ATTRIBUTE_COLOR).is_some(),
            "Should have color attribute"
        );
    }

    #[test]
    fn arbitrary_polygon_concave() {
        // L-shaped concave polygon
        let vertices = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(2.0, 0.0),
            Vec2::new(2.0, 1.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(1.0, 2.0),
            Vec2::new(0.0, 2.0),
        ];
        let mesh = Shape::arbitrary_polygon(vertices, ShapeDetail::Medium).build();
        assert_eq!(mesh.count_vertices(), 6);
        let indices = mesh.indices().expect("Should have indices");
        let idx = match indices {
            bevy::render::mesh::Indices::U32(i) => i.clone(),
            _ => panic!("Expected U32 indices"),
        };
        // 6 vertices -> 4 triangles -> 12 indices
        assert_eq!(
            idx.len(),
            12,
            "Concave polygon should have 12 indices (4 triangles)"
        );
    }

    fn polygon_mesh_of(outline: &[Vec2]) -> Mesh {
        Shape::arbitrary_polygon(outline.to_vec(), ShapeDetail::Medium).build()
    }

    fn near_collinear_outlines() -> Vec<Vec<Vec2>> {
        use crate::geometry::test_support::*;
        vec![
            jigsaw_piece(20, 1e-5),
            jigsaw_piece(30, 1e-4),
            staircase(15, 1e-5),
            comb(12, 1e-5),
        ]
    }

    #[test]
    fn arbitrary_polygon_jigsaw_piece_is_one_faithful_polygon() {
        use crate::geometry::test_support::*;
        let outline = jigsaw_piece(20, 1e-5);
        assert!(outline.len() > 100);
        assert_faithful_fill(&outline, &polygon_mesh_of(&outline));
    }

    #[test]
    fn arbitrary_polygon_near_collinear_outlines_fill_exactly() {
        use crate::geometry::test_support::assert_faithful_fill;
        for outline in near_collinear_outlines() {
            assert_faithful_fill(&outline, &polygon_mesh_of(&outline));
        }
    }

    #[test]
    fn arbitrary_polygon_clockwise_matches_counter_clockwise() {
        use crate::geometry::test_support::assert_faithful_fill;
        for mut outline in near_collinear_outlines() {
            outline.reverse();
            assert_faithful_fill(&outline, &polygon_mesh_of(&outline));
        }
        let mut l_shape = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(2.0, 0.0),
            Vec2::new(2.0, 1.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(1.0, 2.0),
            Vec2::new(0.0, 2.0),
        ];
        l_shape.reverse();
        assert_faithful_fill(&l_shape, &polygon_mesh_of(&l_shape));
    }

    #[test]
    fn arbitrary_polygon_start_vertex_does_not_matter() {
        use crate::geometry::test_support::*;
        let outline = jigsaw_piece(20, 1e-5);
        for shift in [1, 7, 33, outline.len() / 2, outline.len() - 1] {
            let mut rotated = outline.clone();
            rotated.rotate_left(shift);
            assert_faithful_fill(&rotated, &polygon_mesh_of(&rotated));
        }
    }

    #[test]
    fn arbitrary_polygon_ignores_closing_and_repeated_points() {
        use crate::geometry::test_support::*;
        let outline = jigsaw_piece(20, 1e-5);
        let mut messy = Vec::new();
        for (i, p) in outline.iter().enumerate() {
            messy.push(*p);
            if i % 9 == 0 {
                messy.push(*p);
            }
        }
        messy.push(outline[0]);
        assert_faithful_fill(&outline, &polygon_mesh_of(&messy));
    }

    #[test]
    fn arbitrary_polygon_touching_itself_at_a_vertex() {
        use crate::geometry::test_support::assert_faithful_fill;
        // Two triangles joined at (1, 1).
        let pinched = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(2.0, 0.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(2.0, 2.0),
            Vec2::new(0.0, 2.0),
            Vec2::new(1.0, 1.0),
        ];
        assert_faithful_fill(&pinched, &polygon_mesh_of(&pinched));
    }

    #[test]
    fn arbitrary_polygon_all_collinear_is_empty() {
        let line: Vec<Vec2> = (0..12).map(|i| Vec2::new(i as f32, i as f32 * 0.5)).collect();
        let mesh = polygon_mesh_of(&line);
        assert_eq!(mesh.count_vertices(), 0);
    }

    #[test]
    fn arbitrary_polygon_bow_tie_terminates() {
        let bow_tie = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(2.0, 2.0),
            Vec2::new(2.0, 0.0),
            Vec2::new(0.0, 2.0),
        ];
        let mesh = polygon_mesh_of(&bow_tie);
        let n = mesh.count_vertices() as u32;
        if let Some(bevy::render::mesh::Indices::U32(idx)) = mesh.indices() {
            assert!(idx.iter().all(|&i| i < n));
        }
    }

    #[test]
    fn arbitrary_polygon_colors_stay_with_their_vertices() {
        use crate::geometry::test_support::*;
        let color_of = |p: Vec2| [p.x / 100.0, p.y / 100.0, 0.5, 1.0];
        for reverse in [false, true] {
            let mut outline = jigsaw_piece(20, 1e-5);
            if reverse {
                outline.reverse();
            }
            let colors: Vec<[f32; 4]> = outline.iter().map(|&p| color_of(p)).collect();
            let mesh = Shape::arbitrary_polygon_colored(
                outline.clone(),
                colors,
                ShapeDetail::Medium,
            )
            .build();
            assert_faithful_fill(&outline, &mesh);
            let pos = match mesh.attribute(Mesh::ATTRIBUTE_POSITION) {
                Some(bevy::mesh::VertexAttributeValues::Float32x3(v)) => v.clone(),
                _ => panic!("positions"),
            };
            let cols = match mesh.attribute(Mesh::ATTRIBUTE_COLOR) {
                Some(bevy::mesh::VertexAttributeValues::Float32x4(v)) => v.clone(),
                _ => panic!("Should have color attribute"),
            };
            assert_eq!(cols.len(), pos.len());
            for (p, c) in pos.iter().zip(&cols) {
                let want = color_of(Vec2::new(p[0], p[1]));
                assert!((0..4).all(|k| (c[k] - want[k]).abs() < 1e-6), "colour moved off its vertex");
            }
        }
    }

    #[test]
    fn arbitrary_polygon_uvs_are_bounding_box_normalised() {
        use crate::geometry::test_support::jigsaw_piece;
        let outline = jigsaw_piece(20, 1e-5);
        let mesh = polygon_mesh_of(&outline);
        let pos = match mesh.attribute(Mesh::ATTRIBUTE_POSITION) {
            Some(bevy::mesh::VertexAttributeValues::Float32x3(v)) => v.clone(),
            _ => panic!("positions"),
        };
        let uvs = match mesh.attribute(Mesh::ATTRIBUTE_UV_0) {
            Some(bevy::mesh::VertexAttributeValues::Float32x2(v)) => v.clone(),
            _ => panic!("uvs"),
        };
        let normals = match mesh.attribute(Mesh::ATTRIBUTE_NORMAL) {
            Some(bevy::mesh::VertexAttributeValues::Float32x3(v)) => v.clone(),
            _ => panic!("normals"),
        };
        let lo = outline.iter().fold(Vec2::splat(f32::MAX), |a, p| a.min(*p));
        let hi = outline.iter().fold(Vec2::splat(f32::MIN), |a, p| a.max(*p));
        for ((p, uv), n) in pos.iter().zip(&uvs).zip(&normals) {
            let want = (Vec2::new(p[0], p[1]) - lo) / (hi - lo);
            assert!((want - Vec2::new(uv[0], uv[1])).length() < 1e-5);
            assert_eq!(*n, [0.0, 0.0, 1.0]);
        }
    }

    #[test]
    fn arbitrary_polygon_square_is_two_triangles() {
        let square = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(0.0, 1.0),
        ];
        let mesh = polygon_mesh_of(&square);
        match mesh.indices() {
            Some(bevy::render::mesh::Indices::U32(i)) => assert_eq!(i.len(), 6),
            _ => panic!("Expected U32 indices"),
        }
    }

    #[test]
    fn polyline3d_basic() {
        let points = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
        ];
        let mesh = Shape::polyline3d(points, 0.1, false, 8, ShapeDetail::Medium).build();
        assert!(mesh.count_vertices() > 0, "Polyline must have vertices");
        assert!(mesh.indices().is_some(), "Polyline must have indices");
    }

    #[test]
    fn polyline3d_closed() {
        let points = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        let mesh = Shape::polyline3d(points, 0.05, true, 8, ShapeDetail::Medium).build();
        assert!(
            mesh.count_vertices() > 0,
            "Closed polyline must have vertices"
        );
    }

    #[test]
    fn polyline3d_degenerate() {
        // Single point should produce an empty or minimal mesh
        let points = vec![Vec3::new(0.0, 0.0, 0.0)];
        let mesh = Shape::polyline3d(points, 0.1, false, 8, ShapeDetail::Medium).build();
        // Single point still generates a sphere at that point
        assert!(mesh.count_vertices() > 0);
    }

    #[test]
    fn polyline3d_hash_stability() {
        let points1 = vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0)];
        let points2 = vec![Vec3::new(0.001, 0.0, 0.0), Vec3::new(1.001, 0.0, 0.0)];
        let shape1 = Shape::polyline3d(points1, 0.1, false, 8, ShapeDetail::Medium);
        let shape2 = Shape::polyline3d(points2, 0.1, false, 8, ShapeDetail::Medium);
        // Quantized to 2 decimal places, these should be equal
        assert_eq!(shape1, shape2, "Quantized points should match");
    }

    #[test]
    fn bezier_curve_basic() {
        // Linear curve (2 control points)
        let control_points = vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(2.0, 0.0, 0.0)];
        let mesh = Shape::bezier_curve(control_points, 0.1, 8, ShapeDetail::Medium).build();
        assert!(mesh.count_vertices() > 0, "Bézier curve must have vertices");
        assert!(mesh.indices().is_some(), "Bézier curve must have indices");
    }

    #[test]
    fn bezier_curve_cubic() {
        // Cubic Bézier (4 control points)
        let control_points = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 2.0, 0.0),
            Vec3::new(2.0, -2.0, 0.0),
            Vec3::new(3.0, 0.0, 0.0),
        ];
        let mesh = Shape::bezier_curve(control_points, 0.1, 8, ShapeDetail::Medium).build();
        assert!(mesh.count_vertices() > 0, "Cubic Bézier must have vertices");
    }

    #[test]
    fn bezier_curve_degenerate() {
        // Single control point should produce an empty mesh
        let control_points = vec![Vec3::new(0.0, 0.0, 0.0)];
        let mesh = Shape::bezier_curve(control_points, 0.1, 8, ShapeDetail::Medium).build();
        assert_eq!(
            mesh.count_vertices(),
            0,
            "Single point Bézier should be empty"
        );
    }

    #[test]
    fn bezier_curve_hash_stability() {
        let cp1 = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 2.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
        ];
        let cp2 = vec![
            Vec3::new(0.004, 0.0, 0.0),
            Vec3::new(1.004, 2.0, 0.0),
            Vec3::new(2.004, 0.0, 0.0),
        ];
        let shape1 = Shape::bezier_curve(cp1, 0.1, 8, ShapeDetail::Medium);
        let shape2 = Shape::bezier_curve(cp2, 0.1, 8, ShapeDetail::Medium);
        // Quantized to 2 decimal places, these should be equal
        assert_eq!(shape1, shape2, "Quantized control points should match");
    }

    #[test]
    fn tessellate_bezier_linear() {
        let cp = vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(2.0, 0.0, 0.0)];
        let points = tessellate_bezier(&cp, 4);
        assert_eq!(
            points.len(),
            5,
            "Linear Bézier with 4 segments produces 5 points"
        );
        assert!((points[0].x - 0.0).abs() < 1e-6);
        assert!((points[4].x - 2.0).abs() < 1e-6);
    }

    #[test]
    fn tessellate_bezier_cubic_midpoint() {
        // Cubic Bézier from (0,0,0) to (4,0,0) with symmetric control points
        // should pass through (2,0,0) at t=0.5
        let cp = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(3.0, -1.0, 0.0),
            Vec3::new(4.0, 0.0, 0.0),
        ];
        let points = tessellate_bezier(&cp, 4);
        // At t=0.5 (index 2), the point should be (2, 0, 0)
        assert!((points[2].x - 2.0).abs() < 1e-6, "Midpoint X should be 2.0");
        assert!((points[2].y).abs() < 1e-6, "Midpoint Y should be 0.0");
    }

    // --- New shape tests ---

    #[test]
    fn star_generates_mesh() {
        let mesh = Shape::star(5, 1.0, 0.4, ShapeDetail::Medium).build();
        assert!(mesh.count_vertices() > 0, "Star must have vertices");
        assert!(mesh.indices().is_some(), "Star must have indices");
    }

    #[test]
    fn star_degenerate_2_points() {
        // 2-point star should still produce a valid mesh
        let mesh = Shape::star(2, 1.0, 0.3, ShapeDetail::Medium).build();
        assert!(mesh.count_vertices() > 0, "2-point star must have vertices");
    }

    #[test]
    fn star_hash_stability() {
        let s1 = Shape::star(5, 1.0, 0.4, ShapeDetail::Medium);
        let s2 = Shape::star(5, 1.0, 0.4, ShapeDetail::Medium);
        assert_eq!(s1, s2, "Identical stars should be equal");
    }

    #[test]
    fn ring_generates_mesh() {
        let mesh = Shape::ring(1.0, 0.5, ShapeDetail::Medium).build();
        assert!(mesh.count_vertices() > 0, "Ring must have vertices");
        assert!(mesh.indices().is_some(), "Ring must have indices");
    }

    #[test]
    fn ring_equal_radii_empty() {
        // Ring with equal radii should produce empty mesh
        let mesh = Shape::ring(1.0, 1.0, ShapeDetail::Medium).build();
        assert_eq!(
            mesh.count_vertices(),
            0,
            "Equal radius ring should be empty"
        );
    }

    #[test]
    fn ring_hash_stability() {
        let r1 = Shape::ring(1.0, 0.5, ShapeDetail::Medium);
        let r2 = Shape::ring(1.0, 0.5, ShapeDetail::Medium);
        assert_eq!(r1, r2, "Identical rings should be equal");
    }

    #[test]
    fn wedge_generates_mesh() {
        let mesh = Shape::wedge(1.0, PI / 2.0, ShapeDetail::Medium).build();
        assert!(mesh.count_vertices() > 0, "Wedge must have vertices");
        assert!(mesh.indices().is_some(), "Wedge must have indices");
    }

    #[test]
    fn wedge_full_circle() {
        // 360 degwedge should be like a disc
        let mesh = Shape::wedge(1.0, 2.0 * PI, ShapeDetail::Medium).build();
        assert!(mesh.count_vertices() > 0, "Full wedge must have vertices");
    }

    #[test]
    fn wedge_zero_angle_empty() {
        let mesh = Shape::wedge(1.0, 0.0, ShapeDetail::Medium).build();
        assert_eq!(mesh.count_vertices(), 0, "Zero angle wedge should be empty");
    }

    #[test]
    fn wedge_hash_stability() {
        let w1 = Shape::wedge(1.0, PI / 3.0, ShapeDetail::Medium);
        let w2 = Shape::wedge(1.0, PI / 3.0, ShapeDetail::Medium);
        assert_eq!(w1, w2, "Identical wedges should be equal");
    }

    #[test]
    fn tapered_cylinder_generates_mesh() {
        let mesh = Shape::tapered_cylinder(0.5, 1.0, 2.0, ShapeDetail::Medium).build();
        assert!(
            mesh.count_vertices() > 0,
            "Tapered cylinder must have vertices"
        );
        assert!(
            mesh.indices().is_some(),
            "Tapered cylinder must have indices"
        );
    }

    #[test]
    fn tapered_cylinder_equal_radii_like_cylinder() {
        // Equal radii should produce a regular cylinder
        let mesh = Shape::tapered_cylinder(1.0, 1.0, 2.0, ShapeDetail::Medium).build();
        assert!(
            mesh.count_vertices() > 0,
            "Equal radius tapered cylinder must have vertices"
        );
    }

    #[test]
    fn tapered_cylinder_hash_stability() {
        let t1 = Shape::tapered_cylinder(0.5, 1.0, 2.0, ShapeDetail::Medium);
        let t2 = Shape::tapered_cylinder(0.5, 1.0, 2.0, ShapeDetail::Medium);
        assert_eq!(t1, t2, "Identical tapered cylinders should be equal");
    }
}

#[cfg(test)]
mod extended_shape_tests {
    use super::*;
    use crate::plugin::MeshCache;
    use bevy::asset::Assets;
    use bevy::mesh::{Indices, VertexAttributeValues};
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    const D: ShapeDetail = ShapeDetail::Medium;

    fn hash_of(shape: &Shape) -> u64 {
        let mut h = DefaultHasher::new();
        shape.hash(&mut h);
        h.finish()
    }

    fn door_wall() -> Shape {
        Shape::extruded_polygon_with_holes(
            Shape::rounded_rectangle(Vec2::new(4.0, 3.0), 0.2, 3),
            vec![Shape::arch(1.0, 1.6, 8)],
            0.5,
            0.3,
            D,
        )
    }

    fn tower() -> Shape {
        Shape::compound(vec![
            ShapePart::new(Shape::lathe(
                vec![Vec2::new(1.0, 0.0), Vec2::new(0.8, 2.0), Vec2::new(1.1, 2.5)],
                16,
                D,
            )),
            ShapePart::new(Shape::cone(1.3, 1.0, D))
                .with_transform(Transform::from_xyz(0.0, 3.0, 0.0))
                .with_tint(Color::srgb(0.9, 0.3, 0.3)),
        ])
    }

    fn assert_pickable(mesh: &Mesh) {
        let Some(VertexAttributeValues::Float32x3(positions)) =
            mesh.attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            panic!("missing positions");
        };
        assert!(!positions.is_empty());
        assert!(positions.iter().flatten().all(|v| v.is_finite()));
        // Panics when attribute lengths disagree.
        assert_eq!(mesh.count_vertices(), positions.len());
        assert!(mesh.contains_attribute(Mesh::ATTRIBUTE_NORMAL));
        assert!(mesh.contains_attribute(Mesh::ATTRIBUTE_UV_0));
        let indices: Vec<usize> = match mesh.indices().expect("indices") {
            Indices::U16(v) => v.iter().map(|&i| i as usize).collect(),
            Indices::U32(v) => v.iter().map(|&i| i as usize).collect(),
        };
        assert!(!indices.is_empty() && indices.len() % 3 == 0);
        assert!(indices.iter().all(|&i| i < positions.len()));
    }

    #[test]
    fn new_shapes_are_hash_and_eq() {
        assert_eq!(door_wall(), door_wall());
        assert_eq!(hash_of(&door_wall()), hash_of(&door_wall()));
        assert_eq!(tower(), tower());
        assert_eq!(hash_of(&tower()), hash_of(&tower()));
        let moved = Shape::compound(vec![ShapePart::new(Shape::sphere(1.0, D))
            .with_transform(Transform::from_xyz(1.0, 0.0, 0.0))]);
        let other = Shape::compound(vec![ShapePart::new(Shape::sphere(1.0, D))
            .with_transform(Transform::from_xyz(2.0, 0.0, 0.0))]);
        assert_ne!(moved, other);
        let lathe = Shape::lathe(vec![Vec2::X, Vec2::Y], 8, D);
        assert_eq!(lathe, Shape::lathe(vec![Vec2::X, Vec2::Y], 8, D));
        assert_ne!(lathe, Shape::lathe(vec![Vec2::X, Vec2::Y], 9, D));
    }

    #[test]
    fn compounds_and_extrusions_share_one_cached_handle() {
        let mut cache = MeshCache::default();
        let mut meshes = Assets::<Mesh>::default();
        let a = cache.get_or_build_handle(&tower(), &mut meshes);
        let b = cache.get_or_build_handle(&tower(), &mut meshes);
        let c = cache.get_or_build_handle(&door_wall(), &mut meshes);
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_eq!(meshes.len(), 2);
    }

    #[test]
    fn every_shape_builds_a_pickable_mesh() {
        let shapes = [
            Shape::sphere(1.0, D),
            Shape::cuboid(Vec3::ONE, 0.2, D),
            Shape::cylinder(1.0, 2.0, D),
            Shape::cone(1.0, 2.0, D),
            Shape::capsule(0.5, 2.0, D),
            Shape::torus(1.0, 0.2, 0.0, std::f32::consts::TAU, D),
            Shape::pyramid(4, 1.0, 1.0, D),
            Shape::disc(1.0, D),
            Shape::rectangle(Vec2::ONE, D),
            Shape::star(5, 1.0, 0.5, D),
            Shape::ring(1.0, 0.5, D),
            Shape::arbitrary_polygon(Shape::blob(1.0, 0.3, 3), D),
            Shape::extruded_polygon(Shape::arch(1.0, 2.0, 8), 0.3, 0.5, D),
            Shape::extruded_polygon_colored(
                Shape::blob(1.0, 0.3, 9),
                vec![[1.0, 0.8, 0.8, 1.0]; crate::outline::BLOB_VERTICES],
                0.2,
                1.0,
                D,
            ),
            Shape::arbitrary_polygon_with_holes(
                Shape::rounded_rectangle(Vec2::new(4.0, 3.0), 0.3, 3),
                vec![Shape::arch(1.0, 1.5, 6)],
                D,
            ),
            door_wall(),
            tower(),
            Shape::lathe(vec![Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.5), Vec2::new(0.0, 1.0)], 12, D),
            Shape::polyline_2d(vec![Vec2::ZERO, Vec2::new(1.0, 0.5), Vec2::new(2.0, 0.0)], 0.1, false, 8),
            Shape::polyline_2d(Shape::rounded_rectangle(Vec2::splat(2.0), 0.3, 3), 0.1, true, 8),
            Shape::bezier_2d(vec![Vec2::ZERO, Vec2::new(1.0, 2.0), Vec2::new(2.0, 0.0)], 0.1, 16),
        ];
        for shape in &shapes {
            assert_pickable(&shape.build());
            assert_pickable(&shape.build_2d());
        }
    }

    #[test]
    fn build_2d_is_flat_and_faces_plus_z() {
        for shape in [
            Shape::rectangle(Vec2::new(2.0, 1.0), D),
            Shape::disc(1.0, D),
            Shape::arbitrary_polygon_with_holes(
                Shape::rounded_rectangle(Vec2::new(4.0, 3.0), 0.3, 3),
                vec![Shape::arch(1.0, 1.5, 6)],
                D,
            ),
            door_wall(),
        ] {
            let mesh = shape.build_2d();
            let Some(VertexAttributeValues::Float32x3(positions)) =
                mesh.attribute(Mesh::ATTRIBUTE_POSITION)
            else {
                panic!("positions");
            };
            assert!(positions.iter().all(|p| p[2] == 0.0), "{shape:?}");
            let Some(VertexAttributeValues::Float32x3(normals)) =
                mesh.attribute(Mesh::ATTRIBUTE_NORMAL)
            else {
                panic!("normals");
            };
            assert!(normals.iter().all(|n| n[2] > 0.99));
            let Some(bevy::mesh::VertexAttributeValues::Float32x2(uvs)) =
                mesh.attribute(Mesh::ATTRIBUTE_UV_0)
            else {
                panic!("uvs");
            };
            assert!(uvs.iter().flatten().all(|v| (-1e-4..=1.0001).contains(v)));
        }
    }

    #[test]
    fn extruded_polygon_adds_thickness_and_door_wall_has_a_hole() {
        let flat = Shape::arbitrary_polygon_with_holes(
            Shape::rounded_rectangle(Vec2::new(4.0, 3.0), 0.0, 1),
            vec![Shape::arch(1.0, 1.0, 8)],
            D,
        )
        .build();
        let solid = Shape::arbitrary_polygon(Shape::rounded_rectangle(Vec2::new(4.0, 3.0), 0.0, 1), D)
            .build();
        // The hole costs extra vertices and the opening is not covered by triangles.
        assert!(flat.count_vertices() > solid.count_vertices());

        let wall = door_wall().build();
        let Some(VertexAttributeValues::Float32x3(p)) = wall.attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            panic!();
        };
        let (min_z, max_z) = p.iter().fold((f32::MAX, f32::MIN), |(a, b), v| (a.min(v[2]), b.max(v[2])));
        assert!((min_z + 0.25).abs() < 1e-5 && (max_z - 0.25).abs() < 1e-5);
    }

    #[test]
    fn extruded_shapes_lerp_between_matching_outlines() {
        let a = Shape::extruded_polygon(Shape::rounded_rectangle(Vec2::splat(2.0), 0.3, 2), 0.2, 0.0, D);
        let b = Shape::extruded_polygon(Shape::rounded_rectangle(Vec2::splat(4.0), 0.3, 2), 0.6, 1.0, D);
        let mid = a.lerp(&b, 0.5);
        assert_eq!(
            mid,
            Shape::extruded_polygon(Shape::rounded_rectangle(Vec2::splat(3.0), 0.3, 2), 0.4, 0.5, D)
        );
        // Outlines with different vertex counts now morph between the two.
        let c = Shape::extruded_polygon(Shape::arch(1.0, 1.0, 4), 0.2, 0.0, D);
        let morphed = a.lerp(&c, 0.25);
        assert_ne!(morphed, a);
        assert_ne!(morphed, c);
        // Outlines that cannot be paired up (fewer than three vertices) snap.
        let degenerate = Shape::extruded_polygon(vec![Vec2::ZERO, Vec2::X], 0.2, 0.0, D);
        assert_eq!(a.lerp(&degenerate, 0.25), a);
        assert_eq!(a.lerp(&degenerate, 0.75), degenerate);
    }

    #[test]
    fn compound_merges_parts_into_one_mesh_with_tints() {
        let mesh = tower().build();
        assert_pickable(&mesh);
        let a = Shape::lathe(
            vec![Vec2::new(1.0, 0.0), Vec2::new(0.8, 2.0), Vec2::new(1.1, 2.5)],
            16,
            D,
        )
        .build();
        let b = Shape::cone(1.3, 1.0, D).build();
        assert_eq!(mesh.count_vertices(), a.count_vertices() + b.count_vertices());
        let Some(VertexAttributeValues::Float32x4(colors)) = mesh.attribute(Mesh::ATTRIBUTE_COLOR)
        else {
            panic!("tinted compound needs vertex colours");
        };
        assert_eq!(colors[0], [1.0; 4]);
        assert!(colors[a.count_vertices()][1] < 0.5);
    }

    #[test]
    fn lathe_with_zero_segments_uses_detail() {
        let a = Shape::lathe(vec![Vec2::X, Vec2::new(1.0, 1.0)], 0, ShapeDetail::Low).build();
        let b = Shape::lathe(vec![Vec2::X, Vec2::new(1.0, 1.0)], ShapeDetail::Low.segments(), D).build();
        assert_eq!(a.count_vertices(), b.count_vertices());
    }
}

#[cfg(test)]
mod morph_and_bounds_tests {
    use super::*;

    const D: ShapeDetail = ShapeDetail::Medium;

    fn square(half: f32) -> Vec<Vec2> {
        vec![
            Vec2::new(-half, -half),
            Vec2::new(half, -half),
            Vec2::new(half, half),
            Vec2::new(-half, half),
        ]
    }

    fn triangle() -> Vec<Vec2> {
        vec![Vec2::new(0.0, -1.0), Vec2::new(1.0, 1.0), Vec2::new(-1.0, 1.0)]
    }

    fn outline(shape: &Shape) -> (&Vec<Vec2>, &Option<Vec<[f32; 4]>>) {
        match &shape.kind {
            ShapeKind::ArbitraryPolygon { vertices, colors } => (vertices, colors),
            ShapeKind::ExtrudedPolygon { outer, colors, .. } => (outer, colors),
            other => panic!("not a polygon: {other:?}"),
        }
    }

    #[test]
    fn bounds_of_a_cuboid_are_exact() {
        let b = Shape::cuboid(Vec3::new(2.0, 4.0, 6.0), 0.0, D).bounds();
        assert!((b.min - Vec3::new(-1.0, -2.0, -3.0)).abs().max_element() < 1e-4);
        assert!((b.max - Vec3::new(1.0, 2.0, 3.0)).abs().max_element() < 1e-4);
        assert!((b.size() - Vec3::new(2.0, 4.0, 6.0)).abs().max_element() < 1e-4);
        assert!(b.center().abs().max_element() < 1e-4);
        assert!((b.half_extents() - Vec3::new(1.0, 2.0, 3.0)).abs().max_element() < 1e-4);
    }

    #[test]
    fn bounds_follow_the_generated_geometry() {
        let sphere = Shape::sphere(2.0, ShapeDetail::High).bounds();
        assert!(sphere.size().min_element() > 3.8 && sphere.size().max_element() <= 4.0001);
        let rounded = Shape::cuboid(Vec3::splat(2.0), 0.5, D).bounds();
        assert!(rounded.size().max_element() <= 2.0001);
        let moved = Shape::compound(vec![
            ShapePart::new(Shape::cuboid(Vec3::ONE, 0.0, D)),
            ShapePart::new(Shape::cuboid(Vec3::ONE, 0.0, D))
                .with_transform(Transform::from_xyz(3.0, 0.0, 0.0)),
        ])
        .bounds();
        assert!((moved.min.x + 0.5).abs() < 1e-4 && (moved.max.x - 3.5).abs() < 1e-4);
    }

    #[test]
    fn bounds_2d_gives_the_flat_footprint() {
        let b = Shape::rectangle(Vec2::new(4.0, 2.0), D).bounds_2d();
        assert!((b.rect_xy().size() - Vec2::new(4.0, 2.0)).abs().max_element() < 1e-4);
        assert!(b.size().z.abs() < 1e-4);
        let empty = Shape::arbitrary_polygon(vec![Vec2::ZERO, Vec2::X], D).bounds();
        assert_eq!(empty, ShapeBounds::default());
    }

    #[test]
    fn polygons_with_different_counts_morph() {
        let a = Shape::arbitrary_polygon(triangle(), D);
        let b = Shape::arbitrary_polygon(square(1.0), D);
        assert_eq!(a.lerp(&b, 0.0), a);
        assert_eq!(a.lerp(&b, 1.0), b);
        let mid = a.lerp(&b, 0.5);
        let (verts, colors) = outline(&mid);
        assert_eq!(verts.len(), 4);
        assert!(colors.is_none());
        assert_ne!(mid, a);
        assert_ne!(mid, b);
        let low = a.lerp(&b, 0.25);
        assert_eq!(outline(&low).0.len(), 4);
        assert!(!mid.build().attribute(Mesh::ATTRIBUTE_POSITION).unwrap().is_empty());
    }

    #[test]
    fn subdivided_outline_morphs_to_the_same_outline() {
        let sq = square(1.0);
        let dense: Vec<Vec2> = (0..4)
            .flat_map(|i| [sq[i], (sq[i] + sq[(i + 1) % 4]) * 0.5])
            .collect();
        let a = Shape::arbitrary_polygon(sq, D);
        let b = Shape::arbitrary_polygon(dense, D);
        let mid = a.lerp(&b, 0.5);
        let verts = outline(&mid).0.clone();
        assert_eq!(verts.len(), 8);
        assert!((signed_area(&verts) - 4.0).abs() < 1e-4);
        assert!(verts.iter().all(|p| p.abs().max_element() > 0.999));
    }

    #[test]
    fn opposite_winding_and_start_do_not_twist_the_morph() {
        let a = triangle();
        let mut b = square(1.0);
        b.reverse();
        b.rotate_left(2);
        let (verts, _) = morph_rings(&a, None, &b, None, 0.5).unwrap();
        assert_eq!(verts.len(), 4);
        let area_a = signed_area(&a);
        let area_b = signed_area(&square(1.0));
        let area = signed_area(&verts);
        assert!(area.signum() == area_a.signum());
        assert!(area > area_a.abs().min(area_b.abs()) * 0.8);
        assert!(area < area_a.abs().max(area_b.abs()) * 1.2);
    }

    #[test]
    fn colours_blend_and_missing_colours_count_as_white() {
        let red = [1.0, 0.0, 0.0, 1.0];
        let a = Shape::arbitrary_polygon_colored(triangle(), vec![red; 3], D);
        let b = Shape::arbitrary_polygon(square(1.0), D);
        let mid = a.lerp(&b, 0.5);
        let colors = outline(&mid).1.clone().expect("colours survive the morph");
        assert_eq!(colors.len(), 4);
        for c in colors {
            assert!((c[0] - 1.0).abs() < 1e-5 && (c[1] - 0.5).abs() < 1e-5);
        }
    }

    #[test]
    fn extruded_polygons_and_holes_morph_across_counts() {
        let hole_a = vec![Shape::blob(0.2, 0.0, 1)];
        let hole_b = vec![square(0.2)];
        let a = Shape::extruded_polygon_with_holes(triangle(), hole_a.clone(), 0.2, 0.0, D);
        let b = Shape::extruded_polygon_with_holes(square(1.0), hole_b, 0.4, 0.0, D);
        let mid = a.lerp(&b, 0.5);
        match &mid.kind {
            ShapeKind::ExtrudedPolygon {
                outer,
                holes,
                depth,
                ..
            } => {
                assert_eq!(outer.len(), 4);
                assert_eq!(holes.len(), 1);
                assert!(holes[0].len() >= 4);
                assert!((depth - 0.3).abs() < 1e-5);
            }
            other => panic!("unexpected {other:?}"),
        }
        let no_hole = Shape::extruded_polygon(square(1.0), 0.4, 0.0, D);
        assert_eq!(a.lerp(&no_hole, 0.4), a);
        assert_eq!(a.lerp(&no_hole, 0.6), no_hole);
    }

    #[test]
    fn degenerate_polygons_and_open_lists_still_snap() {
        let a = Shape::arbitrary_polygon(vec![Vec2::ZERO, Vec2::X], D);
        let b = Shape::arbitrary_polygon(square(1.0), D);
        assert_eq!(a.lerp(&b, 0.4), a);
        assert_eq!(a.lerp(&b, 0.6), b);
        let p = Shape::polyline3d(vec![Vec3::ZERO, Vec3::X], 0.1, false, 8, D);
        let q = Shape::polyline3d(vec![Vec3::ZERO, Vec3::X, Vec3::Y], 0.1, false, 8, D);
        assert_eq!(p.lerp(&q, 0.4), p);
    }
}

#[cfg(test)]
mod rounded_solid_tests {
    use super::*;

    const D: ShapeDetail = ShapeDetail::Medium;

    fn positions(mesh: &Mesh) -> Vec<Vec3> {
        match mesh.attribute(Mesh::ATTRIBUTE_POSITION) {
            Some(bevy::render::mesh::VertexAttributeValues::Float32x3(p)) => {
                p.iter().map(|p| Vec3::from_array(*p)).collect()
            }
            _ => panic!("no positions"),
        }
    }

    fn normals(mesh: &Mesh) -> Vec<Vec3> {
        match mesh.attribute(Mesh::ATTRIBUTE_NORMAL) {
            Some(bevy::render::mesh::VertexAttributeValues::Float32x3(p)) => {
                p.iter().map(|p| Vec3::from_array(*p)).collect()
            }
            _ => panic!("no normals"),
        }
    }

    fn indices(mesh: &Mesh) -> Vec<u32> {
        mesh.indices().unwrap().iter().map(|i| i as u32).collect()
    }

    /// Triangles whose winding disagrees with their vertex normals.
    fn inward_triangles(mesh: &Mesh) -> (usize, usize) {
        let (p, n, idx) = (positions(mesh), normals(mesh), indices(mesh));
        let mut bad = 0;
        for t in idx.chunks(3) {
            let (a, b, c) = (t[0] as usize, t[1] as usize, t[2] as usize);
            let face = (p[b] - p[a]).cross(p[c] - p[a]);
            if face.length_squared() < 1e-14 {
                continue;
            }
            if face.dot(n[a] + n[b] + n[c]) < 0.0 {
                bad += 1;
            }
        }
        (bad, idx.len() / 3)
    }

    fn assert_sound(mesh: &Mesh, what: &str) {
        let p = positions(mesh);
        assert!(!p.is_empty(), "{what}: empty");
        assert!(p.iter().all(|v| v.is_finite()), "{what}: non-finite");
        assert!(normals(mesh).iter().all(|v| v.is_finite()), "{what}: bad normals");
        let (bad, total) = inward_triangles(mesh);
        assert!(total > 0, "{what}: no triangles");
        assert_eq!(bad, 0, "{what}: {bad}/{total} triangles face inwards");
    }

    #[test]
    fn zero_roundness_is_the_sharp_shape() {
        assert_eq!(Shape::cone(1.0, 2.0, D), Shape::rounded_cone(1.0, 2.0, 0.0, D));
        assert_eq!(
            Shape::pyramid(4, 1.0, 2.0, D),
            Shape::rounded_pyramid(4, 1.0, 2.0, 0.0, D)
        );
        let sharp = Shape::cone(1.0, 2.0, D).build();
        assert_eq!(
            positions(&sharp),
            positions(&Shape::rounded_cone(1.0, 2.0, 0.0, D).build())
        );
    }

    #[test]
    fn roundness_changes_identity_and_blends() {
        let a = Shape::rounded_cone(1.0, 2.0, 0.0, D);
        let b = Shape::rounded_cone(1.0, 2.0, 1.0, D);
        assert_ne!(a, b);
        assert_eq!(a.lerp(&b, 0.5), Shape::rounded_cone(1.0, 2.0, 0.5, D));
        let p = Shape::rounded_pyramid(4, 1.0, 2.0, 0.2, D);
        let q = Shape::rounded_pyramid(4, 1.0, 2.0, 0.6, D);
        assert_eq!(p.lerp(&q, 0.5), Shape::rounded_pyramid(4, 1.0, 2.0, 0.4, D));
    }

    #[test]
    fn rounded_solids_face_outwards_for_every_roundness() {
        for r in [0.1, 0.25, 0.5, 0.75, 1.0] {
            assert_sound(&Shape::rounded_cone(1.0, 2.0, r, D).build(), &format!("cone {r}"));
            for sides in [3, 4, 6] {
                assert_sound(
                    &Shape::rounded_pyramid(sides, 1.0, 1.5, r, D).build(),
                    &format!("pyramid {sides} {r}"),
                );
                assert_sound(
                    &Shape::regular_prism(sides, 1.0, 1.5, r, D).build(),
                    &format!("prism {sides} {r}"),
                );
            }
        }
    }

    #[test]
    fn rounded_solids_stay_inside_the_sharp_shape() {
        let sharp = Shape::cone(1.0, 2.0, D).bounds();
        let soft = Shape::rounded_cone(1.0, 2.0, 0.6, D).bounds();
        assert!(soft.max.y < sharp.max.y - 0.05, "apex should be blunted");
        assert!(soft.min.y >= sharp.min.y - 1e-4);
        assert!(soft.max.x <= sharp.max.x + 1e-4);
        let sharp = Shape::pyramid(4, 1.0, 2.0, D).bounds();
        let soft = Shape::rounded_pyramid(4, 1.0, 2.0, 0.6, D).bounds();
        assert!(soft.max.y < sharp.max.y - 0.05);
        assert!(soft.min.y >= sharp.min.y - 1e-4);
        assert!(soft.max.x <= sharp.max.x + 1e-4 && soft.max.z <= sharp.max.z + 1e-4);
        let sharp = Shape::regular_prism(6, 1.0, 2.0, 0.0, D).bounds();
        let soft = Shape::regular_prism(6, 1.0, 2.0, 0.5, D).bounds();
        assert!((soft.max.y - sharp.max.y).abs() < 1e-4, "height is kept");
        assert!(soft.max.x <= sharp.max.x + 1e-4);
    }

    #[test]
    fn prism_roundness_is_no_longer_ignored() {
        let sharp = Shape::regular_prism(4, 1.0, 2.0, 0.0, D).build();
        let soft = Shape::regular_prism(4, 1.0, 2.0, 0.5, D).build();
        assert_ne!(positions(&sharp), positions(&soft));
        // The sharp prism has corners on its rim; the rounded one pulls them in.
        let reach = |m: &Mesh| positions(m).iter().map(|p| p.length()).fold(0.0, f32::max);
        assert!(reach(&soft) < reach(&sharp) - 0.05);
    }

    #[test]
    fn full_roundness_pyramid_is_a_blob_without_degenerate_output() {
        let mesh = Shape::rounded_pyramid(5, 1.0, 1.0, 1.0, D).build();
        assert_sound(&mesh, "full pyramid");
        for n in normals(&mesh) {
            assert!((n.length() - 1.0).abs() < 1e-3);
        }
    }

    #[test]
    fn rounded_solids_are_pickable() {
        for shape in [
            Shape::rounded_cone(1.0, 2.0, 0.5, D),
            Shape::rounded_pyramid(4, 1.0, 2.0, 0.5, D),
            Shape::regular_prism(6, 1.0, 2.0, 0.5, D),
        ] {
            let mesh = shape.build();
            let n = positions(&mesh).len() as u32;
            assert!(indices(&mesh).iter().all(|i| *i < n));
            assert!(mesh.attribute(Mesh::ATTRIBUTE_UV_0).is_some());
        }
    }

    #[test]
    fn is_round_matches_the_outline_kind() {
        assert!(Shape::sphere(1.0, D).is_round());
        assert!(Shape::ellipsoid(Vec3::new(1.0, 2.0, 3.0), D).is_round());
        assert!(Shape::disc(1.0, D).is_round());
        assert!(Shape::ring(1.0, 0.5, D).is_round());
        assert!(!Shape::cuboid(Vec3::ONE, 0.0, D).is_round());
        assert!(!Shape::rectangle(Vec2::ONE, D).is_round());
        assert!(!Shape::rounded_cone(1.0, 2.0, 0.5, D).is_round());
    }

    #[test]
    fn bounds_convert_to_a_corner_pair() {
        let (lo, hi): (Vec3, Vec3) = Shape::cuboid(Vec3::new(2.0, 4.0, 6.0), 0.0, D).bounds().into();
        assert!((hi - lo - Vec3::new(2.0, 4.0, 6.0)).abs().max_element() < 1e-4);
    }

    #[test]
    fn disc_rim_and_ring_emit_planar_centered_uvs() {
        for shape in [
            Shape::disc_rim(2.0, 0.4, D),
            Shape::ring(2.0, 1.2, D),
        ] {
            let mesh = shape.build();
            let pos = positions(&mesh);
            let Some(bevy::mesh::VertexAttributeValues::Float32x2(uvs)) =
                mesh.attribute(Mesh::ATTRIBUTE_UV_0)
            else {
                panic!("ring mesh must include UVs");
            };
            assert_eq!(pos.len(), uvs.len());
            for (p, uv) in pos.iter().zip(uvs.iter()) {
                let p_dir = p.truncate().normalize();
                let uv_dir = (Vec2::from(*uv) - Vec2::splat(0.5)).normalize();
                assert!(
                    p_dir.dot(uv_dir) > 0.999,
                    "ring UV {:?} is not radially aligned with position {:?}",
                    uv,
                    p
                );
            }
        }
    }
}

