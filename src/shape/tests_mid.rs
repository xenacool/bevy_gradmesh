use super::builders::closed_form_bounds;
use super::mesh_2d::*;
use super::*;
use bevy::color::Color;
use bevy::math::{Vec2, Vec3};
use bevy::render::mesh::{Mesh, PrimitiveTopology};
use bevy::transform::components::Transform;
use bevy_asset::RenderAssetUsages;

#[cfg(test)]
mod from_mesh_tests {
    use super::*;
    use bevy::mesh::VertexAttributeValues;
    use std::collections::hash_map::DefaultHasher;
    use std::hash::Hasher;

    const D: ShapeDetail = ShapeDetail::Medium;

    fn hash_of(s: &Shape) -> u64 {
        let mut h = DefaultHasher::new();
        s.hash(&mut h);
        h.finish()
    }

    fn positions(mesh: &Mesh) -> Vec<[f32; 3]> {
        match mesh.attribute(Mesh::ATTRIBUTE_POSITION) {
            Some(VertexAttributeValues::Float32x3(p)) => p.clone(),
            _ => Vec::new(),
        }
    }

    fn normals(mesh: &Mesh) -> Vec<[f32; 3]> {
        match mesh.attribute(Mesh::ATTRIBUTE_NORMAL) {
            Some(VertexAttributeValues::Float32x3(n)) => n.clone(),
            _ => Vec::new(),
        }
    }

    fn mesh_shape(source: &Shape, key: u64) -> Shape {
        Shape::from_mesh(Arc::new(source.build()), key)
    }

    #[test]
    fn equality_and_hash_follow_the_key() {
        let a = mesh_shape(&Shape::sphere(1.0, D), 7);
        let same_key = mesh_shape(&Shape::cuboid(Vec3::ONE, 0.0, D), 7);
        let other_key = mesh_shape(&Shape::sphere(1.0, D), 8);
        assert_eq!(a, same_key);
        assert_eq!(hash_of(&a), hash_of(&same_key));
        assert_ne!(a, other_key);
        assert_ne!(a, Shape::sphere(1.0, D));
    }

    #[test]
    fn bounds_match_the_positions_without_building() {
        let mesh = Shape::cuboid(Vec3::new(2.0, 4.0, 6.0), 0.0, D).build();
        let expected = ShapeBounds::from_points(positions(&mesh).into_iter().map(Vec3::from_array));
        let shape = Shape::from_mesh(Arc::new(mesh), 1);
        assert_eq!(shape.bounds(), expected);
        assert_eq!(shape.bounds_2d(), expected);
        assert!((shape.bounds().size() - Vec3::new(2.0, 4.0, 6.0)).length() < 1e-5);
    }

    #[test]
    fn is_round_tells_a_sphere_from_a_box() {
        assert!(mesh_shape(&Shape::sphere(1.5, ShapeDetail::High), 1).is_round());
        assert!(!mesh_shape(&Shape::cuboid(Vec3::ONE, 0.0, D), 2).is_round());
    }

    #[test]
    fn build_returns_the_mesh() {
        let source = Shape::sphere(1.0, D).build();
        let shape = Shape::from_mesh(Arc::new(source.clone()), 3);
        assert_eq!(positions(&shape.build()), positions(&source));
        assert_eq!(positions(&shape.build_2d()), positions(&source));
    }

    #[test]
    fn lerp_takes_the_nearer_shape() {
        let a = mesh_shape(&Shape::sphere(1.0, D), 1);
        let b = mesh_shape(&Shape::sphere(2.0, D), 2);
        assert_eq!(a.lerp(&b, 0.3), a);
        assert_eq!(a.lerp(&b, 0.7), b);
    }

    #[test]
    fn works_inside_a_compound() {
        let part = mesh_shape(&Shape::cuboid(Vec3::ONE, 0.0, D), 1);
        let single = part.build();
        let compound = Shape::compound(vec![
            ShapePart::new(part.clone()),
            ShapePart::new(part)
                .with_transform(Transform::from_xyz(5.0, 0.0, 0.0)),
        ]);
        assert_eq!(
            positions(&compound.build()).len(),
            positions(&single).len() * 2
        );
        assert!((compound.bounds().max.x - 5.5).abs() < 1e-5);
    }

    #[test]
    fn mesh_without_normals_or_uvs_still_compounds() {
        let mut bare = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        );
        bare.insert_attribute(
            Mesh::ATTRIBUTE_POSITION,
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        );
        let compound = Shape::compound(vec![ShapePart::new(Shape::from_mesh(Arc::new(bare), 9))]);
        assert_eq!(positions(&compound.build()).len(), 3);
    }

    fn field(sx: u32, sy: u32, f: impl Fn(u32, u32) -> f32) -> Arc<[f32]> {
        (0..sy)
            .flat_map(|y| (0..sx).map(move |x| (x, y)))
            .map(|(x, y)| f(x, y))
            .collect::<Vec<_>>()
            .into()
    }

    fn heightfield(sx: u32, sy: u32, f: impl Fn(u32, u32) -> f32) -> Shape {
        Shape::heightfield(field(sx, sy, f), UVec2::new(sx, sy), Vec2::new(8.0, 6.0))
    }

    fn with_options(sx: u32, sy: u32, f: impl Fn(u32, u32) -> f32, o: HeightfieldOptions) -> Shape {
        Shape::heightfield_with_options(field(sx, sy, f), UVec2::new(sx, sy), Vec2::new(8.0, 6.0), o)
    }

    fn tri_count(mesh: &Mesh) -> usize {
        mesh.indices().map_or(0, |i| i.len() / 3)
    }

    #[test]
    fn a_hole_has_no_triangles_and_no_skirt_under_it() {
        // 3x3 samples, 2x2 cells; the cell at (0, 0) is a hole (a chunk corner).
        let holes = vec![true, false, false, false];
        let full = heightfield(3, 3, |_, _| 0.0).build();
        let holed = with_options(3, 3, |_, _| 0.0, HeightfieldOptions::default().with_holes(holes)).build();
        // One grid cell (2 triangles) and its two edge skirt segments (4 triangles) are gone.
        assert_eq!(tri_count(&full) - tri_count(&holed), 2 + 4);
        // The grid vertex (0, 0) touches only the hole, so it is not meshed.
        let p: Vec<Vec3> = positions(&holed).into_iter().map(Vec3::from_array).collect();
        assert!(!p.iter().any(|p| (p.x + 4.0).abs() < 1e-5 && (p.z + 3.0).abs() < 1e-5 && p.y.abs() < 1e-5));
    }

    #[test]
    fn a_fully_holed_chunk_is_empty_without_a_warning_shape() {
        let all = vec![true; 4];
        let shape = with_options(3, 3, |_, _| 1.0, HeightfieldOptions::default().with_holes(all));
        assert_eq!(tri_count(&shape.build()), 0);
        assert_eq!(shape.bounds(), ShapeBounds::default());
    }

    #[test]
    fn bounds_ignore_what_holes_remove() {
        // A tall spike at (0, 0) that only the hole at cell (0, 0) touches.
        let f = |x: u32, y: u32| if (x, y) == (0, 0) { 50.0 } else { 1.0 };
        let holes = vec![true, false, false, false];
        let shape = with_options(3, 3, f, HeightfieldOptions::default().with_holes(holes));
        assert_eq!(shape.surface_bounds().max.y, 1.0);
        let built = ShapeBounds::from_points(positions(&shape.build()).into_iter().map(Vec3::from_array));
        assert!((shape.bounds().min - built.min).length() < 1e-5);
        assert!((shape.bounds().max - built.max).length() < 1e-5);
    }

    #[test]
    fn closed_form_bounds_match_the_built_mesh_at_every_detail() {
        let details = [
            ShapeDetail::Minimal,
            ShapeDetail::Low,
            ShapeDetail::Medium,
            ShapeDetail::High,
            ShapeDetail::Extreme,
        ];
        for d in details {
            let shapes = [
                ("sphere", Shape::sphere(1.5, d)),
                ("ellipsoid", Shape::ellipsoid(Vec3::new(2.0, 3.0, 5.0), d)),
                ("cuboid", Shape::cuboid(Vec3::new(2.0, 4.0, 6.0), 0.0, d)),
                ("rounded cuboid", Shape::cuboid(Vec3::new(2.0, 4.0, 6.0), 0.5, d)),
                ("cylinder", Shape::cylinder(1.5, 3.0, d)),
                ("cone", Shape::cone(1.5, 3.0, d)),
                ("capsule", Shape::capsule(0.75, 3.0, d)),
                ("rectangle", Shape::rectangle(Vec2::new(3.0, 2.0), d)),
                ("disc", Shape::disc(1.5, d)),
                ("ellipse", Shape::ellipse(Vec2::new(2.0, 1.0), d)),
            ];
            for (name, shape) in shapes {
                let closed = closed_form_bounds(&shape.kind)
                    .unwrap_or_else(|| panic!("{name} has no closed form"));
                let measured = mesh_bounds(&shape.build());
                assert!(
                    (closed.min - measured.min).length() < 1e-4
                        && (closed.max - measured.max).length() < 1e-4,
                    "{name} at {d:?}: closed form {closed:?}, mesh {measured:?}"
                );
                assert_eq!(shape.bounds(), closed);
                assert_eq!(shape.bounds_2d(), closed);
            }
        }
    }

    #[test]
    fn closed_form_bounds_do_not_build_mesh() {
        // Closed-form shapes return bounds without building a mesh.
        let sphere = Shape::sphere(2.0, D);
        let closed = sphere.bounds();
        assert_eq!(closed.min, Vec3::splat(-2.0));
        assert_eq!(closed.max, Vec3::splat(2.0));
        // A kind without a closed form builds the mesh to measure bounds.
        let star = Shape::star(5, 2.0, 1.0, D);
        let measured = star.bounds();
        assert!(measured.size().x > 0.0 && measured.size().y > 0.0);
    }

    #[test]
    fn surface_bounds_leave_out_the_skirts() {
        let shape = heightfield(3, 3, |x, y| (x + y) as f32);
        assert_eq!(shape.surface_bounds().min.y, 0.0);
        assert!(shape.bounds().min.y < 0.0);
        assert_eq!(shape.surface_bounds().max, shape.bounds().max);
        assert_eq!(Shape::sphere(1.0, D).surface_bounds(), Shape::sphere(1.0, D).bounds());
    }

    #[test]
    fn holes_and_border_are_part_of_the_identity() {
        let a = heightfield(3, 3, |_, _| 0.0);
        let holed = with_options(3, 3, |_, _| 0.0, HeightfieldOptions::default().with_holes(vec![true, false, false, false]));
        let other = with_options(3, 3, |_, _| 0.0, HeightfieldOptions::default().with_holes(vec![false, true, false, false]));
        assert_ne!(a, holed);
        assert_ne!(holed, other);
        assert_ne!(hash_of(&holed), hash_of(&other));
        let border = HeightfieldBorder::new(vec![0.0; 3], vec![0.0; 3], vec![0.0; 3], vec![0.0; 3]);
        let mut raised = border.clone();
        raised.east[1] = 1.0;
        let b1 = with_options(3, 3, |_, _| 0.0, HeightfieldOptions::default().with_border(border));
        let b2 = with_options(3, 3, |_, _| 0.0, HeightfieldOptions::default().with_border(raised));
        assert_ne!(b1, b2);
        assert_ne!(hash_of(&b1), hash_of(&b2));
    }

    #[test]
    fn invalid_hole_masks_and_borders_build_an_empty_mesh() {
        let bad_holes = with_options(3, 3, |_, _| 0.0, HeightfieldOptions::default().with_holes(vec![false; 3]));
        assert_eq!(tri_count(&bad_holes.build()), 0);
        let bad_border = HeightfieldBorder::new(vec![0.0; 3], vec![0.0; 2], vec![0.0; 3], vec![0.0; 3]);
        let shape = with_options(3, 3, |_, _| 0.0, HeightfieldOptions::default().with_border(bad_border));
        assert_eq!(tri_count(&shape.build()), 0);
    }

    /// A 9 x 9 grid (8 x 8 cells) over 8 x 8 world units, one unit per cell,
    /// with `holes` given as a predicate over the cell.
    fn edged(edge: HoleEdge, hole: impl Fn(u32, u32) -> bool) -> Shape {
        let holes: Vec<bool> = (0..8).flat_map(|y| (0..8).map(move |x| (x, y))).map(|(x, y)| hole(x, y)).collect();
        let heights: Arc<[f32]> = (0..9).flat_map(|y| (0..9).map(move |x| 0.1 * (x + y) as f32)).collect::<Vec<_>>().into();
        Shape::heightfield_with_options(
            heights,
            UVec2::new(9, 9),
            Vec2::new(8.0, 8.0),
            HeightfieldOptions::default().with_holes(holes).with_hole_edge(edge),
        )
    }

    fn triangles(mesh: &Mesh) -> Vec<[Vec3; 3]> {
        let p: Vec<Vec3> = positions(mesh).into_iter().map(Vec3::from_array).collect();
        let idx: Vec<u32> = mesh.indices().unwrap().iter().map(|i| i as u32).collect();
        idx.chunks(3).map(|t| [p[t[0] as usize], p[t[1] as usize], p[t[2] as usize]]).collect()
    }

    fn face_normal(t: &[Vec3; 3]) -> Vec3 {
        (t[1] - t[0]).cross(t[2] - t[0])
    }

    /// Area of the land seen from above, and the triangles that cover `at`.
    fn land_area(mesh: &Mesh) -> f32 {
        triangles(mesh).iter().map(|t| face_normal(t)).filter(|n| n.y > 1e-6).map(|n| n.y * 0.5).sum()
    }

    fn land_covers(mesh: &Mesh, at: Vec2) -> bool {
        triangles(mesh).iter().filter(|t| face_normal(t).y > 1e-6).any(|t| {
            let [a, b, c] = t.map(|v| Vec2::new(v.x, v.z));
            let side = |p: Vec2, q: Vec2| (q - p).perp_dot(at - p);
            let (s0, s1, s2) = (side(a, b), side(b, c), side(c, a));
            (s0 <= 0.0 && s1 <= 0.0 && s2 <= 0.0) || (s0 >= 0.0 && s1 >= 0.0 && s2 >= 0.0)
        })
    }

    fn a_blob(x: u32, y: u32) -> bool {
        // A round hole in the middle and another one against the west edge.
        let d = Vec2::new(x as f32 + 0.5 - 4.5, y as f32 + 0.5 - 3.5).length();
        d < 2.2 || (x == 0 && (2..5).contains(&y))
    }

    #[test]
    fn hole_edge_is_part_of_the_identity() {
        let cells = edged(HoleEdge::Cells, a_blob);
        let rounded = edged(HoleEdge::Rounded, a_blob);
        let smooth = edged(HoleEdge::Smooth, a_blob);
        assert_eq!(cells, edged(HoleEdge::default(), a_blob));
        assert_ne!(cells, rounded);
        assert_ne!(rounded, smooth);
        assert_ne!(hash_of(&cells), hash_of(&rounded));
        assert_ne!(hash_of(&rounded), hash_of(&smooth));
    }

    #[test]
    fn hole_edge_changes_nothing_without_holes() {
        let plain = heightfield(5, 5, |x, y| (x + y) as f32).build();
        let heights: Arc<[f32]> = (0..25).map(|i| ((i % 5) + (i / 5)) as f32).collect::<Vec<_>>().into();
        let smooth = Shape::heightfield_with_options(
            heights,
            UVec2::new(5, 5),
            Vec2::new(8.0, 6.0),
            HeightfieldOptions::default().with_hole_edge(HoleEdge::Smooth),
        )
        .build();
        assert_eq!(positions(&plain), positions(&smooth));
        assert_eq!(tri_count(&plain), tri_count(&smooth));
    }

    #[test]
    fn cut_outlines_face_up_and_skirts_only_hang_from_the_chunk_border() {
        for edge in [HoleEdge::Rounded, HoleEdge::Smooth] {
            let mesh = edged(edge, a_blob).build();
            for t in triangles(&mesh) {
                let n = face_normal(&t);
                assert!(n.y > -1e-5, "{edge:?}: a triangle faces down: {t:?}");
                if n.y.abs() <= 1e-5 && n.length() > 1e-6 {
                    // A skirt: all three corners on the same chunk border line, facing out.
                    let on = |f: &dyn Fn(Vec3) -> f32| t.iter().all(|v| (f(*v).abs() - 4.0).abs() < 1e-4);
                    assert!(on(&|v| v.x) || on(&|v| v.z), "{edge:?}: a wall under a hole: {t:?}");
                    let mid = (t[0] + t[1] + t[2]) / 3.0;
                    assert!(n.dot(Vec3::new(mid.x, 0.0, mid.z)) > 0.0, "{edge:?}: skirt faces inwards: {t:?}");
                }
            }
        }
    }

    #[test]
    fn the_outline_is_cut_through_the_cells() {
        let cells = land_area(&edged(HoleEdge::Cells, a_blob).build());
        let rounded = land_area(&edged(HoleEdge::Rounded, a_blob).build());
        let smooth = land_area(&edged(HoleEdge::Smooth, a_blob).build());
        // Chamfering the staircase gives land back; a whole-cell mask never does.
        assert!(rounded > cells + 0.5, "cells {cells}, rounded {rounded}");
        assert!(smooth > cells + 0.5, "cells {cells}, smooth {smooth}");
        // No level makes more land than the chunk has.
        assert!(smooth <= 64.0 * 1.2 && rounded <= 64.0 * 1.2);
    }

    #[test]
    fn no_level_removes_a_hole_or_an_island() {
        for edge in [HoleEdge::Cells, HoleEdge::Rounded, HoleEdge::Smooth] {
            let centre = Vec2::new(0.5, 0.5);
            let hole = edged(edge, |x, y| (x, y) == (4, 4)).build();
            assert!(!land_covers(&hole, centre), "{edge:?}: a one-cell hole closed up");
            assert!(land_covers(&hole, Vec2::new(-2.5, -2.5)));
            let island = edged(edge, |x, y| (x, y) != (4, 4)).build();
            assert!(land_covers(&island, centre), "{edge:?}: a one-cell island vanished");
            assert!(!land_covers(&island, Vec2::new(-2.5, -2.5)));
        }
    }

    #[test]
    fn cut_bounds_contain_the_built_mesh() {
        for edge in [HoleEdge::Rounded, HoleEdge::Smooth] {
            let shape = edged(edge, a_blob);
            let built = ShapeBounds::from_points(positions(&shape.build()).into_iter().map(Vec3::from_array));
            let b = shape.bounds();
            assert!(
                built.min.cmpge(b.min - Vec3::splat(1e-4)).all() && built.max.cmple(b.max + Vec3::splat(1e-4)).all(),
                "{edge:?}: bounds {b:?}, mesh {built:?}"
            );
        }
    }

    #[test]
    fn neighbouring_chunks_share_the_normals_of_their_edge() {
        // One continuous ridge z = |x - 2| sampled over 5 columns, cut into two
        // chunks of 3 columns that share column 2 (the crest).
        let h = |x: i32| ((x - 2).abs()) as f32;
        let chunk = |x0: i32, border: Option<HeightfieldBorder>| {
            let heights: Arc<[f32]> = (0..3).flat_map(|_| (0..3).map(|x| h(x0 + x))).collect::<Vec<_>>().into();
            let mut o = HeightfieldOptions::default();
            o.border = border;
            Shape::heightfield_with_options(heights, UVec2::new(3, 3), Vec2::new(2.0, 2.0), o)
        };
        let left_border = HeightfieldBorder::new(vec![h(-1); 3], vec![h(3); 3], vec![h(0), h(1), h(2)], vec![h(0), h(1), h(2)]);
        let right_border = HeightfieldBorder::new(vec![h(1); 3], vec![h(5); 3], vec![h(2), h(3), h(4)], vec![h(2), h(3), h(4)]);
        let (left, right) = (chunk(0, Some(left_border)), chunk(2, Some(right_border)));
        // The crest column: x index 2 of the left chunk, x index 0 of the right one.
        let ln = Vec3::from_array(normals(&left.build())[2]);
        let rn = Vec3::from_array(normals(&right.build())[0]);
        assert!((ln - rn).length() < 1e-6, "{ln:?} vs {rn:?}");
        // Without the border the crest is lopsided: the two normals differ.
        let (left, right) = (chunk(0, None), chunk(2, None));
        let (ln, rn) = (
            Vec3::from_array(normals(&left.build())[2]),
            Vec3::from_array(normals(&right.build())[0]),
        );
        assert!((ln - rn).length() > 0.1);
    }

    #[test]
    fn heightfield_vertex_count_includes_skirts() {
        let mesh = heightfield(5, 4, |_, _| 0.0).build();
        // The skirts of two edges share their vertex at each of the 4 corners.
        assert_eq!(positions(&mesh).len(), 5 * 4 + 2 * (5 + 4) - 4);
        let grid_tris = 4 * 3 * 2;
        let skirt_tris = 2 * (4 + 3) * 2;
        assert_eq!(mesh.indices().unwrap().len(), (grid_tris + skirt_tris) * 3);
    }

    #[test]
    fn flat_heightfield_normals_point_up() {
        let mesh = heightfield(4, 4, |_, _| 2.0).build();
        for n in normals(&mesh).iter().take(16) {
            assert!((Vec3::from_array(*n) - Vec3::Y).length() < 1e-5);
        }
    }

    #[test]
    fn sloped_heightfield_normals_lean_downhill() {
        // Height rises with x, so the normal tilts towards -x.
        let mesh = heightfield(4, 4, |x, _| x as f32).build();
        let n = Vec3::from_array(normals(&mesh)[5]);
        assert!(n.x < -0.1 && n.y > 0.0 && n.z.abs() < 1e-5);
    }

    #[test]
    fn heightfield_triangles_face_up() {
        let mesh = heightfield(3, 3, |_, _| 0.0).build();
        let p: Vec<Vec3> = positions(&mesh).into_iter().map(Vec3::from_array).collect();
        let idx: Vec<u32> = mesh.indices().unwrap().iter().map(|i| i as u32).collect();
        // The first 2x2 cells (8 triangles) are the grid.
        for tri in idx.chunks(3).take(8) {
            let n = (p[tri[1] as usize] - p[tri[0] as usize])
                .cross(p[tri[2] as usize] - p[tri[0] as usize]);
            assert!(n.y > 0.0, "grid triangle faces down: {n:?}");
        }
    }

    #[test]
    fn skirts_hang_below_the_edge_and_face_outwards() {
        let mesh = heightfield(3, 3, |_, _| 1.0).build();
        let p: Vec<Vec3> = positions(&mesh).into_iter().map(Vec3::from_array).collect();
        let idx: Vec<u32> = mesh.indices().unwrap().iter().map(|i| i as u32).collect();
        let centre = Vec3::new(0.0, 1.0, 0.0);
        for tri in idx.chunks(3).skip(8) {
            let (a, b, c) = (p[tri[0] as usize], p[tri[1] as usize], p[tri[2] as usize]);
            let n = (b - a).cross(c - a);
            let mid = (a + b + c) / 3.0;
            assert!(n.dot(mid - centre) > 0.0, "skirt faces inwards: {n:?}");
            assert!(n.y.abs() < 1e-5);
        }
        let lowest = p.iter().map(|p| p.y).fold(f32::MAX, f32::min);
        assert!((lowest - (1.0 - 0.8)).abs() < 1e-5);
    }

    #[test]
    fn heightfield_bounds_include_heights_and_skirts() {
        let shape = heightfield(3, 3, |x, y| (x + y) as f32);
        let b = shape.bounds();
        assert_eq!(b.min.x, -4.0);
        assert_eq!(b.max.z, 3.0);
        assert_eq!(b.max.y, 4.0);
        let built = ShapeBounds::from_points(
            positions(&shape.build()).into_iter().map(Vec3::from_array),
        );
        assert!((b.min - built.min).length() < 1e-5 && (b.max - built.max).length() < 1e-5);
    }

    #[test]
    fn equal_heightfield_parameters_give_equal_shapes() {
        let a = heightfield(3, 3, |_, _| 0.0);
        let b = heightfield(3, 3, |_, _| 0.0);
        assert_eq!(a, b);
        assert_eq!(hash_of(&a), hash_of(&b));
        let moved = Shape::heightfield(field(3, 3, |_, _| 0.0), UVec2::new(3, 3), Vec2::new(8.0, 7.0));
        assert_ne!(a, moved);
        // Different heights are a different shape, with no key to bump.
        let raised = heightfield(3, 3, |x, y| if x == 1 && y == 1 { 0.5 } else { 0.0 });
        assert_ne!(a, raised);
        assert_ne!(hash_of(&a), hash_of(&raised));
        // The same heights in a separate allocation are the same shape.
        let again = Shape::heightfield(field(3, 3, |_, _| 0.0), UVec2::new(3, 3), Vec2::new(8.0, 6.0));
        assert_eq!(a, again);
        assert_eq!(hash_of(&a), hash_of(&again));
    }

    #[test]
    fn invalid_heightfield_builds_an_empty_mesh() {
        let one_wide = heightfield(1, 4, |_, _| 0.0);
        assert!(positions(&one_wide.build()).is_empty());
        let wrong_len = Shape::heightfield(vec![0.0; 5].into(), UVec2::new(3, 3), Vec2::splat(1.0));
        assert!(positions(&wrong_len.build()).is_empty());
        assert_eq!(wrong_len.bounds(), ShapeBounds::default());
    }
}

#[cfg(test)]
mod sweep_tests {
    use super::*;
    use bevy::mesh::{Indices, VertexAttributeValues};
    use std::collections::HashMap;
    use std::collections::hash_map::DefaultHasher;
    use std::hash::Hasher;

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

    /// A 2 wide, 0.2 tall box outline.
    fn slab() -> Vec<Vec2> {
        vec![
            Vec2::new(-1.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(1.0, 0.2),
            Vec2::new(-1.0, 0.2),
        ]
    }

    fn straight() -> Vec<Vec3> {
        vec![Vec3::ZERO, Vec3::new(6.0, 0.0, 0.0)]
    }

    fn near(a: Vec3, b: Vec3) -> bool {
        a.distance(b) < 1e-4
    }

    fn has_vertex(mesh: &Mesh, p: Vec3) -> bool {
        positions(mesh).iter().any(|v| near(*v, p))
    }

    /// Open boundary edges after welding vertices by position; 0 means closed.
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
        // A closed, consistently wound surface uses every edge once per
        // direction, so the signed count cancels out.
        edges.values().filter(|&&v| v != 0).count()
    }

    fn hash_of(s: &Shape) -> u64 {
        let mut h = DefaultHasher::new();
        s.hash(&mut h);
        h.finish()
    }

    #[test]
    fn straight_sweep_counts_and_length() {
        let shape = Shape::sweep(slab(), straight(), SweepOptions::default());
        let mesh = shape.build();
        // 4 corners all hard: 2 vertices each per ring, 2 rings, plus 2 caps of 4.
        assert_eq!(positions(&mesh).len(), 2 * 8 + 2 * 4);
        let b = shape.bounds();
        assert!((b.size() - Vec3::new(6.0, 0.2, 2.0)).length() < 1e-4, "{:?}", b.size());
        let no_caps = Shape::sweep(
            slab(),
            straight(),
            SweepOptions {
                caps: false,
                ..default()
            },
        )
        .build();
        assert_eq!(positions(&no_caps).len(), 16);
        // Caps add two triangles per cap for a quad profile.
        assert_eq!(indices(&mesh).len() - indices(&no_caps).len(), 2 * 2 * 3);
    }

    #[test]
    fn triangles_face_the_way_their_normals_point() {
        for options in [
            SweepOptions::default(),
            SweepOptions {
                closed: true,
                ..default()
            },
        ] {
            let path = if options.closed {
                vec![
                    Vec3::new(-3.0, 0.0, -3.0),
                    Vec3::new(3.0, 0.0, -3.0),
                    Vec3::new(3.0, 0.0, 3.0),
                    Vec3::new(-3.0, 0.0, 3.0),
                ]
            } else {
                vec![Vec3::ZERO, Vec3::new(4.0, 0.0, 0.0), Vec3::new(4.0, 2.0, 4.0)]
            };
            let mesh = Shape::sweep(slab(), path, options).build();
            let (p, n) = (positions(&mesh), normals(&mesh));
            for t in indices(&mesh).chunks_exact(3) {
                let (a, b, c) = (t[0] as usize, t[1] as usize, t[2] as usize);
                let face = (p[b] - p[a]).cross(p[c] - p[a]);
                if face.length() < 1e-6 {
                    continue;
                }
                let avg = n[a] + n[b] + n[c];
                assert!(face.dot(avg) > 0.0, "triangle {t:?} faces against its normals");
            }
        }
    }

    #[test]
    fn sweeps_are_watertight() {
        let open = Shape::sweep(
            slab(),
            vec![Vec3::ZERO, Vec3::new(4.0, 0.0, 0.0), Vec3::new(4.0, 0.0, 4.0)],
            SweepOptions::default(),
        )
        .build();
        assert_eq!(boundary_edges(&open), 0);
        let closed = Shape::sweep(
            slab(),
            vec![
                Vec3::new(-3.0, 0.0, -3.0),
                Vec3::new(3.0, 0.0, -3.0),
                Vec3::new(3.0, 0.0, 3.0),
                Vec3::new(-3.0, 0.0, 3.0),
            ],
            SweepOptions {
                closed: true,
                ..default()
            },
        )
        .build();
        assert_eq!(boundary_edges(&closed), 0);
        let uncapped = Shape::sweep(
            slab(),
            straight(),
            SweepOptions {
                caps: false,
                ..default()
            },
        )
        .build();
        assert_eq!(boundary_edges(&uncapped), 8, "an open tube shows both rims");
    }

    #[test]
    fn mitred_bend_keeps_the_width() {
        let mesh = Shape::sweep(
            slab(),
            vec![Vec3::ZERO, Vec3::new(4.0, 0.0, 0.0), Vec3::new(4.0, 0.0, 4.0)],
            SweepOptions::default(),
        )
        .build();
        // Outer and inner corners of the joint sit exactly one unit from both legs.
        assert!(has_vertex(&mesh, Vec3::new(5.0, 0.2, -1.0)));
        assert!(has_vertex(&mesh, Vec3::new(3.0, 0.2, 1.0)));
        assert!(has_vertex(&mesh, Vec3::new(5.0, 0.0, -1.0)));
        // Every vertex is exactly one unit from the line of one of the two legs
        // in plan view: the sides keep a constant width through the bend.
        for p in positions(&mesh) {
            let d = p.z.abs().min((p.x - 4.0).abs());
            assert!((d - 1.0).abs() < 1e-3, "vertex {p:?} is {d} from the leg lines");
        }
    }

    #[test]
    fn sharp_turn_does_not_spike() {
        let angle = 150.0_f32.to_radians();
        let path = vec![
            Vec3::ZERO,
            Vec3::new(4.0, 0.0, 0.0),
            Vec3::new(4.0, 0.0, 0.0) + Vec3::new(angle.cos(), 0.0, angle.sin()) * 4.0,
        ];
        let mesh = Shape::sweep(slab(), path.clone(), SweepOptions::default()).build();
        let to_path = |p: Vec3| {
            path.windows(2)
                .map(|w| {
                    let ab = w[1] - w[0];
                    let t = ((p - w[0]).dot(ab) / ab.length_squared()).clamp(0.0, 1.0);
                    Vec3::new(p.x, 0.0, p.z).distance(w[0] + ab * t)
                })
                .fold(f32::MAX, f32::min)
        };
        // The mitre tip is the farthest point from the path: 1 / cos(75 deg) ~ 3.9
        // half-widths, never beyond the clamp of 4.
        let farthest = positions(&mesh).iter().map(|p| to_path(*p)).fold(0.0, f32::max);
        assert!(farthest > 3.0, "the sharp joint should widen, got {farthest}");
        assert!(farthest <= 4.0 + 1e-3, "mitre grew to {farthest}");
        assert!(positions(&mesh).iter().all(|p| p.is_finite()));
    }

    #[test]
    fn closed_loop_has_no_seam_gap() {
        let path: Vec<Vec3> = (0..8)
            .map(|i| {
                let a = i as f32 / 8.0 * std::f32::consts::TAU;
                Vec3::new(a.cos() * 5.0, 0.0, a.sin() * 5.0)
            })
            .collect();
        let mesh = Shape::sweep(
            slab(),
            path,
            SweepOptions {
                closed: true,
                caps: true,
                ..default()
            },
        )
        .build();
        // No caps on a closed sweep: 8 rings of 8 vertices.
        assert_eq!(positions(&mesh).len(), 8 * 8);
        assert_eq!(boundary_edges(&mesh), 0);
        // A circle sweep is symmetric: the profile at ring 0 and ring 4 mirror.
        let b = Shape::sweep(
            slab(),
            (0..8)
                .map(|i| {
                    let a = i as f32 / 8.0 * std::f32::consts::TAU;
                    Vec3::new(a.cos() * 5.0, 0.0, a.sin() * 5.0)
                })
                .collect(),
            SweepOptions {
                closed: true,
                ..default()
            },
        )
        .bounds();
        assert!((b.size().y - 0.2).abs() < 1e-4, "frames drifted: {:?}", b.size());
    }

    #[test]
    fn closed_loop_with_a_tilting_path_still_welds() {
        // A loop that leaves the horizontal plane accumulates transport twist.
        let path: Vec<Vec3> = (0..12)
            .map(|i| {
                let a = i as f32 / 12.0 * std::f32::consts::TAU;
                Vec3::new(a.cos() * 5.0, (a * 2.0).sin() * 2.0, a.sin() * 5.0)
            })
            .collect();
        let mesh = Shape::sweep(
            slab(),
            path,
            SweepOptions {
                closed: true,
                ..default()
            },
        )
        .build();
        assert_eq!(boundary_edges(&mesh), 0);
        assert!(positions(&mesh).iter().all(|p| p.is_finite()));
    }

    #[test]
    fn twist_rotates_the_end_profile() {
        let mesh = Shape::sweep(
            slab(),
            straight(),
            SweepOptions {
                twist: 0.25,
                caps: false,
                ..default()
            },
        )
        .build();
        let end: Vec<Vec3> = positions(&mesh)
            .into_iter()
            .filter(|p| (p.x - 6.0).abs() < 1e-4)
            .collect();
        assert!(!end.is_empty());
        let z = end.iter().map(|p| p.z.abs()).fold(0.0, f32::max);
        let y = end.iter().map(|p| p.y.abs()).fold(0.0, f32::max);
        // A quarter turn swaps the wide axis (z) for the tall one (y).
        assert!(z < 0.25, "z extent {z}");
        assert!(y > 0.9, "y extent {y}");
    }

    #[test]
    fn scale_along_scales_the_profile() {
        let options = SweepOptions {
            caps: false,
            ..default()
        }
        .scale_with(2, |t| Vec2::splat(1.0 + t));
        let mesh = Shape::sweep(slab(), straight(), options).build();
        let width_at = |x: f32| {
            positions(&mesh)
                .iter()
                .filter(|p| (p.x - x).abs() < 1e-4)
                .map(|p| p.z.abs())
                .fold(0.0, f32::max)
        };
        assert!((width_at(0.0) - 1.0).abs() < 1e-4);
        assert!((width_at(6.0) - 2.0).abs() < 1e-4);
    }

    #[test]
    fn tint_by_length_writes_vertex_colours() {
        let options = SweepOptions {
            tint_by_length: Some(vec![(0.0, Color::BLACK), (1.0, Color::WHITE)]),
            ..default()
        };
        let mesh = Shape::sweep(slab(), straight(), options).build();
        let Some(VertexAttributeValues::Float32x4(colors)) =
            mesh.attribute(Mesh::ATTRIBUTE_COLOR)
        else {
            panic!("tinted sweep has no vertex colours");
        };
        let p = positions(&mesh);
        let at = |x: f32| {
            let i = (0..p.len()).find(|&i| (p[i].x - x).abs() < 1e-4).unwrap();
            colors[i]
        };
        assert!(at(0.0)[0] < 0.01);
        assert!(at(6.0)[0] > 0.99);
        let mid = at(3.0)[0];
        assert!((0.1..0.9).contains(&mid), "mid tint {mid}");
        // Untinted sweeps carry no colour attribute.
        let plain = Shape::sweep(slab(), straight(), SweepOptions::default()).build();
        assert!(plain.attribute(Mesh::ATTRIBUTE_COLOR).is_none());
    }

    #[test]
    fn rounded_profiles_are_smooth_and_boxes_are_crisp() {
        let circle: Vec<Vec2> = (0..12)
            .map(|i| {
                let a = i as f32 / 12.0 * std::f32::consts::TAU;
                Vec2::new(a.cos(), a.sin()) * 0.5
            })
            .collect();
        let pipe = Shape::sweep(
            circle,
            straight(),
            SweepOptions {
                caps: false,
                ..default()
            },
        )
        .build();
        // One vertex per profile point per ring, plus the u seam at the first.
        assert_eq!(positions(&pipe).len(), 2 * 13);
        let boxy = Shape::sweep(slab(), straight(), SweepOptions { caps: false, ..default() }).build();
        assert_eq!(positions(&boxy).len(), 2 * 8);
    }

    #[test]
    fn degenerate_input_gives_an_empty_mesh() {
        let one_point = Shape::sweep(slab(), vec![Vec3::ZERO], SweepOptions::default());
        assert!(positions(&one_point.build()).is_empty());
        let two_profile_points = Shape::sweep(
            vec![Vec2::ZERO, Vec2::X],
            straight(),
            SweepOptions::default(),
        );
        assert!(positions(&two_profile_points.build()).is_empty());
        let closed_two = Shape::sweep(
            slab(),
            straight(),
            SweepOptions {
                closed: true,
                ..default()
            },
        );
        assert!(positions(&closed_two.build()).is_empty());
    }

    #[test]
    fn repeated_path_points_are_dropped() {
        let clean = Shape::sweep(slab(), straight(), SweepOptions::default()).build();
        let repeated = Shape::sweep(
            slab(),
            vec![Vec3::ZERO, Vec3::ZERO, Vec3::new(6.0, 0.0, 0.0), Vec3::new(6.0, 0.0, 0.0)],
            SweepOptions::default(),
        )
        .build();
        assert_eq!(positions(&repeated), positions(&clean));
    }

    #[test]
    fn clockwise_profiles_are_rewound() {
        let mut cw = slab();
        cw.reverse();
        let a = Shape::sweep(slab(), straight(), SweepOptions::default()).build();
        let b = Shape::sweep(cw, straight(), SweepOptions::default()).build();
        assert_eq!(positions(&a).len(), positions(&b).len());
        let (p, n) = (positions(&b), normals(&b));
        for t in indices(&b).chunks_exact(3) {
            let (i, j, k) = (t[0] as usize, t[1] as usize, t[2] as usize);
            let face = (p[j] - p[i]).cross(p[k] - p[i]);
            assert!(face.dot(n[i] + n[j] + n[k]) > 0.0);
        }
    }

    #[test]
    fn up_hint_orients_the_profile() {
        let flat = Shape::sweep(slab(), straight(), SweepOptions::default()).bounds();
        let sideways = Shape::sweep(
            slab(),
            straight(),
            SweepOptions {
                up: Vec3::Z,
                ..default()
            },
        )
        .bounds();
        assert!((flat.size().y - 0.2).abs() < 1e-4);
        assert!((sideways.size().z - 0.2).abs() < 1e-4);
        // A path along the up hint still gets a valid frame.
        let vertical = Shape::sweep(
            slab(),
            vec![Vec3::ZERO, Vec3::new(0.0, 5.0, 0.0)],
            SweepOptions::default(),
        );
        assert!(positions(&vertical.build()).iter().all(|p| p.is_finite()));
    }

    #[test]
    fn equal_sweeps_are_equal_and_hash_alike() {
        let a = Shape::sweep(slab(), straight(), SweepOptions::default());
        let b = Shape::sweep(slab(), straight(), SweepOptions::default());
        assert_eq!(a, b);
        assert_eq!(hash_of(&a), hash_of(&b));
        let twisted = Shape::sweep(
            slab(),
            straight(),
            SweepOptions {
                twist: 0.5,
                ..default()
            },
        );
        assert_ne!(a, twisted);
        let longer = Shape::sweep(
            slab(),
            vec![Vec3::ZERO, Vec3::new(7.0, 0.0, 0.0)],
            SweepOptions::default(),
        );
        assert_ne!(a, longer);
        assert_eq!(a.lerp(&longer, 0.2), a);
        assert_eq!(a.lerp(&longer, 0.8), longer);
    }

    fn default<T: Default>() -> T {
        T::default()
    }

    fn extent_y(mesh: &Mesh, keep: impl Fn(Vec3) -> bool) -> f32 {
        let ys: Vec<f32> = positions(mesh).into_iter().filter(|p| keep(*p)).map(|p| p.y).collect();
        ys.iter().cloned().fold(f32::MIN, f32::max) - ys.iter().cloned().fold(f32::MAX, f32::min)
    }

    #[test]
    fn a_constant_roll_turns_the_profile_onto_its_side() {
        let mesh = Shape::sweep(
            slab(),
            straight(),
            SweepOptions::default().with_roll_along(vec![(0.0, std::f32::consts::FRAC_PI_2), (1.0, std::f32::consts::FRAC_PI_2)]),
        )
        .build();
        // The 2 wide, 0.2 tall slab now stands 2 tall and 0.2 wide.
        let size = ShapeBounds::from_points(positions(&mesh)).size();
        assert!((size.y - 2.0).abs() < 1e-4 && (size.z - 0.2).abs() < 1e-4, "{size:?}");
    }

    #[test]
    fn roll_follows_its_keyframes_along_the_path() {
        let mesh = Shape::sweep(
            slab(),
            straight(),
            SweepOptions::default().with_roll_along(vec![(0.0, 0.0), (1.0, std::f32::consts::FRAC_PI_2)]),
        )
        .build();
        assert!((extent_y(&mesh, |p| p.x < 1e-4) - 0.2).abs() < 1e-4);
        assert!((extent_y(&mesh, |p| p.x > 6.0 - 1e-4) - 2.0).abs() < 1e-4);
    }

    #[test]
    fn roll_with_samples_a_closure_and_roll_is_part_of_the_identity() {
        let o = SweepOptions::default().roll_with(5, |r| r * 2.0);
        assert_eq!(o.roll_along.as_ref().unwrap().len(), 5);
        assert_eq!(o.roll_along.as_ref().unwrap()[4], (1.0, 2.0));
        let a = Shape::sweep(slab(), straight(), o.clone());
        let b = Shape::sweep(slab(), straight(), o.clone().with_roll_along(vec![(0.0, 0.0), (1.0, 1.0)]));
        assert_eq!(a, Shape::sweep(slab(), straight(), o));
        assert_ne!(a, b);
        assert_ne!(hash_of(&a), hash_of(&b));
    }

    fn straight_frames(bank_end: f32) -> Vec<SweepFrame> {
        // `right x up` points along +X, like the frames the sweep derives.
        let end_up = Vec3::new(0.0, bank_end.cos(), bank_end.sin());
        let end_right = end_up.cross(Vec3::X).normalize();
        vec![
            SweepFrame::new(Vec3::ZERO, -Vec3::Z, Vec3::Y),
            SweepFrame::new(Vec3::new(6.0, 0.0, 0.0), end_right, end_up),
        ]
    }

    #[test]
    fn frames_equal_to_the_derived_ones_give_the_same_mesh() {
        let derived = Shape::sweep(slab(), straight(), SweepOptions::default()).build();
        let given = Shape::sweep_frames(slab(), &straight_frames(0.0), SweepOptions::default()).build();
        let (a, b) = (positions(&derived), positions(&given));
        assert_eq!(a.len(), b.len());
        for (a, b) in a.iter().zip(&b) {
            assert!(near(*a, *b), "{a:?} vs {b:?}");
        }
    }

    #[test]
    fn caller_frames_bank_the_road_and_scale_it() {
        let mut frames = straight_frames(0.5);
        frames[1] = frames[1].with_scale(Vec2::new(2.0, 1.0));
        let mesh = Shape::sweep_frames(slab(), &frames, SweepOptions::default()).build();
        // The start ring is flat; the end ring is banked by 0.5 rad and twice as wide.
        assert!((extent_y(&mesh, |p| p.x < 1e-4) - 0.2).abs() < 1e-4);
        let banked = extent_y(&mesh, |p| p.x > 6.0 - 1e-4);
        assert!((banked - (4.0 * 0.5_f32.sin() + 0.2 * 0.5_f32.cos())).abs() < 1e-3, "{banked}");
        assert_eq!(boundary_edges(&mesh), 0);
    }

    #[test]
    fn frames_are_part_of_the_identity() {
        let a = Shape::sweep_frames(slab(), &straight_frames(0.0), SweepOptions::default());
        let b = Shape::sweep_frames(slab(), &straight_frames(0.1), SweepOptions::default());
        let plain = Shape::sweep(slab(), straight(), SweepOptions::default());
        assert_eq!(a, Shape::sweep_frames(slab(), &straight_frames(0.0), SweepOptions::default()));
        assert_ne!(a, b);
        assert_ne!(hash_of(&a), hash_of(&b));
        assert_ne!(a, plain);
    }

    #[test]
    fn a_left_handed_frame_does_not_turn_the_mesh_inside_out() {
        // `right x up` points along -X here: against the path.
        let frames = [
            SweepFrame::new(Vec3::ZERO, Vec3::Z, Vec3::Y),
            SweepFrame::new(Vec3::new(6.0, 0.0, 0.0), Vec3::Z, Vec3::Y),
        ];
        let mesh = Shape::sweep_frames(slab(), &frames, SweepOptions::default()).build();
        assert!(!positions(&mesh).is_empty());
        assert_eq!(boundary_edges(&mesh), 0);
        let (p, n) = (positions(&mesh), normals(&mesh));
        for t in indices(&mesh).chunks_exact(3) {
            let (a, b, c) = (t[0] as usize, t[1] as usize, t[2] as usize);
            let face = (p[b] - p[a]).cross(p[c] - p[a]);
            if face.length() > 1e-6 {
                assert!(face.dot(n[a] + n[b] + n[c]) > 0.0);
            }
        }
        // `up` is kept, so the slab still sits on top of the path.
        assert!(extent_y(&mesh, |_| true) > 0.19 && positions(&mesh).iter().all(|p| p.y > -1e-4));
    }

    fn square_loop() -> Vec<Vec3> {
        vec![
            Vec3::new(-3.0, 0.0, -3.0),
            Vec3::new(3.0, 0.0, -3.0),
            Vec3::new(3.0, 0.0, 3.0),
            Vec3::new(-3.0, 0.0, 3.0),
        ]
    }

    #[test]
    fn a_closed_sweep_never_shows_a_seam() {
        let plain = positions(&Shape::sweep(slab(), square_loop(), SweepOptions::default().with_closed(true)).build());
        // A twist that is not whole turns is rounded to the nearest turn.
        let twisted = Shape::sweep(slab(), square_loop(), SweepOptions::default().with_closed(true).with_twist(0.4));
        let twisted = positions(&twisted.build());
        assert_eq!(plain.len(), twisted.len());
        assert!(plain.iter().zip(&twisted).all(|(a, b)| near(*a, *b)));
        // Roll that does not come back is spread over the loop, so a roll from
        // 0 to 0.3 rad across the loop is no roll at all.
        let rolled = Shape::sweep(
            slab(),
            square_loop(),
            SweepOptions::default().with_closed(true).with_roll_along(vec![(0.0, 0.0), (1.0, 0.3)]),
        );
        // (Rolled sweeps get extra rings, so look at the profile, not the vertex list.)
        let rolled = rolled.build();
        assert!((extent_y(&rolled, |_| true) - 0.2).abs() < 1e-4);
        // Whole turns still twist.
        let one_turn = Shape::sweep(slab(), square_loop(), SweepOptions::default().with_closed(true).with_twist(1.0));
        let one_turn = one_turn.build();
        assert_eq!(boundary_edges(&one_turn), 0);
        assert!(!positions(&one_turn).iter().zip(&plain).all(|(a, b)| near(*a, *b)));
    }
}

