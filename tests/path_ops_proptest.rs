//! Headless property-based and differential-oracle verification for `path_ops`.
//!
//! All geometric oracles in this file (winding-number point-in-polygon,
//! segment-intersection checks, point-to-polyline distance, Bezier evaluation,
//! and triangulated mesh area) are implemented independently of `i_overlay`.

#![cfg(feature = "path-ops")]

use std::f32::consts::TAU;

use bevy::app::App;
use bevy::asset::Assets;
use bevy::math::Vec2;
use bevy::mesh::{Indices, Mesh, VertexAttributeValues};
use bevy_gradmesh::path_ops::{
    BoolOp, FillRule, LineCap, LineJoin, OffsetOptions, Path2d, PathOpError, Polygon2d,
    StrokeOptions, boolean_paths, boolean_polygons, expand_stroke, normalize_path, offset_path,
    offset_polygons, stroke_to_mesh,
};
use bevy_gradmesh::{Dash2d, GradMeshPlugin, SdfHatch, SdfMaterial2d, SdfUnits, ShapeDetail};
use proptest::prelude::*;

// ============================================================================
// Independent Geometric Oracle Primitives (zero dependency on i_overlay)
// ============================================================================

fn signed_area_f64(ring: &[Vec2]) -> f64 {
    if ring.len() < 3 {
        return 0.0;
    }
    let n = ring.len();
    let mut sum = 0.0_f64;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        sum += f64::from(a.x) * f64::from(b.y) - f64::from(b.x) * f64::from(a.y);
    }
    0.5 * sum
}

fn total_area(polys: &[Polygon2d]) -> f64 {
    polys
        .iter()
        .map(|p| {
            let outer = signed_area_f64(&p.outer);
            let holes: f64 = p.holes.iter().map(|h| signed_area_f64(h)).sum();
            outer + holes
        })
        .sum()
}

/// Exact Dan Sunday winding-number evaluation in `f64`.
fn winding_number(ring: &[Vec2], p: Vec2) -> i32 {
    let n = ring.len();
    if n < 3 {
        return 0;
    }
    let px = f64::from(p.x);
    let py = f64::from(p.y);
    let mut wn = 0_i32;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        let ax = f64::from(a.x);
        let ay = f64::from(a.y);
        let bx = f64::from(b.x);
        let by = f64::from(b.y);
        if ay <= py {
            if by > py && is_left(ax, ay, bx, by, px, py) > 0.0 {
                wn += 1;
            }
        } else if by <= py && is_left(ax, ay, bx, by, px, py) < 0.0 {
            wn -= 1;
        }
    }
    wn
}

fn is_left(ax: f64, ay: f64, bx: f64, by: f64, px: f64, py: f64) -> f64 {
    (bx - ax) * (py - ay) - (px - ax) * (by - ay)
}

fn contains_polygon(poly: &Polygon2d, p: Vec2) -> bool {
    if winding_number(&poly.outer, p) == 0 {
        return false;
    }
    for hole in &poly.holes {
        if winding_number(hole, p) != 0 {
            return false;
        }
    }
    true
}

fn contains_polygons_count(polys: &[Polygon2d], p: Vec2) -> usize {
    polys.iter().filter(|poly| contains_polygon(poly, p)).count()
}

fn contains_rings(rings: &[Vec<Vec2>], p: Vec2, fill_rule: FillRule) -> bool {
    let wn: i32 = rings.iter().map(|r| winding_number(r, p)).sum();
    match fill_rule {
        FillRule::NonZero => wn != 0,
        FillRule::EvenOdd => wn.rem_euclid(2) == 1,
    }
}

fn dist_point_to_segment(p: Vec2, a: Vec2, b: Vec2) -> f64 {
    let px = f64::from(p.x);
    let py = f64::from(p.y);
    let ax = f64::from(a.x);
    let ay = f64::from(a.y);
    let bx = f64::from(b.x);
    let by = f64::from(b.y);
    let dx = bx - ax;
    let dy = by - ay;
    let len_sq = dx * dx + dy * dy;
    if len_sq <= 1e-24 {
        return ((px - ax).powi(2) + (py - ay).powi(2)).sqrt();
    }
    let t = (((px - ax) * dx + (py - ay) * dy) / len_sq).clamp(0.0, 1.0);
    let qx = ax + t * dx;
    let qy = ay + t * dy;
    ((px - qx).powi(2) + (py - qy).powi(2)).sqrt()
}

fn dist_to_polyline(p: Vec2, pts: &[Vec2], closed: bool) -> f64 {
    if pts.is_empty() {
        return f64::INFINITY;
    }
    if pts.len() == 1 {
        return dist_point_to_segment(p, pts[0], pts[0]);
    }
    let segs = if closed { pts.len() } else { pts.len() - 1 };
    let mut best = f64::INFINITY;
    for i in 0..segs {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        best = best.min(dist_point_to_segment(p, a, b));
    }
    best
}

fn min_dist_to_polygons(p: Vec2, polys: &[Polygon2d]) -> f64 {
    let mut best = f64::INFINITY;
    for poly in polys {
        best = best.min(dist_to_polyline(p, &poly.outer, true));
        for hole in &poly.holes {
            best = best.min(dist_to_polyline(p, hole, true));
        }
    }
    best
}

fn min_dist_to_rings(p: Vec2, rings: &[Vec<Vec2>]) -> f64 {
    rings
        .iter()
        .map(|r| dist_to_polyline(p, r, true))
        .fold(f64::INFINITY, f64::min)
}

/// Strict interior crossing test between open segments `(a1, a2)` and `(b1, b2)`.
fn segments_properly_cross(a1: Vec2, a2: Vec2, b1: Vec2, b2: Vec2) -> bool {
    let eps = 1e-9_f64;
    let o1 = is_left(
        f64::from(a1.x),
        f64::from(a1.y),
        f64::from(a2.x),
        f64::from(a2.y),
        f64::from(b1.x),
        f64::from(b1.y),
    );
    let o2 = is_left(
        f64::from(a1.x),
        f64::from(a1.y),
        f64::from(a2.x),
        f64::from(a2.y),
        f64::from(b2.x),
        f64::from(b2.y),
    );
    let o3 = is_left(
        f64::from(b1.x),
        f64::from(b1.y),
        f64::from(b2.x),
        f64::from(b2.y),
        f64::from(a1.x),
        f64::from(a1.y),
    );
    let o4 = is_left(
        f64::from(b1.x),
        f64::from(b1.y),
        f64::from(b2.x),
        f64::from(b2.y),
        f64::from(a2.x),
        f64::from(a2.y),
    );
    ((o1 > eps && o2 < -eps) || (o1 < -eps && o2 > eps))
        && ((o3 > eps && o4 < -eps) || (o3 < -eps && o4 > eps))
}

fn ring_has_proper_self_intersection(ring: &[Vec2]) -> bool {
    let n = ring.len();
    if n < 4 {
        return false;
    }
    for i in 0..n {
        let a1 = ring[i];
        let a2 = ring[(i + 1) % n];
        for j in (i + 2)..n {
            if i == 0 && j == n - 1 {
                continue;
            }
            let b1 = ring[j];
            let b2 = ring[(j + 1) % n];
            if segments_properly_cross(a1, a2, b1, b2) {
                return true;
            }
        }
    }
    false
}

/// Deterministic 2D Halton low-discrepancy sequence across `[lo, hi]`.
fn halton_points(lo: Vec2, hi: Vec2, count: usize) -> Vec<Vec2> {
    fn radical_inverse(mut i: usize, base: usize) -> f32 {
        let mut f = 1.0_f64;
        let mut r = 0.0_f64;
        let b = base as f64;
        while i > 0 {
            f /= b;
            r += f * (i % base) as f64;
            i /= base;
        }
        r as f32
    }
    let size = (hi - lo).max(Vec2::splat(1e-3));
    (1..=count)
        .map(|i| Vec2::new(lo.x + radical_inverse(i, 2) * size.x, lo.y + radical_inverse(i, 3) * size.y))
        .collect()
}

fn bounds_of_polygons(polys: &[Polygon2d]) -> Option<(Vec2, Vec2)> {
    let mut lo = Vec2::splat(f32::INFINITY);
    let mut hi = Vec2::splat(f32::NEG_INFINITY);
    let mut any = false;
    for poly in polys {
        for &p in &poly.outer {
            lo = lo.min(p);
            hi = hi.max(p);
            any = true;
        }
    }
    any.then_some((lo, hi))
}

/// Hard-Core Structural & Topological Invariants (I1..I4).
fn check_polygon_invariants(polys: &[Polygon2d]) -> Result<(), String> {
    for (pi, poly) in polys.iter().enumerate() {
        check_ring_invariants(&poly.outer, true, &format!("poly[{pi}].outer"))?;
        for (hi, hole) in poly.holes.iter().enumerate() {
            check_ring_invariants(hole, false, &format!("poly[{pi}].hole[{hi}]"))?;
            // Every hole must lie inside its parent outer ring (test interior sample points).
            if let Some(probe) = interior_probe_point(hole) {
                if winding_number(&poly.outer, probe) == 0 {
                    return Err(format!("poly[{pi}].hole[{hi}] probe {probe:?} lies outside outer ring"));
                }
            }
        }
        // Sibling holes must be disjoint.
        for hi in 0..poly.holes.len() {
            if let Some(probe) = interior_probe_point(&poly.holes[hi]) {
                for hj in 0..poly.holes.len() {
                    if hi != hj && winding_number(&poly.holes[hj], probe) != 0 {
                        return Err(format!("poly[{pi}].hole[{hi}] overlaps sibling hole[{hj}]"));
                    }
                }
            }
        }
    }
    // Distinct polygons must have disjoint interiors.
    for i in 0..polys.len() {
        if let Some(probe) = interior_probe_point(&polys[i].outer) {
            if contains_polygon(&polys[i], probe) {
                for j in 0..polys.len() {
                    if i != j && contains_polygon(&polys[j], probe) {
                        return Err(format!("poly[{i}] interior probe {probe:?} also inside poly[{j}]"));
                    }
                }
            }
        }
    }
    Ok(())
}

fn check_ring_invariants(ring: &[Vec2], expect_ccw: bool, label: &str) -> Result<(), String> {
    if ring.len() < 3 {
        return Err(format!("{label}: fewer than 3 vertices ({})", ring.len()));
    }
    for (i, &p) in ring.iter().enumerate() {
        if !p.is_finite() {
            return Err(format!("{label}[{i}]: non-finite vertex {p:?}"));
        }
        let next = ring[(i + 1) % ring.len()];
        if p.distance_squared(next) <= 1e-12 {
            return Err(format!("{label}[{i}]: duplicate consecutive vertex {p:?}"));
        }
    }
    let area = signed_area_f64(ring);
    if area.abs() <= 1e-9 {
        return Err(format!("{label}: degenerate area {area}"));
    }
    if expect_ccw && area <= 0.0 {
        return Err(format!("{label}: expected CCW (area > 0), got {area}"));
    }
    if !expect_ccw && area >= 0.0 {
        return Err(format!("{label}: expected CW (area < 0), got {area}"));
    }
    if ring_has_proper_self_intersection(ring) {
        return Err(format!("{label}: ring has proper self-intersection"));
    }
    Ok(())
}

/// Finds a point strictly inside `ring` by probing inward along edge normals.
fn interior_probe_point(ring: &[Vec2]) -> Option<Vec2> {
    let n = ring.len();
    if n < 3 {
        return None;
    }
    let ccw = signed_area_f64(ring) > 0.0;
    let sign = if ccw { 1.0_f32 } else { -1.0_f32 };
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        let edge = b - a;
        let len = edge.length();
        if len < 1e-5 {
            continue;
        }
        let mid = (a + b) * 0.5;
        let inward = Vec2::new(-edge.y, edge.x) * (sign / len);
        for scale in [1e-2_f32, 1e-3, 1e-4, 1e-5] {
            let candidate = mid + inward * (len * scale).min(0.1);
            if winding_number(ring, candidate) != 0 && dist_to_polyline(candidate, ring, true) > 1e-6
            {
                return Some(candidate);
            }
        }
    }
    None
}

// ============================================================================
// Proptest Generators (Continuous, Holed, Lattice-Degenerate, Bezier)
// ============================================================================

fn arb_star_polygon() -> impl Strategy<Value = Polygon2d> {
    (
        -5.0_f32..5.0,
        -5.0_f32..5.0,
        1.0_f32..4.0,
        prop::collection::vec(0.35_f32..1.0, 4..12),
    )
        .prop_map(|(cx, cy, base_r, radii)| {
            let n = radii.len();
            let center = Vec2::new(cx, cy);
            let outer = radii
                .into_iter()
                .enumerate()
                .map(|(i, r)| {
                    let angle = TAU * (i as f32) / (n as f32);
                    center + Vec2::new(angle.cos(), angle.sin()) * (base_r * r)
                })
                .collect();
            Polygon2d::new(outer)
        })
}

fn arb_holed_polygon() -> impl Strategy<Value = Polygon2d> {
    (-4.0_f32..4.0, -4.0_f32..4.0, 2.0_f32..4.0, 0.25_f32..0.55).prop_map(
        |(cx, cy, r_out, hole_frac)| {
            let center = Vec2::new(cx, cy);
            let r_in = r_out * hole_frac;
            let outer = vec![
                center + Vec2::new(-r_out, -r_out),
                center + Vec2::new(r_out, -r_out),
                center + Vec2::new(r_out, r_out),
                center + Vec2::new(-r_out, r_out),
            ];
            let hole = vec![
                center + Vec2::new(-r_in, -r_in),
                center + Vec2::new(-r_in, r_in),
                center + Vec2::new(r_in, r_in),
                center + Vec2::new(r_in, -r_in),
            ];
            Polygon2d::with_holes(outer, vec![hole])
        },
    )
}

/// Adversarial small-integer lattice polygons (`-4..=4`) forcing collinear
/// overlaps, shared corners, T-junctions, and figure-8 self-intersections.
fn arb_lattice_polygons() -> impl Strategy<Value = Vec<Polygon2d>> {
    prop::collection::vec((-4_i32..=4, -4_i32..=4), 3..8).prop_map(|coords| {
        let pts: Vec<Vec2> = coords
            .into_iter()
            .map(|(x, y)| Vec2::new(x as f32, y as f32))
            .collect();
        let path = Path2d::from_points(&pts, true);
        normalize_path(&path, FillRule::EvenOdd, 0.01).unwrap_or_default()
    })
}

fn arb_cubic_bezier_loop() -> impl Strategy<Value = Path2d> {
    (
        -3.0_f32..3.0,
        -3.0_f32..3.0,
        1.2_f32..3.5,
        prop::collection::vec((0.5_f32..1.2, -0.8_f32..0.8), 3..6),
    )
        .prop_map(|(cx, cy, scale, specs)| {
            let n = specs.len();
            let center = Vec2::new(cx, cy);
            let anchors: Vec<Vec2> = specs
                .iter()
                .enumerate()
                .map(|(i, &(r, _))| {
                    let a = TAU * (i as f32) / (n as f32);
                    center + Vec2::new(a.cos(), a.sin()) * (scale * r)
                })
                .collect();
            let mut path = Path2d::new();
            path.move_to(anchors[0]);
            for i in 0..n {
                let p0 = anchors[i];
                let p3 = anchors[(i + 1) % n];
                let tangent_bias = specs[i].1;
                let dir = p3 - p0;
                let perp = Vec2::new(-dir.y, dir.x);
                let c1 = p0.lerp(p3, 0.33) + perp * (0.35 * tangent_bias);
                let c2 = p0.lerp(p3, 0.67) - perp * (0.35 * tangent_bias);
                path.cubic_to(c1, c2, p3);
            }
            path.close();
            path
        })
}

fn arb_open_polyline() -> impl Strategy<Value = Vec<Vec2>> {
    prop::collection::vec((-5.0_f32..5.0, -5.0_f32..5.0), 2..7)
        .prop_map(|v| v.into_iter().map(|(x, y)| Vec2::new(x, y)).collect())
}

// ============================================================================
// Proptest Verification Suites (I1..I8)
// ============================================================================

fn verify_boolean_suite(a: &[Polygon2d], b: &[Polygon2d], fill_rule: FillRule) -> Result<(), TestCaseError> {
    let union = boolean_polygons(a, b, BoolOp::Union, fill_rule).unwrap();
    let inter = boolean_polygons(a, b, BoolOp::Intersect, fill_rule).unwrap();
    let sub_ab = boolean_polygons(a, b, BoolOp::Subtract, fill_rule).unwrap();
    let sub_ba = boolean_polygons(b, a, BoolOp::Subtract, fill_rule).unwrap();
    let xor = boolean_polygons(a, b, BoolOp::Xor, fill_rule).unwrap();
    let div = boolean_polygons(a, b, BoolOp::Divide, fill_rule).unwrap();

    // I1..I4 structural and topological invariants on every result.
    for (name, res) in [
        ("Union", &union),
        ("Intersect", &inter),
        ("Subtract(A,B)", &sub_ab),
        ("Subtract(B,A)", &sub_ba),
        ("Xor", &xor),
        ("Divide", &div),
    ] {
        if let Err(e) = check_polygon_invariants(res) {
            return Err(TestCaseError::fail(format!("{name} invariant violation: {e}")));
        }
    }

    // I6 measure-theoretic conservation laws.
    let area_a = total_area(a);
    let area_b = total_area(b);
    let area_u = total_area(&union);
    let area_i = total_area(&inter);
    let area_sab = total_area(&sub_ab);
    let area_sba = total_area(&sub_ba);
    let area_x = total_area(&xor);
    let area_d = total_area(&div);
    let scale = (area_a + area_b).max(1.0);
    let eps = 1e-3 * scale;

    prop_assert!(
        ((area_u + area_i) - (area_a + area_b)).abs() <= eps,
        "inclusion-exclusion failed: U={area_u} I={area_i} A={area_a} B={area_b}"
    );
    prop_assert!(
        ((area_sab + area_i) - area_a).abs() <= eps,
        "A\\B + A∩B != A: sub={area_sab} inter={area_i} A={area_a}"
    );
    prop_assert!(
        ((area_sab + area_sba) - area_x).abs() <= eps,
        "Xor != (A\\B)+(B\\A): xor={area_x} sab={area_sab} sba={area_sba}"
    );
    prop_assert!(
        (area_d - area_u).abs() <= eps,
        "Divide area != Union area: div={area_d} union={area_u}"
    );

    // Commutativity and double-difference algebraic laws.
    let union_ba = boolean_polygons(b, a, BoolOp::Union, fill_rule).unwrap();
    let sym_u = boolean_polygons(&union, &union_ba, BoolOp::Xor, fill_rule).unwrap();
    prop_assert!(total_area(&sym_u) <= eps, "Union not commutative: sym_diff={}", total_area(&sym_u));

    let double_sub = boolean_polygons(a, &sub_ab, BoolOp::Subtract, fill_rule).unwrap();
    let sym_ds = boolean_polygons(&double_sub, &inter, BoolOp::Xor, fill_rule).unwrap();
    prop_assert!(
        total_area(&sym_ds) <= eps,
        "A \\ (A \\ B) != A ∩ B: sym_diff={}",
        total_area(&sym_ds)
    );

    // Independent Point-Membership Differential Oracle (128 Halton samples).
    let mut all_in = Vec::with_capacity(a.len() + b.len());
    all_in.extend_from_slice(a);
    all_in.extend_from_slice(b);
    if let Some((lo, hi)) = bounds_of_polygons(&all_in) {
        let pad = Vec2::splat(0.5);
        let samples = halton_points(lo - pad, hi + pad, 128);
        let boundary_margin = 2e-3_f64;
        for q in samples {
            if min_dist_to_polygons(q, &all_in) < boundary_margin {
                continue;
            }
            let in_a = contains_polygons_count(a, q) > 0;
            let in_b = contains_polygons_count(b, q) > 0;

            prop_assert_eq!(
                contains_polygons_count(&union, q) > 0,
                in_a || in_b,
                "Union point oracle mismatch at {:?}",
                q
            );
            prop_assert_eq!(
                contains_polygons_count(&inter, q) > 0,
                in_a && in_b,
                "Intersect point oracle mismatch at {:?}",
                q
            );
            prop_assert_eq!(
                contains_polygons_count(&sub_ab, q) > 0,
                in_a && !in_b,
                "Subtract point oracle mismatch at {:?}",
                q
            );
            prop_assert_eq!(
                contains_polygons_count(&xor, q) > 0,
                in_a ^ in_b,
                "Xor point oracle mismatch at {:?}",
                q
            );
            let div_hits = contains_polygons_count(&div, q);
            let expected_div = usize::from(in_a || in_b);
            prop_assert_eq!(
                div_hits,
                expected_div,
                "Divide partition oracle mismatch at {:?}: hits={}, expected={}",
                q,
                div_hits,
                expected_div
            );
        }
    }
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn prop_boolean_algebra_and_point_oracle_continuous(
        a in prop_oneof![arb_star_polygon(), arb_holed_polygon()],
        b in prop_oneof![arb_star_polygon(), arb_holed_polygon()],
    ) {
        verify_boolean_suite(&[a.clone()], &[b], FillRule::NonZero)?;

        // Idempotence and annihilation on A.
        let aa_u = boolean_polygons(&[a.clone()], &[a.clone()], BoolOp::Union, FillRule::NonZero).unwrap();
        let aa_sub = boolean_polygons(&[a.clone()], &[a.clone()], BoolOp::Subtract, FillRule::NonZero).unwrap();
        let aa_xor = boolean_polygons(&[a.clone()], &[a.clone()], BoolOp::Xor, FillRule::NonZero).unwrap();
        prop_assert!((total_area(&aa_u) - total_area(&[a])).abs() <= 1e-3);
        prop_assert!(aa_sub.is_empty(), "A \\ A should be empty");
        prop_assert!(aa_xor.is_empty(), "A xor A should be empty");
    }

    #[test]
    fn prop_boolean_lattice_degeneracies(
        a in arb_lattice_polygons(),
        b in arb_lattice_polygons(),
    ) {
        verify_boolean_suite(&a, &b, FillRule::EvenOdd)?;
    }

    #[test]
    fn prop_bezier_flattening_error_bound(
        p0 in (-10.0_f32..10.0, -10.0_f32..10.0),
        p1 in (-10.0_f32..10.0, -10.0_f32..10.0),
        p2 in (-10.0_f32..10.0, -10.0_f32..10.0),
        p3 in (-10.0_f32..10.0, -10.0_f32..10.0),
        tol in 0.005_f32..0.25,
    ) {
        let (v0, v1, v2, v3) = (
            Vec2::new(p0.0, p0.1),
            Vec2::new(p1.0, p1.1),
            Vec2::new(p2.0, p2.1),
            Vec2::new(p3.0, p3.1),
        );

        // Quadratic Bezier error bound (I5).
        let mut qpath = Path2d::new();
        qpath.move_to(v0).quad_to(v1, v2);
        let qflat = qpath.flatten(tol).unwrap();
        let qpts = &qflat[0].points;
        for step in 0..=64 {
            let t = step as f32 / 64.0;
            let u = 1.0 - t;
            let exact = v0 * (u * u) + v1 * (2.0 * u * t) + v2 * (t * t);
            let dist = dist_to_polyline(exact, qpts, false);
            prop_assert!(dist <= f64::from(tol) + 1e-4, "quad deviation {dist} > tol {tol}");
        }

        // Cubic Bezier error bound (I5).
        let mut cpath = Path2d::new();
        cpath.move_to(v0).cubic_to(v1, v2, v3);
        let cflat = cpath.flatten(tol).unwrap();
        let cpts = &cflat[0].points;
        for step in 0..=64 {
            let t = step as f32 / 64.0;
            let u = 1.0 - t;
            let exact = v0 * (u * u * u)
                + v1 * (3.0 * u * u * t)
                + v2 * (3.0 * u * t * t)
                + v3 * (t * t * t);
            let dist = dist_to_polyline(exact, cpts, false);
            prop_assert!(dist <= f64::from(tol) + 1e-4, "cubic deviation {dist} > tol {tol}");
        }
    }

    #[test]
    fn prop_bezier_booleans_and_divide(
        a in arb_cubic_bezier_loop(),
        b in arb_cubic_bezier_loop(),
    ) {
        let tol = 0.03;
        let union = boolean_paths(&a, &b, BoolOp::Union, FillRule::NonZero, tol).unwrap();
        let inter = boolean_paths(&a, &b, BoolOp::Intersect, FillRule::NonZero, tol).unwrap();
        let sub = boolean_paths(&a, &b, BoolOp::Subtract, FillRule::NonZero, tol).unwrap();
        let xor = boolean_paths(&a, &b, BoolOp::Xor, FillRule::NonZero, tol).unwrap();
        let div = boolean_paths(&a, &b, BoolOp::Divide, FillRule::NonZero, tol).unwrap();

        for res in [&union, &inter, &sub, &xor, &div] {
            if let Err(e) = check_polygon_invariants(res) {
                return Err(TestCaseError::fail(e));
            }
        }

        let flat_a: Vec<Vec<Vec2>> = a.flatten(tol).unwrap().into_iter().map(|s| s.points).collect();
        let flat_b: Vec<Vec<Vec2>> = b.flatten(tol).unwrap().into_iter().map(|s| s.points).collect();
        let norm_a = normalize_path(&a, FillRule::NonZero, tol).unwrap();
        let norm_b = normalize_path(&b, FillRule::NonZero, tol).unwrap();
        let eps = 1e-2 * (total_area(&norm_a) + total_area(&norm_b)).max(1.0);

        prop_assert!(((total_area(&union) + total_area(&inter)) - (total_area(&norm_a) + total_area(&norm_b))).abs() <= eps);
        prop_assert!((total_area(&div) - total_area(&union)).abs() <= eps);

        // Point oracle against exact flattened rings.
        let mut all_rings = flat_a.clone();
        all_rings.extend(flat_b.iter().cloned());
        if let Some((lo, hi)) = bounds_of_polygons(&union) {
            for q in halton_points(lo - Vec2::splat(0.3), hi + Vec2::splat(0.3), 96) {
                if min_dist_to_rings(q, &all_rings) < 5e-3 {
                    continue;
                }
                let in_a = contains_rings(&flat_a, q, FillRule::NonZero);
                let in_b = contains_rings(&flat_b, q, FillRule::NonZero);
                prop_assert_eq!(contains_polygons_count(&union, q) > 0, in_a || in_b);
                prop_assert_eq!(contains_polygons_count(&inter, q) > 0, in_a && in_b);
                prop_assert_eq!(contains_polygons_count(&sub, q) > 0, in_a && !in_b);
                prop_assert_eq!(contains_polygons_count(&xor, q) > 0, in_a ^ in_b);
                prop_assert_eq!(contains_polygons_count(&div, q), usize::from(in_a || in_b));
            }
        }
    }

    #[test]
    fn prop_expand_stroke_distance_field_oracle(
        pts in arb_open_polyline(),
        closed in any::<bool>(),
        width in 0.2_f32..1.5,
    ) {
        // Need at least one non-degenerate segment to stroke.
        prop_assume!(pts.windows(2).any(|w| w[0].distance(w[1]) > 0.05));
        let path = Path2d::from_points(&pts, closed);
        let tol = 0.02;

        // Round cap + Round join must match the exact Euclidean distance field `dist(q, P) < width/2` (I7).
        let opts = StrokeOptions::new(width)
            .with_caps(LineCap::Round)
            .with_join(LineJoin::Round)
            .with_tolerance(tol);
        let stroke = expand_stroke(&path, opts).unwrap();
        if let Err(e) = check_polygon_invariants(&stroke) {
            return Err(TestCaseError::fail(format!("round stroke invariant failed: {e}")));
        }

        let r = f64::from(width) * 0.5;
        let band = f64::from(tol) * 3.0 + 0.02;
        if let Some((lo, hi)) = bounds_of_polygons(&stroke) {
            for q in halton_points(lo - Vec2::splat(width), hi + Vec2::splat(width), 128) {
                let d = dist_to_polyline(q, &pts, closed);
                if (d - r).abs() <= band {
                    continue;
                }
                let inside = contains_polygons_count(&stroke, q) > 0;
                prop_assert_eq!(
                    inside,
                    d < r,
                    "stroke distance-field mismatch at {:?}: dist={}, r={}, inside={}",
                    q,
                    d,
                    r,
                    inside
                );
            }
        }

        // Also verify Butt/Square caps and Bevel/Miter joins satisfy I1..I4.
        for (cap, join) in [
            (LineCap::Butt, LineJoin::Bevel),
            (LineCap::Square, LineJoin::Miter(4.0)),
        ] {
            let s = expand_stroke(
                &path,
                StrokeOptions::new(width).with_caps(cap).with_join(join).with_tolerance(tol),
            )
            .unwrap();
            if let Err(e) = check_polygon_invariants(&s) {
                return Err(TestCaseError::fail(format!("stroke {cap:?}/{join:?} invariant failed: {e}")));
            }
        }
    }

    #[test]
    fn prop_offset_containment_and_monotonicity(
        poly in prop_oneof![arb_star_polygon(), arb_holed_polygon()],
        delta in 0.05_f32..0.45,
        join_idx in 0_usize..3,
    ) {
        let join = match join_idx {
            0 => LineJoin::Bevel,
            1 => LineJoin::Miter(4.0),
            _ => LineJoin::Round,
        };
        let opts = OffsetOptions::new(join).with_tolerance(0.02);
        let orig = vec![poly];
        let orig_area = total_area(&orig);
        let eps = 1e-2 * orig_area.max(1.0);

        // Positive offset: A ⊆ offset(A, +d) and Area(offset(A, +d)) >= Area(A) (I7).
        let inflated = offset_polygons(&orig, delta, opts).unwrap();
        if let Err(e) = check_polygon_invariants(&inflated) {
            return Err(TestCaseError::fail(format!("inflate invariant failed: {e}")));
        }
        let leaked = boolean_polygons(&orig, &inflated, BoolOp::Subtract, FillRule::NonZero).unwrap();
        prop_assert!(
            total_area(&leaked) <= eps,
            "A not contained in inflate(A, +{delta}): leaked area = {}",
            total_area(&leaked)
        );
        prop_assert!(total_area(&inflated) + eps >= orig_area);

        // Negative offset: offset(A, -d) ⊆ A and Area(offset(A, -d)) <= Area(A) (I7).
        let deflated = offset_polygons(&orig, -delta, opts).unwrap();
        if let Err(e) = check_polygon_invariants(&deflated) {
            return Err(TestCaseError::fail(format!("deflate invariant failed: {e}")));
        }
        let outside = boolean_polygons(&deflated, &orig, BoolOp::Subtract, FillRule::NonZero).unwrap();
        prop_assert!(
            total_area(&outside) <= eps,
            "deflate(A, -{delta}) leaked outside A: area = {}",
            total_area(&outside)
        );
        prop_assert!(total_area(&deflated) <= orig_area + eps);

        // Extreme deflation collapses cleanly to empty.
        let vanished = offset_polygons(&orig, -100.0, opts).unwrap();
        prop_assert!(vanished.is_empty(), "extreme deflation should vanish cleanly");

        // Zero-delta offset preserves area.
        let zero = offset_polygons(&orig, 0.0, opts).unwrap();
        prop_assert!((total_area(&zero) - orig_area).abs() <= eps);
    }

    #[test]
    fn prop_headless_bevy_mesh_roundtrip(
        a in arb_star_polygon(),
        b in arb_star_polygon(),
    ) {
        let mut app = App::new();
        app.add_plugins(GradMeshPlugin);

        let mut all_pieces = boolean_polygons(&[a.clone()], &[b], BoolOp::Divide, FillRule::NonZero).unwrap();
        let stroked = expand_stroke(
            &a.to_path(),
            StrokeOptions::new(0.25).with_join(LineJoin::Round).with_tolerance(0.03),
        )
        .unwrap();
        let offset = offset_polygons(&[a], 0.2, OffsetOptions::new(LineJoin::Bevel)).unwrap();
        all_pieces.extend(stroked);
        all_pieces.extend(offset);

        let mut meshes = app.world_mut().resource_mut::<Assets<Mesh>>();

        for poly in &all_pieces {
            let mesh_2d = poly.to_shape(ShapeDetail::Medium).build_2d();
            let area_2d = verify_mesh_and_2d_area(&mesh_2d).map_err(TestCaseError::fail)?;
            let expected = f64::from(poly.area());
            prop_assert!(
                (area_2d - expected).abs() <= 1e-2 * expected.max(1.0),
                "2D mesh area {area_2d} != polygon area {expected}"
            );

            let mesh_3d = poly.to_extruded_shape(0.5, 0.0, ShapeDetail::Low).build();
            verify_mesh_attributes(&mesh_3d).map_err(TestCaseError::fail)?;

            let _h2 = meshes.add(mesh_2d);
            let _h3 = meshes.add(mesh_3d);
        }
    }
}

fn verify_mesh_attributes(mesh: &Mesh) -> Result<(), String> {
    let Some(VertexAttributeValues::Float32x3(positions)) =
        mesh.attribute(Mesh::ATTRIBUTE_POSITION)
    else {
        return Err("missing Float32x3 POSITION attribute".into());
    };
    if positions.is_empty() {
        return Err("empty mesh positions".into());
    }
    for (i, p) in positions.iter().enumerate() {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            return Err(format!("non-finite position at {i}: {p:?}"));
        }
    }
    if let Some(VertexAttributeValues::Float32x3(normals)) =
        mesh.attribute(Mesh::ATTRIBUTE_NORMAL)
    {
        for (i, n) in normals.iter().enumerate() {
            if !n[0].is_finite() || !n[1].is_finite() || !n[2].is_finite() {
                return Err(format!("non-finite normal at {i}: {n:?}"));
            }
        }
    }
    let Some(Indices::U32(indices)) = mesh.indices() else {
        return Err("missing U32 indices".into());
    };
    if indices.is_empty() || !indices.len().is_multiple_of(3) {
        return Err(format!("invalid index count {}", indices.len()));
    }
    let vcount = positions.len() as u32;
    for &idx in indices {
        if idx >= vcount {
            return Err(format!("index {idx} out of bounds ({vcount})"));
        }
    }
    Ok(())
}

fn verify_mesh_and_2d_area(mesh: &Mesh) -> Result<f64, String> {
    verify_mesh_attributes(mesh)?;
    let Some(VertexAttributeValues::Float32x3(positions)) =
        mesh.attribute(Mesh::ATTRIBUTE_POSITION)
    else {
        unreachable!()
    };
    let Some(Indices::U32(indices)) = mesh.indices() else {
        unreachable!()
    };
    let mut area = 0.0_f64;
    for tri in indices.chunks_exact(3) {
        let a = positions[tri[0] as usize];
        let b = positions[tri[1] as usize];
        let c = positions[tri[2] as usize];
        let abx = f64::from(b[0] - a[0]);
        let aby = f64::from(b[1] - a[1]);
        let acx = f64::from(c[0] - a[0]);
        let acy = f64::from(c[1] - a[1]);
        area += 0.5 * (abx * acy - aby * acx).abs();
    }
    Ok(area)
}

// ============================================================================
// Adversarial Boundary & Failure-Mode Unit Tests
// ============================================================================

fn rect(x0: f32, y0: f32, x1: f32, y1: f32) -> Polygon2d {
    Polygon2d::new(vec![
        Vec2::new(x0, y0),
        Vec2::new(x1, y0),
        Vec2::new(x1, y1),
        Vec2::new(x0, y1),
    ])
}

#[test]
fn adversarial_collinear_and_corner_touching_squares() {
    // Sharing an exact vertical edge at x = 2.
    let left = [rect(0.0, 0.0, 2.0, 2.0)];
    let right = [rect(2.0, 0.0, 4.0, 2.0)];
    let u = boolean_polygons(&left, &right, BoolOp::Union, FillRule::NonZero).unwrap();
    let i = boolean_polygons(&left, &right, BoolOp::Intersect, FillRule::NonZero).unwrap();
    let d = boolean_polygons(&left, &right, BoolOp::Divide, FillRule::NonZero).unwrap();
    check_polygon_invariants(&u).unwrap();
    check_polygon_invariants(&i).unwrap();
    check_polygon_invariants(&d).unwrap();
    assert_eq!(u.len(), 1);
    assert!((total_area(&u) - 8.0).abs() < 1e-4);
    assert!(i.is_empty());
    assert_eq!(d.len(), 2);

    // Touching at a single corner (1, 1).
    let bl = [rect(0.0, 0.0, 1.0, 1.0)];
    let tr = [rect(1.0, 1.0, 2.0, 2.0)];
    let uc = boolean_polygons(&bl, &tr, BoolOp::Union, FillRule::NonZero).unwrap();
    check_polygon_invariants(&uc).unwrap();
    assert!((total_area(&uc) - 2.0).abs() < 1e-4);
}

#[test]
fn adversarial_figure_eight_fill_rules() {
    // Self-intersecting bowtie: (0,0) -> (2,2) -> (2,0) -> (0,2).
    let bowtie = Path2d::from_points(
        &[
            Vec2::new(0.0, 0.0),
            Vec2::new(2.0, 2.0),
            Vec2::new(2.0, 0.0),
            Vec2::new(0.0, 2.0),
        ],
        true,
    );
    let eo = normalize_path(&bowtie, FillRule::EvenOdd, 0.01).unwrap();
    let nz = normalize_path(&bowtie, FillRule::NonZero, 0.01).unwrap();
    check_polygon_invariants(&eo).unwrap();
    check_polygon_invariants(&nz).unwrap();
    assert_eq!(eo.len(), 2);
    assert_eq!(nz.len(), 2);
    assert!((total_area(&eo) - 2.0).abs() < 1e-4);
    assert!((total_area(&nz) - 2.0).abs() < 1e-4);

    // Concentric same-winding squares: EvenOdd punches a hole, NonZero keeps solid.
    let mut nested = Path2d::from_points(&rect(0.0, 0.0, 4.0, 4.0).outer, true);
    nested
        .move_to(Vec2::new(1.0, 1.0))
        .line_to(Vec2::new(3.0, 1.0))
        .line_to(Vec2::new(3.0, 3.0))
        .line_to(Vec2::new(1.0, 3.0))
        .close();
    let nested_eo = normalize_path(&nested, FillRule::EvenOdd, 0.01).unwrap();
    let nested_nz = normalize_path(&nested, FillRule::NonZero, 0.01).unwrap();
    check_polygon_invariants(&nested_eo).unwrap();
    check_polygon_invariants(&nested_nz).unwrap();
    assert_eq!(nested_eo.len(), 1);
    assert_eq!(nested_eo[0].holes.len(), 1);
    assert!((total_area(&nested_eo) - 12.0).abs() < 1e-4);
    assert_eq!(nested_nz.len(), 1);
    assert!(nested_nz[0].holes.is_empty());
    assert!((total_area(&nested_nz) - 16.0).abs() < 1e-4);
}

#[test]
fn adversarial_closed_loop_stroke_ring_topology() {
    let square = Path2d::from_points(&rect(0.0, 0.0, 10.0, 10.0).outer, true);
    let stroked = expand_stroke(
        &square,
        StrokeOptions::new(1.0).with_join(LineJoin::Miter(4.0)),
    )
    .unwrap();
    check_polygon_invariants(&stroked).unwrap();
    assert_eq!(stroked.len(), 1);
    assert_eq!(stroked[0].holes.len(), 1);
    // Outer square 11x11 = 121, inner hole 9x9 = 81 -> ring area = 40.
    assert!((total_area(&stroked) - 40.0).abs() < 1e-2);
}

#[test]
fn adversarial_hairpin_miter_limit_bounds_spike() {
    let hairpin = Path2d::from_points(
        &[
            Vec2::new(0.0, 0.0),
            Vec2::new(10.0, 0.0),
            Vec2::new(0.0, 0.05),
        ],
        false,
    );
    let width = 1.0;
    let limit = 2.0;
    let stroked = expand_stroke(
        &hairpin,
        StrokeOptions::new(width)
            .with_caps(LineCap::Butt)
            .with_join(LineJoin::Miter(limit)),
    )
    .unwrap();
    check_polygon_invariants(&stroked).unwrap();
    let (_, hi) = bounds_of_polygons(&stroked).unwrap();
    // Without miter clamping the spike would shoot past x = 200.
    assert!(hi.x < 10.0 + width * limit, "miter spike escaped bound: max_x = {}", hi.x);
}

#[test]
fn adversarial_empty_degenerate_and_extreme_scales() {
    let empty = Path2d::new();
    let single = Path2d::from_points(&[Vec2::new(1.0, 2.0)], false);
    let seg = Path2d::from_points(&[Vec2::ZERO, Vec2::X], false);

    assert!(boolean_paths(&empty, &empty, BoolOp::Union, FillRule::NonZero, 0.01).unwrap().is_empty());
    assert!(expand_stroke(&empty, StrokeOptions::new(1.0)).unwrap().is_empty());
    assert!(expand_stroke(&single, StrokeOptions::new(1.0)).unwrap().is_empty());
    assert!(expand_stroke(&seg, StrokeOptions::new(0.0)).unwrap().is_empty());
    assert!(offset_path(&empty, 1.0, FillRule::NonZero, OffsetOptions::default()).unwrap().is_empty());

    // Tiny scale (1e-4) and large scale (1e5).
    for scale in [1e-4_f32, 1e5_f32] {
        let a = [rect(0.0, 0.0, 2.0 * scale, 2.0 * scale)];
        let b = [rect(scale, 0.0, 3.0 * scale, 2.0 * scale)];
        let u = boolean_polygons(&a, &b, BoolOp::Union, FillRule::NonZero).unwrap();
        assert_eq!(u.len(), 1);
        let expected = 6.0 * f64::from(scale) * f64::from(scale);
        let actual = total_area(&u);
        assert!(
            (actual - expected).abs() <= 1e-2 * expected,
            "scale {scale}: expected {expected}, got {actual}"
        );
    }
}

#[test]
fn adversarial_invalid_inputs_return_explicit_errors() {
    let mut nan_path = Path2d::new();
    nan_path.move_to(Vec2::new(f32::NAN, 0.0)).line_to(Vec2::ONE);
    assert_eq!(
        nan_path.flatten(0.01),
        Err(PathOpError::NonFinite)
    );
    assert_eq!(
        boolean_paths(&nan_path, &Path2d::new(), BoolOp::Union, FillRule::NonZero, 0.01),
        Err(PathOpError::NonFinite)
    );

    let ok_path = Path2d::from_points(&rect(0.0, 0.0, 2.0, 2.0).outer, true);
    assert!(matches!(
        ok_path.flatten(0.0),
        Err(PathOpError::InvalidTolerance(_))
    ));
    assert!(matches!(
        ok_path.flatten(-1.0),
        Err(PathOpError::InvalidTolerance(_))
    ));
    assert!(matches!(
        ok_path.flatten(f32::NAN),
        Err(PathOpError::InvalidTolerance(_))
    ));
    assert!(matches!(
        expand_stroke(&ok_path, StrokeOptions::new(-0.5)),
        Err(PathOpError::InvalidWidth(_))
    ));
    assert!(matches!(
        expand_stroke(&ok_path, StrokeOptions::new(f32::INFINITY)),
        Err(PathOpError::InvalidWidth(_))
    ));
    assert!(matches!(
        expand_stroke(&ok_path, StrokeOptions::new(1.0).with_join(LineJoin::Miter(0.5))),
        Err(PathOpError::InvalidMiterLimit(_))
    ));
    assert_eq!(
        offset_polygons(&[rect(0.0, 0.0, 2.0, 2.0)], f32::NAN, OffsetOptions::default()),
        Err(PathOpError::NonFinite)
    );
    assert_eq!(
        expand_stroke(&ok_path, StrokeOptions::new(1.0).with_dash_array(Vec::<f32>::new())),
        Err(PathOpError::InvalidDashPattern)
    );
    assert_eq!(
        expand_stroke(&ok_path, StrokeOptions::new(1.0).with_dash_array([0.0, 0.0])),
        Err(PathOpError::InvalidDashPattern)
    );
    assert_eq!(
        expand_stroke(&ok_path, StrokeOptions::new(1.0).with_dash_array([-1.0, 2.0])),
        Err(PathOpError::InvalidDashPattern)
    );
    assert_eq!(
        expand_stroke(
            &ok_path,
            StrokeOptions::new(1.0).with_dash_array([1.0, 1.0]).with_dash_offset(f32::NAN)
        ),
        Err(PathOpError::InvalidDashPattern)
    );
}

#[test]
fn arc_to_zero_radius_degrades_to_line_and_bulge_circle_matches_area() {
    // Zero radius degrades to straight line per SVG F.6.2.
    let mut p = Path2d::new();
    p.move_to(Vec2::ZERO)
        .arc_to(Vec2::new(0.0, 5.0), 0.0, false, true, Vec2::new(4.0, 0.0));
    let flat = p.flatten(0.05).unwrap();
    assert_eq!(flat.len(), 1);
    assert_eq!(flat[0].points, vec![Vec2::ZERO, Vec2::new(4.0, 0.0)]);

    // Two semicircles with bulge = 1.0 form a circle of radius 5.0 (area = 25 * PI).
    let mut circle = Path2d::new();
    circle
        .move_to(Vec2::new(-5.0, 0.0))
        .arc_from_bulge(Vec2::new(5.0, 0.0), 1.0)
        .arc_from_bulge(Vec2::new(-5.0, 0.0), 1.0)
        .close();
    let norm = normalize_path(&circle, FillRule::NonZero, 0.002).unwrap();
    check_polygon_invariants(&norm).unwrap();
    let expected = std::f64::consts::PI * 25.0;
    assert!(
        (total_area(&norm) - expected).abs() < 0.1,
        "bulge circle area {} != {}",
        total_area(&norm),
        expected
    );
}

#[test]
fn sdf2d_screen_units_and_hatch_pack_uniform_flags() {
    let mat = SdfMaterial2d::rect(Vec2::new(100.0, 60.0))
        .with_screen_border(3.0, bevy::color::Color::WHITE)
        .with_dash(Dash2d::by_screen_px(8.0, 4.0))
        .with_hatch(SdfHatch::new(0.78, 12.0, 2.0, bevy::color::Color::WHITE).with_cross(true));
    let bits = mat.uniform.flags.x.round() as u32;
    assert_eq!(bits & 2, 2, "screen border bit should be set");
    assert_eq!(bits & 8, 8, "screen dash bit should be set");
    assert!(mat.uniform.flags.y >= 5.0, "screen padding should expand for border");
    assert_eq!(mat.uniform.hatch_params.y, 12.0);
    assert_eq!(mat.uniform.hatch_params.w, 1.0);
    assert_eq!(Dash2d::by_screen_px(8.0, 4.0).units, SdfUnits::ScreenPx);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn prop_arc_to_and_bulge_flattening_error_bound(
        r in 1.0_f32..8.0,
        bulge in prop_oneof![-2.5_f32..-0.05, 0.05_f32..2.5],
        tol in 0.005_f32..0.15,
    ) {
        let a = Vec2::new(-r, 0.0);
        let b = Vec2::new(r, 0.0);
        let mut path = Path2d::new();
        path.move_to(a).arc_from_bulge(b, bulge);
        let flat = path.flatten(tol).unwrap();
        prop_assert_eq!(flat.len(), 1);
        let pts = &flat[0].points;
        prop_assert!(pts.len() >= 2);
        prop_assert!(pts.first().unwrap().distance(a) < 1e-4);
        prop_assert!(pts.last().unwrap().distance(b) < 1e-4);

        // Analytical circle center and radius from chord `2r` and `bulge = tan(sweep / 4)`.
        let chord = 2.0 * f64::from(r);
        let bg = f64::from(bulge);
        let radius = chord * (1.0 + bg * bg) / (4.0 * bg.abs());
        let signed_h = (chord * 0.5) * (1.0 - bg * bg) / (2.0 * bg);
        let center = Vec2::new(0.0, signed_h as f32);

        // Every flattened vertex must lie on the circle, and every chord midpoint within `tol`.
        for w in pts.windows(2) {
            let d0 = f64::from(w[0].distance(center));
            prop_assert!((d0 - radius).abs() < 1e-3 * radius.max(1.0));
            let mid = (w[0] + w[1]) * 0.5;
            let sagitta = (radius - f64::from(mid.distance(center))).abs();
            prop_assert!(
                sagitta <= f64::from(tol) + 1e-3,
                "arc sagitta {sagitta} > tol {tol} (r={r}, bulge={bulge})"
            );
        }
    }

    #[test]
    fn prop_dashed_expand_stroke_invariants(
        pts in arb_open_polyline(),
        closed in any::<bool>(),
        width in 0.2_f32..1.0,
        dash in 0.4_f32..1.8,
        gap in 0.3_f32..1.5,
        offset in -2.0_f32..2.0,
    ) {
        prop_assume!(pts.windows(2).any(|w| w[0].distance(w[1]) > 0.2));
        let path = Path2d::from_points(&pts, closed);
        let opts = StrokeOptions::new(width)
            .with_caps(LineCap::Round)
            .with_join(LineJoin::Round)
            .with_tolerance(0.03)
            .with_dash_array([dash, gap])
            .with_dash_offset(offset);
        let dashed = expand_stroke(&path, opts).unwrap();
        if let Err(e) = check_polygon_invariants(&dashed) {
            return Err(TestCaseError::fail(format!("dashed stroke invariant failed: {e}")));
        }
    }

    #[test]
    fn prop_stroke_to_mesh_attributes_and_winding(
        pts in arb_open_polyline(),
        closed in any::<bool>(),
        width in 0.2_f32..1.5,
        cap_idx in 0_usize..3,
        join_idx in 0_usize..3,
        dashed in any::<bool>(),
    ) {
        prop_assume!(pts.windows(2).any(|w| w[0].distance(w[1]) > 0.1));
        let path = Path2d::from_points(&pts, closed);
        let cap = match cap_idx {
            0 => LineCap::Butt,
            1 => LineCap::Round,
            _ => LineCap::Square,
        };
        let join = match join_idx {
            0 => LineJoin::Bevel,
            1 => LineJoin::Miter(4.0),
            _ => LineJoin::Round,
        };
        let mut opts = StrokeOptions::new(width)
            .with_caps(cap)
            .with_join(join)
            .with_tolerance(0.05);
        if dashed {
            opts = opts.with_dash_array([0.8, 0.5]);
        }
        let mesh = stroke_to_mesh(&path, &opts).unwrap();
        if let Some(VertexAttributeValues::Float32x3(pos)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION) {
            if !pos.is_empty() {
                verify_mesh_attributes(&mesh).map_err(TestCaseError::fail)?;
            }
        }
    }
}
