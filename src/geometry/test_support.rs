use super::extrude::read_f32x3;
use super::triangulate::{point_in_ring, signed_area};
use super::*;

/// Splits every edge of the closed polyline `corners` into `pieces` almost
/// straight segments; interior points are nudged sideways by up to
/// `jitter` times the edge length.
pub fn subdivide(corners: &[Vec2], pieces: usize, jitter: f32) -> Vec<Vec2> {
    let mut out = Vec::new();
    for (e, &a) in corners.iter().enumerate() {
        let b = corners[(e + 1) % corners.len()];
        let d = b - a;
        let perp = Vec2::new(d.y, -d.x).normalize_or_zero();
        for k in 0..pieces {
            let w = if k == 0 {
                0.0
            } else {
                jitter * d.length() * (k as f32 * 12.9898 + e as f32 * 78.233).sin()
            };
            out.push(a + d * (k as f32 / pieces as f32) + perp * w);
        }
    }
    out
}

/// One edge of a puzzle piece from `a` to `b`: a straight run of almost
/// collinear points, optionally with a knob (`knob = 1`, bulb on a neck
/// pointing out of the piece) or a blank (`knob = -1`, pointing in).
fn jigsaw_edge(a: Vec2, b: Vec2, knob: f32, pieces: usize, jitter: f32, seed: f32) -> Vec<Vec2> {
    let d = b - a;
    let len = d.length();
    let dir = d / len;
    let out = Vec2::new(dir.y, -dir.x);
    let at = |t: f32, h: f32| a + dir * (t * len) + out * (h * len);
    let mut pts = Vec::new();
    let mut k = 0usize;
    let mut run = |pts: &mut Vec<Vec2>, t0: f32, t1: f32| {
        let n = ((pieces as f32 * (t1 - t0)).ceil() as usize).max(1);
        for i in 0..n {
            let h = if t0 == 0.0 && i == 0 {
                0.0
            } else {
                jitter * (k as f32 * 12.9898 + seed * 78.233).sin()
            };
            k += 1;
            pts.push(at(t0 + (t1 - t0) * i as f32 / n as f32, h));
        }
    };
    if knob == 0.0 {
        run(&mut pts, 0.0, 1.0);
        return pts;
    }
    run(&mut pts, 0.0, 0.42);
    pts.push(at(0.42, 0.0));
    pts.push(at(0.42, knob * 0.055));
    let (from, to) = (216.87f32.to_radians(), -36.87f32.to_radians());
    for j in 0..=24 {
        let ang = from + (to - from) * j as f32 / 24.0;
        pts.push(at(0.5 + 0.1 * ang.cos(), knob * (0.17 + 0.1 * ang.sin())));
    }
    pts.push(at(0.58, knob * 0.055));
    pts.push(at(0.58, 0.0));
    run(&mut pts, 0.58, 1.0);
    pts
}

/// Counter-clockwise puzzle piece, 100 units wide: flat bottom and left
/// edges, a knob on the right, a blank on top. Every edge is subdivided
/// into `pieces` almost collinear points.
pub fn jigsaw_piece(pieces: usize, jitter: f32) -> Vec<Vec2> {
    let c = [
        Vec2::new(0.0, 0.0),
        Vec2::new(100.0, 0.0),
        Vec2::new(100.0, 100.0),
        Vec2::new(0.0, 100.0),
    ];
    let knobs = [0.0, 1.0, -1.0, 0.0];
    (0..4)
        .flat_map(|e| jigsaw_edge(c[e], c[(e + 1) % 4], knobs[e], pieces, jitter, e as f32))
        .collect()
}

/// Counter-clockwise staircase with subdivided, jittered edges.
pub fn staircase(pieces: usize, jitter: f32) -> Vec<Vec2> {
    let c: Vec<Vec2> = [
        (0.0, 0.0),
        (4.0, 0.0),
        (4.0, 1.0),
        (3.0, 1.0),
        (3.0, 2.0),
        (2.0, 2.0),
        (2.0, 3.0),
        (1.0, 3.0),
        (1.0, 4.0),
        (0.0, 4.0),
    ]
    .iter()
    .map(|&(x, y)| Vec2::new(x, y))
    .collect();
    subdivide(&c, pieces, jitter)
}

/// Counter-clockwise comb with subdivided, jittered edges.
pub fn comb(pieces: usize, jitter: f32) -> Vec<Vec2> {
    let c: Vec<Vec2> = [
        (0.0, 0.0),
        (7.0, 0.0),
        (7.0, 2.0),
        (6.0, 2.0),
        (6.0, 1.0),
        (5.0, 1.0),
        (5.0, 2.0),
        (4.0, 2.0),
        (4.0, 1.0),
        (3.0, 1.0),
        (3.0, 2.0),
        (2.0, 2.0),
        (2.0, 1.0),
        (1.0, 1.0),
        (1.0, 2.0),
        (0.0, 2.0),
    ]
    .iter()
    .map(|&(x, y)| Vec2::new(x, y))
    .collect();
    subdivide(&c, pieces, jitter)
}

/// Asserts that `mesh` fills `outline` exactly: indices in range, every
/// triangle counter-clockwise, no triangle inside another, all inside the
/// outline and the summed area equal to the outline's area.
pub fn assert_faithful_fill(outline: &[Vec2], mesh: &Mesh) {
    let pos = read_f32x3(mesh, Mesh::ATTRIBUTE_POSITION).unwrap();
    let idx: Vec<u32> = match mesh.indices().expect("mesh has indices") {
        Indices::U32(v) => v.clone(),
        Indices::U16(v) => v.iter().map(|&i| u32::from(i)).collect(),
    };
    assert!(!idx.is_empty() && idx.len() % 3 == 0, "no triangles");
    assert!(idx.iter().all(|&i| (i as usize) < pos.len()), "index out of range");
    let tris: Vec<[Vec2; 3]> = idx
        .chunks_exact(3)
        .map(|t| [0, 1, 2].map(|k| pos[t[k] as usize].truncate()))
        .collect();

    let expected = signed_area(outline).abs() as f64;
    let mut sum = 0.0f64;
    for (i, t) in tris.iter().enumerate() {
        let area = (t[1] - t[0]).perp_dot(t[2] - t[0]) * 0.5;
        assert!(area > 0.0, "triangle {i} {t:?} is not counter-clockwise (area {area})");
        sum += f64::from(area);
    }
    assert!(
        (sum - expected).abs() <= 1e-4 * expected,
        "triangle area {sum} differs from polygon area {expected}"
    );

    let outline: Vec<Vec2> = outline.to_vec();
    // Slivers along near-collinear edges sit within float noise of the
    // outline; anything further than this from it is a misplaced triangle.
    let (lo, hi) = outline
        .iter()
        .fold((Vec2::splat(f32::MAX), Vec2::splat(f32::MIN)), |(l, h), p| (l.min(*p), h.max(*p)));
    let edge_tol = 1e-4 * (hi - lo).max_element();
    let boundary_distance = |p: Vec2, ring: &[Vec2]| -> f32 {
        (0..ring.len())
            .map(|k| {
                let (a, b) = (ring[k], ring[(k + 1) % ring.len()]);
                let ab = b - a;
                let t = if ab.length_squared() > 0.0 {
                    ((p - a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                p.distance(a + ab * t)
            })
            .fold(f32::MAX, f32::min)
    };
    for (i, t) in tris.iter().enumerate() {
        let area = (t[1] - t[0]).perp_dot(t[2] - t[0]) * 0.5;
        if f64::from(area) < 1e-6 * expected {
            continue;
        }
        let centroid = (t[0] + t[1] + t[2]) / 3.0;
        assert!(
            point_in_ring(centroid, &outline) || boundary_distance(centroid, &outline) <= edge_tol,
            "triangle {i} {t:?} (area {area}, polygon area {expected}) lies outside the outline"
        );
        for (j, u) in tris.iter().enumerate() {
            if i == j {
                continue;
            }
            let s = |a: Vec2, b: Vec2| (b - a).perp_dot(centroid - a);
            let inside = s(u[0], u[1]) > 0.0 && s(u[1], u[2]) > 0.0 && s(u[2], u[0]) > 0.0;
            assert!(!inside, "triangle {i} overlaps triangle {j}");
        }
    }
}
