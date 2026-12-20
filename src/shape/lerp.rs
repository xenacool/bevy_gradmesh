use super::*;
use bevy::math::{Vec2, Vec3};

pub(super) fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a * (1.0 - t) + b * t
}

pub(super) fn lerp_vec2(a: Vec2, b: Vec2, t: f32) -> Vec2 {
    Vec2::new(lerp_f32(a.x, b.x, t), lerp_f32(a.y, b.y, t))
}

pub(super) fn lerp_vec3(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    Vec3::new(
        lerp_f32(a.x, b.x, t),
        lerp_f32(a.y, b.y, t),
        lerp_f32(a.z, b.z, t),
    )
}

/// Picks one of two values based on a step function at `t == 0.5`.
///
/// Returns `a` when `t < 0.5` and `b` otherwise. Used for integer counts
/// (sides, segments, points) and boolean flags (capped, closed) that cannot
/// be meaningfully interpolated — a prism cannot have 6.3 sides.
///
/// # Animation implications
///
/// Because this is a hard step, animating `t` from 0.0 to 1.0 will show the
/// first value unchanged until `t` crosses 0.5, then instantly jump to the
/// second value. For example, lerping a 4-sided prism to an 8-sided prism
/// will display the 4-sided version for the first half of the animation and
/// the 8-sided version for the second half, with no gradual transition.
///
/// To avoid the jump in visible animations, consider these strategies:
///
/// * **Quantise `t`** before calling [`Shape::lerp`]: round to a small set of
///   steps so the switch happens at a predictable frame rather than mid-animation.
/// * **Pre-compute a keyframe table**: build the intermediate shapes at fixed `t`
///   values (e.g. 0.0, 0.25, 0.5, 1.0) and switch between them, rather than
///   calling `lerp` every frame. See [`Shape::lerp`] for more on keyframing.
/// * **Animate a continuous proxy** instead: for example, animate `Transform`
///   scale on a fixed shape rather than morphing the shape itself.
pub(super) fn pick<T>(t: f32, a: T, b: T) -> T {
    if t < 0.5 { a } else { b }
}

/// Interpolates two equally long point lists; `None` when the lengths differ.
pub(super) fn lerp_points<P: Copy>(a: &[P], b: &[P], t: f32, f: fn(P, P, f32) -> P) -> Option<Vec<P>> {
    (a.len() == b.len()).then(|| a.iter().zip(b).map(|(a, b)| f(*a, *b, t)).collect())
}

type Rgba = [f32; 4];

pub(super) fn lerp_rgba(a: Rgba, b: Rgba, t: f32) -> Rgba {
    std::array::from_fn(|i| lerp_f32(a[i], b[i], t))
}

pub(super) fn signed_area(p: &[Vec2]) -> f32 {
    let n = p.len();
    (0..n).map(|i| p[i].perp_dot(p[(i + 1) % n])).sum::<f32>() * 0.5
}

/// Describes `n` points on a closed ring of `m <= n` vertices as
/// `(vertex, fraction towards the next vertex)`. Every original vertex is kept;
/// the extra points go onto the edges with the longest pieces.
pub(super) fn ring_samples(p: &[Vec2], n: usize) -> Vec<(usize, f32)> {
    let m = p.len();
    let lens: Vec<f32> = (0..m).map(|i| p[i].distance(p[(i + 1) % m])).collect();
    let mut pieces = vec![1usize; m];
    for _ in m..n {
        let mut best = 0;
        let mut best_len = -1.0;
        for i in 0..m {
            let len = lens[i] / pieces[i] as f32;
            if len > best_len {
                best_len = len;
                best = i;
            }
        }
        pieces[best] += 1;
    }
    let mut out = Vec::with_capacity(n);
    for (i, &k) in pieces.iter().enumerate() {
        out.extend((0..k).map(|j| (i, j as f32 / k as f32)));
    }
    out
}

pub(super) fn sample_ring<T: Copy>(v: &[T], samples: &[(usize, f32)], f: fn(T, T, f32) -> T) -> Vec<T> {
    let m = v.len();
    samples
        .iter()
        .map(|&(i, frac)| {
            if frac == 0.0 {
                v[i]
            } else {
                f(v[i], v[(i + 1) % m], frac)
            }
        })
        .collect()
}

/// Pairing of two closed rings with different vertex counts: both are grown to
/// the larger count, `b` is flipped to match the winding of `a` and rotated to
/// the start that moves the points the least.
struct RingMorph {
    a: Vec<(usize, f32)>,
    b: Vec<(usize, f32)>,
    reverse_b: bool,
}

impl RingMorph {
    fn new(a: &[Vec2], b: &[Vec2]) -> Option<Self> {
        if a.len() < 3 || b.len() < 3 {
            return None;
        }
        let n = a.len().max(b.len());
        let reverse_b = signed_area(a) * signed_area(b) < 0.0;
        let b_pts = Self::orient(b, reverse_b);
        let sa = ring_samples(a, n);
        let mut sb = ring_samples(&b_pts, n);
        let pa = sample_ring(a, &sa, lerp_vec2);
        let pb = sample_ring(&b_pts, &sb, lerp_vec2);
        let cost = |shift: usize| -> f32 {
            (0..n)
                .map(|k| pa[k].distance_squared(pb[(k + shift) % n]))
                .sum()
        };
        let shift = (0..n).min_by(|&x, &y| cost(x).total_cmp(&cost(y)))?;
        sb.rotate_left(shift);
        Some(Self {
            a: sa,
            b: sb,
            reverse_b,
        })
    }

    fn orient<T: Copy>(v: &[T], reverse: bool) -> Vec<T> {
        if reverse {
            v.iter().rev().copied().collect()
        } else {
            v.to_vec()
        }
    }

    fn blend<T: Copy>(&self, a: &[T], b: &[T], t: f32, f: fn(T, T, f32) -> T) -> Vec<T> {
        let pa = sample_ring(a, &self.a, f);
        let pb = sample_ring(&Self::orient(b, self.reverse_b), &self.b, f);
        pa.iter().zip(&pb).map(|(a, b)| f(*a, *b, t)).collect()
    }
}

/// Morphs two closed polygons whose vertex counts differ, with optional
/// per-vertex colours (a missing colour list counts as white). `None` when a
/// ring has fewer than three vertices or a colour list does not match its
/// vertices.

pub(super) fn morph_rings(
    a: &[Vec2],
    ca: Option<&[Rgba]>,
    b: &[Vec2],
    cb: Option<&[Rgba]>,
    t: f32,
) -> Option<(Vec<Vec2>, Option<Vec<Rgba>>)> {
    let morph = RingMorph::new(a, b)?;
    let vertices = morph.blend(a, b, t, lerp_vec2);
    let colors = if ca.is_none() && cb.is_none() {
        None
    } else {
        let ca = ca.map_or_else(|| vec![[1.0; 4]; a.len()], <[Rgba]>::to_vec);
        let cb = cb.map_or_else(|| vec![[1.0; 4]; b.len()], <[Rgba]>::to_vec);
        if ca.len() != a.len() || cb.len() != b.len() {
            return None;
        }
        Some(morph.blend(&ca, &cb, t, lerp_rgba))
    };
    Some((vertices, colors))
}

/// Blends two closed rings: index by index when the counts match, otherwise by
/// growing both to the larger count (see [`RingMorph`]).
fn lerp_rings(a: &[Vec2], b: &[Vec2], t: f32) -> Option<Vec<Vec2>> {
    if a.len() == b.len() {
        lerp_points(a, b, t, lerp_vec2)
    } else {
        morph_rings(a, None, b, None, t).map(|(v, _)| v)
    }
}

impl ShapeKind {
    /// Interpolates two shapes of the same kind. Returns `None` when the kinds
    /// differ or when point lists of different lengths cannot be paired up.
    fn lerp(&self, other: &Self, t: f32) -> Option<Self> {
        use ShapeKind as K;
        let l = |a: &f32, b: &f32| lerp_f32(*a, *b, t);
        Some(match (self, other) {
            (K::Sphere { radius: a }, K::Sphere { radius: b }) => K::Sphere { radius: l(a, b) },
            (K::Ellipsoid { size: a }, K::Ellipsoid { size: b }) => K::Ellipsoid {
                size: lerp_vec3(*a, *b, t),
            },
            (
                K::Cuboid {
                    size: s1,
                    roundness: r1,
                },
                K::Cuboid {
                    size: s2,
                    roundness: r2,
                },
            ) => K::Cuboid {
                size: lerp_vec3(*s1, *s2, t),
                roundness: l(r1, r2),
            },
            (
                K::BoxFrame {
                    size: s1,
                    thickness: t1,
                },
                K::BoxFrame {
                    size: s2,
                    thickness: t2,
                },
            ) => K::BoxFrame {
                size: lerp_vec3(*s1, *s2, t),
                thickness: l(t1, t2),
            },
            (
                K::Cylinder {
                    radius: r1,
                    height: h1,
                    roundness: n1,
                },
                K::Cylinder {
                    radius: r2,
                    height: h2,
                    roundness: n2,
                },
            ) => K::Cylinder {
                radius: l(r1, r2),
                height: l(h1, h2),
                roundness: l(n1, n2),
            },
            (
                K::Cone {
                    radius: r1,
                    height: h1,
                    roundness: o1,
                },
                K::Cone {
                    radius: r2,
                    height: h2,
                    roundness: o2,
                },
            ) => K::Cone {
                radius: l(r1, r2),
                height: l(h1, h2),
                roundness: l(o1, o2),
            },
            (
                K::Capsule {
                    radius: r1,
                    height: h1,
                },
                K::Capsule {
                    radius: r2,
                    height: h2,
                },
            ) => K::Capsule {
                radius: l(r1, r2),
                height: l(h1, h2),
            },
            (
                K::Hemisphere {
                    radius: r1,
                    capped: c1,
                },
                K::Hemisphere {
                    radius: r2,
                    capped: c2,
                },
            ) => K::Hemisphere {
                radius: l(r1, r2),
                capped: pick(t, *c1, *c2),
            },
            (
                K::Torus {
                    radius: r1,
                    thickness: k1,
                    start: s1,
                    span: p1,
                },
                K::Torus {
                    radius: r2,
                    thickness: k2,
                    start: s2,
                    span: p2,
                },
            ) => K::Torus {
                radius: l(r1, r2),
                thickness: l(k1, k2),
                start: l(s1, s2),
                span: l(p1, p2),
            },
            (
                K::RegularPrism {
                    sides: n1,
                    radius: r1,
                    height: h1,
                    roundness: o1,
                },
                K::RegularPrism {
                    sides: n2,
                    radius: r2,
                    height: h2,
                    roundness: o2,
                },
            ) => K::RegularPrism {
                sides: pick(t, *n1, *n2),
                radius: l(r1, r2),
                height: l(h1, h2),
                roundness: l(o1, o2),
            },
            (
                K::Pyramid {
                    sides: n1,
                    radius: r1,
                    height: h1,
                    roundness: o1,
                },
                K::Pyramid {
                    sides: n2,
                    radius: r2,
                    height: h2,
                    roundness: o2,
                },
            ) => K::Pyramid {
                sides: pick(t, *n1, *n2),
                radius: l(r1, r2),
                height: l(h1, h2),
                roundness: l(o1, o2),
            },
            (K::Rectangle { size: a }, K::Rectangle { size: b }) => K::Rectangle {
                size: lerp_vec2(*a, *b, t),
            },
            (
                K::RectangleRim {
                    size: s1,
                    rim_width: w1,
                },
                K::RectangleRim {
                    size: s2,
                    rim_width: w2,
                },
            ) => K::RectangleRim {
                size: lerp_vec2(*s1, *s2, t),
                rim_width: l(w1, w2),
            },
            (K::Disc { radius: a }, K::Disc { radius: b }) => K::Disc { radius: l(a, b) },
            (
                K::DiscRim {
                    radius: r1,
                    rim_width: w1,
                },
                K::DiscRim {
                    radius: r2,
                    rim_width: w2,
                },
            ) => K::DiscRim {
                radius: l(r1, r2),
                rim_width: l(w1, w2),
            },
            (
                K::Polygon {
                    sides: n1,
                    radius: r1,
                },
                K::Polygon {
                    sides: n2,
                    radius: r2,
                },
            ) => K::Polygon {
                sides: pick(t, *n1, *n2),
                radius: l(r1, r2),
            },
            (
                K::PolygonRim {
                    sides: n1,
                    radius: r1,
                    rim_width: w1,
                },
                K::PolygonRim {
                    sides: n2,
                    radius: r2,
                    rim_width: w2,
                },
            ) => K::PolygonRim {
                sides: pick(t, *n1, *n2),
                radius: l(r1, r2),
                rim_width: l(w1, w2),
            },
            (K::Ellipse { radius: a }, K::Ellipse { radius: b }) => K::Ellipse {
                radius: lerp_vec2(*a, *b, t),
            },
            (
                K::EllipseRim {
                    radius: r1,
                    rim_width: w1,
                },
                K::EllipseRim {
                    radius: r2,
                    rim_width: w2,
                },
            ) => K::EllipseRim {
                radius: lerp_vec2(*r1, *r2, t),
                rim_width: l(w1, w2),
            },
            (
                K::ArbitraryPolygon {
                    vertices: v1,
                    colors: c1,
                },
                K::ArbitraryPolygon {
                    vertices: v2,
                    colors: c2,
                },
            ) if v1.len() != v2.len() => {
                let (vertices, colors) =
                    morph_rings(v1, c1.as_deref(), v2, c2.as_deref(), t)?;
                K::ArbitraryPolygon { vertices, colors }
            }
            (
                K::ArbitraryPolygon {
                    vertices: v1,
                    colors: c1,
                },
                K::ArbitraryPolygon {
                    vertices: v2,
                    colors: c2,
                },
            ) => K::ArbitraryPolygon {
                vertices: lerp_points(v1, v2, t, lerp_vec2)?,
                colors: match (c1, c2) {
                    (Some(a), Some(b)) if a.len() == b.len() => Some(
                        a.iter()
                            .zip(b)
                            .map(|(a, b)| std::array::from_fn(|i| lerp_f32(a[i], b[i], t)))
                            .collect(),
                    ),
                    _ => pick(t, c1.clone(), c2.clone()),
                },
            },
            (
                K::Polyline3D {
                    points: p1,
                    thickness: k1,
                    closed: c1,
                    segments: s1,
                },
                K::Polyline3D {
                    points: p2,
                    thickness: k2,
                    closed: c2,
                    segments: s2,
                },
            ) => K::Polyline3D {
                points: lerp_points(p1, p2, t, lerp_vec3)?,
                thickness: l(k1, k2),
                closed: pick(t, *c1, *c2),
                segments: pick(t, *s1, *s2),
            },
            (
                K::BezierCurve {
                    control_points: p1,
                    thickness: k1,
                    segments: s1,
                },
                K::BezierCurve {
                    control_points: p2,
                    thickness: k2,
                    segments: s2,
                },
            ) => K::BezierCurve {
                control_points: lerp_points(p1, p2, t, lerp_vec3)?,
                thickness: l(k1, k2),
                segments: pick(t, *s1, *s2),
            },
            (
                K::Star {
                    points: n1,
                    outer_radius: o1,
                    inner_radius: i1,
                },
                K::Star {
                    points: n2,
                    outer_radius: o2,
                    inner_radius: i2,
                },
            ) => K::Star {
                points: pick(t, *n1, *n2),
                outer_radius: l(o1, o2),
                inner_radius: l(i1, i2),
            },
            (
                K::Ring {
                    outer_radius: o1,
                    inner_radius: i1,
                },
                K::Ring {
                    outer_radius: o2,
                    inner_radius: i2,
                },
            ) => K::Ring {
                outer_radius: l(o1, o2),
                inner_radius: l(i1, i2),
            },
            (
                K::Wedge {
                    radius: r1,
                    angle: a1,
                },
                K::Wedge {
                    radius: r2,
                    angle: a2,
                },
            ) => K::Wedge {
                radius: l(r1, r2),
                angle: l(a1, a2),
            },
            (
                K::TaperedCylinder {
                    top_radius: t1,
                    bottom_radius: b1,
                    height: h1,
                },
                K::TaperedCylinder {
                    top_radius: t2,
                    bottom_radius: b2,
                    height: h2,
                },
            ) => K::TaperedCylinder {
                top_radius: l(t1, t2),
                bottom_radius: l(b1, b2),
                height: l(h1, h2),
            },
            (
                K::ExtrudedPolygon {
                    outer: o1,
                    holes: h1,
                    colors: c1,
                    depth: d1,
                    roundness: r1,
                },
                K::ExtrudedPolygon {
                    outer: o2,
                    holes: h2,
                    colors: c2,
                    depth: d2,
                    roundness: r2,
                },
            ) => {
                if h1.len() != h2.len() {
                    return None;
                }
                let holes = h1
                    .iter()
                    .zip(h2)
                    .map(|(a, b)| lerp_rings(a, b, t))
                    .collect::<Option<Vec<_>>>()?;
                let (outer, colors) = if o1.len() != o2.len() {
                    morph_rings(o1, c1.as_deref(), o2, c2.as_deref(), t)?
                } else {
                    (lerp_points(o1, o2, t, lerp_vec2)?, {
                        // When vertex counts match, blend colors directly.
                        // If only one side has colors, treat the missing side as white,
                        // consistent with `morph_rings` behavior for different counts.
                        let white = [1.0, 1.0, 1.0, 1.0];
                        match (c1, c2) {
                            (None, None) => None,
                            (Some(a), Some(b)) => {
                                Some(a.iter().zip(b).map(|(x, y)| lerp_rgba(*x, *y, t)).collect())
                            }
                            (Some(a), None) => {
                                // Blend `a`'s colors towards white
                                Some(a.iter().map(|x| lerp_rgba(*x, white, t)).collect())
                            }
                            (None, Some(b)) => {
                                // Blend white towards `b`'s colors
                                Some(b.iter().map(|y| lerp_rgba(white, *y, t)).collect())
                            }
                        }
                    })
                };
                K::ExtrudedPolygon {
                    outer,
                    holes,
                    colors,
                    depth: l(d1, d2),
                    roundness: l(r1, r2),
                }
            }
            (
                K::Lathe {
                    profile: p1,
                    segments: s1,
                },
                K::Lathe {
                    profile: p2,
                    segments: s2,
                },
            ) => K::Lathe {
                profile: lerp_points(p1, p2, t, lerp_vec2)?,
                segments: pick(t, *s1, *s2),
            },
            (
                K::Polyline2D {
                    points: p1,
                    thickness: t1,
                    closed: c1,
                    segments: s1,
                },
                K::Polyline2D {
                    points: p2,
                    thickness: t2,
                    closed: c2,
                    segments: s2,
                },
            ) => K::Polyline2D {
                points: lerp_points(p1, p2, t, lerp_vec2)?,
                thickness: l(t1, t2),
                closed: pick(t, *c1, *c2),
                segments: pick(t, *s1, *s2),
            },
            (
                K::Bezier2D {
                    control_points: p1,
                    thickness: t1,
                    segments: s1,
                },
                K::Bezier2D {
                    control_points: p2,
                    thickness: t2,
                    segments: s2,
                },
            ) => K::Bezier2D {
                control_points: lerp_points(p1, p2, t, lerp_vec2)?,
                thickness: l(t1, t2),
                segments: pick(t, *s1, *s2),
            },
            _ => return None,
        })
    }
}

/// Blends two `ShapeKind` values by `t` in `0.0..=1.0`, falling back to flat outline morphing
/// when the kinds differ.
pub(super) fn lerp_shape_kind(
    a: &ShapeKind,
    da: ShapeDetail,
    b: &ShapeKind,
    db: ShapeDetail,
    t: f32,
) -> Option<ShapeKind> {
    if std::mem::discriminant(a) == std::mem::discriminant(b) {
        a.lerp(b, t)
    } else {
        lerp_flat_outlines(a, da, b, db, t)
    }
}

/// The outline of a filled flat shape, counter-clockwise, with its
/// per-vertex colours if it has any.  For rims and rings the outer edge
/// is returned (the inner hole is ignored), so a rim can cross-morph into
/// a filled shape of a different kind.
fn flat_outline(kind: &ShapeKind, detail: ShapeDetail) -> Option<(Vec<Vec2>, Option<Vec<Rgba>>)> {
    let round = |radius: Vec2| {
        let n = detail.segments() as usize;
        (0..n)
            .map(|i| {
                let a = i as f32 * 2.0 * PI / n as f32;
                Vec2::new(a.cos() * radius.x, a.sin() * radius.y)
            })
            .collect::<Vec<_>>()
    };
    Some(match kind {
            ShapeKind::Rectangle { size } => {
                let h = *size * 0.5;
                (
                    vec![Vec2::new(-h.x, -h.y), Vec2::new(h.x, -h.y), Vec2::new(h.x, h.y), Vec2::new(-h.x, h.y)],
                    None,
                )
            }
            ShapeKind::RectangleRim { size, rim_width } => {
                // Outer edge of the rim
                let h = *size * 0.5 + *rim_width;
                (
                    vec![Vec2::new(-h.x, -h.y), Vec2::new(h.x, -h.y), Vec2::new(h.x, h.y), Vec2::new(-h.x, h.y)],
                    None,
                )
            }
            ShapeKind::Disc { radius } => (round(Vec2::splat(*radius)), None),
            ShapeKind::DiscRim { radius, rim_width } => {
                // Outer edge of the rim
                (round(Vec2::splat(*radius + *rim_width)), None)
            }
            ShapeKind::Ellipse { radius } => (round(*radius), None),
            ShapeKind::EllipseRim { radius, rim_width } => {
                // Outer edge of the rim (approximate: add rim_width to both axes)
                (round(*radius + Vec2::splat(*rim_width)), None)
            }
            ShapeKind::Polygon { sides, radius } => {
                let n = (*sides).max(3) as usize;
                (
                    (0..n)
                        .map(|i| {
                            let a = i as f32 * 2.0 * PI / n as f32;
                            Vec2::new(a.cos() * radius, a.sin() * radius)
                        })
                        .collect(),
                    None,
                )
            }
            ShapeKind::PolygonRim { sides, radius, rim_width } => {
                let n = (*sides).max(3) as usize;
                // Outer edge of the rim
                (
                    (0..n)
                        .map(|i| {
                            let a = i as f32 * 2.0 * PI / n as f32;
                            Vec2::new(a.cos() * (radius + rim_width), a.sin() * (radius + rim_width))
                        })
                        .collect(),
                    None,
                )
            }
            ShapeKind::Star {
                points,
                outer_radius,
                inner_radius,
            } => {
                let n = (*points).max(2) as usize;
                (
                    (0..n * 2)
                        .map(|i| {
                            let a = i as f32 * PI / n as f32 - PI / 2.0;
                            let r = if i % 2 == 0 { *outer_radius } else { *inner_radius };
                            Vec2::new(a.cos() * r, a.sin() * r)
                        })
                        .collect(),
                    None,
                )
            }
            ShapeKind::Ring { outer_radius, inner_radius: _ } => {
                // Outer edge only; inner hole ignored for outline morphing
                (round(Vec2::splat(*outer_radius)), None)
            }
            ShapeKind::Wedge { radius, angle } => {
                // Wedge outline: centre -> tip along start angle -> arc -> centre
                let n = detail.segments() as usize;
                let mut verts = Vec::with_capacity(n + 2);
                verts.push(Vec2::ZERO); // centre
                for i in 0..=n {
                    let a = i as f32 * *angle / n as f32;
                    verts.push(Vec2::new(a.cos() * radius, a.sin() * radius));
                }
                (verts, None)
            }
            ShapeKind::ArbitraryPolygon { vertices, colors } => (vertices.clone(), colors.clone()),
            _ => return None,
        })
}

/// Blends two different kinds of filled flat shape as outlines, the way
/// two arbitrary polygons of different vertex counts blend.
fn lerp_flat_outlines(
    a: &ShapeKind,
    da: ShapeDetail,
    b: &ShapeKind,
    db: ShapeDetail,
    t: f32,
) -> Option<ShapeKind> {
    let (a, ca) = flat_outline(a, da)?;
    let (b, cb) = flat_outline(b, db)?;
    let (vertices, colors) = morph_rings(&a, ca.as_deref(), &b, cb.as_deref(), t)?;
    Some(ShapeKind::ArbitraryPolygon { vertices, colors })
}

