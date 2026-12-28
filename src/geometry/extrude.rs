use super::triangulate::*;
use super::{MeshBuilder, SMOOTH_COS, WHITE};
use bevy::color::{Color, ColorToComponents};
use bevy::math::{Mat3, Quat, Vec2, Vec3};
use bevy::mesh::{Indices, VertexAttributeValues};
use bevy::render::mesh::Mesh;
use bevy::transform::components::Transform;
use std::f32::consts::{FRAC_PI_2, TAU};

/// Builds a flat 2D variable-width ribbon in the XY plane (facing `+Z`) with
/// miter-clamped corners and normalized `(u = across, v = arc-length)` UVs.
pub(crate) fn ribbon_2d_mesh(
    points: &[Vec2],
    widths: &[f32],
    closed: bool,
    miter_limit: f32,
) -> Mesh {
    let mut pts: Vec<Vec2> = Vec::with_capacity(points.len());
    let mut ws: Vec<f32> = Vec::with_capacity(points.len());
    for (i, &p) in points.iter().enumerate() {
        if !p.is_finite() {
            continue;
        }
        let w = widths.get(i).copied().or_else(|| widths.last().copied()).unwrap_or(0.1);
        let w = if w.is_finite() { w.max(0.0) } else { 0.0 };
        if pts.last().is_none_or(|prev| prev.distance_squared(p) > 1e-10) {
            pts.push(p);
            ws.push(w);
        }
    }
    if closed && pts.len() > 2 && pts.first().unwrap().distance_squared(*pts.last().unwrap()) <= 1e-10 {
        pts.pop();
        ws.pop();
    }
    let n = pts.len();
    if n < 2 {
        return MeshBuilder::default().into_mesh(false);
    }

    let limit = if miter_limit.is_finite() {
        miter_limit.max(1.0)
    } else {
        2.5
    };
    let min_denom = 1.0 / limit;

    let seg_count = if closed { n } else { n - 1 };
    let mut cum_len = Vec::with_capacity(seg_count + 1);
    cum_len.push(0.0_f32);
    for i in 0..seg_count {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        cum_len.push(cum_len.last().unwrap() + a.distance(b));
    }
    let total_len = cum_len.last().copied().unwrap_or(0.0).max(1e-6);

    let left_normal = |dir: Vec2| Vec2::new(-dir.y, dir.x);
    let mut offsets = Vec::with_capacity(n);
    for i in 0..n {
        let half_w = ws[i] * 0.5;
        let t_in = if i == 0 {
            if closed {
                (pts[0] - pts[n - 1]).normalize_or_zero()
            } else {
                (pts[1] - pts[0]).normalize_or_zero()
            }
        } else {
            (pts[i] - pts[i - 1]).normalize_or_zero()
        };
        let t_out = if i + 1 == n {
            if closed {
                (pts[0] - pts[n - 1]).normalize_or_zero()
            } else {
                (pts[n - 1] - pts[n - 2]).normalize_or_zero()
            }
        } else {
            (pts[i + 1] - pts[i]).normalize_or_zero()
        };
        let n_in = left_normal(t_in);
        let n_out = left_normal(t_out);
        let bisector = (n_in + n_out).normalize_or(if n_out.length_squared() > 0.0 {
            n_out
        } else {
            Vec2::Y
        });
        let denom = bisector.dot(n_out).abs().max(min_denom);
        offsets.push(bisector * (half_w / denom));
    }

    let mut data = MeshBuilder::default();
    let vert_rings = if closed { n + 1 } else { n };
    for ring in 0..vert_rings {
        let i = ring % n;
        let v = cum_len[ring] / total_len;
        let p = pts[i];
        let off = offsets[i];
        let left = p + off;
        let right = p - off;
        data.push(Vec3::new(right.x, right.y, 0.0), Vec3::Z, Vec2::new(1.0, v), WHITE);
        data.push(Vec3::new(left.x, left.y, 0.0), Vec3::Z, Vec2::new(0.0, v), WHITE);
    }
    for ring in 0..(vert_rings - 1) {
        let base = (ring * 2) as u32;
        let r0 = base;
        let l0 = base + 1;
        let r1 = base + 2;
        let l1 = base + 3;
        data.tri(r0, r1, l0);
        data.tri(l0, r1, l1);
    }
    data.into_mesh(false)
}


// --- Polygon / extruded polygon ---

fn empty_mesh() -> Mesh {
    MeshBuilder::default().into_mesh(false)
}

/// Builds a flat (`depth <= 0`) or extruded polygon, optionally with holes.
///
/// The polygon lies in the XY plane, facing +Z, and extrusion is centred on
/// `z = 0`. `roundness` (`0..=1`) rounds the rim with a quarter-circle bevel up
/// to half the depth; `bevel_steps` is the number of pieces per bevel. Per-vertex
/// `colors` apply to the outer ring.
pub(crate) fn polygon_mesh(
    outer: &[Vec2],
    colors: Option<&[[f32; 4]]>,
    holes: &[Vec<Vec2>],
    depth: f32,
    roundness: f32,
    bevel_steps: u32,
) -> Mesh {
    let Some(outer) = Ring::new(outer, colors, true) else {
        return empty_mesh();
    };
    let has_colors = outer.colors.is_some();
    let holes: Vec<Ring> = holes
        .iter()
        .filter_map(|h| Ring::new(h, None, false))
        .collect();
    let rings: Vec<&Ring> = std::iter::once(&outer).chain(holes.iter()).collect();

    let (lo, hi) = outer
        .pts
        .iter()
        .fold((Vec2::splat(f32::MAX), Vec2::splat(f32::MIN)), |(l, h), p| {
            (l.min(*p), h.max(*p))
        });
    let extent = (hi - lo).max(Vec2::splat(1e-3));
    let cap_uv = |p: Vec2| (p - lo) / extent;

    let depth = if depth.is_nan() { 0.0 } else { depth.max(0.0) };
    let mut data = MeshBuilder::default();

    let add_cap = |data: &mut MeshBuilder, loops: &[Vec<Vec2>], z: f32, up: bool| {
        let hole_refs: Vec<&[Vec2]> = loops[1..].iter().map(Vec::as_slice).collect();
        let tri = triangulate_with_holes(&loops[0], &hole_refs);
        let normal = if up { Vec3::Z } else { Vec3::NEG_Z };
        let base = data.positions.len() as u32;
        for (p, &(r, v)) in tri.points.iter().zip(&tri.source) {
            data.push(Vec3::new(p.x, p.y, z), normal, cap_uv(*p), rings[r].color(v));
        }
        for t in tri.indices.chunks_exact(3) {
            if up {
                data.tri(base + t[0], base + t[1], base + t[2]);
            } else {
                data.tri(base + t[0], base + t[2], base + t[1]);
            }
        }
    };

    if depth <= 1e-6 {
        let flat: Vec<Vec<Vec2>> = rings.iter().map(|r| r.pts.clone()).collect();
        add_cap(&mut data, &flat, 0.0, true);
        return data.into_mesh(has_colors);
    }

    let half = depth * 0.5;
    let bevel = roundness.clamp(0.0, 1.0) * half.min(0.25 * extent.min_element());
    let bevel = if bevel.is_nan() { 0.0 } else { bevel };

    // Rim profile from the top cap edge down to the bottom cap edge.
    struct Profile {
        inset: f32,
        z: f32,
        nxy: f32,
        nz: f32,
    }
    let mut profile: Vec<Profile> = Vec::new();
    if bevel <= 1e-6 {
        profile.push(Profile { inset: 0.0, z: half, nxy: 1.0, nz: 0.0 });
        profile.push(Profile { inset: 0.0, z: -half, nxy: 1.0, nz: 0.0 });
    } else {
        let steps = bevel_steps.max(1);
        for k in 0..=steps {
            let phi = FRAC_PI_2 * (1.0 - k as f32 / steps as f32);
            profile.push(Profile {
                inset: bevel * (1.0 - phi.cos()),
                z: half - bevel + bevel * phi.sin(),
                nxy: phi.cos(),
                nz: phi.sin(),
            });
        }
        for k in 0..=steps {
            let phi = FRAC_PI_2 * k as f32 / steps as f32;
            profile.push(Profile {
                inset: bevel * (1.0 - phi.cos()),
                z: -(half - bevel + bevel * phi.sin()),
                nxy: phi.cos(),
                nz: -phi.sin(),
            });
        }
    }

    // Caps sit at the first / last profile point.
    for (up, p) in [(true, &profile[0]), (false, &profile[profile.len() - 1])] {
        let inset_rings: Vec<Vec<Vec2>> = rings.iter().map(|r| r.inset(p.inset)).collect();
        add_cap(&mut data, &inset_rings, p.z, up);
    }

    // Side walls: one quad strip per ring edge and profile segment.
    for ring in &rings {
        let n = ring.len();
        let offsets: Vec<Vec<Vec2>> = profile.iter().map(|p| ring.inset(p.inset)).collect();
        let lengths: Vec<f32> = (0..n)
            .map(|i| ring.pts[i].distance(ring.pts[(i + 1) % n]))
            .collect();
        let perimeter: f32 = lengths.iter().sum::<f32>().max(1e-6);
        let mut travelled = 0.0;
        for i in 0..n {
            let j = (i + 1) % n;
            let (u0, u1) = (travelled / perimeter, (travelled + lengths[i]) / perimeter);
            travelled += lengths[i];
            let (na, nb) = (ring.vertex_normal(i, i), ring.vertex_normal(j, i));
            for pi in 0..profile.len() - 1 {
                let vertex = |level: usize, k: usize, normal: Vec2, u: f32, data: &mut MeshBuilder| {
                    let p = &profile[level];
                    let xy = offsets[level][k];
                    let nrm = Vec3::new(normal.x * p.nxy, normal.y * p.nxy, p.nz).normalize_or_zero();
                    data.push(
                        Vec3::new(xy.x, xy.y, p.z),
                        nrm,
                        Vec2::new(u, (p.z + half) / depth),
                        ring.color(k),
                    )
                };
                let ta = vertex(pi, i, na, u0, &mut data);
                let tb = vertex(pi, j, nb, u1, &mut data);
                let ba = vertex(pi + 1, i, na, u0, &mut data);
                let bb = vertex(pi + 1, j, nb, u1, &mut data);
                data.tri(ta, bb, tb);
                data.tri(ta, ba, bb);
            }
        }
    }
    data.into_mesh(has_colors)
}


// --- Lathe ---

/// Revolves `profile` (`x` = radius, `y` = height) around the Y axis.
///
/// The profile is reordered bottom-to-top if needed so normals face outward.
/// Hard corners keep a crisp edge; open ends with a radius above zero get flat
/// caps so the surface is closed.
pub(crate) fn lathe_mesh(profile: &[Vec2], segments: u32) -> Mesh {
    let mut pts: Vec<Vec2> = Vec::with_capacity(profile.len());
    for p in profile {
        let p = Vec2::new(p.x.max(0.0), p.y);
        if pts.last().is_none_or(|l| l.distance_squared(p) > 1e-10) {
            pts.push(p);
        }
    }
    if pts.len() < 2 {
        return empty_mesh();
    }
    if pts[0].y > pts[pts.len() - 1].y {
        pts.reverse();
    }
    let segments = segments.max(3);
    let n = pts.len();

    let edge_normal = |i: usize| -> Vec2 {
        let d = pts[i + 1] - pts[i];
        Vec2::new(d.y, -d.x).normalize_or_zero()
    };
    let vertex_normal = |k: usize, edge: usize| -> Vec2 {
        if k > 0 && k < n - 1 {
            let (a, b) = (edge_normal(k - 1), edge_normal(k));
            if a.dot(b) > SMOOTH_COS {
                return (a + b).normalize_or(edge_normal(edge));
            }
        }
        edge_normal(edge)
    };

    let mut lengths = vec![0.0f32];
    for i in 0..n - 1 {
        lengths.push(lengths[i] + pts[i].distance(pts[i + 1]));
    }
    let total = lengths[n - 1].max(1e-6);

    let mut data = MeshBuilder::default();
    let ring = |data: &mut MeshBuilder, k: usize, edge: usize| -> Vec<u32> {
        let nrm = vertex_normal(k, edge);
        (0..=segments)
            .map(|s| {
                let (sin, cos) = (TAU * s as f32 / segments as f32).sin_cos();
                data.push(
                    Vec3::new(pts[k].x * cos, pts[k].y, pts[k].x * sin),
                    Vec3::new(nrm.x * cos, nrm.y, nrm.x * sin).normalize_or_zero(),
                    Vec2::new(s as f32 / segments as f32, lengths[k] / total),
                    WHITE,
                )
            })
            .collect()
    };
    for i in 0..n - 1 {
        if (pts[i].distance_squared(pts[i + 1])) < 1e-10 {
            continue;
        }
        let a = ring(&mut data, i, i);
        let b = ring(&mut data, i + 1, i);
        for s in 0..segments as usize {
            data.tri(a[s], b[s], a[s + 1]);
            data.tri(a[s + 1], b[s], b[s + 1]);
        }
    }

    for (p, up) in [(pts[0], false), (pts[n - 1], true)] {
        if p.x <= 1e-6 {
            continue;
        }
        let normal = if up { Vec3::Y } else { Vec3::NEG_Y };
        let centre = data.push(Vec3::new(0.0, p.y, 0.0), normal, Vec2::splat(0.5), WHITE);
        let rim: Vec<u32> = (0..=segments)
            .map(|s| {
                let (sin, cos) = (TAU * s as f32 / segments as f32).sin_cos();
                data.push(
                    Vec3::new(p.x * cos, p.y, p.x * sin),
                    normal,
                    Vec2::new(0.5 + 0.5 * cos, 0.5 + 0.5 * sin),
                    WHITE,
                )
            })
            .collect();
        for s in 0..segments as usize {
            if up {
                data.tri(centre, rim[s + 1], rim[s]);
            } else {
                data.tri(centre, rim[s], rim[s + 1]);
            }
        }
    }
    data.into_mesh(false)
}

// --- Flat curves ---

/// Thick flat polyline in the XY plane (facing +Z) with mitred joints.
///
/// `u` runs along the line (0 at the start, 1 at the end) and `v` across it, so
/// `Style::dual_directional` with direction `X` fades along the curve and `Y`
/// fades across it.
pub(crate) fn polyline_2d_mesh(points: &[Vec2], thickness: f32, closed: bool) -> Mesh {
    let mut pts: Vec<Vec2> = Vec::with_capacity(points.len());
    for p in points {
        if pts.last().is_none_or(|l| l.distance_squared(*p) > 1e-10) {
            pts.push(*p);
        }
    }
    if closed && pts.len() > 1 && pts[0].distance_squared(pts[pts.len() - 1]) <= 1e-10 {
        pts.pop();
    }
    let closed = closed && pts.len() >= 3;
    let n = pts.len();
    if n < 2 {
        return empty_mesh();
    }
    let half = thickness.abs() * 0.5;

    let segment = |i: usize| -> Vec2 {
        let d = (pts[(i + 1) % n] - pts[i]).normalize_or_zero();
        Vec2::new(-d.y, d.x)
    };
    let mut left = Vec::with_capacity(n);
    let mut right = Vec::with_capacity(n);
    for i in 0..n {
        let normal = if closed || (i > 0 && i < n - 1) {
            let (a, b) = (segment((i + n - 1) % n), segment(i));
            let sum = a + b;
            if sum.length_squared() < 1e-8 {
                a
            } else {
                let m = sum / (1.0 + a.dot(b)).max(1e-3);
                if m.length() > 2.0 { m.normalize() * 2.0 } else { m }
            }
        } else if i == 0 {
            segment(0)
        } else {
            segment(n - 2)
        };
        left.push(pts[i] + normal * half);
        right.push(pts[i] - normal * half);
    }

    let edges = if closed { n } else { n - 1 };
    let mut lengths = vec![0.0f32];
    for i in 0..edges {
        lengths.push(lengths[i] + pts[i].distance(pts[(i + 1) % n]));
    }
    let total = lengths[edges].max(1e-6);

    let mut data = MeshBuilder::default();
    for i in 0..edges {
        let j = (i + 1) % n;
        let (u0, u1) = (lengths[i] / total, lengths[i + 1] / total);
        let v = |p: Vec2, u: f32, v: f32, data: &mut MeshBuilder| {
            data.push(Vec3::new(p.x, p.y, 0.0), Vec3::Z, Vec2::new(u, v), WHITE)
        };
        let l0 = v(left[i], u0, 1.0, &mut data);
        let r0 = v(right[i], u0, 0.0, &mut data);
        let l1 = v(left[j], u1, 1.0, &mut data);
        let r1 = v(right[j], u1, 0.0, &mut data);
        data.tri(l0, r0, l1);
        data.tri(r0, r1, l1);
    }
    data.into_mesh(false)
}

/// Samples a Bézier curve of any degree (De Casteljau) into `segments + 1` points.
pub(crate) fn de_casteljau_points<V>(control_points: &[V], segments: u32) -> Vec<V>
where
    V: Copy + bevy::math::VectorSpace<Scalar = f32>,
{
    if control_points.len() < 2 {
        return Vec::new();
    }
    let segments = segments.max(1);
    let mut scratch = control_points.to_vec();
    (0..=segments)
        .map(|i| {
            let t = i as f32 / segments as f32;
            scratch.copy_from_slice(control_points);
            for level in (1..scratch.len()).rev() {
                for k in 0..level {
                    scratch[k] = scratch[k].lerp(scratch[k + 1], t);
                }
            }
            scratch[0]
        })
        .collect()
}

/// Samples a 2D Bézier curve of any degree (De Casteljau) into `segments + 1` points.
pub(crate) fn bezier_2d_points(control_points: &[Vec2], segments: u32) -> Vec<Vec2> {
    de_casteljau_points(control_points, segments)
}

// --- Compound merge ---

pub(super) fn read_f32x3(mesh: &Mesh, attr: bevy::mesh::MeshVertexAttribute) -> Option<Vec<Vec3>> {
    match mesh.attribute(attr)? {
        VertexAttributeValues::Float32x3(v) => Some(v.iter().map(|a| Vec3::from(*a)).collect()),
        _ => None,
    }
}

/// Merges `parts` into one mesh, applying each transform and multiplying each
/// part's vertex colours by its tint (linear RGBA).
pub(crate) fn merge_meshes(parts: &[(Mesh, Transform, Option<Color>)]) -> Mesh {
    merge_meshes_with_spans(parts, None).0
}

/// Merges `parts` into one mesh while returning per-part vertex/index ranges and
/// transformed bounds, optionally separating flush coplanar faces across distinct
/// parts by `coplanar_epsilon` along their outward normal to avoid z-fighting.
pub(crate) fn merge_meshes_with_spans(
    parts: &[(Mesh, Transform, Option<Color>)],
    coplanar_epsilon: Option<f32>,
) -> (Mesh, Vec<super::PartSpan>) {
    let any_colors = parts.iter().any(|(m, _, tint)| {
        tint.is_some() || m.attribute(Mesh::ATTRIBUTE_COLOR).is_some()
    });
    let mut data = MeshBuilder::default();
    let mut spans = Vec::with_capacity(parts.len());

    for (mesh, transform, tint) in parts {
        let start_v = data.positions.len();
        let start_i = data.indices.len();
        let Some(positions) = read_f32x3(mesh, Mesh::ATTRIBUTE_POSITION) else {
            spans.push(super::PartSpan {
                vertices: start_v..start_v,
                indices: start_i..start_i,
                bounds: super::ShapeBounds::default(),
            });
            continue;
        };
        let normals = read_f32x3(mesh, Mesh::ATTRIBUTE_NORMAL);
        let uvs = match mesh.attribute(Mesh::ATTRIBUTE_UV_0) {
            Some(VertexAttributeValues::Float32x2(v)) => Some(v.clone()),
            _ => None,
        };
        let colors = match mesh.attribute(Mesh::ATTRIBUTE_COLOR) {
            Some(VertexAttributeValues::Float32x4(v)) => Some(v.clone()),
            _ => None,
        };
        let tint = tint.map_or(WHITE, |c| c.to_linear().to_f32_array());

        let affine = transform.compute_affine();
        let linear = Mat3::from(affine.matrix3);
        let det = linear.determinant();
        let normal_matrix = if det.abs() > 1e-12 {
            linear.inverse().transpose()
        } else {
            Mat3::from_quat(if transform.rotation.is_finite() { transform.rotation } else { Quat::IDENTITY })
        };

        let base = data.positions.len() as u32;
        for (i, p) in positions.iter().enumerate() {
            let n = normals.as_ref().map_or(Vec3::Y, |n| n[i]);
            let c = colors.as_ref().map_or(WHITE, |c| c[i]);
            data.push(
                affine.transform_point3(*p),
                (normal_matrix * n).normalize_or(Vec3::Y),
                uvs.as_ref().map_or(Vec2::ZERO, |u| Vec2::from(u[i])),
                [c[0] * tint[0], c[1] * tint[1], c[2] * tint[2], c[3] * tint[3]],
            );
        }
        let indices: Vec<u32> = match mesh.indices() {
            Some(Indices::U16(v)) => v.iter().map(|&i| u32::from(i)).collect(),
            Some(Indices::U32(v)) => v.clone(),
            None => (0..positions.len() as u32).collect(),
        };
        for t in indices.chunks_exact(3) {
            if det < 0.0 {
                data.tri(base + t[0], base + t[2], base + t[1]);
            } else {
                data.tri(base + t[0], base + t[1], base + t[2]);
            }
        }
        let end_v = data.positions.len();
        let end_i = data.indices.len();
        let bounds = super::ShapeBounds::from_points(data.positions[start_v..end_v].iter().copied());
        spans.push(super::PartSpan {
            vertices: start_v..end_v,
            indices: start_i..end_i,
            bounds,
        });
    }

    if let Some(eps) = coplanar_epsilon.filter(|e| e.is_finite() && *e > 0.0)
        && spans.len() > 1
    {
        separate_coplanar_data(&mut data, &mut spans, eps);
    }

    (data.into_mesh(any_colors), spans)
}

fn separate_coplanar_data(
    data: &mut MeshBuilder,
    spans: &mut [super::PartSpan],
    eps: f32,
) {
    struct TriInfo {
        part: usize,
        verts: [usize; 3],
        normal: Vec3,
        plane_d: f32,
        min: Vec3,
        max: Vec3,
    }
    let mut tris = Vec::new();
    for (part_idx, span) in spans.iter().enumerate() {
        for tri in data.indices[span.indices.clone()].chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let (p0, p1, p2) = (data.positions[i0], data.positions[i1], data.positions[i2]);
            let cross = (p1 - p0).cross(p2 - p0);
            if cross.length_squared() <= 1e-12 {
                continue;
            }
            let normal = cross.normalize();
            let plane_d = normal.dot(p0);
            let min = p0.min(p1).min(p2);
            let max = p0.max(p1).max(p2);
            tris.push(TriInfo {
                part: part_idx,
                verts: [i0, i1, i2],
                normal,
                plane_d,
                min,
                max,
            });
        }
    }

    let mut nudged = vec![false; data.positions.len()];
    let pad = Vec3::splat(eps);
    for a in 0..tris.len() {
        for b in (a + 1)..tris.len() {
            if tris[a].part == tris[b].part {
                continue;
            }
            let ta = &tris[a];
            let tb = &tris[b];
            // AABB overlap check (with epsilon slack).
            if ta.max.x + pad.x < tb.min.x
                || tb.max.x + pad.x < ta.min.x
                || ta.max.y + pad.y < tb.min.y
                || tb.max.y + pad.y < ta.min.y
                || ta.max.z + pad.z < tb.min.z
                || tb.max.z + pad.z < ta.min.z
            {
                continue;
            }
            // Nearly parallel normals and coplanar distance within eps.
            let ndot = ta.normal.dot(tb.normal);
            if ndot.abs() < 0.999 {
                continue;
            }
            let plane_dist = if ndot >= 0.0 {
                (tb.plane_d - ta.plane_d).abs()
            } else {
                (tb.plane_d + ta.plane_d).abs()
            };
            if plane_dist <= eps {
                let offset = tb.normal * (eps * tb.part as f32);
                for &vi in &tb.verts {
                    if !nudged[vi] {
                        data.positions[vi] += offset;
                        nudged[vi] = true;
                    }
                }
            }
        }
    }

    for span in spans.iter_mut() {
        span.bounds =
            super::ShapeBounds::from_points(data.positions[span.vertices.clone()].iter().copied());
    }
}

