//! Direct 2D stroke mesh tessellation (caps, joins, and optional dashes) without
//! running an `i_overlay` boolean union pass.

use std::f32::consts::PI;

use bevy::math::{Vec2, Vec3};
use bevy::mesh::Indices;
use bevy::render::mesh::{Mesh, PrimitiveTopology};
use bevy_asset::RenderAssetUsages;

use super::flatten::{slice_dashed_subpaths, validate_tolerance};
use super::{FlattenedSubpath, LineCap, LineJoin, Path2d, PathOpError, StrokeOptions};

struct StrokeMeshBuilder {
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    uvs: Vec<Vec2>,
    indices: Vec<u32>,
}

impl StrokeMeshBuilder {
    fn new() -> Self {
        Self {
            positions: Vec::new(),
            normals: Vec::new(),
            uvs: Vec::new(),
            indices: Vec::new(),
        }
    }

    fn push(&mut self, p: Vec2, uv: Vec2) -> u32 {
        #[allow(clippy::cast_possible_truncation)]
        let idx = self.positions.len() as u32;
        self.positions.push(Vec3::new(p.x, p.y, 0.0));
        self.normals.push(Vec3::Z);
        self.uvs.push(uv);
        idx
    }

    fn tri(&mut self, a: u32, b: u32, c: u32) {
        self.indices.extend_from_slice(&[a, b, c]);
    }

    fn tri_ccw(&mut self, a: Vec2, uv_a: Vec2, b: Vec2, uv_b: Vec2, c: Vec2, uv_c: Vec2) {
        let ia = self.push(a, uv_a);
        let ib = self.push(b, uv_b);
        let ic = self.push(c, uv_c);
        if (b - a).perp_dot(c - a) >= 0.0 {
            self.tri(ia, ib, ic);
        } else {
            self.tri(ia, ic, ib);
        }
    }

    fn into_mesh(self) -> Mesh {
        let mut mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        );
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, self.positions);
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, self.normals);
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, self.uvs);
        mesh.insert_indices(Indices::U32(self.indices));
        mesh
    }
}

/// Directly tessellates a [`Path2d`] into a flat XY triangle mesh (`+Z` normals)
/// with caps, joins, and optional dashing, bypassing boolean union cleanup.
pub(super) fn stroke_to_mesh_impl(
    path: &Path2d,
    options: &StrokeOptions,
) -> Result<Mesh, PathOpError> {
    if !options.width.is_finite() || options.width < 0.0 {
        return Err(PathOpError::InvalidWidth(options.width));
    }
    let tol = validate_tolerance(options.tolerance)?;
    if let LineJoin::Miter(limit) = options.join {
        if !limit.is_finite() || limit < 1.0 {
            return Err(PathOpError::InvalidMiterLimit(limit));
        }
    }

    let mut subpaths = path.flatten(tol)?;
    if let Some(ref dashes) = options.dash_array {
        subpaths = slice_dashed_subpaths(subpaths, dashes, options.dash_offset)?;
    }

    let mut builder = StrokeMeshBuilder::new();
    if options.width == 0.0 {
        return Ok(builder.into_mesh());
    }

    let half_w = options.width * 0.5;
    for sp in &subpaths {
        tessellate_subpath(&mut builder, sp, half_w, options, tol);
    }

    Ok(builder.into_mesh())
}

fn tessellate_subpath(
    builder: &mut StrokeMeshBuilder,
    sp: &FlattenedSubpath,
    half_w: f32,
    options: &StrokeOptions,
    tol: f32,
) {
    let n = sp.points.len();
    if n < 2 {
        return;
    }
    let seg_count = if sp.closed { n } else { n - 1 };

    let mut dirs: Vec<Vec2> = Vec::with_capacity(seg_count);
    let mut normals: Vec<Vec2> = Vec::with_capacity(seg_count);
    let mut seg_starts: Vec<Vec2> = Vec::with_capacity(seg_count);
    let mut seg_ends: Vec<Vec2> = Vec::with_capacity(seg_count);
    let mut cum_len = Vec::with_capacity(seg_count + 1);
    cum_len.push(0.0_f32);

    for i in 0..seg_count {
        let a = sp.points[i];
        let b = sp.points[(i + 1) % n];
        let d = b - a;
        let len = d.length();
        if len <= 1e-7 {
            continue;
        }
        let dir = d / len;
        let left = Vec2::new(-dir.y, dir.x);
        seg_starts.push(a);
        seg_ends.push(b);
        dirs.push(dir);
        normals.push(left);
        cum_len.push(cum_len.last().copied().unwrap_or(0.0) + len);
    }

    let m = dirs.len();
    if m == 0 {
        return;
    }
    let total_len = cum_len.last().copied().unwrap_or(1.0).max(1e-6);

    // 1. Emit one quad per segment.
    for i in 0..m {
        let a = seg_starts[i];
        let b = seg_ends[i];
        let off = normals[i] * half_w;
        let v0 = cum_len[i] / total_len;
        let v1 = cum_len[i + 1] / total_len;
        let r0 = builder.push(a - off, Vec2::new(1.0, v0));
        let l0 = builder.push(a + off, Vec2::new(0.0, v0));
        let r1 = builder.push(b - off, Vec2::new(1.0, v1));
        let l1 = builder.push(b + off, Vec2::new(0.0, v1));
        builder.tri(r0, r1, l0);
        builder.tri(l0, r1, l1);
    }

    // 2. Emit outer corner joins between consecutive segments.
    let join_count = if sp.closed { m } else { m.saturating_sub(1) };
    for i in 0..join_count {
        let next_i = (i + 1) % m;
        let center = seg_ends[i];
        let d0 = dirs[i];
        let d1 = dirs[next_i];
        let turn = d0.perp_dot(d1);
        if turn.abs() <= 1e-5 {
            continue;
        }
        let v_coord = cum_len[i + 1] / total_len;
        // Turn left (turn > 0) -> outer side is right (-normal); turn right -> outer side is left (+normal).
        let sign = if turn > 0.0 { -1.0_f32 } else { 1.0_f32 };
        let n0 = normals[i] * sign;
        let n1 = normals[next_i] * sign;
        let p0 = center + n0 * half_w;
        let p1 = center + n1 * half_w;
        let u_out = if sign > 0.0 { 0.0 } else { 1.0 };

        match options.join {
            LineJoin::Bevel => {
                builder.tri_ccw(
                    center,
                    Vec2::new(0.5, v_coord),
                    p0,
                    Vec2::new(u_out, v_coord),
                    p1,
                    Vec2::new(u_out, v_coord),
                );
            }
            LineJoin::Miter(limit) => {
                let bis = n0 + n1;
                let bis_len = bis.length();
                let denom = (1.0 + n0.dot(n1)) * 0.5;
                if bis_len > 1e-5 && denom > 1e-6 {
                    let miter_dir = bis / bis_len;
                    let miter_len = half_w / denom.sqrt();
                    if miter_len <= half_w * limit {
                        let tip = center + miter_dir * miter_len;
                        builder.tri_ccw(
                            center,
                            Vec2::new(0.5, v_coord),
                            p0,
                            Vec2::new(u_out, v_coord),
                            tip,
                            Vec2::new(u_out, v_coord),
                        );
                        builder.tri_ccw(
                            center,
                            Vec2::new(0.5, v_coord),
                            tip,
                            Vec2::new(u_out, v_coord),
                            p1,
                            Vec2::new(u_out, v_coord),
                        );
                    } else {
                        builder.tri_ccw(
                            center,
                            Vec2::new(0.5, v_coord),
                            p0,
                            Vec2::new(u_out, v_coord),
                            p1,
                            Vec2::new(u_out, v_coord),
                        );
                    }
                } else {
                    builder.tri_ccw(
                        center,
                        Vec2::new(0.5, v_coord),
                        p0,
                        Vec2::new(u_out, v_coord),
                        p1,
                        Vec2::new(u_out, v_coord),
                    );
                }
            }
            LineJoin::Round => {
                emit_arc_fan(builder, center, n0, n1, half_w, tol, v_coord, u_out);
            }
        }
    }

    // 3. Emit start and end caps for open subpaths.
    if !sp.closed {
        emit_cap(builder, seg_starts[0], -dirs[0], normals[0], half_w, options.start_cap, tol, 0.0);
        emit_cap(
            builder,
            seg_ends[m - 1],
            dirs[m - 1],
            normals[m - 1],
            half_w,
            options.end_cap,
            tol,
            1.0,
        );
    }
}

fn emit_arc_fan(
    builder: &mut StrokeMeshBuilder,
    center: Vec2,
    n0: Vec2,
    n1: Vec2,
    radius: f32,
    tol: f32,
    v_coord: f32,
    u_out: f32,
) {
    let a0 = n0.y.atan2(n0.x);
    let mut delta = n0.perp_dot(n1).atan2(n0.dot(n1));
    if delta.abs() <= 1e-5 {
        return;
    }
    let max_step = if tol >= radius {
        PI * 0.5
    } else {
        (2.0 * (1.0 - tol / radius).clamp(-1.0, 1.0).acos()).clamp(0.05, PI * 0.5)
    };
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let steps = (delta.abs() / max_step).ceil().clamp(1.0, 128.0) as usize;
    let mut prev_p = center + n0 * radius;
    for k in 1..=steps {
        let ang = a0 + delta * (k as f32 / steps as f32);
        let next_p = if k == steps {
            center + n1 * radius
        } else {
            center + Vec2::new(ang.cos(), ang.sin()) * radius
        };
        builder.tri_ccw(
            center,
            Vec2::new(0.5, v_coord),
            prev_p,
            Vec2::new(u_out, v_coord),
            next_p,
            Vec2::new(u_out, v_coord),
        );
        prev_p = next_p;
    }
    delta = 0.0;
    let _ = delta;
}

fn emit_cap(
    builder: &mut StrokeMeshBuilder,
    tip: Vec2,
    outward: Vec2,
    left: Vec2,
    half_w: f32,
    cap: LineCap,
    tol: f32,
    v_coord: f32,
) {
    match cap {
        LineCap::Butt => {}
        LineCap::Square => {
            let off = left * half_w;
            let ext = outward * half_w;
            let a = tip - off;
            let b = tip + off;
            let c = tip + off + ext;
            let d = tip - off + ext;
            builder.tri_ccw(a, Vec2::new(1.0, v_coord), b, Vec2::new(0.0, v_coord), c, Vec2::new(0.0, v_coord));
            builder.tri_ccw(a, Vec2::new(1.0, v_coord), c, Vec2::new(0.0, v_coord), d, Vec2::new(1.0, v_coord));
        }
        LineCap::Round => {
            let a0 = (-left).y.atan2((-left).x);
            let sign = if (-left).perp_dot(outward) >= 0.0 { 1.0_f32 } else { -1.0_f32 };
            let max_step = if tol >= half_w {
                PI * 0.5
            } else {
                (2.0 * (1.0 - tol / half_w).clamp(-1.0, 1.0).acos()).clamp(0.05, PI * 0.5)
            };
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let steps = (PI / max_step).ceil().clamp(2.0, 128.0) as usize;
            let mut prev_p = tip - left * half_w;
            for k in 1..=steps {
                let ang = a0 + sign * PI * (k as f32 / steps as f32);
                let next_p = if k == steps {
                    tip + left * half_w
                } else {
                    tip + Vec2::new(ang.cos(), ang.sin()) * half_w
                };
                builder.tri_ccw(
                    tip,
                    Vec2::new(0.5, v_coord),
                    prev_p,
                    Vec2::new(0.5, v_coord),
                    next_p,
                    Vec2::new(0.5, v_coord),
                );
                prev_p = next_p;
            }
        }
    }
}
