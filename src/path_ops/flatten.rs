//! Adaptive flatness-bounded flattening of 2D paths, Bezier curves, elliptical
//! arcs, and arc-length dash slicing.

use std::f64::consts::{PI, TAU};

use bevy::math::Vec2;

use super::{FlattenedSubpath, PathOpError, PathSegment};

/// Caps recursive Bezier subdivision at `2^16 = 65_536` segments per curve so
/// extreme coordinate ranges or tiny tolerances cannot overflow the stack.
const MAX_SUBDIV_DEPTH: u32 = 16;

/// Caps arc subdivision to prevent unbounded allocations on huge radii with tiny tolerances.
const MAX_ARC_STEPS: usize = 65_536;

/// Squared distance threshold below which consecutive vertices are collapsed.
const DEDUP_EPS_SQ: f32 = 1e-12;

/// Validates that a tolerance is finite and strictly positive.
pub(super) fn validate_tolerance(tolerance: f32) -> Result<f32, PathOpError> {
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Err(PathOpError::InvalidTolerance(tolerance));
    }
    Ok(tolerance)
}

fn validate_point(p: Vec2) -> Result<Vec2, PathOpError> {
    if !p.is_finite() {
        return Err(PathOpError::NonFinite);
    }
    Ok(p)
}

/// Flattens a sequence of [`PathSegment`] commands into polylines whose maximum
/// deviation from any Bezier or elliptical arc curve is at most `tolerance`.
pub(super) fn flatten_segments(
    segments: &[PathSegment],
    tolerance: f32,
) -> Result<Vec<FlattenedSubpath>, PathOpError> {
    let tol = validate_tolerance(tolerance)?;
    let tol_sq = tol * tol;

    let mut subpaths: Vec<FlattenedSubpath> = Vec::new();
    let mut current: Vec<Vec2> = Vec::new();
    let mut start = Vec2::ZERO;
    let mut cursor = Vec2::ZERO;
    let mut has_cursor = false;

    for &seg in segments {
        match seg {
            PathSegment::MoveTo(p) => {
                let p = validate_point(p)?;
                flush_subpath(&mut subpaths, &mut current, false);
                current.push(p);
                start = p;
                cursor = p;
                has_cursor = true;
            }
            PathSegment::LineTo(p) => {
                let p = validate_point(p)?;
                if has_cursor {
                    push_dedup(&mut current, p);
                } else {
                    current.push(p);
                    start = p;
                    has_cursor = true;
                }
                cursor = p;
            }
            PathSegment::QuadTo { ctrl, to } => {
                let ctrl = validate_point(ctrl)?;
                let to = validate_point(to)?;
                if has_cursor {
                    flatten_quad(cursor, ctrl, to, tol_sq, 0, &mut current);
                } else {
                    current.push(to);
                    start = to;
                    has_cursor = true;
                }
                cursor = to;
            }
            PathSegment::CubicTo { ctrl1, ctrl2, to } => {
                let ctrl1 = validate_point(ctrl1)?;
                let ctrl2 = validate_point(ctrl2)?;
                let to = validate_point(to)?;
                if has_cursor {
                    flatten_cubic(cursor, ctrl1, ctrl2, to, tol_sq, 0, &mut current);
                } else {
                    current.push(to);
                    start = to;
                    has_cursor = true;
                }
                cursor = to;
            }
            PathSegment::ArcTo {
                radii,
                x_rotation,
                large_arc,
                sweep,
                to,
            } => {
                let radii = validate_point(radii)?;
                if !x_rotation.is_finite() {
                    return Err(PathOpError::NonFinite);
                }
                let to = validate_point(to)?;
                if has_cursor {
                    flatten_arc(cursor, radii, x_rotation, large_arc, sweep, to, tol, &mut current);
                } else {
                    current.push(to);
                    start = to;
                    has_cursor = true;
                }
                cursor = to;
            }
            PathSegment::Close => {
                if has_cursor {
                    flush_subpath(&mut subpaths, &mut current, true);
                    cursor = start;
                    has_cursor = false;
                }
            }
        }
    }

    flush_subpath(&mut subpaths, &mut current, false);
    Ok(subpaths)
}

fn push_dedup(out: &mut Vec<Vec2>, p: Vec2) {
    if out.last().is_none_or(|prev| prev.distance_squared(p) > DEDUP_EPS_SQ) {
        out.push(p);
    }
}

fn flush_subpath(subpaths: &mut Vec<FlattenedSubpath>, current: &mut Vec<Vec2>, closed: bool) {
    if current.is_empty() {
        return;
    }
    let mut pts = std::mem::take(current);
    if closed {
        while pts.len() > 1 && pts[0].distance_squared(pts[pts.len() - 1]) <= DEDUP_EPS_SQ {
            pts.pop();
        }
    }
    if !pts.is_empty() {
        subpaths.push(FlattenedSubpath {
            points: pts,
            closed,
        });
    }
}

/// Adaptive De Casteljau flattening for a quadratic Bezier `(p0, p1, p2)`.
fn flatten_quad(
    p0: Vec2,
    p1: Vec2,
    p2: Vec2,
    tol_sq: f32,
    depth: u32,
    out: &mut Vec<Vec2>,
) {
    let chord_mid = (p0 + p2) * 0.5;
    let err = (p1 - chord_mid) * 0.5;
    if depth >= MAX_SUBDIV_DEPTH || err.length_squared() <= tol_sq {
        push_dedup(out, p2);
        return;
    }
    let q0 = (p0 + p1) * 0.5;
    let q1 = (p1 + p2) * 0.5;
    let mid = (q0 + q1) * 0.5;
    flatten_quad(p0, q0, mid, tol_sq, depth + 1, out);
    flatten_quad(mid, q1, p2, tol_sq, depth + 1, out);
}

/// Adaptive De Casteljau flattening for a cubic Bezier `(p0, p1, p2, p3)`.
fn flatten_cubic(
    p0: Vec2,
    p1: Vec2,
    p2: Vec2,
    p3: Vec2,
    tol_sq: f32,
    depth: u32,
    out: &mut Vec<Vec2>,
) {
    let l1 = p0.lerp(p3, 1.0 / 3.0);
    let l2 = p0.lerp(p3, 2.0 / 3.0);
    let d1_sq = (p1 - l1).length_squared();
    let d2_sq = (p2 - l2).length_squared();
    let max_err_sq = 0.5625 * d1_sq.max(d2_sq);
    if depth >= MAX_SUBDIV_DEPTH || max_err_sq <= tol_sq {
        push_dedup(out, p3);
        return;
    }
    let q0 = (p0 + p1) * 0.5;
    let q1 = (p1 + p2) * 0.5;
    let q2 = (p2 + p3) * 0.5;
    let r0 = (q0 + q1) * 0.5;
    let r1 = (q1 + q2) * 0.5;
    let mid = (r0 + r1) * 0.5;
    flatten_cubic(p0, q0, r0, mid, tol_sq, depth + 1, out);
    flatten_cubic(mid, r1, q2, p3, tol_sq, depth + 1, out);
}

/// Exact SVG F.6.5/F.6.6 elliptical arc flattening with sagitta error `<= tol`.
fn flatten_arc(
    from: Vec2,
    radii: Vec2,
    x_rotation: f32,
    large_arc: bool,
    sweep: bool,
    to: Vec2,
    tol: f32,
    out: &mut Vec<Vec2>,
) {
    if from.distance_squared(to) <= DEDUP_EPS_SQ {
        return;
    }
    let mut rx = f64::from(radii.x.abs());
    let mut ry = f64::from(radii.y.abs());
    if rx <= 1e-9 || ry <= 1e-9 {
        push_dedup(out, to);
        return;
    }

    let phi = f64::from(x_rotation);
    let (sin_phi, cos_phi) = phi.sin_cos();

    let dx2 = 0.5 * (f64::from(from.x) - f64::from(to.x));
    let dy2 = 0.5 * (f64::from(from.y) - f64::from(to.y));
    let x1p = cos_phi * dx2 + sin_phi * dy2;
    let y1p = -sin_phi * dx2 + cos_phi * dy2;

    let rx_sq = rx * rx;
    let ry_sq = ry * ry;
    let x1p_sq = x1p * x1p;
    let y1p_sq = y1p * y1p;

    let lambda = x1p_sq / rx_sq + y1p_sq / ry_sq;
    if lambda > 1.0 {
        let s = lambda.sqrt();
        rx *= s;
        ry *= s;
    }
    let rx_sq = rx * rx;
    let ry_sq = ry * ry;

    let num = (rx_sq * ry_sq - rx_sq * y1p_sq - ry_sq * x1p_sq).max(0.0);
    let den = (rx_sq * y1p_sq + ry_sq * x1p_sq).max(1e-30);
    let factor = (num / den).sqrt() * if large_arc == sweep { -1.0 } else { 1.0 };
    let cxp = factor * (rx * y1p / ry);
    let cyp = factor * (-ry * x1p / rx);

    let mid_x = 0.5 * (f64::from(from.x) + f64::from(to.x));
    let mid_y = 0.5 * (f64::from(from.y) + f64::from(to.y));
    let cx = cos_phi * cxp - sin_phi * cyp + mid_x;
    let cy = sin_phi * cxp + cos_phi * cyp + mid_y;

    let ux = (x1p - cxp) / rx;
    let uy = (y1p - cyp) / ry;
    let vx = (-x1p - cxp) / rx;
    let vy = (-y1p - cyp) / ry;

    let theta1 = vec_angle(1.0, 0.0, ux, uy);
    let mut dtheta = vec_angle(ux, uy, vx, vy);
    if !sweep && dtheta > 0.0 {
        dtheta -= TAU;
    } else if sweep && dtheta < 0.0 {
        dtheta += TAU;
    }

    let r_max = rx.max(ry);
    let tol64 = f64::from(tol);
    let max_step = if tol64 >= r_max {
        PI * 0.5
    } else {
        (2.0 * (1.0 - tol64 / r_max).clamp(-1.0, 1.0).acos()).max(1e-4)
    };
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let steps = (dtheta.abs() / max_step).ceil().clamp(1.0, MAX_ARC_STEPS as f64) as usize;

    for k in 1..steps {
        let theta = theta1 + dtheta * (k as f64 / steps as f64);
        let (st, ct) = theta.sin_cos();
        let ex = rx * ct;
        let ey = ry * st;
        let px = cos_phi * ex - sin_phi * ey + cx;
        let py = sin_phi * ex + cos_phi * ey + cy;
        #[allow(clippy::cast_possible_truncation)]
        push_dedup(out, Vec2::new(px as f32, py as f32));
    }
    push_dedup(out, to);
}

fn vec_angle(ux: f64, uy: f64, vx: f64, vy: f64) -> f64 {
    let cross = ux * vy - uy * vx;
    let dot = ux * vx + uy * vy;
    cross.atan2(dot)
}

/// Validates and slices flattened subpaths into open dashed intervals per SVG
/// `stroke-dasharray` / `stroke-dashoffset` rules.
pub(super) fn slice_dashed_subpaths(
    subpaths: Vec<FlattenedSubpath>,
    dash_array: &[f32],
    dash_offset: f32,
) -> Result<Vec<FlattenedSubpath>, PathOpError> {
    if !dash_offset.is_finite() {
        return Err(PathOpError::InvalidDashPattern);
    }
    if dash_array.is_empty() || dash_array.iter().any(|&d| !d.is_finite() || d < 0.0) {
        return Err(PathOpError::InvalidDashPattern);
    }
    let mut pattern: Vec<f32> = dash_array.to_vec();
    if pattern.len() % 2 == 1 {
        pattern.extend_from_within(..);
    }
    let period: f32 = pattern.iter().sum();
    if !period.is_finite() || period <= 1e-9 {
        return Err(PathOpError::InvalidDashPattern);
    }

    let start_offset = dash_offset.rem_euclid(period);
    let mut out = Vec::new();

    for sp in subpaths {
        if sp.points.len() < 2 {
            continue;
        }
        let seg_count = if sp.closed {
            sp.points.len()
        } else {
            sp.points.len() - 1
        };

        // Find initial pattern index and remaining length in that phase.
        let mut pat_idx = 0usize;
        let mut rem_in_phase = pattern[0];
        let mut advance = start_offset;
        while advance > 0.0 {
            if advance < rem_in_phase {
                rem_in_phase -= advance;
                advance = 0.0;
            } else {
                advance -= rem_in_phase;
                pat_idx = (pat_idx + 1) % pattern.len();
                rem_in_phase = pattern[pat_idx];
            }
        }

        let mut sp_dashes: Vec<Vec<Vec2>> = Vec::new();
        let mut active: Vec<Vec2> = Vec::new();
        let started_on = pat_idx % 2 == 0;

        for s in 0..seg_count {
            let a = sp.points[s];
            let b = sp.points[(s + 1) % sp.points.len()];
            let seg_len = a.distance(b);
            if seg_len <= 1e-9 {
                continue;
            }
            let mut pos = 0.0_f32;
            while pos < seg_len - 1e-9 {
                let is_on = pat_idx % 2 == 0;
                if rem_in_phase <= 1e-9 {
                    pat_idx = (pat_idx + 1) % pattern.len();
                    rem_in_phase = pattern[pat_idx];
                    continue;
                }
                let step = (seg_len - pos).min(rem_in_phase);
                let p0 = a.lerp(b, (pos / seg_len).clamp(0.0, 1.0));
                let p1 = a.lerp(b, ((pos + step) / seg_len).clamp(0.0, 1.0));
                if is_on {
                    if active.is_empty() {
                        active.push(p0);
                    }
                    push_dedup(&mut active, p1);
                }
                pos += step;
                rem_in_phase -= step;
                if rem_in_phase <= 1e-9 {
                    if is_on && active.len() >= 2 {
                        sp_dashes.push(std::mem::take(&mut active));
                    } else {
                        active.clear();
                    }
                    pat_idx = (pat_idx + 1) % pattern.len();
                    rem_in_phase = pattern[pat_idx];
                }
            }
        }
        let ended_on = !active.is_empty();
        if active.len() >= 2 {
            sp_dashes.push(active);
        }

        // Merge wrap-around dash on closed subpaths when both start and end are on.
        if sp.closed && started_on && ended_on && sp_dashes.len() > 1 {
            if let Some(mut last) = sp_dashes.pop() {
                if let Some(first) = sp_dashes.first_mut() {
                    if last.last().is_some_and(|p| p.distance_squared(first[0]) <= 1e-6) {
                        last.pop();
                    }
                    last.extend(first.iter().copied());
                    *first = last;
                }
            }
        }

        for pts in sp_dashes {
            if pts.len() >= 2 {
                out.push(FlattenedSubpath {
                    points: pts,
                    closed: false,
                });
            }
        }
    }

    Ok(out)
}
