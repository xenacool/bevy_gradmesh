//! Adaptive flatness-bounded flattening of 2D paths and Bezier curves.

use bevy::math::Vec2;

use super::{FlattenedSubpath, PathOpError, PathSegment};

/// Caps recursive Bezier subdivision at `2^16 = 65_536` segments per curve so
/// extreme coordinate ranges or tiny tolerances cannot overflow the stack.
const MAX_SUBDIV_DEPTH: u32 = 16;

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
/// deviation from any quadratic or cubic Bezier curve is at most `tolerance`.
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
///
/// The parametric deviation `||B(t) - lerp(p0, p2, t)||` attains its maximum at
/// `t = 0.5`, where it equals `0.5 * ||p1 - 0.5 * (p0 + p2)||`.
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
///
/// For all `t in [0, 1]`,
/// `||B(t) - lerp(p0, p3, t)|| <= 0.75 * max(||p1 - L(1/3)||, ||p2 - L(2/3)||)`.
/// This conservative bound holds even on self-intersecting loops and cusps.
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
    // (0.75)^2 = 9/16 = 0.5625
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
