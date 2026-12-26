//! `i_overlay`-backed 2D boolean clipping, stroke expansion, and offsetting.

use std::f32::consts::PI;

use bevy::math::Vec2;
use i_overlay::core::extract::BooleanExtractionBuffer;
use i_overlay::core::fill_rule::FillRule as IoFillRule;
use i_overlay::core::overlay_rule::OverlayRule;
use i_overlay::core::solver::Solver;
use i_overlay::float::overlay::{FloatOverlay, OverlayOptions};
use i_overlay::mesh::float::outline::offset::OutlineOffset;
use i_overlay::mesh::float::stroke::offset::StrokeOffset;
use i_overlay::mesh::float::style::{
    LineCap as IoLineCap, LineJoin as IoLineJoin, OutlineStyle, StrokeStyle,
};

use super::flatten::{slice_dashed_subpaths, validate_tolerance};
use super::{
    BoolOp, FillRule, LineCap, LineJoin, OffsetOptions, Path2d, PathOpError, Polygon2d,
    StrokeOptions,
};

type Contour = Vec<[f32; 2]>;
type Shapes = Vec<Vec<Contour>>;

/// Minimum squared distance between consecutive ring vertices after extraction.
const CLEAN_EPS_SQ: f32 = 1e-12;
/// Minimum absolute signed area for a valid output ring.
const MIN_RING_AREA: f32 = 1e-9;

fn to_io_fill_rule(rule: FillRule) -> IoFillRule {
    match rule {
        FillRule::EvenOdd => IoFillRule::EvenOdd,
        FillRule::NonZero => IoFillRule::NonZero,
    }
}

fn validate_polygons(polygons: &[Polygon2d]) -> Result<Vec<Contour>, PathOpError> {
    let mut contours = Vec::new();
    for poly in polygons {
        validate_ring(&poly.outer)?;
        if poly.outer.len() >= 3 {
            contours.push(poly.outer.iter().map(|p| [p.x, p.y]).collect());
        }
        for hole in &poly.holes {
            validate_ring(hole)?;
            if hole.len() >= 3 {
                contours.push(hole.iter().map(|p| [p.x, p.y]).collect());
            }
        }
    }
    Ok(contours)
}

fn validate_ring(ring: &[Vec2]) -> Result<(), PathOpError> {
    if ring.iter().all(|p| p.is_finite()) {
        Ok(())
    } else {
        Err(PathOpError::NonFinite)
    }
}

fn path_to_closed_contours(path: &Path2d, tolerance: f32) -> Result<Vec<Contour>, PathOpError> {
    let subpaths = path.flatten(tolerance)?;
    Ok(subpaths
        .into_iter()
        .filter(|s| s.points.len() >= 3)
        .map(|s| s.points.into_iter().map(|p| [p.x, p.y]).collect())
        .collect())
}

fn overlay_options() -> OverlayOptions<f32, i64> {
    OverlayOptions::<f32, i64>::ogc()
}

fn run_boolean_contours(
    subj: &[Contour],
    clip: &[Contour],
    op: BoolOp,
    fill_rule: FillRule,
) -> Vec<Polygon2d> {
    let io_fill = to_io_fill_rule(fill_rule);

    if subj.is_empty() && clip.is_empty() {
        return Vec::new();
    }

    let mut overlay =
        FloatOverlay::<[f32; 2], i64>::from_subj_and_clip_custom(subj, clip, overlay_options(), Solver::AUTO);

    if op == BoolOp::Divide {
        let Some(graph) = overlay.build_graph_view(io_fill) else {
            return Vec::new();
        };
        let mut buf = BooleanExtractionBuffer::<i64>::default();
        let mut out = Vec::new();
        for rule in [
            OverlayRule::Difference,
            OverlayRule::Intersect,
            OverlayRule::InverseDifference,
        ] {
            let shapes = graph.extract_shapes(rule, &mut buf);
            out.extend(shapes_to_polygons(shapes));
        }
        return out;
    }

    let rule = match op {
        BoolOp::Union => OverlayRule::Union,
        BoolOp::Intersect => OverlayRule::Intersect,
        BoolOp::Subtract => OverlayRule::Difference,
        BoolOp::Xor => OverlayRule::Xor,
        BoolOp::Divide => unreachable!(),
    };
    let shapes = overlay.overlay(rule, io_fill);
    shapes_to_polygons(shapes)
}

pub(super) fn boolean_polygons_impl(
    subject: &[Polygon2d],
    clip: &[Polygon2d],
    op: BoolOp,
    fill_rule: FillRule,
) -> Result<Vec<Polygon2d>, PathOpError> {
    let subj = validate_polygons(subject)?;
    let clip = validate_polygons(clip)?;
    Ok(run_boolean_contours(&subj, &clip, op, fill_rule))
}

pub(super) fn boolean_paths_impl(
    subject: &Path2d,
    clip: &Path2d,
    op: BoolOp,
    fill_rule: FillRule,
    tolerance: f32,
) -> Result<Vec<Polygon2d>, PathOpError> {
    let tol = validate_tolerance(tolerance)?;
    let subj = path_to_closed_contours(subject, tol)?;
    let clip = path_to_closed_contours(clip, tol)?;
    Ok(run_boolean_contours(&subj, &clip, op, fill_rule))
}

pub(super) fn normalize_path_impl(
    path: &Path2d,
    fill_rule: FillRule,
    tolerance: f32,
) -> Result<Vec<Polygon2d>, PathOpError> {
    let tol = validate_tolerance(tolerance)?;
    let subj = path_to_closed_contours(path, tol)?;
    if subj.is_empty() {
        return Ok(Vec::new());
    }
    let mut overlay =
        FloatOverlay::<[f32; 2], i64>::from_subj_custom(&subj, overlay_options(), Solver::AUTO);
    let shapes = overlay.overlay(OverlayRule::Subject, to_io_fill_rule(fill_rule));
    Ok(shapes_to_polygons(shapes))
}

/// Computes the maximum arc step angle (radians) for a circular arc of `radius`
/// whose chord sagitta error is at most `tolerance`.
fn arc_step_angle(radius: f32, tolerance: f32) -> f32 {
    if radius <= 1e-9 {
        return 0.25 * PI;
    }
    let ratio = (tolerance / radius).clamp(1e-6, 0.99);
    let angle = 2.0 * (1.0 - ratio).acos();
    angle.clamp(0.01 * PI, 0.25 * PI)
}

fn validate_join(join: LineJoin, radius: f32, tolerance: f32) -> Result<IoLineJoin<f32>, PathOpError> {
    match join {
        LineJoin::Bevel => Ok(IoLineJoin::Bevel),
        LineJoin::Round => Ok(IoLineJoin::Round(arc_step_angle(radius, tolerance))),
        LineJoin::Miter(limit) => {
            if !limit.is_finite() || limit < 1.0 {
                return Err(PathOpError::InvalidMiterLimit(limit));
            }
            let min_angle = (2.0 * (1.0 / limit).clamp(0.0, 1.0).asin()).clamp(0.01 * PI, 0.99 * PI);
            Ok(IoLineJoin::Miter(min_angle))
        }
    }
}

fn to_io_cap(cap: LineCap, radius: f32, tolerance: f32) -> IoLineCap<[f32; 2]> {
    match cap {
        LineCap::Butt => IoLineCap::Butt,
        LineCap::Square => IoLineCap::Square,
        LineCap::Round => IoLineCap::Round(arc_step_angle(radius, tolerance)),
    }
}

pub(super) fn expand_stroke_impl(
    path: &Path2d,
    options: &StrokeOptions,
) -> Result<Vec<Polygon2d>, PathOpError> {
    if !options.width.is_finite() || options.width < 0.0 {
        return Err(PathOpError::InvalidWidth(options.width));
    }
    let tol = validate_tolerance(options.tolerance)?;
    let radius = options.width * 0.5;
    let join = validate_join(options.join, radius, tol)?;

    let mut subpaths = path.flatten(tol)?;
    if let Some(ref dashes) = options.dash_array {
        subpaths = slice_dashed_subpaths(subpaths, dashes, options.dash_offset)?;
    }
    if options.width == 0.0 || subpaths.is_empty() {
        return Ok(Vec::new());
    }

    let style = StrokeStyle::<[f32; 2]>::new(options.width)
        .start_cap(to_io_cap(options.start_cap, radius, tol))
        .end_cap(to_io_cap(options.end_cap, radius, tol))
        .line_join(join);

    let mut open_paths: Vec<Contour> = Vec::new();
    let mut closed_paths: Vec<Contour> = Vec::new();
    for sp in subpaths {
        if sp.points.len() < 2 {
            continue;
        }
        let contour: Contour = sp.points.into_iter().map(|p| [p.x, p.y]).collect();
        if sp.closed {
            closed_paths.push(contour);
        } else {
            open_paths.push(contour);
        }
    }

    let opts = overlay_options();
    let mut combined: Vec<Contour> = Vec::new();

    if !open_paths.is_empty() {
        let shapes = open_paths.stroke_custom_as::<i64>(style.clone(), false, opts);
        push_shape_contours(&mut combined, shapes);
    }
    if !closed_paths.is_empty() {
        let shapes = closed_paths.stroke_custom_as::<i64>(style, true, opts);
        push_shape_contours(&mut combined, shapes);
    }

    if combined.is_empty() {
        return Ok(Vec::new());
    }

    let mut overlay =
        FloatOverlay::<[f32; 2], i64>::from_subj_custom(&combined, opts, Solver::AUTO);
    let merged = overlay.overlay(OverlayRule::Subject, IoFillRule::NonZero);
    Ok(shapes_to_polygons(merged))
}

fn push_shape_contours(dst: &mut Vec<Contour>, shapes: Shapes) {
    for shape in shapes {
        for contour in shape {
            if contour.len() >= 3 {
                dst.push(contour);
            }
        }
    }
}

pub(super) fn offset_polygons_impl(
    polygons: &[Polygon2d],
    delta: f32,
    options: OffsetOptions,
) -> Result<Vec<Polygon2d>, PathOpError> {
    if !delta.is_finite() {
        return Err(PathOpError::NonFinite);
    }
    let tol = validate_tolerance(options.tolerance)?;
    let join = validate_join(options.join, delta.abs(), tol)?;

    let contours = validate_polygons(polygons)?;
    if contours.is_empty() {
        return Ok(Vec::new());
    }

    let opts = overlay_options();
    // Normalize input into canonical CCW outer / CW hole shapes before offsetting.
    let mut overlay =
        FloatOverlay::<[f32; 2], i64>::from_subj_custom(&contours, opts, Solver::AUTO);
    let normalized = overlay.overlay(OverlayRule::Subject, IoFillRule::NonZero);

    if delta == 0.0 || normalized.is_empty() {
        return Ok(shapes_to_polygons(normalized));
    }

    let style = OutlineStyle::new(delta).line_join(join);
    let shapes = normalized.outline_custom_as::<i64>(&style, opts);
    Ok(shapes_to_polygons(shapes))
}

pub(super) fn offset_path_impl(
    path: &Path2d,
    delta: f32,
    fill_rule: FillRule,
    options: OffsetOptions,
) -> Result<Vec<Polygon2d>, PathOpError> {
    if !delta.is_finite() {
        return Err(PathOpError::NonFinite);
    }
    let tol = validate_tolerance(options.tolerance)?;
    let normalized = normalize_path_impl(path, fill_rule, tol)?;
    offset_polygons_impl(&normalized, delta, options)
}

/// Converts `i_overlay` float shapes into canonical [`Polygon2d`] values,
/// enforcing CCW outer rings, CW hole rings, no duplicate consecutive vertices,
/// and non-degenerate area.
fn shapes_to_polygons(shapes: Shapes) -> Vec<Polygon2d> {
    let mut out = Vec::with_capacity(shapes.len());
    for shape in shapes {
        let mut iter = shape.into_iter();
        let Some(raw_outer) = iter.next() else {
            continue;
        };
        let Some(outer) = clean_ring(raw_outer, true) else {
            continue;
        };
        let holes = iter
            .filter_map(|raw_hole| clean_ring(raw_hole, false))
            .collect();
        out.push(Polygon2d { outer, holes });
    }
    out
}

fn clean_ring(raw: Contour, expect_ccw: bool) -> Option<Vec<Vec2>> {
    let mut pts: Vec<Vec2> = Vec::with_capacity(raw.len());
    for [x, y] in raw {
        let p = Vec2::new(x, y);
        if !p.is_finite() {
            return None;
        }
        if pts.last().is_none_or(|prev| prev.distance_squared(p) > CLEAN_EPS_SQ) {
            pts.push(p);
        }
    }
    while pts.len() > 1 && pts[0].distance_squared(pts[pts.len() - 1]) <= CLEAN_EPS_SQ {
        pts.pop();
    }
    if pts.len() < 3 {
        return None;
    }
    let area = ring_signed_area(&pts);
    if area.abs() <= MIN_RING_AREA {
        return None;
    }
    if (area > 0.0) != expect_ccw {
        pts.reverse();
    }
    Some(pts)
}

pub(super) fn ring_signed_area(ring: &[Vec2]) -> f32 {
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
    #[allow(clippy::cast_possible_truncation)]
    let area = (sum * 0.5) as f32;
    area
}
