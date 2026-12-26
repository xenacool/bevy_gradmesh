//! 2D boolean path clipping, stroke expansion, and polygon offsetting on
//! arbitrary freeform and Bezier outlines.
//!
//! Enabled by the `path-ops` Cargo feature (on by default).
//!
//! All operations return editable [`Polygon2d`] contours (counter-clockwise
//! outer ring, clockwise hole rings) that convert directly into Bevy meshes via
//! [`Polygon2d::to_shape`] and [`Polygon2d::to_extruded_shape`].

mod flatten;
mod mesh;
mod ops;

use std::fmt;

use bevy::math::Vec2;
use bevy::render::mesh::Mesh;

use crate::{Shape, ShapeDetail};

/// Default flatness / arc approximation tolerance used when none is specified.
pub const DEFAULT_TOLERANCE: f32 = 0.01;

/// Default miter limit (`4.0`, matching SVG and Canvas defaults).
pub const DEFAULT_MITER_LIMIT: f32 = 4.0;

/// Errors returned by 2D path operations on invalid inputs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PathOpError {
    /// A coordinate or offset distance was `NaN` or infinite.
    NonFinite,
    /// Flattening or arc tolerance was `<= 0.0` or non-finite.
    InvalidTolerance(f32),
    /// Stroke width was `< 0.0` or non-finite.
    InvalidWidth(f32),
    /// Miter limit was `< 1.0` or non-finite.
    InvalidMiterLimit(f32),
    /// Dash array was empty, had negative/non-finite lengths, zero total period,
    /// or a non-finite dash offset.
    InvalidDashPattern,
}

impl fmt::Display for PathOpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::NonFinite => write!(f, "path operation received a non-finite coordinate or offset"),
            Self::InvalidTolerance(t) => {
                write!(f, "path operation tolerance must be finite and > 0, got {t}")
            }
            Self::InvalidWidth(w) => {
                write!(f, "stroke width must be finite and >= 0, got {w}")
            }
            Self::InvalidMiterLimit(m) => {
                write!(f, "miter limit must be finite and >= 1, got {m}")
            }
            Self::InvalidDashPattern => {
                write!(f, "dash pattern must have finite non-negative lengths with positive period")
            }
        }
    }
}

impl std::error::Error for PathOpError {}

/// A single drawing command inside a [`Path2d`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PathSegment {
    /// Starts a new subpath at the given point.
    MoveTo(Vec2),
    /// Straight line segment to the given point.
    LineTo(Vec2),
    /// Quadratic Bezier curve from the current point through `ctrl` to `to`.
    QuadTo { ctrl: Vec2, to: Vec2 },
    /// Cubic Bezier curve from the current point through `ctrl1` and `ctrl2` to `to`.
    CubicTo { ctrl1: Vec2, ctrl2: Vec2, to: Vec2 },
    /// Elliptical arc from the current point to `to` (SVG `A` parameterization).
    ///
    /// `radii` are `(rx, ry)`, `x_rotation` is the ellipse rotation in radians,
    /// `large_arc` chooses the arc spanning `> PI`, and `sweep` chooses the
    /// positive-angle (counter-clockwise in Y-up) direction.
    ArcTo {
        radii: Vec2,
        x_rotation: f32,
        large_arc: bool,
        sweep: bool,
        to: Vec2,
    },
    /// Closes the current subpath back to its starting point.
    Close,
}

/// A flattened polyline extracted from a [`Path2d`] subpath.
#[derive(Debug, Clone, PartialEq)]
pub struct FlattenedSubpath {
    /// Ordered vertices of the subpath (closing duplicate stripped when `closed` is true).
    pub points: Vec<Vec2>,
    /// Whether this subpath was explicitly closed with [`PathSegment::Close`].
    pub closed: bool,
}

/// A 2D vector path composed of lines, quadratic Beziers, and cubic Beziers.
///
/// May contain multiple open or closed subpaths.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Path2d {
    segments: Vec<PathSegment>,
}

impl Path2d {
    /// Creates an empty path.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a path from a single polyline (`closed = true` appends [`PathSegment::Close`]).
    #[must_use]
    pub fn from_points(points: &[Vec2], closed: bool) -> Self {
        let mut path = Self::new();
        if let Some((&first, rest)) = points.split_first() {
            path.move_to(first);
            for &p in rest {
                path.line_to(p);
            }
            if closed {
                path.close();
            }
        }
        path
    }

    /// Creates a closed path containing a [`Polygon2d`]'s outer ring and all of its holes.
    #[must_use]
    pub fn from_polygon(polygon: &Polygon2d) -> Self {
        let mut path = Self::from_points(&polygon.outer, true);
        for hole in &polygon.holes {
            if let Some((&first, rest)) = hole.split_first() {
                path.move_to(first);
                for &p in rest {
                    path.line_to(p);
                }
                path.close();
            }
        }
        path
    }

    /// Starts a new subpath at `p`.
    pub fn move_to(&mut self, p: Vec2) -> &mut Self {
        self.segments.push(PathSegment::MoveTo(p));
        self
    }

    /// Appends a straight segment to `p`.
    pub fn line_to(&mut self, p: Vec2) -> &mut Self {
        self.segments.push(PathSegment::LineTo(p));
        self
    }

    /// Appends a quadratic Bezier curve through `ctrl` to `to`.
    pub fn quad_to(&mut self, ctrl: Vec2, to: Vec2) -> &mut Self {
        self.segments.push(PathSegment::QuadTo { ctrl, to });
        self
    }

    /// Appends a cubic Bezier curve through `ctrl1` and `ctrl2` to `to`.
    pub fn cubic_to(&mut self, ctrl1: Vec2, ctrl2: Vec2, to: Vec2) -> &mut Self {
        self.segments.push(PathSegment::CubicTo { ctrl1, ctrl2, to });
        self
    }

    /// Appends an elliptical arc to `to` (SVG `A` parameterization).
    pub fn arc_to(
        &mut self,
        radii: Vec2,
        x_rotation: f32,
        large_arc: bool,
        sweep: bool,
        to: Vec2,
    ) -> &mut Self {
        self.segments.push(PathSegment::ArcTo {
            radii,
            x_rotation,
            large_arc,
            sweep,
            to,
        });
        self
    }

    /// Appends a circular arc to `to` defined by a CAD/DXF `bulge = tan(sweep / 4)`.
    ///
    /// Positive `bulge` curves counter-clockwise (left of chord); negative curves
    /// clockwise; `bulge == 0.0` appends a straight segment.
    pub fn arc_from_bulge(&mut self, to: Vec2, bulge: f32) -> &mut Self {
        if !bulge.is_finite() {
            return self.arc_to(Vec2::splat(f32::NAN), 0.0, false, false, to);
        }
        if bulge.abs() <= 1e-7 {
            return self.line_to(to);
        }
        let from = self.current_point();
        let Some(from) = from else {
            return self.line_to(to);
        };
        let chord = from.distance(to);
        if chord <= 1e-7 {
            return self;
        }
        let b = bulge.abs();
        let radius = chord * (1.0 + b * b) / (4.0 * b);
        let large_arc = b > 1.0;
        let sweep = bulge > 0.0;
        self.arc_to(Vec2::splat(radius), 0.0, large_arc, sweep, to)
    }

    fn current_point(&self) -> Option<Vec2> {
        let mut start = None;
        let mut cursor = None;
        for &seg in &self.segments {
            match seg {
                PathSegment::MoveTo(p) => {
                    start = Some(p);
                    cursor = Some(p);
                }
                PathSegment::LineTo(p)
                | PathSegment::QuadTo { to: p, .. }
                | PathSegment::CubicTo { to: p, .. }
                | PathSegment::ArcTo { to: p, .. } => {
                    if start.is_none() {
                        start = Some(p);
                    }
                    cursor = Some(p);
                }
                PathSegment::Close => {
                    cursor = start;
                }
            }
        }
        cursor
    }

    /// Closes the current subpath.
    pub fn close(&mut self) -> &mut Self {
        self.segments.push(PathSegment::Close);
        self
    }

    /// Returns the raw segment commands of this path.
    #[must_use]
    pub fn segments(&self) -> &[PathSegment] {
        &self.segments
    }

    /// Returns `true` if the path contains no segments.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.segments.is_empty()
    }

    /// Adaptively flattens all curves into polylines within `tolerance` of the
    /// exact curve.
    pub fn flatten(&self, tolerance: f32) -> Result<Vec<FlattenedSubpath>, PathOpError> {
        flatten::flatten_segments(&self.segments, tolerance)
    }
}

/// An editable 2D polygon with a counter-clockwise outer ring and zero or more
/// clockwise hole rings.
#[derive(Debug, Clone, PartialEq)]
pub struct Polygon2d {
    /// Outer boundary vertices, wound counter-clockwise.
    pub outer: Vec<Vec2>,
    /// Interior hole boundaries, each wound clockwise.
    pub holes: Vec<Vec<Vec2>>,
}

impl Polygon2d {
    /// Creates a polygon with no holes.
    #[must_use]
    pub fn new(outer: Vec<Vec2>) -> Self {
        Self {
            outer,
            holes: Vec::new(),
        }
    }

    /// Creates a polygon with explicit hole rings.
    #[must_use]
    pub fn with_holes(outer: Vec<Vec2>, holes: Vec<Vec<Vec2>>) -> Self {
        Self { outer, holes }
    }

    /// Signed area of the polygon (outer area plus signed hole areas).
    /// For a canonical CCW outer + CW holes polygon, this is strictly positive.
    #[must_use]
    pub fn signed_area(&self) -> f32 {
        let mut total = ops::ring_signed_area(&self.outer);
        for hole in &self.holes {
            total += ops::ring_signed_area(hole);
        }
        total
    }

    /// Non-negative net area of the polygon (`|outer| - sum(|holes|)`).
    #[must_use]
    pub fn area(&self) -> f32 {
        let outer = ops::ring_signed_area(&self.outer).abs();
        let holes: f32 = self.holes.iter().map(|h| ops::ring_signed_area(h).abs()).sum();
        (outer - holes).max(0.0)
    }

    /// Converts this polygon into a closed [`Path2d`] containing its outer ring and holes.
    #[must_use]
    pub fn to_path(&self) -> Path2d {
        Path2d::from_polygon(self)
    }

    /// Converts this polygon into a flat 2D [`Shape`] ready for `Mesh2d` rendering.
    #[must_use]
    pub fn to_shape(&self, detail: ShapeDetail) -> Shape {
        if self.holes.is_empty() {
            Shape::arbitrary_polygon(self.outer.clone(), detail)
        } else {
            Shape::arbitrary_polygon_with_holes(self.outer.clone(), self.holes.clone(), detail)
        }
    }

    /// Converts this polygon into a 3D extruded [`Shape`] with the given `depth`,
    /// rim bevel `roundness` (`0.0..=1.0`), and `detail`.
    #[must_use]
    pub fn to_extruded_shape(&self, depth: f32, roundness: f32, detail: ShapeDetail) -> Shape {
        if self.holes.is_empty() {
            Shape::extruded_polygon(self.outer.clone(), depth, roundness, detail)
        } else {
            Shape::extruded_polygon_with_holes(
                self.outer.clone(),
                self.holes.clone(),
                depth,
                roundness,
                detail,
            )
        }
    }
}

/// Fill rule determining interior membership for self-intersecting or nested contours.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FillRule {
    /// Alternates inside/outside on each boundary crossing.
    EvenOdd,
    /// Inside wherever the winding number is non-zero (standard for CCW outer / CW holes).
    #[default]
    NonZero,
}

/// 2D boolean operation between a subject and clip shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BoolOp {
    /// Area covered by `subject` or `clip` (`A ∪ B`).
    Union,
    /// Area covered by both `subject` and `clip` (`A ∩ B`).
    Intersect,
    /// Area covered by `subject` but outside `clip` (`A \ B`).
    Subtract,
    /// Area covered by `subject` or `clip`, excluding their overlap (`A ⊕ B`).
    Xor,
    /// Full planar partition into non-overlapping editable pieces (`A \ B`, `A ∩ B`, `B \ A`).
    Divide,
}

/// Endpoint cap style for open strokes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum LineCap {
    /// Flat cap ending exactly at the endpoint.
    #[default]
    Butt,
    /// Semicircular cap of radius `width / 2` centered on the endpoint.
    Round,
    /// Flat cap extended past the endpoint by `width / 2`.
    Square,
}

/// Corner join style for strokes and polygon offsets.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum LineJoin {
    /// Flat bevel across the outside of the corner.
    #[default]
    Bevel,
    /// Sharp mitered corner, falling back to bevel when `1 / sin(angle / 2) > limit`.
    Miter(f32),
    /// Circular arc around the corner.
    Round,
}

/// Configuration for [`expand_stroke`] and [`stroke_to_mesh`].
#[derive(Debug, Clone, PartialEq)]
pub struct StrokeOptions {
    /// Full stroke width (radius is `width / 2`).
    pub width: f32,
    /// Cap applied at the start of open subpaths.
    pub start_cap: LineCap,
    /// Cap applied at the end of open subpaths.
    pub end_cap: LineCap,
    /// Join style at corners between segments.
    pub join: LineJoin,
    /// Maximum geometric deviation for curve flattening and round caps/joins.
    pub tolerance: f32,
    /// Optional SVG-style alternating `[dash, gap, ...]` lengths in world units.
    /// `None` draws a solid stroke with zero heap allocation.
    pub dash_array: Option<Vec<f32>>,
    /// Starting phase offset along `dash_array` in world units.
    pub dash_offset: f32,
}

impl StrokeOptions {
    /// Creates stroke options with the given width, butt caps, bevel joins, and default tolerance.
    #[must_use]
    pub fn new(width: f32) -> Self {
        Self {
            width,
            start_cap: LineCap::Butt,
            end_cap: LineCap::Butt,
            join: LineJoin::Bevel,
            tolerance: DEFAULT_TOLERANCE,
            dash_array: None,
            dash_offset: 0.0,
        }
    }

    /// Sets both start and end caps.
    #[must_use]
    pub fn with_caps(mut self, cap: LineCap) -> Self {
        self.start_cap = cap;
        self.end_cap = cap;
        self
    }

    /// Sets the start cap for open subpaths.
    #[must_use]
    pub fn with_start_cap(mut self, cap: LineCap) -> Self {
        self.start_cap = cap;
        self
    }

    /// Sets the end cap for open subpaths.
    #[must_use]
    pub fn with_end_cap(mut self, cap: LineCap) -> Self {
        self.end_cap = cap;
        self
    }

    /// Sets the corner join style.
    #[must_use]
    pub fn with_join(mut self, join: LineJoin) -> Self {
        self.join = join;
        self
    }

    /// Sets the curve flattening and round cap/join approximation tolerance.
    #[must_use]
    pub fn with_tolerance(mut self, tolerance: f32) -> Self {
        self.tolerance = tolerance;
        self
    }

    /// Sets an SVG-style alternating `[dash, gap, ...]` pattern in world units.
    #[must_use]
    pub fn with_dash_array(mut self, dash_array: impl Into<Vec<f32>>) -> Self {
        self.dash_array = Some(dash_array.into());
        self
    }

    /// Sets the starting phase offset along `dash_array` in world units.
    #[must_use]
    pub fn with_dash_offset(mut self, dash_offset: f32) -> Self {
        self.dash_offset = dash_offset;
        self
    }
}

/// Configuration for [`offset_polygons`] and [`offset_path`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OffsetOptions {
    /// Corner join style for offset edges.
    pub join: LineJoin,
    /// Maximum geometric deviation for curve flattening and round joins.
    pub tolerance: f32,
}

impl Default for OffsetOptions {
    fn default() -> Self {
        Self {
            join: LineJoin::Miter(DEFAULT_MITER_LIMIT),
            tolerance: DEFAULT_TOLERANCE,
        }
    }
}

impl OffsetOptions {
    /// Creates offset options with the given join style and default tolerance.
    #[must_use]
    pub fn new(join: LineJoin) -> Self {
        Self {
            join,
            tolerance: DEFAULT_TOLERANCE,
        }
    }

    /// Sets the curve flattening and round join approximation tolerance.
    #[must_use]
    pub fn with_tolerance(mut self, tolerance: f32) -> Self {
        self.tolerance = tolerance;
        self
    }
}

/// Runs a 2D boolean operation on two arbitrary [`Path2d`] outlines (including
/// quadratic and cubic Beziers), returning editable [`Polygon2d`] results.
pub fn boolean_paths(
    subject: &Path2d,
    clip: &Path2d,
    op: BoolOp,
    fill_rule: FillRule,
    tolerance: f32,
) -> Result<Vec<Polygon2d>, PathOpError> {
    ops::boolean_paths_impl(subject, clip, op, fill_rule, tolerance)
}

/// Runs a 2D boolean operation directly on two slices of [`Polygon2d`].
pub fn boolean_polygons(
    subject: &[Polygon2d],
    clip: &[Polygon2d],
    op: BoolOp,
    fill_rule: FillRule,
) -> Result<Vec<Polygon2d>, PathOpError> {
    ops::boolean_polygons_impl(subject, clip, op, fill_rule)
}

/// Resolves self-intersections and normalizes a single arbitrary [`Path2d`]
/// into canonical non-overlapping [`Polygon2d`] outlines.
pub fn normalize_path(
    path: &Path2d,
    fill_rule: FillRule,
    tolerance: f32,
) -> Result<Vec<Polygon2d>, PathOpError> {
    ops::normalize_path_impl(path, fill_rule, tolerance)
}

/// Expands the stroke of an open or closed [`Path2d`] (including Bezier curves,
/// arcs, and optional dashes) into clean, non-self-intersecting editable
/// [`Polygon2d`] contours.
pub fn expand_stroke(path: &Path2d, options: StrokeOptions) -> Result<Vec<Polygon2d>, PathOpError> {
    ops::expand_stroke_impl(path, &options)
}

/// Directly tessellates a [`Path2d`] stroke (caps, joins, and optional dashes)
/// into a flat 2D Bevy [`Mesh`] (`+Z` normals) without running a boolean union pass.
pub fn stroke_to_mesh(path: &Path2d, options: &StrokeOptions) -> Result<Mesh, PathOpError> {
    mesh::stroke_to_mesh_impl(path, options)
}

/// Offsets closed [`Polygon2d`] contours outward (`delta > 0`) or inward (`delta < 0`),
/// resolving self-intersections, pinch-offs, and hole merges.
pub fn offset_polygons(
    polygons: &[Polygon2d],
    delta: f32,
    options: OffsetOptions,
) -> Result<Vec<Polygon2d>, PathOpError> {
    ops::offset_polygons_impl(polygons, delta, options)
}

/// Flattens, normalizes, and offsets an arbitrary [`Path2d`] outward (`delta > 0`)
/// or inward (`delta < 0`).
pub fn offset_path(
    path: &Path2d,
    delta: f32,
    fill_rule: FillRule,
    options: OffsetOptions,
) -> Result<Vec<Polygon2d>, PathOpError> {
    ops::offset_path_impl(path, delta, fill_rule, options)
}
