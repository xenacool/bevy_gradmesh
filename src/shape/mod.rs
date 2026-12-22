//! Procedural mesh primitives with configurable detail levels.
//!
//! Each primitive generates watertight geometry with proper normals and UVs.

use bevy::color::{Color, ColorToComponents};
use bevy::math::{Rect, UVec2, Vec2, Vec3};
use bevy::render::mesh::Mesh;
use bevy::transform::components::Transform;

use crate::geometry;
use std::f32::consts::PI;
use std::hash::Hash;
use std::sync::Arc;

/// Mesh detail level controlling segment count.
mod builders;
mod lerp;
mod mesh_2d;
mod mesh_3d;

#[cfg(test)]
mod tests_advanced;
#[cfg(test)]
mod tests_core;
#[cfg(test)]
mod tests_mid;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ShapeDetail {
    /// Very low poly (8 segments)
    Minimal,
    /// Low poly (12 segments)
    Low,
    #[default]
    /// Medium poly (16 segments)
    Medium,
    /// High poly (24 segments)
    High,
    /// Very high poly (32 segments)
    Extreme,
}

impl ShapeDetail {
    /// Returns the segment count for this detail level.
    pub fn segments(self) -> u32 {
        match self {
            ShapeDetail::Minimal => 8,
            ShapeDetail::Low => 12,
            ShapeDetail::Medium => 16,
            ShapeDetail::High => 24,
            ShapeDetail::Extreme => 32,
        }
    }
}

/// Descriptor for a procedural primitive shape.
#[derive(Debug, Clone)]
pub struct Shape {
    kind: ShapeKind,
    detail: ShapeDetail,
}

impl PartialEq for Shape {
    fn eq(&self, other: &Self) -> bool {
        self.kind == other.kind && self.detail == other.detail
    }
}

impl Eq for Shape {}

impl std::hash::Hash for Shape {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.kind.hash(state);
        self.detail.hash(state);
    }
}

/// Axis-aligned bounding box of a shape's geometry, in the shape's local space.
///
/// Returned by [`Shape::bounds`] and [`Shape::bounds_2d`]. Empty shapes (for
/// example a polyline with fewer than two points) have a zero-sized box at the
/// origin.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ShapeBounds {
    /// Smallest corner.
    pub min: Vec3,
    /// Largest corner.
    pub max: Vec3,
}

impl From<ShapeBounds> for (Vec3, Vec3) {
    fn from(b: ShapeBounds) -> Self {
        (b.min, b.max)
    }
}

impl ShapeBounds {
    /// Bounds of a set of points; a zero box at the origin when empty.
    pub fn from_points(points: impl IntoIterator<Item = Vec3>) -> Self {
        let mut it = points.into_iter();
        let Some(first) = it.next() else {
            return Self::default();
        };
        let (min, max) = it.fold((first, first), |(lo, hi), p| (lo.min(p), hi.max(p)));
        Self { min, max }
    }

    /// Midpoint of the box.
    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    /// Full extent along each axis.
    pub fn size(&self) -> Vec3 {
        self.max - self.min
    }

    /// Half of [`ShapeBounds::size`].
    pub fn half_extents(&self) -> Vec3 {
        self.size() * 0.5
    }

    /// Footprint on the XY plane, for flat shapes and `Mesh2d` layout.
    pub fn rect_xy(&self) -> Rect {
        Rect::from_corners(self.min.truncate(), self.max.truncate())
    }
}

/// Local origin alignment applied to a [`ShapePart`] before its [`Transform`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Anchor {
    /// Keep the shape's native local origin (the default).
    #[default]
    Original,
    /// Shift local geometry so its bounding-box center sits at `(0, 0, 0)`.
    Center,
    /// Shift local geometry so its horizontal center sits at `(0, *, 0)` and `min.y == 0.0`.
    Base,
}

/// An opening cut through a [`Shape::wall_with_openings`] wall.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WallOpening {
    /// Rectangular opening centered at `center` (in wall XY coordinates) with `size`.
    Rect { center: Vec2, size: Vec2 },
    /// Arched opening centered at `center` (in wall XY coordinates) with total `width`,
    /// `height`, and arch curve `segments`.
    Arch {
        center: Vec2,
        width: f32,
        height: f32,
        segments: u32,
    },
}

/// Vertex/index slice and transformed bounds of one part inside a merged compound mesh.
#[derive(Debug, Clone, PartialEq)]
pub struct PartSpan {
    /// Range of vertices belonging to this part in the merged `Mesh`.
    pub vertices: std::ops::Range<usize>,
    /// Range of triangle indices belonging to this part in the merged `Mesh`.
    pub indices: std::ops::Range<usize>,
    /// Axis-aligned bounds of this part after anchoring and transform.
    pub bounds: ShapeBounds,
}

/// One piece of a [`Shape::compound`]: a shape placed by a transform, with an
/// optional vertex tint and local [`Anchor`].
///
/// Internal part stored inside [`ShapeKind::Compound`] so [`ShapeKind`] stays
/// independent of [`Shape`] and [`ShapePart`].
#[derive(Debug, Clone)]
pub(super) struct CompoundPart {
    pub(super) kind: ShapeKind,
    pub(super) detail: ShapeDetail,
    pub(super) transform: Transform,
    pub(super) tint: Option<Color>,
    pub(super) anchor: Anchor,
}

impl CompoundPart {
    fn tint_bits(&self) -> Option<[u32; 4]> {
        self.tint.map(|c| c.to_srgba().to_f32_array().map(f32::to_bits))
    }

    fn transform_bits(&self) -> [u32; 10] {
        transform_bits(&self.transform)
    }
}

impl PartialEq for CompoundPart {
    fn eq(&self, other: &Self) -> bool {
        self.kind == other.kind
            && self.detail == other.detail
            && self.transform_bits() == other.transform_bits()
            && self.tint_bits() == other.tint_bits()
            && self.anchor == other.anchor
    }
}

impl Eq for CompoundPart {}

impl std::hash::Hash for CompoundPart {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.kind.hash(state);
        self.detail.hash(state);
        self.transform_bits().hash(state);
        self.tint_bits().hash(state);
        self.anchor.hash(state);
    }
}

fn transform_bits(t: &Transform) -> [u32; 10] {
    let r = t.rotation.to_array();
    [
        t.translation.x.to_bits(),
        t.translation.y.to_bits(),
        t.translation.z.to_bits(),
        r[0].to_bits(),
        r[1].to_bits(),
        r[2].to_bits(),
        r[3].to_bits(),
        t.scale.x.to_bits(),
        t.scale.y.to_bits(),
        t.scale.z.to_bits(),
    ]
}

/// The tint multiplies the part's gradient colour (via vertex colours), so every
/// part keeps its own gradient while the compound stays a single mesh.
#[derive(Debug, Clone)]
pub struct ShapePart {
    pub shape: Shape,
    pub transform: Transform,
    pub tint: Option<Color>,
    pub anchor: Anchor,
}

impl ShapePart {
    /// A part at the origin without tint.
    pub fn new(shape: Shape) -> Self {
        Self {
            shape,
            transform: Transform::IDENTITY,
            tint: None,
            anchor: Anchor::Original,
        }
    }

    /// Places the part with `transform`.
    #[must_use]
    pub fn with_transform(mut self, transform: Transform) -> Self {
        self.transform = transform;
        self
    }

    /// Multiplies the part's colour by `tint`.
    #[must_use]
    pub fn with_tint(mut self, tint: Color) -> Self {
        self.tint = Some(tint);
        self
    }

    /// Aligns the part's local origin before applying [`Self::transform`].
    #[must_use]
    pub fn with_anchor(mut self, anchor: Anchor) -> Self {
        self.anchor = anchor;
        self
    }

    pub(crate) fn effective_transform(&self) -> Transform {
        let shift = match self.anchor {
            Anchor::Original => Vec3::ZERO,
            Anchor::Center => -self.shape.bounds().center(),
            Anchor::Base => {
                let b = self.shape.bounds();
                let c = b.center();
                Vec3::new(-c.x, -b.min.y, -c.z)
            }
        };
        if shift == Vec3::ZERO {
            self.transform
        } else {
            self.transform * Transform::from_translation(shift)
        }
    }

    fn tint_bits(&self) -> Option<[u32; 4]> {
        self.tint.map(|c| c.to_srgba().to_f32_array().map(f32::to_bits))
    }

    fn transform_bits(&self) -> [u32; 10] {
        transform_bits(&self.transform)
    }
}

impl PartialEq for ShapePart {
    fn eq(&self, other: &Self) -> bool {
        self.shape == other.shape
            && self.transform_bits() == other.transform_bits()
            && self.tint_bits() == other.tint_bits()
            && self.anchor == other.anchor
    }
}

impl Eq for ShapePart {}

impl std::hash::Hash for ShapePart {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.shape.hash(state);
        self.transform_bits().hash(state);
        self.tint_bits().hash(state);
        self.anchor.hash(state);
    }
}

/// Heights of the samples just outside a heightfield chunk, used for the
/// normals of its edge vertices and never meshed. See
/// [`HeightfieldOptions::border`].
///
/// For a chunk of `size` samples: `west` is the column left of column 0
/// (`size.y` heights, one per row), `east` the column right of the last one
/// (`size.y` heights), `north` the row before row 0 (`size.x` heights, one per
/// column; rows run along +Z, so this is the -Z side) and `south` the row
/// after the last one (`size.x` heights). The corners are not needed.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct HeightfieldBorder {
    /// Heights at `x = -1`, one per row.
    pub west: Vec<f32>,
    /// Heights at `x = size.x`, one per row.
    pub east: Vec<f32>,
    /// Heights at `y = -1`, one per column.
    pub north: Vec<f32>,
    /// Heights at `y = size.y`, one per column.
    pub south: Vec<f32>,
}

impl HeightfieldBorder {
    /// A border from its four sides; see the type for their lengths.
    pub fn new(west: Vec<f32>, east: Vec<f32>, north: Vec<f32>, south: Vec<f32>) -> Self {
        Self {
            west,
            east,
            north,
            south,
        }
    }

    fn identity_bits(&self) -> Vec<u32> {
        let mut v = Vec::with_capacity(4 + self.west.len() * 2 + self.north.len() * 2);
        for side in [&self.west, &self.east, &self.north, &self.south] {
            v.push(side.len() as u32);
            v.extend(side.iter().map(|h| h.to_bits()));
        }
        v
    }
}

/// How the outline of a heightfield hole is cut, from the cheapest to the
/// smoothest. See [`HeightfieldOptions::hole_edge`].
///
/// The hole mask has one flag per cell, so the outline of a hole can only follow
/// cell borders: a round hole comes out as a staircase. The two other levels
/// cut the cells along the outline instead. No level ever removes a hole or an
/// island of land: a one-cell hole stays a hole (a diamond, or a small round
/// opening) and a one-cell island stays land.
///
/// Only cells that border a hole cost more. Cells away from every hole keep two
/// triangles at every level.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum HoleEdge {
    /// Whole cells: a cell is land or hole. Two triangles per land cell, the
    /// cheapest, and a staircase along every curved outline.
    #[default]
    Cells,
    /// Cells that border a hole are cut through the midpoints of their edges,
    /// so every staircase corner becomes a 45 degree chamfer and a one-cell
    /// hole a diamond. Up to four triangles (and the cut) per border cell.
    Rounded,
    /// The mask is blurred over the neighbouring cells and the outline follows
    /// that, so a curved hole is cut along a curve, not along a chamfered
    /// staircase. Same triangle count as [`HoleEdge::Rounded`], more border
    /// cells, and the outline of a hole can move by up to about a cell.
    Smooth,
}

/// Options for [`Shape::heightfield_with_options`].
///
/// `#[non_exhaustive]`: start from [`HeightfieldOptions::default`] and use the
/// `with_*` methods.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct HeightfieldOptions {
    /// One flag per cell, `(size.x - 1) * (size.y - 1)` of them, `holes[cx + cy *
    /// (size.x - 1)]` for the cell between columns `cx` and `cx + 1` and rows
    /// `cy` and `cy + 1`. A hole has no triangles; the terrain is see-through
    /// there. Hole rims get no skirt (a skirt only hides seams between chunks),
    /// and vertices that touch only holes are not in the mesh.
    pub holes: Option<Vec<bool>>,
    /// How the outline of the holes is cut: whole cells (the default, a
    /// staircase), rounded corners or a smoothed outline. See [`HoleEdge`].
    /// Without holes this changes nothing.
    pub hole_edge: HoleEdge,
    /// Neighbour heights for the normals of the edge vertices, so that chunks
    /// that share an edge also share its normals exactly. See
    /// [`HeightfieldBorder`].
    pub border: Option<HeightfieldBorder>,
    /// Optional per-vertex (`size.x * size.y`) or per-cell (`(size.x - 1) * (size.y - 1)`)
    /// vertex colors populated into `Mesh::ATTRIBUTE_COLOR`.
    pub colors: Option<Vec<Color>>,
}

impl std::hash::Hash for HeightfieldOptions {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.holes.hash(state);
        self.hole_edge.hash(state);
        self.border
            .as_ref()
            .map(HeightfieldBorder::identity_bits)
            .hash(state);
        self.colors.as_ref().map(|cols| cols.len()).hash(state);
        if let Some(cols) = &self.colors {
            for c in cols {
                let lin = c.to_linear();
                for v in [lin.red, lin.green, lin.blue, lin.alpha] {
                    v.to_bits().hash(state);
                }
            }
        }
    }
}

impl HeightfieldOptions {
    /// Sets [`HeightfieldOptions::holes`].
    #[must_use]
    pub fn with_holes(mut self, holes: Vec<bool>) -> Self {
        self.holes = Some(holes);
        self
    }

    /// Sets [`HeightfieldOptions::hole_edge`].
    #[must_use]
    pub fn with_hole_edge(mut self, hole_edge: HoleEdge) -> Self {
        self.hole_edge = hole_edge;
        self
    }

    /// Sets [`HeightfieldOptions::border`].
    #[must_use]
    pub fn with_border(mut self, border: HeightfieldBorder) -> Self {
        self.border = Some(border);
        self
    }

    /// Sets [`HeightfieldOptions::colors`] (either `size.x * size.y` per-vertex
    /// colors or `(size.x - 1) * (size.y - 1)` per-cell colors).
    #[must_use]
    pub fn with_colors(mut self, colors: Vec<Color>) -> Self {
        self.colors = Some(colors);
        self
    }
}

/// Options for [`Shape::sweep`].
///
/// Everything here is plain data (no closures), so a swept [`Shape`] stays
/// `Clone + Eq + Hash` and can be cached like any other shape. Floats compare
/// and hash by their bits.
///
/// The struct is `#[non_exhaustive]`: start from [`SweepOptions::default`] and
/// use the `with_*` methods, so new options never break existing code.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct SweepOptions {
    /// Joins the last path point back to the first. Closed sweeps have no caps
    /// and no seam: a fractional [`SweepOptions::twist`] is rounded to the
    /// nearest whole turn, and a [`SweepOptions::roll_along`] that does not
    /// return to its starting angle (modulo a whole turn) has the difference
    /// spread evenly over the loop.
    pub closed: bool,
    /// Closes the two open ends of an open sweep with flat caps.
    pub caps: bool,
    /// The up direction the first frame starts from; later frames follow by
    /// parallel transport (the same rule as
    /// [`CatmullRomSpline::bake`](crate::CatmullRomSpline::bake)).
    pub up: Vec3,
    /// Profile scale along the path as `(ratio, scale)` keyframes, with `ratio`
    /// running `0.0..=1.0` over the path length and linear steps in between.
    /// `scale.x` stretches across the path and `scale.y` upwards. See
    /// [`SweepOptions::scale_with`] to fill this from a closure.
    pub scale_along: Option<Vec<(f32, Vec2)>>,
    /// Turns of the profile around the path over its whole length.
    pub twist: f32,
    /// Roll of the profile about the path tangent as `(ratio, radians)`
    /// keyframes, with the same rules as [`SweepOptions::scale_along`]: `ratio`
    /// runs `0.0..=1.0` over the path length, steps are linear and the values
    /// are held beyond the first and last key. Roll turns the (already scaled)
    /// profile on top of the parallel-transported frame, or of the frames given
    /// to [`Shape::sweep_frames`], and adds to [`SweepOptions::twist`]. See
    /// [`SweepOptions::roll_with`] to fill this from a closure.
    pub roll_along: Option<Vec<(f32, f32)>>,
    /// With twist, scale or tint, long path segments are split into
    /// `detail / 4` pieces so the change looks smooth.
    pub detail: ShapeDetail,
    /// Vertex tint along the path as `(ratio, colour)` keyframes (linear steps in
    /// between). It multiplies the style's gradient colour.
    pub tint_by_length: Option<Vec<(f32, Color)>>,
    /// Gates and windows cut through the swept body. See [`SweepOpening`].
    pub openings: Vec<SweepOpening>,
}

/// One cross-section of a sweep given by the caller: see [`Shape::sweep_frames`].
///
pub use crate::spline::SweepFrame;

/// A hole through a swept wall: a gate or a window.
///
/// `outline` lives in wall-face coordinates: `x` runs `0.0..=1.0` over the
/// opening's `t` range along the path and `y` is the height above the profile
/// origin, in profile units (before any [`SweepOptions::scale_along`]). The hole
/// goes through the whole thickness of the profile, with reveal faces (sill,
/// lintel and jambs) on the inside.
///
/// Rules:
/// * The outline should be convex, or at least cross every vertical line twice
///   at most (rectangles, arches, circles and trapezoids all qualify); the hole
///   spans the full height range of the outline at each position.
/// * A gate is an outline that reaches the profile's lowest height: the wall
///   (and its bottom face) is cut open there. Outlines that reach the top cut
///   the top as well.
/// * Outlines that leave the wall are clipped: `x` is clamped to `0..=1` and
///   heights beyond the profile just open the wall. On an open path, openings
///   are kept 0.1% of the path length away from its ends.
/// * Openings cannot overlap along the path; a later one that does is ignored
///   with a warning, like one with fewer than three outline points.
/// * Openings expect profiles whose horizontal cross-section is one interval
///   (walls, rails, kerbs), and are meant for sweeps without twist.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct SweepOpening {
    /// The stretch of the path the opening's `x` axis maps onto, as ratios of
    /// the path length.
    pub t: std::ops::Range<f32>,
    /// The hole's outline, `x` across the `t` range and `y` as height.
    pub outline: Vec<Vec2>,
}

impl SweepOpening {
    /// An opening with a custom `outline` over the `t` range of the path (see
    /// the type for the coordinates and rules).
    pub fn new(t: std::ops::Range<f32>, outline: Vec<Vec2>) -> Self {
        Self { t, outline }
    }

    /// A rectangle spanning `x` of its range and heights `y_min..y_max`.
    pub fn rect(t: std::ops::Range<f32>, y_min: f32, y_max: f32) -> Self {
        Self {
            t,
            outline: vec![
                Vec2::new(0.0, y_min),
                Vec2::new(1.0, y_min),
                Vec2::new(1.0, y_max),
                Vec2::new(0.0, y_max),
            ],
        }
    }

    /// A gate: a rectangle from `y_min` up to `spring`, topped by a round arch
    /// of `segments` pieces that peaks at `y_max`.
    pub fn arch(t: std::ops::Range<f32>, y_min: f32, spring: f32, y_max: f32, segments: u32) -> Self {
        let segments = segments.max(2);
        let mut outline = vec![Vec2::new(0.0, y_min), Vec2::new(1.0, y_min)];
        for i in 0..=segments {
            let a = i as f32 / segments as f32 * std::f32::consts::PI;
            outline.push(Vec2::new(
                0.5 + 0.5 * a.cos(),
                spring + (y_max - spring) * a.sin(),
            ));
        }
        Self { t, outline }
    }
}

impl Default for SweepOptions {
    fn default() -> Self {
        Self {
            closed: false,
            caps: true,
            up: Vec3::Y,
            scale_along: None,
            twist: 0.0,
            roll_along: None,
            detail: ShapeDetail::default(),
            tint_by_length: None,
            openings: Vec::new(),
        }
    }
}

impl SweepOptions {
    /// Sets [`SweepOptions::closed`].
    #[must_use]
    pub fn with_closed(mut self, closed: bool) -> Self {
        self.closed = closed;
        self
    }

    /// Sets [`SweepOptions::caps`].
    #[must_use]
    pub fn with_caps(mut self, caps: bool) -> Self {
        self.caps = caps;
        self
    }

    /// Sets [`SweepOptions::up`].
    #[must_use]
    pub fn with_up(mut self, up: Vec3) -> Self {
        self.up = up;
        self
    }

    /// Sets [`SweepOptions::scale_along`].
    #[must_use]
    pub fn with_scale_along(mut self, keys: Vec<(f32, Vec2)>) -> Self {
        self.scale_along = Some(keys);
        self
    }

    /// Sets [`SweepOptions::twist`].
    #[must_use]
    pub fn with_twist(mut self, turns: f32) -> Self {
        self.twist = turns;
        self
    }

    /// Sets [`SweepOptions::roll_along`].
    #[must_use]
    pub fn with_roll_along(mut self, keys: Vec<(f32, f32)>) -> Self {
        self.roll_along = Some(keys);
        self
    }

    /// Sets [`SweepOptions::detail`].
    #[must_use]
    pub fn with_detail(mut self, detail: ShapeDetail) -> Self {
        self.detail = detail;
        self
    }

    /// Sets [`SweepOptions::tint_by_length`].
    #[must_use]
    pub fn with_tint_by_length(mut self, keys: Vec<(f32, Color)>) -> Self {
        self.tint_by_length = Some(keys);
        self
    }

    /// Sets [`SweepOptions::openings`].
    #[must_use]
    pub fn with_openings(mut self, openings: Vec<SweepOpening>) -> Self {
        self.openings = openings;
        self
    }

    /// Fills [`SweepOptions::roll_along`] by sampling `f` (path ratio to roll in
    /// radians) at `samples` evenly spaced ratios from 0 to 1 (at least 2).
    #[must_use]
    pub fn roll_with(mut self, samples: usize, f: impl Fn(f32) -> f32) -> Self {
        let samples = samples.max(2);
        self.roll_along = Some(
            (0..samples)
                .map(|i| {
                    let r = i as f32 / (samples - 1) as f32;
                    (r, f(r))
                })
                .collect(),
        );
        self
    }

    /// Fills [`SweepOptions::scale_along`] by sampling `f` (path ratio to
    /// profile scale) at `samples` evenly spaced ratios from 0 to 1 (at least 2).
    ///
    /// A closure cannot be stored in a hashable shape, so it is baked into
    /// keyframes here.
    #[must_use]
    pub fn scale_with(mut self, samples: usize, f: impl Fn(f32) -> Vec2) -> Self {
        let samples = samples.max(2);
        self.scale_along = Some(
            (0..samples)
                .map(|i| {
                    let r = i as f32 / (samples - 1) as f32;
                    (r, f(r))
                })
                .collect(),
        );
        self
    }

    /// Every float and flag that makes two options different, as bits.
    fn identity_bits(&self) -> Vec<u32> {
        let mut v = vec![
            u32::from(self.closed),
            u32::from(self.caps),
            self.up.x.to_bits(),
            self.up.y.to_bits(),
            self.up.z.to_bits(),
            self.twist.to_bits(),
        ];
        match &self.roll_along {
            None => v.push(0),
            Some(keys) => {
                v.extend([1, keys.len() as u32]);
                for (r, a) in keys {
                    v.extend([r.to_bits(), a.to_bits()]);
                }
            }
        }
        match &self.scale_along {
            None => v.push(0),
            Some(keys) => {
                v.extend([1, keys.len() as u32]);
                for (r, s) in keys {
                    v.extend([r.to_bits(), s.x.to_bits(), s.y.to_bits()]);
                }
            }
        }
        match &self.tint_by_length {
            None => v.push(0),
            Some(keys) => {
                v.extend([1, keys.len() as u32]);
                for (r, c) in keys {
                    v.push(r.to_bits());
                    v.extend(c.to_srgba().to_f32_array().map(f32::to_bits));
                }
            }
        }
        v.push(self.openings.len() as u32);
        for op in &self.openings {
            v.extend([op.t.start.to_bits(), op.t.end.to_bits(), op.outline.len() as u32]);
            for p in &op.outline {
                v.extend([p.x.to_bits(), p.y.to_bits()]);
            }
        }
        v
    }
}

/// Pieces per rounded rim of an extruded polygon.
pub(super) fn bevel_steps(detail: ShapeDetail) -> u32 {
    (detail.segments() / 4).max(2)
}

#[derive(Debug, Clone)]
pub(super) enum ShapeKind {
    Sphere {
        radius: f32,
    },
    Ellipsoid {
        size: Vec3,
    },
    Cuboid {
        size: Vec3,
        roundness: f32,
    },
    BoxFrame {
        size: Vec3,
        thickness: f32,
    },
    Cylinder {
        radius: f32,
        height: f32,
        roundness: f32,
    },
    Cone {
        radius: f32,
        height: f32,
        roundness: f32,
    },
    Capsule {
        radius: f32,
        height: f32,
    },
    Hemisphere {
        radius: f32,
        capped: bool,
    },
    Torus {
        radius: f32,
        thickness: f32,
        start: f32,
        span: f32,
    },
    RegularPrism {
        sides: u32,
        radius: f32,
        height: f32,
        roundness: f32,
    },
    Pyramid {
        sides: u32,
        radius: f32,
        height: f32,
        roundness: f32,
    },
    // 2D shapes (billboarded flat quads)
    Rectangle {
        size: Vec2,
    },
    RectangleRim {
        size: Vec2,
        rim_width: f32,
    },
    Disc {
        radius: f32,
    },
    DiscRim {
        radius: f32,
        rim_width: f32,
    },
    Polygon {
        sides: u32,
        radius: f32,
    },
    PolygonRim {
        sides: u32,
        radius: f32,
        rim_width: f32,
    },
    Ellipse {
        radius: Vec2,
    },
    EllipseRim {
        radius: Vec2,
        rim_width: f32,
    },
    /// Arbitrary polygon with optional per-vertex colors.
    ArbitraryPolygon {
        vertices: Vec<Vec2>,
        colors: Option<Vec<[f32; 4]>>,
    },
    /// 3D polyline rendered as tube geometry.
    Polyline3D {
        points: Vec<Vec3>,
        thickness: f32,
        closed: bool,
        segments: u32,
    },
    /// Bézier curve rendered as a tube along the curve path.
    BezierCurve {
        control_points: Vec<Vec3>,
        thickness: f32,
        segments: u32,
    },
    /// Catmull-Rom spline rendered as a tube (convenience wrapper around sweep).
    CatmullRom3D {
        points: Vec<Vec3>,
        thickness: f32,
        closed: bool,
        segments: u32,
    },
    /// N-pointed star (2D flat quad, like polygon).
    Star {
        points: u32,
        outer_radius: f32,
        inner_radius: f32,
    },
    /// Ring/annulus (2D flat quad with a hole).
    Ring {
        outer_radius: f32,
        inner_radius: f32,
    },
    /// Wedge/slice of a cylinder (2D flat pie slice).
    Wedge {
        radius: f32,
        angle: f32,
    },
    /// Tapered cylinder (cone-frustum-like, but with flat top and bottom).
    TaperedCylinder {
        top_radius: f32,
        bottom_radius: f32,
        height: f32,
    },
    /// Polygon with optional holes, extruded along Z by `depth` (flat when 0).
    ExtrudedPolygon {
        outer: Vec<Vec2>,
        holes: Vec<Vec<Vec2>>,
        colors: Option<Vec<[f32; 4]>>,
        depth: f32,
        roundness: f32,
    },
    /// Several shapes merged into one mesh.
    Compound { parts: Vec<CompoundPart> },
    /// Profile of (radius, height) points revolved around Y.
    Lathe { profile: Vec<Vec2>, segments: u32 },
    /// Flat thick polyline in the XY plane.
    Polyline2D {
        points: Vec<Vec2>,
        thickness: f32,
        closed: bool,
        segments: u32,
    },
    /// Flat variable-width tapered ribbon in the XY plane.
    Ribbon2D {
        points: Vec<Vec2>,
        widths: Vec<f32>,
        closed: bool,
        miter_limit: f32,
    },
    /// Flat thick Bézier curve in the XY plane.
    Bezier2D {
        control_points: Vec<Vec2>,
        thickness: f32,
        segments: u32,
    },
    /// A caller-supplied mesh, identified by `key` (see [`Shape::from_mesh`]).
    Mesh {
        mesh: Arc<Mesh>,
        key: u64,
        bounds: ShapeBounds,
        round: bool,
    },
    /// A profile swept along a path (see [`Shape::sweep`]).
    Sweep {
        profile: Vec<Vec2>,
        path: Vec<Vec3>,
        frames: Option<Vec<SweepFrame>>,
        options: SweepOptions,
    },
    /// A grid of heights over the XZ plane (see [`Shape::heightfield`]).
    Heightfield {
        size: UVec2,
        extent: Vec2,
        heights: Arc<[f32]>,
        holes: Option<Arc<[bool]>>,
        hole_edge: HoleEdge,
        border: Option<Arc<HeightfieldBorder>>,
        colors: Option<Arc<[[f32; 4]]>>,
        /// Hash of `heights`, `holes`, `hole_edge`, `border` and `colors`, computed once so that
        /// hashing the shape does not walk them again.
        fingerprint: u64,
        /// Bounds of the surface and bounds with skirts.
        bounds: (ShapeBounds, ShapeBounds),
    },
}

impl ShapeKind {
    fn is_flat(&self) -> bool {
        match self {
            Self::Rectangle { .. }
            | Self::RectangleRim { .. }
            | Self::Disc { .. }
            | Self::DiscRim { .. }
            | Self::Polygon { .. }
            | Self::PolygonRim { .. }
            | Self::Ellipse { .. }
            | Self::EllipseRim { .. }
            | Self::ArbitraryPolygon { .. }
            | Self::Star { .. }
            | Self::Ring { .. }
            | Self::Wedge { .. }
            | Self::ExtrudedPolygon { .. }
            | Self::Polyline2D { .. }
            | Self::Ribbon2D { .. }
            | Self::Bezier2D { .. } => true,
            Self::Compound { parts } => parts.iter().all(|p| p.kind.is_flat()),
            _ => false,
        }
    }
}

/// [`Shape::as_flat`] refused a shape that has depth (a solid, a tube, a lathe,
/// a sweep, a heightfield or a caller-supplied mesh).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NotFlat;

impl std::fmt::Display for NotFlat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("shape is not flat, so it has no 2D form")
    }
}

impl std::error::Error for NotFlat {}

/// Why [`FlatShape::sdf_2d`] could not draw a flat shape with the SDF backend.
///
/// Use [`FlatShape::build_2d`] for any of these shapes: it draws all of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SdfConvertError {
    /// A size, radius or rim width is zero, negative or not finite, or a ring's
    /// inner radius is not smaller than its outer radius.
    Degenerate,
    /// The shape has holes; the SDF backend draws one outline.
    HasHoles,
    /// The shape has per-vertex colours; the SDF backend colours by gradient.
    VertexColours,
    /// The shape is flat but has no SDF primitive: a 2D polyline or Bézier
    /// curve, or a compound.
    Unsupported,
    /// A polygon outline has too few or too many vertices.
    Polygon(crate::SdfPolygonError),
}

impl std::fmt::Display for SdfConvertError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Degenerate => f.write_str("a size, radius or rim width is not a positive finite number"),
            Self::HasHoles => f.write_str("shapes with holes need the mesh backend"),
            Self::VertexColours => f.write_str("per-vertex colours need the mesh backend"),
            Self::Unsupported => f.write_str("curves, polylines and compounds need the mesh backend"),
            Self::Polygon(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for SdfConvertError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Polygon(e) => Some(e),
            _ => None,
        }
    }
}

impl From<crate::SdfPolygonError> for SdfConvertError {
    fn from(e: crate::SdfPolygonError) -> Self {
        Self::Polygon(e)
    }
}

impl Shape {
    /// Merges `parts` into one mesh (one draw call).
    ///
    /// Each part is built, moved by its transform and tinted with its optional
    /// colour (applied as vertex colours that multiply the gradient). The compound
    /// is `Hash + Eq`, so it can be cached like any other shape.
    pub fn compound(parts: Vec<ShapePart>) -> Self {
        Self {
            kind: ShapeKind::Compound {
                parts: parts
                    .into_iter()
                    .map(|p| CompoundPart {
                        kind: p.shape.kind,
                        detail: p.shape.detail,
                        transform: p.transform,
                        tint: p.tint,
                        anchor: p.anchor,
                    })
                    .collect(),
            },
            detail: ShapeDetail::default(),
        }
    }

    /// Builds a compound mesh from `parts` and returns `(Mesh, Vec<PartSpan>)`
    /// with per-part vertex/index ranges and transformed bounds.
    ///
    /// Pass `coplanar_epsilon = Some(1e-4)` to nudge flush overlapping faces across
    /// distinct parts along their outward normal to prevent depth-buffer z-fighting.
    pub fn build_compound_with_parts(
        parts: &[ShapePart],
        coplanar_epsilon: Option<f32>,
    ) -> (Mesh, Vec<PartSpan>) {
        let built: Vec<_> = parts
            .iter()
            .map(|p| (p.shape.build(), p.effective_transform(), p.tint))
            .collect();
        builders::merge_compound_parts(&built, coplanar_epsilon)
    }

    /// Proves that this shape is flat, returning a [`FlatShape`] on which the
    /// 2D conversions ([`FlatShape::build_2d`], [`FlatShape::bounds_2d`],
    /// [`FlatShape::sdf_2d`]) exist.
    ///
    /// Flat shapes are the 2D primitives (rectangle, disc, ellipse, polygon,
    /// rims, star, ring, wedge, arbitrary polygon), extruded polygons (drawn
    /// without depth), 2D polylines and Bézier curves, and compounds made only
    /// of flat parts.
    pub fn as_flat(&self) -> Result<FlatShape<'_>, NotFlat> {
        if self.kind.is_flat() {
            Ok(FlatShape { shape: self })
        } else {
            Err(NotFlat)
        }
    }
}

/// A [`Shape`] known to be flat (see [`Shape::as_flat`]). The 2D conversions
/// live here, so asking for the flat form of a sphere does not type-check
/// instead of returning something odd.
#[derive(Debug, Clone, Copy)]
pub struct FlatShape<'a> {
    shape: &'a Shape,
}

impl<'a> FlatShape<'a> {
    /// The underlying shape.
    #[must_use]
    pub fn shape(&self) -> &'a Shape {
        self.shape
    }

    /// Flat geometry for `Mesh2d`: in the XY plane, facing +Z, with gradient
    /// UVs. Extruded polygons lose their depth. See [`Shape::build_2d`].
    #[must_use]
    pub fn build_2d(&self) -> Mesh {
        self.shape.build_2d()
    }

    /// Bounds of [`FlatShape::build_2d`]. See [`Shape::bounds_2d`].
    #[must_use]
    pub fn bounds_2d(&self) -> ShapeBounds {
        self.shape.bounds_2d()
    }

    /// The [`SdfMaterial2d`](crate::SdfMaterial2d) that draws this shape on the
    /// shared [`unit_quad`](crate::unit_quad).
    ///
    /// Covered: rectangles, discs, ellipses, regular polygons and their rims,
    /// stars, rings, wedges and arbitrary or extruded polygons of 3 to 16
    /// vertices without holes or per-vertex colours (an extruded polygon is
    /// drawn without depth, like [`FlatShape::build_2d`]).
    ///
    /// The material is centred on the middle of the shape's bounds, so for an
    /// arbitrary polygon place the entity at the middle of
    /// [`FlatShape::bounds_2d`]. Set the entity's `Transform` scale to
    /// [`SdfMaterial2d::quad_scale`](crate::SdfMaterial2d::quad_scale). Rim
    /// widths match the mesh builders: on a regular polygon the mesh rim is
    /// measured along the radius, so the SDF rim is scaled by `cos(pi / sides)`
    /// to the same thickness. [`ShapeDetail`] has no effect, because the field
    /// is exact at any size.
    ///
    /// # Errors
    ///
    /// [`SdfConvertError`] says why the SDF backend cannot draw the shape;
    /// [`FlatShape::build_2d`] still can.
    pub fn sdf_2d(&self) -> Result<crate::SdfMaterial2d, SdfConvertError> {
        use crate::SdfMaterial2d;
        let positive = |v: f32| v.is_finite() && v > 0.0;
        let size_ok = |v: Vec2| positive(v.x) && positive(v.y);
        let rim_ok = |w: f32| w.is_finite();
        let valid = |ok: bool| if ok { Ok(()) } else { Err(SdfConvertError::Degenerate) };
        match &self.shape.kind {
            ShapeKind::Rectangle { size } => {
                valid(size_ok(*size))?;
                Ok(SdfMaterial2d::rect(*size))
            }
            ShapeKind::RectangleRim { size, rim_width } => {
                valid(size_ok(*size) && rim_ok(*rim_width))?;
                Ok(SdfMaterial2d::rect(*size).with_rim(*rim_width))
            }
            ShapeKind::Disc { radius } => {
                valid(positive(*radius))?;
                Ok(SdfMaterial2d::disc(*radius))
            }
            ShapeKind::DiscRim { radius, rim_width } => {
                valid(positive(*radius) && rim_ok(*rim_width))?;
                Ok(SdfMaterial2d::disc(*radius).with_rim(*rim_width))
            }
            ShapeKind::Ellipse { radius } => {
                valid(size_ok(*radius))?;
                Ok(SdfMaterial2d::ellipse(*radius))
            }
            ShapeKind::EllipseRim { radius, rim_width } => {
                valid(size_ok(*radius) && rim_ok(*rim_width))?;
                Ok(SdfMaterial2d::ellipse(*radius).with_rim(*rim_width))
            }
            ShapeKind::Polygon { sides, radius } => {
                valid(positive(*radius))?;
                Ok(SdfMaterial2d::polygon(*sides, *radius))
            }
            ShapeKind::PolygonRim {
                sides,
                radius,
                rim_width,
            } => {
                valid(positive(*radius) && rim_ok(*rim_width))?;
                let sides = (*sides).max(3);
                let apothem_scale = (PI / sides as f32).cos();
                Ok(SdfMaterial2d::polygon(sides, *radius).with_rim(rim_width * apothem_scale))
            }
            ShapeKind::Star {
                points,
                outer_radius,
                inner_radius,
            } => {
                valid(positive(*outer_radius) && inner_radius.is_finite())?;
                Ok(SdfMaterial2d::star(*points, *outer_radius, *inner_radius))
            }
            ShapeKind::Ring {
                outer_radius,
                inner_radius,
            } => {
                valid(positive(*outer_radius) && inner_radius.is_finite() && *inner_radius < *outer_radius)?;
                Ok(SdfMaterial2d::disc(*outer_radius).with_rim(outer_radius - inner_radius.max(0.0)))
            }
            ShapeKind::Wedge { radius, angle } => {
                valid(positive(*radius) && positive(*angle))?;
                Ok(SdfMaterial2d::disc(*radius).with_arc(0.0, *angle))
            }
            ShapeKind::ArbitraryPolygon { vertices, colors } => {
                if colors.is_some() {
                    return Err(SdfConvertError::VertexColours);
                }
                Ok(SdfMaterial2d::polygon_from_points(vertices)?)
            }
            ShapeKind::ExtrudedPolygon {
                outer,
                holes,
                colors,
                ..
            } => {
                if !holes.is_empty() {
                    return Err(SdfConvertError::HasHoles);
                }
                if colors.is_some() {
                    return Err(SdfConvertError::VertexColours);
                }
                Ok(SdfMaterial2d::polygon_from_points(outer)?)
            }
            _ => Err(SdfConvertError::Unsupported),
        }
    }
}


// --- Canonical Eq & Hash for ShapeKind ---
// Both trait implementations are generated from a single variant-and-field table
// so `PartialEq` and `Hash` cannot drift when new `ShapeKind` variants are added.

use std::hash::Hasher;

/// Bit-exact equality and hashing for `ShapeKind` payload fields.
trait ShapeKey {
    fn key_eq(&self, other: &Self) -> bool;
    fn key_hash<H: Hasher>(&self, state: &mut H);
}

impl ShapeKey for f32 {
    fn key_eq(&self, other: &Self) -> bool {
        self.to_bits() == other.to_bits()
    }
    fn key_hash<H: Hasher>(&self, state: &mut H) {
        self.to_bits().hash(state);
    }
}

impl ShapeKey for Vec2 {
    fn key_eq(&self, other: &Self) -> bool {
        self.x.to_bits() == other.x.to_bits() && self.y.to_bits() == other.y.to_bits()
    }
    fn key_hash<H: Hasher>(&self, state: &mut H) {
        self.x.to_bits().hash(state);
        self.y.to_bits().hash(state);
    }
}

impl ShapeKey for Vec3 {
    fn key_eq(&self, other: &Self) -> bool {
        self.x.to_bits() == other.x.to_bits()
            && self.y.to_bits() == other.y.to_bits()
            && self.z.to_bits() == other.z.to_bits()
    }
    fn key_hash<H: Hasher>(&self, state: &mut H) {
        self.x.to_bits().hash(state);
        self.y.to_bits().hash(state);
        self.z.to_bits().hash(state);
    }
}

impl ShapeKey for [f32; 4] {
    fn key_eq(&self, other: &Self) -> bool {
        self.iter()
            .zip(other.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits())
    }
    fn key_hash<H: Hasher>(&self, state: &mut H) {
        for c in self {
            c.to_bits().hash(state);
        }
    }
}

impl ShapeKey for SweepFrame {
    fn key_eq(&self, other: &Self) -> bool {
        self.identity_bits() == other.identity_bits()
    }
    fn key_hash<H: Hasher>(&self, state: &mut H) {
        self.identity_bits().hash(state);
    }
}

/// Wrapper for 3D curve control points quantized to 2 decimal places for stable cache keys.
struct QuantizedVec3s<'a>(&'a [Vec3]);

fn quantize_vec3(v: Vec3) -> [u32; 3] {
    [
        ((v.x * 100.0).round() / 100.0).to_bits(),
        ((v.y * 100.0).round() / 100.0).to_bits(),
        ((v.z * 100.0).round() / 100.0).to_bits(),
    ]
}

impl ShapeKey for QuantizedVec3s<'_> {
    fn key_eq(&self, other: &Self) -> bool {
        self.0.len() == other.0.len()
            && self
                .0
                .iter()
                .zip(other.0.iter())
                .all(|(&a, &b)| quantize_vec3(a) == quantize_vec3(b))
    }
    fn key_hash<H: Hasher>(&self, state: &mut H) {
        self.0.len().hash(state);
        for &v in self.0 {
            quantize_vec3(v).hash(state);
        }
    }
}

macro_rules! impl_std_shape_key {
    ($($t:ty),* $(,)?) => {
        $(
            impl ShapeKey for $t {
                fn key_eq(&self, other: &Self) -> bool {
                    self == other
                }
                fn key_hash<H: Hasher>(&self, state: &mut H) {
                    self.hash(state);
                }
            }
        )*
    };
}

impl ShapeKey for SweepOptions {
    fn key_eq(&self, other: &Self) -> bool {
        self.identity_bits() == other.identity_bits()
    }
    fn key_hash<H: Hasher>(&self, state: &mut H) {
        self.identity_bits().hash(state);
    }
}

impl_std_shape_key!(bool, u32, u64, UVec2, CompoundPart);

impl<T: ShapeKey> ShapeKey for Vec<T> {
    fn key_eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().zip(other.iter()).all(|(a, b)| a.key_eq(b))
    }
    fn key_hash<H: Hasher>(&self, state: &mut H) {
        self.len().hash(state);
        for item in self {
            item.key_hash(state);
        }
    }
}

impl<T: ShapeKey> ShapeKey for Option<T> {
    fn key_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (None, None) => true,
            (Some(a), Some(b)) => a.key_eq(b),
            _ => false,
        }
    }
    fn key_hash<H: Hasher>(&self, state: &mut H) {
        self.is_some().hash(state);
        if let Some(v) = self {
            v.key_hash(state);
        }
    }
}

// Generates both `PartialEq` and `Hash` for `ShapeKind` from a single field table.
macro_rules! impl_shape_kind_variants {
    (
        $( $variant:ident { $( $a:ident : $b:ident ),* $(,)? } ),* $(,)?
    ) => {
        impl PartialEq for ShapeKind {
            fn eq(&self, other: &Self) -> bool {
                match (self, other) {
                    $(
                        (
                            Self::$variant { $( $a ),* },
                            Self::$variant { $( $a: $b ),* },
                        ) => {
                            true $( && ShapeKey::key_eq($a, $b) )*
                        }
                    )*
                    (Self::Mesh { key: a, .. }, Self::Mesh { key: b, .. }) => a == b,
                    (
                        Self::Polyline3D {
                            points: p1,
                            thickness: t1,
                            closed: c1,
                            segments: s1,
                        },
                        Self::Polyline3D {
                            points: p2,
                            thickness: t2,
                            closed: c2,
                            segments: s2,
                        },
                    ) => {
                        QuantizedVec3s(p1).key_eq(&QuantizedVec3s(p2))
                            && t1.key_eq(t2)
                            && c1 == c2
                            && s1 == s2
                    }
                    (
                        Self::BezierCurve {
                            control_points: p1,
                            thickness: t1,
                            segments: s1,
                        },
                        Self::BezierCurve {
                            control_points: p2,
                            thickness: t2,
                            segments: s2,
                        },
                    ) => {
                        QuantizedVec3s(p1).key_eq(&QuantizedVec3s(p2))
                            && t1.key_eq(t2)
                            && s1 == s2
                    }
                    (
                        Self::CatmullRom3D {
                            points: p1,
                            thickness: t1,
                            closed: c1,
                            segments: s1,
                        },
                        Self::CatmullRom3D {
                            points: p2,
                            thickness: t2,
                            closed: c2,
                            segments: s2,
                        },
                    ) => {
                        QuantizedVec3s(p1).key_eq(&QuantizedVec3s(p2))
                            && t1.key_eq(t2)
                            && c1 == c2
                            && s1 == s2
                    }
                    (
                        Self::Heightfield {
                            size: s1,
                            extent: e1,
                            heights: h1,
                            holes: ho1,
                            hole_edge: he1,
                            border: b1,
                            colors: c1,
                            fingerprint: f1,
                            ..
                        },
                        Self::Heightfield {
                            size: s2,
                            extent: e2,
                            heights: h2,
                            holes: ho2,
                            hole_edge: he2,
                            border: b2,
                            colors: c2,
                            fingerprint: f2,
                            ..
                        },
                    ) => {
                        s1 == s2
                            && e1.key_eq(e2)
                            && f1 == f2
                            && he1 == he2
                            && b1 == b2
                            && (Arc::ptr_eq(h1, h2)
                                || (h1.len() == h2.len()
                                    && h1.iter().zip(h2.iter()).all(|(a, b)| a.to_bits() == b.to_bits())))
                            && match (ho1, ho2) {
                                (None, None) => true,
                                (Some(a), Some(b)) => Arc::ptr_eq(a, b) || a == b,
                                _ => false,
                            }
                            && match (c1, c2) {
                                (None, None) => true,
                                (Some(a), Some(b)) => {
                                    Arc::ptr_eq(a, b)
                                        || (a.len() == b.len()
                                            && a.iter().zip(b.iter()).all(|(ca, cb)| ca.key_eq(cb)))
                                }
                                _ => false,
                            }
                    }
                    _ => false,
                }
            }
        }

        impl Eq for ShapeKind {}

        impl Hash for ShapeKind {
            fn hash<H: Hasher>(&self, state: &mut H) {
                std::mem::discriminant(self).hash(state);
                match self {
                    $(
                        Self::$variant { $( $a ),* } => {
                            $( ShapeKey::key_hash($a, state); )*
                        }
                    )*
                    Self::Mesh { key, .. } => key.hash(state),
                    Self::Polyline3D {
                        points,
                        thickness,
                        closed,
                        segments,
                    } => {
                        QuantizedVec3s(points).key_hash(state);
                        thickness.key_hash(state);
                        closed.hash(state);
                        segments.hash(state);
                    }
                    Self::BezierCurve {
                        control_points,
                        thickness,
                        segments,
                    } => {
                        QuantizedVec3s(control_points).key_hash(state);
                        thickness.key_hash(state);
                        segments.hash(state);
                    }
                    Self::CatmullRom3D {
                        points,
                        thickness,
                        closed,
                        segments,
                    } => {
                        QuantizedVec3s(points).key_hash(state);
                        thickness.key_hash(state);
                        closed.hash(state);
                        segments.hash(state);
                    }
                    Self::Heightfield {
                        size,
                        extent,
                        fingerprint,
                        ..
                    } => {
                        size.hash(state);
                        extent.key_hash(state);
                        fingerprint.hash(state);
                    }
                }
            }
        }
    };
}

impl_shape_kind_variants! {
    Sphere { radius: r2 },
    Ellipsoid { size: s2 },
    Cuboid { size: s2, roundness: r2 },
    BoxFrame { size: s2, thickness: t2 },
    Cylinder { radius: r2, height: h2, roundness: rn2 },
    Cone { radius: r2, height: h2, roundness: rn2 },
    Capsule { radius: r2, height: h2 },
    Hemisphere { radius: r2, capped: c2 },
    Torus { radius: r2, thickness: t2, start: s2, span: sp2 },
    RegularPrism { sides: s2, radius: r2, height: h2, roundness: rn2 },
    Pyramid { sides: s2, radius: r2, height: h2, roundness: rn2 },
    Rectangle { size: s2 },
    RectangleRim { size: s2, rim_width: r2 },
    Disc { radius: r2 },
    DiscRim { radius: r2, rim_width: w2 },
    Polygon { sides: s2, radius: r2 },
    PolygonRim { sides: s2, radius: r2, rim_width: w2 },
    Ellipse { radius: r2 },
    EllipseRim { radius: r2, rim_width: w2 },
    ArbitraryPolygon { vertices: v2, colors: c2 },
    Star { points: p2, outer_radius: o2, inner_radius: i2 },
    Ring { outer_radius: o2, inner_radius: i2 },
    Wedge { radius: r2, angle: a2 },
    TaperedCylinder { top_radius: t2, bottom_radius: b2, height: h2 },
    ExtrudedPolygon { outer: o2, holes: h2, colors: c2, depth: d2, roundness: r2 },
    Compound { parts: p2 },
    Lathe { profile: p2, segments: s2 },
    Polyline2D { points: p2, thickness: t2, closed: c2, segments: s2 },
    Ribbon2D { points: p2, widths: w2, closed: c2, miter_limit: m2 },
    Bezier2D { control_points: p2, thickness: t2, segments: s2 },
    Sweep { profile: pr2, path: pa2, frames: f2, options: o2 },
}
