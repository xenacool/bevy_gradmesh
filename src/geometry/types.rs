//! Pure geometry configuration and output types shared between `geometry` and `shape`.

use bevy::color::{Color, ColorToComponents};
use bevy::math::{Rect, Vec2, Vec3};

pub use crate::spline::SweepFrame;

/// Mesh detail level controlling segment count.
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

/// Axis-aligned bounding box of a shape's geometry, in the shape's local space.
///
/// Returned by [`Shape::bounds`](crate::Shape::bounds) and
/// [`Shape::bounds_2d`](crate::Shape::bounds_2d). Empty shapes (for example a
/// polyline with fewer than two points) have a zero-sized box at the origin.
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

/// Heights of the samples just outside a heightfield chunk, used for the
/// normals of its edge vertices and never meshed. See
/// [`HeightfieldOptions::border`](crate::HeightfieldOptions::border).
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

    pub(crate) fn identity_bits(&self) -> Vec<u32> {
        let mut v = Vec::with_capacity(4 + self.west.len() * 2 + self.north.len() * 2);
        for side in [&self.west, &self.east, &self.north, &self.south] {
            v.push(side.len() as u32);
            v.extend(side.iter().map(|h| h.to_bits()));
        }
        v
    }
}

/// How the outline of a heightfield hole is cut, from the cheapest to the
/// smoothest. See [`HeightfieldOptions::hole_edge`](crate::HeightfieldOptions::hole_edge).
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

/// Options for [`Shape::sweep`](crate::Shape::sweep).
///
/// Everything here is plain data (no closures), so a swept [`Shape`](crate::Shape) stays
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
    /// to [`Shape::sweep_frames`](crate::Shape::sweep_frames), and adds to
    /// [`SweepOptions::twist`]. See [`SweepOptions::roll_with`] to fill this
    /// from a closure.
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
    pub(crate) fn identity_bits(&self) -> Vec<u32> {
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
            v.extend([
                op.t.start.to_bits(),
                op.t.end.to_bits(),
                op.outline.len() as u32,
            ]);
            for p in &op.outline {
                v.extend([p.x.to_bits(), p.y.to_bits()]);
            }
        }
        v
    }
}
