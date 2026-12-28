//! Signed-distance-field 2D shapes drawn on one shared quad.
//!
//! [`SdfMaterial2d`] is a `Material2d` whose fragment shader evaluates the shape
//! (rounded rectangle or ellipse, optionally a rim and/or a partial arc) from
//! parameters in a uniform buffer. Every shape uses the *same* unit quad mesh
//! ([`unit_quad`]); the quad is scaled to the shape's size by `Transform`.
//!
//! Compared with building a mesh per shape ([`Shape::build_2d`](crate::Shape::build_2d)):
//!
//! * edges are anti-aliased from screen-space derivatives, so no MSAA is needed;
//! * radius, rim width, corner radius and arc span can be animated every frame by
//!   changing a few floats - no new mesh, no mesh cache entry;
//! * every shape shares one mesh asset.
//!
//! ```ignore
//! let quad = meshes.add(unit_quad());
//! let material = SdfMaterial2d::ellipse(Vec2::splat(120.0))
//!     .with_rim(10.0)
//!     .with_arc(0.0, std::f32::consts::PI)
//!     .with_colors(Color::srgb(1.0, 0.3, 0.2), Color::srgb(1.0, 0.9, 0.3));
//! commands.spawn((
//!     Mesh2d(quad.clone()),
//!     Transform::from_scale(material.quad_scale()),
//!     MeshMaterial2d(materials.add(material)),
//! ));
//! ```
//!
//! The material is always alpha-blended. `Transform` scale **must** be
//! [`SdfMaterial2d::quad_scale`]; scale the shape through the material instead.

use bevy::app::{App, Plugin};
use bevy::asset::{Asset, AssetPath};
use bevy::color::Color;
use bevy::math::{Vec2, Vec3, Vec4};
use bevy::mesh::Mesh;
use bevy::prelude::Rectangle;
use bevy::reflect::TypePath;
use bevy::render::render_resource::{AsBindGroup, ShaderType};
use bevy::shader::ShaderRef;
use bevy::sprite_render::{AlphaMode2d, Material2d, Material2dPlugin};

use crate::mix_space::MixSpace;

/// Which signed distance function the shader evaluates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SdfKind {
    /// Rectangle with optional rounded corners.
    #[default]
    Rect,
    /// Ellipse (a circle when both radii are equal).
    Ellipse,
    /// Regular polygon with a vertex pointing up (+Y).
    Polygon,
    /// Star with an outer point pointing up (+Y).
    Star,
    /// Polygon through up to 16 given vertices, concave outlines allowed.
    ArbitraryPolygon,
    /// Analytic capsule / line segment with rounded end caps.
    Segment,
    /// Analytic quadratic Bézier stroke with rounded end caps.
    QuadraticBezier,
    /// Fixed-capacity smooth-boolean CSG composition (up to 4 primitives).
    Csg,
}

impl SdfKind {
    pub(crate) const fn gpu_code(self) -> f32 {
        match self {
            Self::Rect => 0.0,
            Self::Ellipse => 1.0,
            Self::Polygon => 2.0,
            Self::Star => 3.0,
            Self::ArbitraryPolygon => 4.0,
            Self::Segment => 5.0,
            Self::QuadraticBezier => 6.0,
            Self::Csg => 7.0,
        }
    }
}

/// Boolean operation combining a primitive into an [`SdfMaterial2d::csg`] composition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SdfCsgOp {
    /// Sharp union (`min(d1, d2)`).
    Union,
    /// Smooth polynomial union with blend radius `k`.
    SmoothUnion(f32),
    /// Subtract this primitive from the accumulated shape (`max(d1, -d2)`).
    Subtract,
    /// Intersect this primitive with the accumulated shape (`max(d1, d2)`).
    Intersect,
}

impl SdfCsgOp {
    fn gpu_code_and_k(self) -> (f32, f32) {
        match self {
            Self::Union => (0.0, 0.0),
            Self::SmoothUnion(k) => (1.0, if k.is_finite() { k.max(0.0) } else { 0.0 }),
            Self::Subtract => (2.0, 0.0),
            Self::Intersect => (3.0, 0.0),
        }
    }
}

/// Primitive node inside an [`SdfMaterial2d::csg`] composition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SdfCsgPrimitive {
    /// Axis-aligned rectangle with optional corner radius.
    Rect {
        center: Vec2,
        size: Vec2,
        corner_radius: f32,
    },
    /// Circle with `radius` centered at `center`.
    Circle { center: Vec2, radius: f32 },
    /// Ellipse with `radii` centered at `center`.
    Ellipse { center: Vec2, radii: Vec2 },
}

impl SdfCsgPrimitive {
    fn bounds(self) -> (Vec2, Vec2) {
        match self {
            Self::Rect { center, size, .. } => {
                let h = size.abs() * 0.5;
                (center - h, center + h)
            }
            Self::Circle { center, radius } => {
                let h = Vec2::splat(radius.abs());
                (center - h, center + h)
            }
            Self::Ellipse { center, radii } => {
                let h = radii.abs();
                (center - h, center + h)
            }
        }
    }
}

/// Uniform buffer layout read by `sdf2d.wesl`.
#[derive(Debug, Clone, Copy, PartialEq, ShaderType)]
pub struct SdfUniform {
    /// Primary colour, sRGB components + alpha.
    pub color: Vec4,
    /// Secondary colour, sRGB components + alpha.
    pub secondary_color: Vec4,
    /// `x` kind code, `y` rim width (0 = filled), `z` arc start (rad), `w` arc span (rad).
    pub shape: Vec4,
    /// `xy` shape size, `z` corner radius, `w` quad padding per side.
    pub size: Vec4,
    /// `xy` gradient direction (`x` is the start angle for angular modes), `z` colour
    /// mode (see [`SdfGradient`]), `w` mix-space code.
    pub gradient: Vec4,
    /// `x` dash length (> 0) or minus the dash count (< 0), `0` for no dashes;
    /// `y` gap, `z` offset, `w` snap code (see [`Dash2d`]).
    pub dash: Vec4,
    /// `x` side or point count (or stroke radius for `Segment`), `y` inner radius
    /// ratio (stars), `z` border width (`0` = no border), `w` vertex / CSG primitive count.
    pub params: Vec4,
    /// Up to 16 arbitrary polygon vertices (or Segment/QuadraticBezier/CSG data),
    /// packed into 8 `Vec4`s.
    pub vertices: [Vec4; 8],
    /// Single-pass border colour (sRGB + alpha) used when `params.z > 0.0`.
    pub border_color: Vec4,
    /// Optional 4-stop colour ramp (sRGB + alpha) used when `ramp_stops.w >= 0.0`.
    pub ramp_colors: [Vec4; 4],
    /// Ascending ramp stop positions in `[0, 1]`; `w < 0.0` disables the ramp.
    pub ramp_stops: Vec4,
    /// `x`: screen-space unit bitmask (`1` rim, `2` border, `4` segment/bezier stroke, `8` dash);
    /// `y`: extra screen-space quad padding in logical pixels; `z`, `w`: reserved.
    pub flags: Vec4,
    /// `x`: hatch angle (rad), `y`: spacing in world units (`0` = off),
    /// `z`: hatch stroke width, `w`: `1.0` for cross-hatch.
    pub hatch_params: Vec4,
    /// Hatch line colour (sRGB + alpha).
    pub hatch_color: Vec4,
}

/// Coordinate unit space for [`SdfMaterial2d`] stroke, border, rim, and dash widths.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SdfUnits {
    /// World units (default).
    #[default]
    World,
    /// Logical screen pixels (stays constant across orthographic zoom).
    ScreenPx,
}

/// Procedural 2D diagonal hatch or cross-hatch pattern for [`SdfMaterial2d`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SdfHatch {
    /// Line angle in radians.
    pub angle: f32,
    /// Distance between parallel hatch lines in world units.
    pub spacing: f32,
    /// Width of each hatch line in world units.
    pub stroke_width: f32,
    /// When `true`, draws a second perpendicular set of lines.
    pub cross: bool,
    /// Hatch line colour.
    pub color: Color,
}

impl SdfHatch {
    /// Creates parallel hatch lines with the given angle, spacing, width, and colour.
    #[must_use]
    pub fn new(angle: f32, spacing: f32, stroke_width: f32, color: Color) -> Self {
        Self {
            angle,
            spacing,
            stroke_width,
            cross: false,
            color,
        }
    }

    /// Enables or disables perpendicular cross-hatching.
    #[must_use]
    pub fn with_cross(mut self, cross: bool) -> Self {
        self.cross = cross;
        self
    }
}

/// How a [`SdfMaterial2d`] colours its pixels.
///
/// The numeric codes are the values of `SdfUniform::gradient.z`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SdfGradient {
    /// Linear between the two colours along the gradient direction.
    Linear,
    /// Radial, fitted to the shape's bounds: the second colour is reached at the
    /// edge midpoints of the bounding rectangle (the outline of an ellipse).
    Radial,
    /// Angular and mirrored: the first colour at the start angle, the second
    /// half a turn later, and back again, so there is no seam.
    Angular,
    /// Angular sweep: one full turn from the first to the second colour, with a
    /// hard seam at the start angle.
    AngularSweep,
}

impl SdfGradient {
    const fn gpu_code(self) -> f32 {
        match self {
            Self::Linear => 1.0,
            Self::Radial => 2.0,
            Self::Angular => 3.0,
            Self::AngularSweep => 4.0,
        }
    }
}

/// How a dash pattern is fitted to the outline it runs along.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DashSnap {
    /// Use the pattern as given. A closed outline is cut where it starts and
    /// ends, so the last dash may be partial.
    Off,
    /// Round the number of periods to a whole number and rescale the period, so
    /// the pattern repeats cleanly with no seam.
    #[default]
    Tiling,
    /// Like [`DashSnap::Tiling`] on closed outlines. On a partial arc the first
    /// dash starts at the arc start and the last dash ends at the arc end.
    EndToEnd,
}

impl DashSnap {
    const fn gpu_code(self) -> f32 {
        match self {
            Self::Off => 0.0,
            Self::Tiling => 1.0,
            Self::EndToEnd => 2.0,
        }
    }
}

/// A dash pattern for the rim of a [`SdfMaterial2d`] (see [`SdfMaterial2d::with_dash`]).
///
/// Dashes are measured along the outline: counter-clockwise from +X, in the
/// shape's world units. For circles and rounded rectangles the length is exact;
/// on an eccentric ellipse the dashes are spaced evenly by angle, so they
/// stretch where the outline is flatter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dash2d {
    /// Dash length in world units. `0` means the pattern is given by `count`.
    pub length: f32,
    /// Number of dashes, used when `length` is `0`.
    pub count: u32,
    /// Gap between dashes: world units in length mode, or a `0..1` share of one
    /// period in count mode.
    pub gap: f32,
    /// Shifts the pattern along the outline, as a share (`0..1`) of one period.
    pub offset: f32,
    /// How the pattern is fitted to the outline.
    pub snap: DashSnap,
    /// Unit space for `length` and `gap` (`World` or `ScreenPx`).
    pub units: SdfUnits,
}

impl Dash2d {
    /// `count` dashes around the outline, separated by gaps of `gap` (a `0..1`
    /// share of each period).
    #[must_use]
    pub fn by_count(count: u32, gap: f32) -> Self {
        Self {
            length: 0.0,
            count,
            gap,
            offset: 0.0,
            snap: DashSnap::Tiling,
            units: SdfUnits::World,
        }
    }

    /// Dashes `length` long separated by gaps of `gap`, both in world units.
    #[must_use]
    pub fn by_length(length: f32, gap: f32) -> Self {
        Self {
            length,
            count: 0,
            gap,
            offset: 0.0,
            snap: DashSnap::Tiling,
            units: SdfUnits::World,
        }
    }

    /// Dashes `dash_px` long separated by gaps of `gap_px`, in logical screen pixels.
    #[must_use]
    pub fn by_screen_px(dash_px: f32, gap_px: f32) -> Self {
        Self {
            length: dash_px,
            count: 0,
            gap: gap_px,
            offset: 0.0,
            snap: DashSnap::Off,
            units: SdfUnits::ScreenPx,
        }
    }

    /// Sets the snap mode.
    #[must_use]
    pub fn with_snap(mut self, snap: DashSnap) -> Self {
        self.snap = snap;
        self
    }

    /// Shifts the pattern by `offset` periods.
    #[must_use]
    pub fn with_offset(mut self, offset: f32) -> Self {
        self.offset = offset;
        self
    }

    /// Whether the pattern draws any dashes.
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.length > 0.0 || self.count > 0
    }

    /// `(period, dash length)` once the pattern is fitted to `span` world units of
    /// outline (`is_arc` for a partial arc, where `span` is the arc length).
    ///
    /// The shader runs the same maths (`dash_pattern` in `sdf2d.wesl`); this copy
    /// lets the snapping rules be tested without a GPU.
    #[must_use]
    pub fn pattern(&self, span: f32, is_arc: bool) -> (f32, f32) {
        if self.length <= 0.0 {
            let n = self.count.max(1) as f32;
            let r = self.gap.clamp(0.0, 0.95);
            let period = if is_arc && self.snap == DashSnap::EndToEnd {
                span / (n - r)
            } else {
                span / n
            };
            return (period, period * (1.0 - r));
        }
        let (len, gap) = (self.length, self.gap.max(0.0));
        let t0 = len + gap;
        match self.snap {
            DashSnap::Off => (t0, len),
            DashSnap::EndToEnd if is_arc => {
                let n = ((span + gap) / t0).round().max(1.0);
                let k = span / (n * len + (n - 1.0) * gap);
                (t0 * k, len * k)
            }
            _ => {
                let n = (span / t0).round().max(1.0);
                let k = span / (n * t0);
                (t0 * k, len * k)
            }
        }
    }

    /// The period after snapping; see [`Dash2d::pattern`].
    #[must_use]
    pub fn snapped_period(&self, span: f32, is_arc: bool) -> f32 {
        self.pattern(span, is_arc).0
    }

    fn gpu_value(&self) -> Vec4 {
        let x = if self.length > 0.0 {
            self.length
        } else {
            -(self.count as f32)
        };
        Vec4::new(x, self.gap.max(0.0), self.offset, self.snap.gpu_code())
    }
}

/// Default quad padding per side, in world units (pixels with the default `Camera2d`).
const DEFAULT_PADDING: f32 = 2.0;

/// A 2D shape evaluated per pixel from a signed distance field.
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
pub struct SdfMaterial2d {
    /// Shape, colour and gradient parameters.
    #[uniform(0)]
    pub uniform: SdfUniform,
}

impl SdfMaterial2d {
    pub(crate) fn new(kind: SdfKind, size: Vec2) -> Self {
        Self {
            uniform: SdfUniform {
                color: Vec4::ONE,
                secondary_color: Vec4::ONE,
                shape: Vec4::new(kind.gpu_code(), 0.0, 0.0, std::f32::consts::TAU),
                size: Vec4::new(size.x, size.y, 0.0, DEFAULT_PADDING),
                gradient: Vec4::new(0.0, 1.0, 0.0, MixSpace::default().gpu_code()),
                dash: Vec4::ZERO,
                params: Vec4::ZERO,
                vertices: [Vec4::ZERO; 8],
                border_color: Vec4::ZERO,
                ramp_colors: [Vec4::ONE; 4],
                ramp_stops: Vec4::new(0.0, 0.0, 0.0, -1.0),
                flags: Vec4::ZERO,
                hatch_params: Vec4::ZERO,
                hatch_color: Vec4::ZERO,
            },
        }
    }

    /// A filled rectangle of the given size.
    #[must_use]
    pub fn rect(size: Vec2) -> Self {
        Self::new(SdfKind::Rect, size)
    }

    /// A filled ellipse with the given radii.
    #[must_use]
    pub fn ellipse(radii: Vec2) -> Self {
        Self::new(SdfKind::Ellipse, radii * 2.0)
    }

    /// A filled circle with the given radius.
    #[must_use]
    pub fn disc(radius: f32) -> Self {
        Self::ellipse(Vec2::splat(radius))
    }

    /// An analytic capsule / line segment from `a` to `b` with rounded end caps of `radius`.
    #[must_use]
    pub fn segment(a: Vec2, b: Vec2, radius: f32) -> Self {
        let r = if radius.is_finite() { radius.max(0.0) } else { 0.0 };
        let min = a.min(b) - Vec2::splat(r);
        let max = a.max(b) + Vec2::splat(r);
        let center = (min + max) * 0.5;
        let size = (max - min).max(Vec2::splat(1e-3));
        let la = a - center;
        let lb = b - center;
        let mut mat = Self::new(SdfKind::Segment, size);
        mat.uniform.params.x = r;
        mat.uniform.vertices[0] = Vec4::new(la.x, la.y, lb.x, lb.y);
        mat
    }

    /// An analytic quadratic Bézier stroke (`a` -> control `b` -> `c`) with rounded end caps of `radius`.
    #[must_use]
    pub fn quadratic_bezier(a: Vec2, b: Vec2, c: Vec2, radius: f32) -> Self {
        let r = if radius.is_finite() { radius.max(0.0) } else { 0.0 };
        let min = a.min(b).min(c) - Vec2::splat(r);
        let max = a.max(b).max(c) + Vec2::splat(r);
        let center = (min + max) * 0.5;
        let size = (max - min).max(Vec2::splat(1e-3));
        let la = a - center;
        let lb = b - center;
        let lc = c - center;
        let mut mat = Self::new(SdfKind::QuadraticBezier, size);
        mat.uniform.vertices[0] = Vec4::new(la.x, la.y, lb.x, lb.y);
        mat.uniform.vertices[1] = Vec4::new(lc.x, lc.y, r, 0.0);
        mat
    }

    /// A fixed-capacity (up to 4 primitives) smooth-boolean CSG composition evaluated in one pass.
    ///
    /// `quad_scale()` automatically includes all child primitive bounds plus smooth-union radius padding.
    #[must_use]
    pub fn csg(items: &[(SdfCsgOp, SdfCsgPrimitive)]) -> Self {
        let count = items.len().min(4);
        if count == 0 {
            return Self::disc(1.0);
        }
        let mut min_p = Vec2::splat(f32::MAX);
        let mut max_p = Vec2::splat(f32::MIN);
        let mut max_k = 0.0_f32;
        for &(op, prim) in &items[..count] {
            let (bmin, bmax) = prim.bounds();
            min_p = min_p.min(bmin);
            max_p = max_p.max(bmax);
            let (_, k) = op.gpu_code_and_k();
            max_k = max_k.max(k);
        }
        let center = (min_p + max_p) * 0.5;
        let size = (max_p - min_p + Vec2::splat(max_k * 2.0)).max(Vec2::splat(1e-3));
        let mut mat = Self::new(SdfKind::Csg, size);
        mat.uniform.params.w = count as f32;
        for (i, &(op, prim)) in items[..count].iter().enumerate() {
            let (op_code, k) = op.gpu_code_and_k();
            let (c, h, prim_kind, cr) = match prim {
                SdfCsgPrimitive::Rect {
                    center: pc,
                    size: ps,
                    corner_radius,
                } => (pc - center, ps.abs() * 0.5, 0.0, corner_radius.max(0.0)),
                SdfCsgPrimitive::Circle { center: pc, radius } => {
                    (pc - center, Vec2::splat(radius.abs()), 1.0, 0.0)
                }
                SdfCsgPrimitive::Ellipse { center: pc, radii } => {
                    (pc - center, radii.abs(), 1.0, 0.0)
                }
            };
            mat.uniform.vertices[i * 2] = Vec4::new(c.x, c.y, h.x, h.y);
            mat.uniform.vertices[i * 2 + 1] = Vec4::new(prim_kind, op_code, k, cr);
        }
        mat
    }

    /// Draws an anti-aliased colored border of `width` world units inside the shape's outer edge
    /// in a single pass while keeping the interior fill intact.
    #[must_use]
    pub fn with_border(mut self, width: f32, color: Color) -> Self {
        self.uniform.params.z = if width.is_finite() { width.max(0.0) } else { 0.0 };
        self.uniform.border_color = srgb_vec4(color);
        self
    }

    /// Sets a multi-stop colour ramp (up to 4 `(position, Color)` stops) evaluated in the
    /// material's [`MixSpace`] along the active gradient mode (defaults to linear if single-color).
    #[must_use]
    pub fn with_color_ramp(mut self, stops: &[(f32, Color)]) -> Self {
        let ramp = crate::mix_space::ColorRamp::from_stops(stops);
        for i in 0..4 {
            self.uniform.ramp_colors[i] = srgb_vec4(ramp.colors[i]);
        }
        self.uniform.ramp_stops = Vec4::from_array(ramp.positions);
        self.uniform.color = self.uniform.ramp_colors[0];
        self.uniform.secondary_color = self.uniform.ramp_colors[3];
        if self.uniform.gradient.z < 0.5 {
            self.uniform.gradient.z = SdfGradient::Linear.gpu_code();
        }
        self
    }

    /// Sets the corner radius of a rectangle (clamped to half the shortest side).
    #[must_use]
    pub fn with_corner_radius(mut self, radius: f32) -> Self {
        self.uniform.size.z = radius.max(0.0);
        self
    }

    /// Turns the shape into a rim (hollow outline) of the given width, drawn
    /// inside the shape's outline. `0.0` restores the filled shape.
    #[must_use]
    pub fn with_rim(mut self, width: f32) -> Self {
        self.uniform.shape.y = width.max(0.0);
        self
    }

    /// Clips the shape to the angular sector starting at `start` radians
    /// (counter-clockwise from +X) and covering `span` radians. A span of
    /// `TAU` or more draws the full shape.
    #[must_use]
    pub fn with_arc(mut self, start: f32, span: f32) -> Self {
        self.uniform.shape.z = start;
        self.uniform.shape.w = span.clamp(0.0, std::f32::consts::TAU);
        self
    }

    /// Sets a single flat colour.
    #[must_use]
    pub fn with_color(mut self, color: Color) -> Self {
        let c = srgb_vec4(color);
        self.uniform.color = c;
        self.uniform.secondary_color = c;
        self.uniform.gradient.z = 0.0;
        self
    }

    /// Sets a two-colour gradient along the current gradient direction
    /// (default: bottom to top, `+Y`). An already chosen radial or angular mode
    /// is kept, so the colours may be set before or after it.
    #[must_use]
    pub fn with_colors(mut self, from: Color, to: Color) -> Self {
        self.uniform.color = srgb_vec4(from);
        self.uniform.secondary_color = srgb_vec4(to);
        if self.uniform.gradient.z < 0.5 {
            self.uniform.gradient.z = SdfGradient::Linear.gpu_code();
        }
        self
    }

    /// Fills the shape with a radial gradient fitted to its bounds: the first
    /// colour at the centre, the second at the edge midpoints (clamped beyond, so
    /// the corners of a rectangle stay at the second colour). Blends in the
    /// current [`MixSpace`].
    #[must_use]
    pub fn with_radial_gradient(mut self) -> Self {
        self.uniform.gradient.z = SdfGradient::Radial.gpu_code();
        self
    }

    /// Fills the shape with an angular gradient around its centre, starting at
    /// `start` radians (counter-clockwise from +X). The gradient is mirrored: the
    /// second colour is reached half a turn later and it fades back, so there is
    /// no seam. Use [`SdfMaterial2d::with_angular_sweep`] for a one-way sweep.
    #[must_use]
    pub fn with_angular_gradient(mut self, start: f32) -> Self {
        self.uniform.gradient.x = start;
        self.uniform.gradient.z = SdfGradient::Angular.gpu_code();
        self
    }

    /// Like [`SdfMaterial2d::with_angular_gradient`], but one turn runs from the
    /// first to the second colour with a hard seam at `start`.
    #[must_use]
    pub fn with_angular_sweep(mut self, start: f32) -> Self {
        self.uniform.gradient.x = start;
        self.uniform.gradient.z = SdfGradient::AngularSweep.gpu_code();
        self
    }

    /// Dashes the rim (or open `Segment` / `QuadraticBezier` stroke).
    /// A pattern with neither `length` nor `count` draws a solid outline.
    #[must_use]
    pub fn with_dash(mut self, dash: Dash2d) -> Self {
        let mut bits = self.uniform.flags.x.max(0.0).round() as u32;
        if dash.is_enabled() {
            self.uniform.dash = dash.gpu_value();
            if dash.units == SdfUnits::ScreenPx {
                bits |= 8;
            } else {
                bits &= !8;
            }
        } else {
            self.uniform.dash = Vec4::ZERO;
            bits &= !8;
        }
        self.uniform.flags.x = bits as f32;
        self
    }

    /// Draws a hollow rim whose thickness stays constant at `px` logical screen
    /// pixels across orthographic zoom levels.
    #[must_use]
    pub fn with_screen_rim(mut self, px: f32) -> Self {
        let px = if px.is_finite() { px.max(0.0) } else { 0.0 };
        self.uniform.shape.y = px;
        let bits = (self.uniform.flags.x.max(0.0).round() as u32) | 1;
        self.uniform.flags.x = bits as f32;
        self.uniform.flags.y = self.uniform.flags.y.max(px + 2.0);
        self
    }

    /// Draws a single-pass border whose thickness stays constant at `px` logical
    /// screen pixels across orthographic zoom levels.
    #[must_use]
    pub fn with_screen_border(mut self, px: f32, color: Color) -> Self {
        let px = if px.is_finite() { px.max(0.0) } else { 0.0 };
        self.uniform.params.z = px;
        self.uniform.border_color = srgb_vec4(color);
        let bits = (self.uniform.flags.x.max(0.0).round() as u32) | 2;
        self.uniform.flags.x = bits as f32;
        self.uniform.flags.y = self.uniform.flags.y.max(px + 2.0);
        self
    }

    /// Sets a screen-space stroke radius in logical pixels for `Segment` and
    /// `QuadraticBezier` SDFs so line thickness stays constant across zoom.
    #[must_use]
    pub fn with_screen_stroke(mut self, radius_px: f32) -> Self {
        let px = if radius_px.is_finite() {
            radius_px.max(0.0)
        } else {
            0.0
        };
        if (self.uniform.shape.x - SdfKind::QuadraticBezier.gpu_code()).abs() < 0.5 {
            self.uniform.vertices[1].z = px;
        } else {
            self.uniform.params.x = px;
        }
        let bits = (self.uniform.flags.x.max(0.0).round() as u32) | 4;
        self.uniform.flags.x = bits as f32;
        self.uniform.flags.y = self.uniform.flags.y.max(px + 2.0);
        self
    }

    /// Overlays an anti-aliased procedural 2D hatch (or cross-hatch) pattern
    /// inside the shape's fill.
    #[must_use]
    pub fn with_hatch(mut self, hatch: SdfHatch) -> Self {
        let spacing = if hatch.spacing.is_finite() {
            hatch.spacing.max(0.0)
        } else {
            0.0
        };
        let stroke = if hatch.stroke_width.is_finite() {
            hatch.stroke_width.max(0.0)
        } else {
            0.0
        };
        self.uniform.hatch_params = Vec4::new(
            if hatch.angle.is_finite() { hatch.angle } else { 0.0 },
            spacing,
            stroke,
            if hatch.cross { 1.0 } else { 0.0 },
        );
        self.uniform.hatch_color = srgb_vec4(hatch.color);
        self
    }

    /// Length of the full outline in world units: the exact perimeter of a
    /// rounded rectangle, or Ramanujan's approximation for an ellipse.
    #[must_use]
    pub fn perimeter(&self) -> f32 {
        let size = self.size();
        if self.uniform.shape.x == SdfKind::Ellipse.gpu_code() {
            let (a, b) = (size.x * 0.5, size.y * 0.5);
            let h = (a - b) * (a - b) / ((a + b) * (a + b)).max(1e-5);
            return std::f32::consts::PI * (a + b) * (1.0 + 3.0 * h / (10.0 + (4.0 - 3.0 * h).sqrt()));
        }
        let r = self.uniform.size.z.min(size.x.min(size.y) * 0.5);
        2.0 * (size.x + size.y) - 8.0 * r + std::f32::consts::TAU * r
    }

    /// Sets the gradient direction in the shape's frame (+Y up).
    #[must_use]
    pub fn with_gradient_direction(mut self, direction: Vec2) -> Self {
        self.uniform.gradient.x = direction.x;
        self.uniform.gradient.y = direction.y;
        self
    }

    /// Sets the colour space the gradient is mixed in.
    #[must_use]
    pub fn with_mix_space(mut self, space: MixSpace) -> Self {
        self.uniform.gradient.w = space.gpu_code();
        self
    }

    /// Sets how far the quad extends past the shape on each side, so the anti-aliased
    /// fringe is not clipped. Defaults to 2 world units.
    #[must_use]
    pub fn with_padding(mut self, padding: f32) -> Self {
        self.uniform.size.w = padding.max(0.0);
        self
    }

    /// The shape size in world units (without padding).
    #[must_use]
    pub fn size(&self) -> Vec2 {
        Vec2::new(self.uniform.size.x, self.uniform.size.y)
    }

    /// The `Transform` scale to give the shared [`unit_quad`] so it covers the
    /// shape plus its padding.
    #[must_use]
    pub fn quad_scale(&self) -> Vec3 {
        let pad = self.uniform.size.w * 2.0;
        Vec3::new(self.uniform.size.x + pad, self.uniform.size.y + pad, 1.0)
    }

    /// Resizes the shape. Keep `Transform` scale in sync via [`Self::quad_scale`].
    pub fn set_size(&mut self, size: Vec2) {
        self.uniform.size.x = size.x;
        self.uniform.size.y = size.y;
    }

    /// Blends this material towards `other` by `t` (clamped to `0.0..=1.0`;
    /// `t == 0.0` is a copy of `self` and `t == 1.0` a copy of `other`).
    ///
    /// * Size, corner radius, rim width, arc, padding, the gradient direction
    ///   and the dash length, gap and offset blend linearly. The two colours
    ///   mix in `self`'s [`MixSpace`], like [`Style::lerp`](crate::Style::lerp).
    /// * A circle blends into a rectangle through its corner radius (a circle
    ///   is a rectangle whose corners take up the whole side), so the outline
    ///   never jumps. Any other pairing of a rectangle and an ellipse cannot
    ///   be blended and switches at `t == 0.5`. Polygons, stars and arbitrary
    ///   polygons switch kind, point counts and vertices at `t == 0.5` as well.
    /// * The gradient mode, the mix space, the dash snapping, and whether
    ///   there are dashes at all or how they are given (by length or by count)
    ///   switch at `t == 0.5`. A count of dashes stays a whole number.
    #[must_use]
    pub fn lerp(&self, other: &Self, t: f32) -> Self {
        let t = if t.is_nan() { 0.0 } else { t.clamp(0.0, 1.0) };
        if t <= 0.0 {
            return self.clone();
        }
        if t >= 1.0 {
            return other.clone();
        }
        let (mut a, mut b) = (self.uniform, other.uniform);
        let near = if t < 0.5 { a } else { b };
        let mix = |x: f32, y: f32| x + (y - x) * t;
        let is_rect = |u: &SdfUniform| u.shape.x < 0.5;
        let is_ellipse = |u: &SdfUniform| u.shape.x == SdfKind::Ellipse.gpu_code();
        let is_circle = |u: &SdfUniform| is_ellipse(u) && (u.size.x - u.size.y).abs() < 1e-6;
        let as_rect = |mut u: SdfUniform| {
            u.shape.x = SdfKind::Rect.gpu_code();
            u.size.z = u.size.x * 0.5;
            u
        };
        if is_circle(&a) && is_rect(&b) {
            a = as_rect(a);
        } else if is_circle(&b) && is_rect(&a) {
            b = as_rect(b);
        }
        let kind = if a.shape.x == b.shape.x { a.shape.x } else { near.shape.x };

        let space = MixSpace::from_gpu_code(self.uniform.gradient.w);
        let color_of = |v: Vec4| Color::srgba(v.x, v.y, v.z, v.w);
        let mixed = |x: Vec4, y: Vec4| srgb_vec4(space.mix(color_of(x), color_of(y), t));

        let mut gradient = Vec4::new(
            mix(a.gradient.x, b.gradient.x),
            mix(a.gradient.y, b.gradient.y),
            near.gradient.z,
            near.gradient.w,
        );
        if a.gradient.z == b.gradient.z && a.gradient.z == SdfGradient::Linear.gpu_code() {
            let d = Vec2::new(gradient.x, gradient.y).normalize_or(Vec2::new(near.gradient.x, near.gradient.y));
            gradient.x = d.x;
            gradient.y = d.y;
        }

        let dashes = |u: &SdfUniform| u.dash.x != 0.0;
        let dash = if dashes(&a) && dashes(&b) && (a.dash.x > 0.0) == (b.dash.x > 0.0) {
            let x = mix(a.dash.x, b.dash.x);
            let x = if x < 0.0 { x.round().min(-1.0) } else { x };
            Vec4::new(x, mix(a.dash.y, b.dash.y), mix(a.dash.z, b.dash.z), near.dash.w)
        } else {
            near.dash
        };

        Self {
            uniform: SdfUniform {
                color: mixed(a.color, b.color),
                secondary_color: mixed(a.secondary_color, b.secondary_color),
                shape: Vec4::new(kind, mix(a.shape.y, b.shape.y), mix(a.shape.z, b.shape.z), mix(a.shape.w, b.shape.w)),
                size: Vec4::new(
                    mix(a.size.x, b.size.x),
                    mix(a.size.y, b.size.y),
                    mix(a.size.z, b.size.z),
                    mix(a.size.w, b.size.w),
                ),
                gradient,
                dash,
                params: Vec4::new(
                    near.params.x,
                    near.params.y,
                    mix(a.params.z, b.params.z),
                    near.params.w,
                ),
                vertices: near.vertices,
                border_color: mixed(a.border_color, b.border_color),
                ramp_colors: if a.ramp_stops.w >= 0.0 && b.ramp_stops.w >= 0.0 {
                    [
                        mixed(a.ramp_colors[0], b.ramp_colors[0]),
                        mixed(a.ramp_colors[1], b.ramp_colors[1]),
                        mixed(a.ramp_colors[2], b.ramp_colors[2]),
                        mixed(a.ramp_colors[3], b.ramp_colors[3]),
                    ]
                } else {
                    near.ramp_colors
                },
                ramp_stops: if a.ramp_stops.w >= 0.0 && b.ramp_stops.w >= 0.0 {
                    Vec4::new(
                        mix(a.ramp_stops.x, b.ramp_stops.x),
                        mix(a.ramp_stops.y, b.ramp_stops.y),
                        mix(a.ramp_stops.z, b.ramp_stops.z),
                        mix(a.ramp_stops.w, b.ramp_stops.w),
                    )
                } else {
                    near.ramp_stops
                },
                flags: near.flags,
                hatch_params: near.hatch_params,
                hatch_color: mixed(a.hatch_color, b.hatch_color),
            },
        }
    }
}

fn srgb_vec4(color: Color) -> Vec4 {
    let c = color.to_srgba();
    Vec4::new(c.red, c.green, c.blue, c.alpha)
}

/// The one quad mesh shared by every [`SdfMaterial2d`] entity (1x1, centred).
#[must_use]
pub fn unit_quad() -> Mesh {
    Mesh::from(Rectangle::new(1.0, 1.0))
}

fn sdf2d_shader_ref() -> ShaderRef {
    ShaderRef::Path(
        AssetPath::from_path_buf(bevy::asset::embedded_path!("shader/sdf2d.wesl"))
            .with_source("embedded"),
    )
}

impl Material2d for SdfMaterial2d {
    fn vertex_shader() -> ShaderRef {
        sdf2d_shader_ref()
    }

    fn fragment_shader() -> ShaderRef {
        sdf2d_shader_ref()
    }

    fn alpha_mode(&self) -> AlphaMode2d {
        AlphaMode2d::Blend
    }
}

#[derive(bevy::ecs::resource::Resource)]
struct SdfMaterial2dRegistered;

/// Registers [`SdfMaterial2d`]. [`GradMeshPlugin`](crate::GradMeshPlugin) adds it
/// automatically when Bevy's 2D mesh renderer is present; it is safe to add twice.
pub struct SdfMaterial2dPlugin;

impl Plugin for SdfMaterial2dPlugin {
    fn is_unique(&self) -> bool {
        false
    }

    fn build(&self, app: &mut App) {
        if app.world().contains_resource::<SdfMaterial2dRegistered>() {
            return;
        }
        app.insert_resource(SdfMaterial2dRegistered);

        if !crate::app_support::has_render_app(app) {
            crate::app_support::ensure_asset::<SdfMaterial2d>(app);
            return;
        }
        if app.is_plugin_added::<Material2dPlugin<SdfMaterial2d>>() {
            return;
        }
        if crate::app_support::has_embedded_registry(app) {
            crate::app_support::load_shared_shader_libraries(app);
            bevy::asset::embedded_asset!(app, "shader/sdf2d.wesl");
        }
        app.add_plugins(Material2dPlugin::<SdfMaterial2d>::default());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disc_is_full_ellipse_with_diameter_size() {
        let m = SdfMaterial2d::disc(50.0);
        assert_eq!(m.size(), Vec2::splat(100.0));
        assert_eq!(m.uniform.shape.x, SdfKind::Ellipse.gpu_code());
        assert!((m.uniform.shape.w - std::f32::consts::TAU).abs() < 1e-6);
    }

    #[test]
    fn quad_scale_includes_padding_on_both_sides() {
        let m = SdfMaterial2d::rect(Vec2::new(100.0, 40.0)).with_padding(3.0);
        assert_eq!(m.quad_scale(), Vec3::new(106.0, 46.0, 1.0));
    }

    #[test]
    fn builders_clamp_their_inputs() {
        let m = SdfMaterial2d::rect(Vec2::splat(10.0))
            .with_rim(-4.0)
            .with_corner_radius(-1.0)
            .with_arc(1.0, 100.0);
        assert_eq!(m.uniform.shape.y, 0.0);
        assert_eq!(m.uniform.size.z, 0.0);
        assert!((m.uniform.shape.w - std::f32::consts::TAU).abs() < 1e-6);
        assert_eq!(m.uniform.shape.z, 1.0);
    }

    #[test]
    fn colors_set_gradient_mode() {
        let flat = SdfMaterial2d::disc(1.0).with_color(Color::WHITE);
        assert_eq!(flat.uniform.gradient.z, 0.0);
        let grad = flat.with_colors(Color::BLACK, Color::WHITE);
        assert_eq!(grad.uniform.gradient.z, 1.0);
        assert_eq!(grad.uniform.color, Vec4::new(0.0, 0.0, 0.0, 1.0));
    }

    #[test]
    fn gradient_modes_have_their_codes() {
        let base = SdfMaterial2d::disc(1.0).with_colors(Color::BLACK, Color::WHITE);
        assert_eq!(base.clone().with_radial_gradient().uniform.gradient.z, 2.0);
        let angular = base.clone().with_angular_gradient(0.5);
        assert_eq!(angular.uniform.gradient.z, 3.0);
        assert_eq!(angular.uniform.gradient.x, 0.5);
        let sweep = base.with_angular_sweep(1.5);
        assert_eq!(sweep.uniform.gradient.z, 4.0);
        assert_eq!(sweep.uniform.gradient.x, 1.5);
    }

    #[test]
    fn colors_keep_a_chosen_gradient_mode() {
        let m = SdfMaterial2d::disc(1.0)
            .with_radial_gradient()
            .with_colors(Color::BLACK, Color::WHITE);
        assert_eq!(m.uniform.gradient.z, 2.0);
        let flat = m.with_color(Color::WHITE);
        assert_eq!(flat.uniform.gradient.z, 0.0);
    }

    #[test]
    fn mix_space_applies_to_the_new_gradients() {
        let m = SdfMaterial2d::disc(1.0)
            .with_radial_gradient()
            .with_mix_space(MixSpace::Oklch);
        assert_eq!(m.uniform.gradient.w, MixSpace::Oklch.gpu_code());
    }

    #[test]
    fn dash_uniform_packing() {
        let by_length = Dash2d::by_length(12.0, 5.0)
            .with_offset(0.25)
            .with_snap(DashSnap::EndToEnd);
        let m = SdfMaterial2d::disc(50.0).with_rim(4.0).with_dash(by_length);
        assert_eq!(m.uniform.dash, Vec4::new(12.0, 5.0, 0.25, 2.0));

        let by_count = SdfMaterial2d::disc(50.0).with_dash(Dash2d::by_count(8, 0.3));
        assert_eq!(by_count.uniform.dash, Vec4::new(-8.0, 0.3, 0.0, 1.0));

        let none = SdfMaterial2d::disc(50.0)
            .with_dash(by_length)
            .with_dash(Dash2d::by_count(0, 0.5));
        assert_eq!(none.uniform.dash, Vec4::ZERO);
    }

    #[test]
    fn tiling_rounds_the_period_count() {
        let d = Dash2d::by_length(10.0, 5.0).with_snap(DashSnap::Tiling);
        // 100 / 15 = 6.67 -> 7 periods of 14.2857.
        let (period, dash) = d.pattern(100.0, false);
        assert!((period * 7.0 - 100.0).abs() < 1e-3);
        assert!((dash / period - 10.0 / 15.0).abs() < 1e-5);
        // Tiny shapes keep at least one period.
        let (period, _) = d.pattern(3.0, false);
        assert!((period - 3.0).abs() < 1e-5);
    }

    #[test]
    fn off_keeps_the_given_pattern() {
        let d = Dash2d::by_length(10.0, 5.0).with_snap(DashSnap::Off);
        assert_eq!(d.pattern(100.0, false), (15.0, 10.0));
        assert_eq!(d.snapped_period(100.0, true), 15.0);
    }

    #[test]
    fn end_to_end_fits_dashes_to_an_arc() {
        let d = Dash2d::by_length(10.0, 5.0).with_snap(DashSnap::EndToEnd);
        for span in [37.0_f32, 100.0, 251.3, 8.0] {
            let (period, dash) = d.pattern(span, true);
            let gap = period - dash;
            let n = ((span + gap) / period).round();
            // n dashes and n - 1 gaps fill the arc exactly.
            assert!((n * dash + (n - 1.0) * gap - span).abs() < 1e-3, "span {span}");
        }
        // On a closed outline it tiles like `Tiling`.
        let tiled = Dash2d::by_length(10.0, 5.0);
        assert_eq!(d.pattern(100.0, false), tiled.pattern(100.0, false));
    }

    #[test]
    fn count_mode_divides_the_span() {
        let d = Dash2d::by_count(10, 0.25);
        let (period, dash) = d.pattern(200.0, false);
        assert!((period - 20.0).abs() < 1e-4);
        assert!((dash - 15.0).abs() < 1e-4);
        // End to end on an arc: 10 dashes and 9 gaps.
        let e = d.with_snap(DashSnap::EndToEnd);
        let (period, dash) = e.pattern(200.0, true);
        assert!((10.0 * dash + 9.0 * (period - dash) - 200.0).abs() < 1e-3);
    }

    #[test]
    fn empty_dash_is_disabled() {
        assert!(!Dash2d::by_count(0, 0.5).is_enabled());
        assert!(!Dash2d::by_length(0.0, 3.0).is_enabled());
        assert!(Dash2d::by_count(1, 0.0).is_enabled());
    }

    #[test]
    fn perimeter_matches_known_shapes() {
        let circle = SdfMaterial2d::disc(10.0).perimeter();
        assert!((circle - std::f32::consts::TAU * 10.0).abs() < 1e-3);
        let rect = SdfMaterial2d::rect(Vec2::new(40.0, 20.0)).perimeter();
        assert!((rect - 120.0).abs() < 1e-4);
        // A rectangle with the corner radius at half the short side is a stadium.
        let stadium = SdfMaterial2d::rect(Vec2::new(40.0, 20.0))
            .with_corner_radius(10.0)
            .perimeter();
        assert!((stadium - (40.0 + std::f32::consts::TAU * 10.0)).abs() < 1e-3);
    }

    #[test]
    fn lerp_blends_continuous_values_and_keeps_endpoints() {
        let a = SdfMaterial2d::rect(Vec2::new(40.0, 20.0))
            .with_corner_radius(2.0)
            .with_rim(1.0)
            .with_padding(2.0)
            .with_color(Color::srgb(1.0, 0.0, 0.0));
        let b = SdfMaterial2d::rect(Vec2::new(80.0, 40.0))
            .with_corner_radius(6.0)
            .with_rim(5.0)
            .with_padding(4.0)
            .with_color(Color::srgb(0.0, 0.0, 1.0));
        assert_eq!(a.lerp(&b, 0.0).uniform, a.uniform);
        assert_eq!(a.lerp(&b, 1.0).uniform, b.uniform);
        assert_eq!(a.lerp(&b, f32::NAN).uniform, a.uniform);
        let m = a.lerp(&b, 0.5).uniform;
        assert_eq!(m.size, Vec4::new(60.0, 30.0, 4.0, 3.0));
        assert_eq!(m.shape.y, 3.0);
        assert!(m.color.x > 0.0 && m.color.x < 1.0 && m.color.z > 0.0 && m.color.z < 1.0);
    }

    #[test]
    fn a_circle_becomes_a_rectangle_through_its_corner_radius() {
        let circle = SdfMaterial2d::disc(10.0);
        let rect = SdfMaterial2d::rect(Vec2::new(20.0, 20.0));
        let m = circle.lerp(&rect, 0.25).uniform;
        assert_eq!(m.shape.x, SdfKind::Rect.gpu_code());
        // Corners start fully round (radius 10) and shrink to square.
        assert!((m.size.z - 7.5).abs() < 1e-4, "{}", m.size.z);
        let back = rect.lerp(&circle, 0.75).uniform;
        assert!((back.size.z - 7.5).abs() < 1e-4);
    }

    #[test]
    fn kinds_that_cannot_blend_switch_halfway() {
        let ellipse = SdfMaterial2d::ellipse(Vec2::new(20.0, 10.0));
        let rect = SdfMaterial2d::rect(Vec2::new(40.0, 20.0));
        assert_eq!(ellipse.lerp(&rect, 0.4).uniform.shape.x, SdfKind::Ellipse.gpu_code());
        assert_eq!(ellipse.lerp(&rect, 0.6).uniform.shape.x, SdfKind::Rect.gpu_code());
    }

    #[test]
    fn dash_counts_stay_whole_and_dash_modes_switch() {
        let ring = |dash: Dash2d| SdfMaterial2d::disc(10.0).with_rim(2.0).with_dash(dash);
        let a = ring(Dash2d::by_count(10, 0.2));
        let b = ring(Dash2d::by_count(15, 0.4));
        let m = a.lerp(&b, 0.2).uniform.dash;
        assert_eq!(m.x, -11.0);
        assert!((m.y - 0.24).abs() < 1e-5);
        // Count against length cannot blend: the nearer pattern wins.
        let c = ring(Dash2d::by_length(3.0, 1.0));
        assert_eq!(a.lerp(&c, 0.4).uniform.dash, a.uniform.dash);
        assert_eq!(a.lerp(&c, 0.6).uniform.dash, c.uniform.dash);
        // No dashes against dashes: the nearer one wins too.
        let none = SdfMaterial2d::disc(10.0).with_rim(2.0);
        assert_eq!(none.lerp(&a, 0.4).uniform.dash, Vec4::ZERO);
    }

    #[test]
    fn opposite_gradient_directions_do_not_collapse() {
        let up = SdfMaterial2d::rect(Vec2::splat(10.0)).with_colors(Color::BLACK, Color::WHITE);
        let down = up.clone().with_gradient_direction(Vec2::NEG_Y);
        let g = up.lerp(&down, 0.5).uniform.gradient;
        assert!((Vec2::new(g.x, g.y).length() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn border_packs_and_lerps_cleanly() {
        let a = SdfMaterial2d::rect(Vec2::new(100.0, 60.0))
            .with_color(Color::srgb(0.2, 0.4, 0.8))
            .with_border(4.0, Color::srgb(1.0, 0.0, 0.0));
        let b = SdfMaterial2d::rect(Vec2::new(100.0, 60.0))
            .with_color(Color::srgb(0.2, 0.4, 0.8))
            .with_border(12.0, Color::srgb(0.0, 0.0, 1.0));
        assert_eq!(a.uniform.params.z, 4.0);
        let mid = a.lerp(&b, 0.5);
        assert!((mid.uniform.params.z - 8.0).abs() < 1e-5);
        assert!(mid.uniform.border_color.x > 0.1 && mid.uniform.border_color.z > 0.1);
    }

    #[test]
    fn segment_bezier_and_csg_pack_and_bound_quad_scale() {
        let seg = SdfMaterial2d::segment(Vec2::new(-30.0, 0.0), Vec2::new(30.0, 0.0), 8.0);
        assert_eq!(seg.uniform.shape.x, SdfKind::Segment.gpu_code());
        assert_eq!(seg.uniform.params.x, 8.0);
        assert!(seg.quad_scale().x >= 76.0 && seg.quad_scale().y >= 16.0);

        let bez = SdfMaterial2d::quadratic_bezier(
            Vec2::new(-40.0, 0.0),
            Vec2::new(0.0, 50.0),
            Vec2::new(40.0, 0.0),
            6.0,
        );
        assert_eq!(bez.uniform.shape.x, SdfKind::QuadraticBezier.gpu_code());
        assert_eq!(bez.uniform.vertices[1].z, 6.0);
        assert!(bez.quad_scale().x >= 92.0 && bez.quad_scale().y >= 62.0);

        let csg = SdfMaterial2d::csg(&[
            (
                SdfCsgOp::Union,
                SdfCsgPrimitive::Circle {
                    center: Vec2::new(-20.0, 0.0),
                    radius: 25.0,
                },
            ),
            (
                SdfCsgOp::SmoothUnion(12.0),
                SdfCsgPrimitive::Circle {
                    center: Vec2::new(20.0, 0.0),
                    radius: 25.0,
                },
            ),
        ]);
        assert_eq!(csg.uniform.shape.x, SdfKind::Csg.gpu_code());
        assert_eq!(csg.uniform.params.w, 2.0);
        // Width must cover [-45, +45] = 90 plus smooth-union padding 2*12 = 24 -> >= 114.
        assert!(csg.quad_scale().x >= 114.0);
    }

    #[test]
    fn sdf_color_ramp_packs_sorted_stops() {
        let m = SdfMaterial2d::disc(50.0).with_color_ramp(&[
            (1.0, Color::srgb(1.0, 1.0, 0.0)),
            (0.0, Color::srgb(0.0, 0.0, 1.0)),
            (0.5, Color::srgb(0.0, 1.0, 0.5)),
        ]);
        assert!(m.uniform.ramp_stops.w >= 0.0);
        assert_eq!(m.uniform.ramp_stops.x, 0.0);
        assert_eq!(m.uniform.ramp_stops.y, 0.5);
        assert_eq!(m.uniform.ramp_stops.z, 1.0);
    }
}
