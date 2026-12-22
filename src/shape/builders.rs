use super::mesh_2d::*;
use super::mesh_3d::*;
use super::*;
use bevy::math::{Vec2, Vec3};
use bevy::render::mesh::Mesh;
use bevy::transform::components::Transform;

impl Shape {
    /// Creates a sphere with the given radius.
    pub fn sphere(radius: f32, detail: ShapeDetail) -> Self {
        Self {
            kind: ShapeKind::Sphere { radius },
            detail,
        }
    }

    /// Creates an ellipsoid with the given size (X, Y, Z dimensions).
    pub fn ellipsoid(size: Vec3, detail: ShapeDetail) -> Self {
        Self {
            kind: ShapeKind::Ellipsoid { size },
            detail,
        }
    }

    /// Creates a cuboid with the given size and optional roundness (0.0-1.0).
    pub fn cuboid(size: Vec3, roundness: f32, detail: ShapeDetail) -> Self {
        Self {
            kind: ShapeKind::Cuboid { size, roundness },
            detail,
        }
    }

    /// Creates a cuboid whose edges and corners are rounded with a uniform
    /// physical fillet `radius` across all axes (clamped to `0.25 * size.abs().min_element()`).
    pub fn chamfered_cuboid(size: Vec3, radius: f32, detail: ShapeDetail) -> Self {
        let min_dim = size.abs().min_element();
        let roundness = if min_dim > 1e-6 && radius > 0.0 && radius.is_finite() {
            (2.0 * radius / min_dim).clamp(0.0, 1.0)
        } else {
            0.0
        };
        Self::cuboid(size, roundness, detail)
    }

    /// Creates a watertight 3D 12-edge wireframe box (edge-cage) of outer dimensions `size`
    /// with rectangular bars of physical cross-section `thickness`.
    pub fn box_frame(size: Vec3, thickness: f32) -> Self {
        Self {
            kind: ShapeKind::BoxFrame { size, thickness },
            detail: ShapeDetail::default(),
        }
    }

    /// Creates a solid stepped staircase spanning `width` (X), `height` (Y), and `depth` (Z)
    /// with `steps` equal risers/treads, rising along `+Y` towards `-Z`.
    pub fn staircase(width: f32, height: f32, depth: f32, steps: u32) -> Self {
        let w = width.abs().max(1e-4);
        let h = height.abs().max(1e-4);
        let d = depth.abs().max(1e-4);
        let n = steps.max(1);
        let (hd, hh) = (d * 0.5, h * 0.5);
        let step_d = d / n as f32;
        let step_h = h / n as f32;

        // 2D side profile in XY: bottom-left -> bottom-right -> top-right -> stepped descent.
        let mut profile = Vec::with_capacity(2 * n as usize + 2);
        profile.push(Vec2::new(-hd, -hh));
        profile.push(Vec2::new(hd, -hh));
        profile.push(Vec2::new(hd, hh));
        for i in (0..n).rev() {
            let x_front = -hd + i as f32 * step_d;
            let y_top = -hh + (i + 1) as f32 * step_h;
            profile.push(Vec2::new(x_front, y_top));
            if i > 0 {
                let y_next = -hh + i as f32 * step_h;
                profile.push(Vec2::new(x_front, y_next));
            }
        }
        let extruded = Self::extruded_polygon(profile, w, 0.0, ShapeDetail::Medium);
        Self {
            kind: ShapeKind::Compound {
                parts: vec![CompoundPart {
                    kind: extruded.kind,
                    detail: extruded.detail,
                    transform: Transform::from_rotation(bevy::math::Quat::from_rotation_y(
                        std::f32::consts::FRAC_PI_2,
                    )),
                    tint: None,
                    anchor: Anchor::Original,
                }],
            },
            detail: ShapeDetail::default(),
        }
    }

    /// Creates a beveled 3D ramp spanning `width` (X), `height` (Y), and `depth` (Z)
    /// with optional edge `bevel` radius.
    pub fn beveled_ramp(width: f32, height: f32, depth: f32, bevel: f32) -> Self {
        let w = width.abs().max(1e-4);
        let h = height.abs().max(1e-4);
        let d = depth.abs().max(1e-4);
        let (hd, hh) = (d * 0.5, h * 0.5);
        let profile = vec![
            Vec2::new(-hd, -hh),
            Vec2::new(hd, -hh),
            Vec2::new(hd, hh),
        ];
        let b = if bevel.is_finite() {
            bevel.clamp(0.0, w.min(h).min(d) * 0.2)
        } else {
            0.0
        };
        let extruded = Self::extruded_polygon(profile, w, b, ShapeDetail::Medium);
        Self {
            kind: ShapeKind::Compound {
                parts: vec![CompoundPart {
                    kind: extruded.kind,
                    detail: extruded.detail,
                    transform: Transform::from_rotation(bevy::math::Quat::from_rotation_y(
                        std::f32::consts::FRAC_PI_2,
                    )),
                    tint: None,
                    anchor: Anchor::Original,
                }],
            },
            detail: ShapeDetail::default(),
        }
    }

    /// Creates a 3D wall of dimensions `width` (X), `height` (Y), and `thickness` (Z)
    /// pierced by rectangular or arched [`WallOpening`]s.
    pub fn wall_with_openings(
        width: f32,
        height: f32,
        thickness: f32,
        openings: &[WallOpening],
    ) -> Self {
        let w = width.abs().max(1e-4);
        let h = height.abs().max(1e-4);
        let t = thickness.abs().max(1e-4);
        let (hw, hh) = (w * 0.5, h * 0.5);
        let outer = vec![
            Vec2::new(-hw, -hh),
            Vec2::new(hw, -hh),
            Vec2::new(hw, hh),
            Vec2::new(-hw, hh),
        ];
        let mut holes = Vec::with_capacity(openings.len());
        for &opening in openings {
            match opening {
                WallOpening::Rect { center, size } => {
                    let hs = size.abs() * 0.5;
                    if hs.x > 1e-5 && hs.y > 1e-5 {
                        holes.push(vec![
                            center + Vec2::new(-hs.x, -hs.y),
                            center + Vec2::new(hs.x, -hs.y),
                            center + Vec2::new(hs.x, hs.y),
                            center + Vec2::new(-hs.x, hs.y),
                        ]);
                    }
                }
                WallOpening::Arch {
                    center,
                    width: ow,
                    height: oh,
                    segments,
                } => {
                    let pts: Vec<Vec2> = crate::outline::arch(ow.abs(), oh.abs(), segments.max(4))
                        .into_iter()
                        .map(|p| p + center)
                        .collect();
                    if pts.len() >= 3 {
                        holes.push(pts);
                    }
                }
            }
        }
        Self::extruded_polygon_with_holes(outer, holes, t, 0.0, ShapeDetail::Medium)
    }

    /// Builds this shape and subdivides triangles whose longest edge exceeds `max_edge_len`
    /// (up to `max_triangles`), useful for pairing flat 3D primitives with vertex deformation.
    pub fn build_subdivided(&self, max_edge_len: f32, max_triangles: usize) -> Mesh {
        let mut mesh = self.build();
        crate::mesh_utils::subdivide_mesh(&mut mesh, max_edge_len, max_triangles);
        mesh
    }

    /// Creates a cylinder with the given radius and height.
    pub fn cylinder(radius: f32, height: f32, detail: ShapeDetail) -> Self {
        Self {
            kind: ShapeKind::Cylinder {
                radius,
                height,
                roundness: 0.0,
            },
            detail,
        }
    }

    /// Creates a cone with the given base radius and height.
    pub fn cone(radius: f32, height: f32, detail: ShapeDetail) -> Self {
        Self::rounded_cone(radius, height, 0.0, detail)
    }

    /// Creates a cone whose apex and base rim are rounded.
    ///
    /// `roundness` runs from `0.0` (sharp, same as [`Shape::cone`]) to `1.0`
    /// (as round as the cone allows: an inscribed, ice-cream-drop shape). The
    /// rounded solid stays inside the sharp cone.
    pub fn rounded_cone(radius: f32, height: f32, roundness: f32, detail: ShapeDetail) -> Self {
        Self {
            kind: ShapeKind::Cone {
                radius,
                height,
                roundness,
            },
            detail,
        }
    }

    /// Creates a capsule with the given radius and total height.
    /// Height must be at least 2x the radius.
    pub fn capsule(radius: f32, height: f32, detail: ShapeDetail) -> Self {
        Self {
            kind: ShapeKind::Capsule { radius, height },
            detail,
        }
    }

    /// Creates a hemisphere (half sphere) with the given radius.
    /// If `capped` is true, the flat face is filled with geometry.
    pub fn hemisphere(radius: f32, capped: bool, detail: ShapeDetail) -> Self {
        Self {
            kind: ShapeKind::Hemisphere { radius, capped },
            detail,
        }
    }

    /// Creates a torus with the given major radius and tube thickness.
    /// `start` and `span` define the arc in radians (default: full circle).
    /// `detail` controls the segment count for both the major and minor rings.
    pub fn torus(radius: f32, thickness: f32, start: f32, span: f32, detail: ShapeDetail) -> Self {
        Self {
            kind: ShapeKind::Torus {
                radius,
                thickness,
                start,
                span,
            },
            detail,
        }
    }

    /// Creates a regular prism with the given number of sides, radius, and height.
    pub fn regular_prism(
        sides: u32,
        radius: f32,
        height: f32,
        roundness: f32,
        detail: ShapeDetail,
    ) -> Self {
        Self {
            kind: ShapeKind::RegularPrism {
                sides,
                radius,
                height,
                roundness,
            },
            detail,
        }
    }

    /// Creates a pyramid with the given number of sides, base radius, and height.
    pub fn pyramid(sides: u32, radius: f32, height: f32, detail: ShapeDetail) -> Self {
        Self::rounded_pyramid(sides, radius, height, 0.0, detail)
    }

    /// Creates a pyramid whose apex, base rim and corner edges are rounded.
    ///
    /// `roundness` runs from `0.0` (sharp, same as [`Shape::pyramid`]) to `1.0`
    /// (as round as the pyramid allows). The rounded solid stays inside the
    /// sharp pyramid, so soft roofs and gems keep their footprint.
    pub fn rounded_pyramid(
        sides: u32,
        radius: f32,
        height: f32,
        roundness: f32,
        detail: ShapeDetail,
    ) -> Self {
        Self {
            kind: ShapeKind::Pyramid {
                sides,
                radius,
                height,
                roundness,
            },
            detail,
        }
    }

    /// Creates a 2D rectangle with the given width and height.
    pub fn rectangle(size: Vec2, detail: ShapeDetail) -> Self {
        Self {
            kind: ShapeKind::Rectangle { size },
            detail,
        }
    }

    /// Creates a 2D rectangle with a hollow rim (rim_width from the edge).
    pub fn rectangle_rim(size: Vec2, rim_width: f32, detail: ShapeDetail) -> Self {
        Self {
            kind: ShapeKind::RectangleRim { size, rim_width },
            detail,
        }
    }

    /// Creates a 2D disc (circle) with the given radius.
    pub fn disc(radius: f32, detail: ShapeDetail) -> Self {
        Self {
            kind: ShapeKind::Disc { radius },
            detail,
        }
    }

    /// Creates a 2D disc with a hollow rim (rim_width from the edge).
    pub fn disc_rim(radius: f32, rim_width: f32, detail: ShapeDetail) -> Self {
        Self {
            kind: ShapeKind::DiscRim { radius, rim_width },
            detail,
        }
    }

    /// Creates a 2D regular polygon with the given number of sides and radius.
    pub fn polygon(sides: u32, radius: f32, detail: ShapeDetail) -> Self {
        Self {
            kind: ShapeKind::Polygon { sides, radius },
            detail,
        }
    }

    /// Creates a 2D regular polygon with a hollow rim.
    pub fn polygon_rim(sides: u32, radius: f32, rim_width: f32, detail: ShapeDetail) -> Self {
        Self {
            kind: ShapeKind::PolygonRim {
                sides,
                radius,
                rim_width,
            },
            detail,
        }
    }

    /// Creates a 2D ellipse with the given X and Y radii.
    pub fn ellipse(radius: Vec2, detail: ShapeDetail) -> Self {
        Self {
            kind: ShapeKind::Ellipse { radius },
            detail,
        }
    }

    /// Creates a 2D ellipse with a hollow rim.
    pub fn ellipse_rim(radius: Vec2, rim_width: f32, detail: ShapeDetail) -> Self {
        Self {
            kind: ShapeKind::EllipseRim { radius, rim_width },
            detail,
        }
    }

    /// Creates an arbitrary polygon from a list of 2D vertices.
    ///
    /// The polygon is triangulated using ear-clipping and always faces +Z.
    /// Either winding is accepted, and repeated points, the closing duplicate
    /// and collinear or near-collinear vertices (an edge subdivided into many
    /// almost straight points) are cleaned up, so a concave outline such as a
    /// jigsaw piece with knobs and blanks can be one single polygon. Outlines
    /// that cross themselves have no well-defined fill; they still produce a
    /// mesh, but not a meaningful one. Outlines with no area give an empty mesh.
    ///
    /// # Arguments
    /// * `vertices` - List of 2D vertex positions (minimum 3 vertices).
    /// * `detail` - Ignored; polygon uses exact vertices.
    pub fn arbitrary_polygon(vertices: Vec<Vec2>, detail: ShapeDetail) -> Self {
        Self {
            kind: ShapeKind::ArbitraryPolygon {
                vertices,
                colors: None,
            },
            detail,
        }
    }

    /// Creates an arbitrary polygon with per-vertex colors.
    ///
    /// # Arguments
    /// * `vertices` - List of 2D vertex positions.
    /// * `colors` - Per-vertex RGBA colors (must match vertex count).
    /// * `detail` - Ignored; polygon uses exact vertices.
    pub fn arbitrary_polygon_colored(
        vertices: Vec<Vec2>,
        colors: Vec<[f32; 4]>,
        detail: ShapeDetail,
    ) -> Self {
        let colors = if colors.len() == vertices.len() {
            Some(colors)
        } else {
            None
        };
        Self {
            kind: ShapeKind::ArbitraryPolygon { vertices, colors },
            detail,
        }
    }

    /// Creates a 3D polyline rendered as tube geometry.
    ///
    /// # Arguments
    /// * `points` - Path vertices (minimum 2 points).
    /// * `thickness` - Tube radius.
    /// * `closed` - Whether the polyline forms a closed loop.
    /// * `segments` - Cross-section segments around the tube.
    /// * `detail` - Ignored; uses `segments` for detail.
    pub fn polyline3d(
        points: Vec<Vec3>,
        thickness: f32,
        closed: bool,
        segments: u32,
        detail: ShapeDetail,
    ) -> Self {
        Self {
            kind: ShapeKind::Polyline3D {
                points,
                thickness,
                closed,
                segments,
            },
            detail,
        }
    }

    /// Creates a Bézier curve rendered as a tube along the curve path.
    ///
    /// # Arguments
    /// * `control_points` - Bézier control points (minimum 2).
    /// * `thickness` - Tube radius.
    /// * `segments` - Cross-section segments around the tube.
    /// * `detail` - Ignored; uses `segments` for detail.
    pub fn bezier_curve(
        control_points: Vec<Vec3>,
        thickness: f32,
        segments: u32,
        detail: ShapeDetail,
    ) -> Self {
        Self {
            kind: ShapeKind::BezierCurve {
                control_points,
                thickness,
                segments,
            },
            detail,
        }
    }

    /// Creates an N-pointed star (2D flat quad).
    /// `inner_radius` controls how deep the indentations are (0.0-`outer_radius`).
    pub fn star(points: u32, outer_radius: f32, inner_radius: f32, detail: ShapeDetail) -> Self {
        Self {
            kind: ShapeKind::Star {
                points: points.max(2),
                outer_radius,
                inner_radius,
            },
            detail,
        }
    }

    /// Creates a ring/annulus (2D flat quad with a hole).
    /// If `inner_radius` >= `outer_radius`, produces an empty mesh.
    pub fn ring(outer_radius: f32, inner_radius: f32, detail: ShapeDetail) -> Self {
        Self {
            kind: ShapeKind::Ring {
                outer_radius,
                inner_radius: inner_radius.min(outer_radius),
            },
            detail,
        }
    }

    /// Creates a wedge/pie-slice (2D flat quad).
    /// `angle` is in radians (0 to 2*PI). A full circle at 2*PI.
    pub fn wedge(radius: f32, angle: f32, detail: ShapeDetail) -> Self {
        Self {
            kind: ShapeKind::Wedge {
                radius,
                angle: angle.clamp(0.0, 2.0 * PI),
            },
            detail,
        }
    }

    /// Creates a tapered cylinder (cone-frustum with flat top and bottom).
    /// When `top_radius` == `bottom_radius`, equivalent to a regular cylinder.
    pub fn tapered_cylinder(
        top_radius: f32,
        bottom_radius: f32,
        height: f32,
        detail: ShapeDetail,
    ) -> Self {
        Self {
            kind: ShapeKind::TaperedCylinder {
                top_radius,
                bottom_radius,
                height,
            },
            detail,
        }
    }

    /// Creates a polygon extruded along its normal (+Z) by `depth`, centred on
    /// `z = 0`, with rounded edges.
    ///
    /// * `vertices` - outline in the XY plane; either winding is accepted (see
    ///   [`arch`](crate::outline::arch), [`rounded_rectangle`](crate::outline::rounded_rectangle)
    ///   and [`blob`](crate::outline::blob) for ready-made outlines).
    /// * `roundness` - `0.0` (sharp edges) to `1.0` (rim rounded as far as the
    ///   depth and outline size allow).
    /// * `detail` - controls how many pieces the rounded rim has.
    pub fn extruded_polygon(
        vertices: Vec<Vec2>,
        depth: f32,
        roundness: f32,
        detail: ShapeDetail,
    ) -> Self {
        Self::extruded_polygon_with_holes(vertices, Vec::new(), depth, roundness, detail)
    }

    /// Like [`Shape::extruded_polygon`] with per-vertex RGBA colours (one per
    /// vertex, linear). They multiply the gradient colour, so cobbles can carry
    /// tinted tops. Mismatched lengths are ignored.
    pub fn extruded_polygon_colored(
        vertices: Vec<Vec2>,
        colors: Vec<[f32; 4]>,
        depth: f32,
        roundness: f32,
        detail: ShapeDetail,
    ) -> Self {
        let colors = (colors.len() == vertices.len()).then_some(colors);
        Self {
            kind: ShapeKind::ExtrudedPolygon {
                outer: vertices,
                holes: Vec::new(),
                colors,
                depth,
                roundness,
            },
            detail,
        }
    }

    /// Creates a flat polygon with one or more holes (for example a wall with a
    /// door opening). Either winding is accepted for every ring.
    pub fn arbitrary_polygon_with_holes(
        outer: Vec<Vec2>,
        holes: Vec<Vec<Vec2>>,
        detail: ShapeDetail,
    ) -> Self {
        Self::extruded_polygon_with_holes(outer, holes, 0.0, 0.0, detail)
    }

    /// Creates a polygon with holes extruded like [`Shape::extruded_polygon`].
    pub fn extruded_polygon_with_holes(
        outer: Vec<Vec2>,
        holes: Vec<Vec<Vec2>>,
        depth: f32,
        roundness: f32,
        detail: ShapeDetail,
    ) -> Self {
        Self {
            kind: ShapeKind::ExtrudedPolygon {
                outer,
                holes,
                colors: None,
                depth,
                roundness,
            },
            detail,
        }
    }

    /// Unified constructor for extruded polygons supporting holes **and** colours
    /// in a single call.
    ///
    /// This replaces the fragmented API of [`Shape::extruded_polygon`],
    /// [`Shape::extruded_polygon_colored`], and [`Shape::extruded_polygon_with_holes`]
    /// by accepting all options at once. When `colors` is provided, its length
    /// must match `outer`; otherwise it is ignored.
    pub fn extruded_polygon_with_options(
        outer: Vec<Vec2>,
        holes: Vec<Vec<Vec2>>,
        colors: Option<Vec<[f32; 4]>>,
        depth: f32,
        roundness: f32,
        detail: ShapeDetail,
    ) -> Self {
        let colors = colors.and_then(|c| (c.len() == outer.len()).then_some(c));
        Self {
            kind: ShapeKind::ExtrudedPolygon {
                outer,
                holes,
                colors,
                depth,
                roundness,
            },
            detail,
        }
    }

    /// Revolves a profile of `(radius, height)` points around the Y axis.
    ///
    /// Points run along the silhouette from one end to the other; the profile is
    /// reordered bottom-to-top if necessary so normals face outward. Corners
    /// sharper than about 35 degrees stay crisp, gentle ones are smoothed, and
    /// open ends away from the axis get flat caps. `segments` is the number of
    /// slices around the axis (at least 3; `0` uses the segment count of
    /// `detail`).
    pub fn lathe(profile: Vec<Vec2>, segments: u32, detail: ShapeDetail) -> Self {
        Self {
            kind: ShapeKind::Lathe { profile, segments },
            detail,
        }
    }

    /// Creates a flat polyline `thickness` wide in the XY plane (facing +Z) with
    /// mitred joints, for 2D curves, guide lines and connection noodles. Use
    /// [`Shape::build_2d`] with `Mesh2d`.
    ///
    /// UVs run along the line in `u` (0 to 1) and across it in `v`, so a
    /// `dual_directional` gradient along `X` fades along the curve. `closed` joins
    /// the last point back to the first. `segments` controls cross-section detail
    /// (at least 3). The flat counterpart of [`Shape::polyline3d`].
    pub fn polyline_2d(points: Vec<Vec2>, thickness: f32, closed: bool, segments: u32) -> Self {
        Self {
            kind: ShapeKind::Polyline2D {
                points,
                thickness,
                closed,
                segments,
            },
            detail: ShapeDetail::default(),
        }
    }

    /// Creates a flat 2D variable-width tapered ribbon with miter-clamped corners
    /// (`miter_limit = 2.5`) and `(u = across, v = arc-length)` UVs.
    pub fn ribbon_2d(points: Vec<Vec2>, widths: Vec<f32>, closed: bool) -> Self {
        Self::ribbon_2d_with_miter(points, widths, closed, 2.5)
    }

    /// Creates a flat 2D variable-width tapered ribbon with an explicit `miter_limit`.
    pub fn ribbon_2d_with_miter(
        points: Vec<Vec2>,
        widths: Vec<f32>,
        closed: bool,
        miter_limit: f32,
    ) -> Self {
        Self {
            kind: ShapeKind::Ribbon2D {
                points,
                widths,
                closed,
                miter_limit,
            },
            detail: ShapeDetail::default(),
        }
    }

    /// Creates a flat Bézier curve `thickness` wide through any number of control
    /// points (degree = points - 1) in the XY plane. `segments` sets how finely the
    /// curve is sampled (at least 4). The flat counterpart of the 3D Bézier curve.
    pub fn bezier_2d(control_points: Vec<Vec2>, thickness: f32, segments: u32) -> Self {
        Self {
            kind: ShapeKind::Bezier2D {
                control_points,
                thickness,
                segments,
            },
            detail: ShapeDetail::default(),
        }
    }

    /// Creates a Catmull-Rom spline rendered as a tube along the curve path.
    ///
    /// This is the one-shot convenience counterpart of [`Shape::polyline3d`] and
    /// [`Shape::bezier_curve`]: pass control points and get a smooth tube without
    /// manually building a [`CatmullRomSpline`](crate::CatmullRomSpline).
    ///
    /// # Arguments
    /// * `points` - Control points the curve passes through (minimum 2 for open, 3 for closed).
    /// * `thickness` - Tube radius.
    /// * `closed` - Whether the spline forms a closed loop.
    /// * `segments` - Cross-section segments around the tube.
    /// * `detail` - Ignored; uses `segments` for detail.
    ///
    /// If fewer than 2 points are given (or fewer than 3 for closed), an empty
    /// mesh is produced with a warning.
    pub fn catmull_rom_3d(
        points: Vec<Vec3>,
        thickness: f32,
        closed: bool,
        segments: u32,
        detail: ShapeDetail,
    ) -> Self {
        Self {
            kind: ShapeKind::CatmullRom3D {
                points,
                thickness,
                closed,
                segments,
            },
            detail,
        }
    }

    /// A shape made of a caller-supplied `mesh`, identified by `key`.
    ///
    /// The shape is `Eq` and `Hash` by `key` (and detail) only; the mesh itself is
    /// never compared. The caller owns key uniqueness: two different meshes with
    /// the same key share one cache entry. Bounds and [`Shape::is_round`] are
    /// measured from the mesh positions once, here, so [`Shape::bounds`] does not
    /// build anything. [`Shape::build`] and [`Shape::build_2d`] return a copy of
    /// the mesh, [`Shape::lerp`] takes the nearer shape, and the shape works as a
    /// [`ShapePart`] of [`Shape::compound`].
    pub fn from_mesh(mesh: Arc<Mesh>, key: u64) -> Self {
        let bounds = mesh_bounds(&mesh);
        let round = mesh_is_round(&mesh, &bounds);
        Self {
            kind: ShapeKind::Mesh {
                mesh,
                key,
                bounds,
                round,
            },
            detail: ShapeDetail::default(),
        }
    }

    /// Sweeps `profile` along `path` as one mesh: roads, rails, pipes and walls
    /// along a curve.
    ///
    /// `profile` is a closed outline in the local XY plane, `x` across the path
    /// and `y` up (the frame's `right` and `up`, as in
    /// [`SplineFrame`](crate::SplineFrame)); it is wound counter-clockwise for you.
    /// `path` is a polyline; for a baked spline pass the frame positions. Repeated
    /// path points are dropped.
    ///
    /// Frames come from parallel transport starting at [`SweepOptions::up`].
    /// Joints are mitred, so the sides keep a constant width through a bend (the
    /// mitre is clamped to 4 times the width at very sharp turns; the inside of a
    /// tight bend with a wide profile can still overlap itself). Normals are smooth
    /// along the path; across the profile a corner sharper than about 40 degrees
    /// stays crisp and gentler ones are smoothed. UVs run across the profile in
    /// `u` and along the path in `v`.
    ///
    /// With fewer than two distinct path points (three when closed) or fewer than
    /// three distinct profile points the mesh is empty and a warning is logged.
    /// Two sweeps blend with [`Shape::lerp`] only as the nearer one.
    pub fn sweep(profile: Vec<Vec2>, path: Vec<Vec3>, options: SweepOptions) -> Self {
        let detail = options.detail;
        Self {
            kind: ShapeKind::Sweep {
                profile,
                path,
                frames: None,
                options,
            },
            detail,
        }
    }

    /// Sweeps `profile` through cross-sections you supply, instead of letting
    /// the sweep derive frames from a polyline.
    ///
    /// Use it when the frames already exist, for example the baked frames of a
    /// spline with its own banking: the sweep keeps their `right` and `up`
    /// (and `scale`) as given and does not run parallel transport,
    /// [`SweepOptions::up`] is unused, and [`SweepOptions::roll_along`],
    /// [`SweepOptions::twist`] and [`SweepOptions::scale_along`] still apply on
    /// top of them. Frames in between (at the extra rings that smoothness,
    /// openings and tint need) are blended from their neighbours. Frames at the
    /// same position as the one before are dropped.
    ///
    /// `right x up` should point along the path (see [`SweepFrame`]); a
    /// closed sweep joins the last frame back to the first and does not
    /// correct the frames at the seam, so make them meet. Everything else works
    /// as in [`Shape::sweep`].
    pub fn sweep_frames(profile: Vec<Vec2>, frames: &[SweepFrame], options: SweepOptions) -> Self {
        let detail = options.detail;
        Self {
            kind: ShapeKind::Sweep {
                profile,
                path: frames.iter().map(|f| f.position).collect(),
                frames: Some(frames.to_vec()),
                options,
            },
            detail,
        }
    }

    /// Alias for [`Shape::sweep`]: sweeps `profile` along a polyline `path`.
    ///
    /// The name makes the relationship with [`Shape::sweep_with_frames`] clearer:
    /// `sweep_path` derives frames from a polyline, `sweep_with_frames` accepts
    /// pre-baked frames.
    pub fn sweep_path(profile: Vec<Vec2>, path: Vec<Vec3>, options: SweepOptions) -> Self {
        Self::sweep(profile, path, options)
    }

    /// Alias for [`Shape::sweep_frames`]: sweeps `profile` through pre-baked frames.
    ///
    /// The name makes the relationship with [`Shape::sweep_path`] clearer:
    /// `sweep_path` derives frames from a polyline, `sweep_with_frames` accepts
    /// pre-baked frames (e.g. from a baked spline).
    pub fn sweep_with_frames(profile: Vec<Vec2>, frames: &[SweepFrame], options: SweepOptions) -> Self {
        Self::sweep_frames(profile, frames, options)
    }

    /// A terrain chunk: a grid of `size.x * size.y` height samples spread over
    /// `extent` world units and centred on the origin in XZ. Shorthand for
    /// [`Shape::heightfield_with_options`] with no holes and no border.
    pub fn heightfield(heights: Arc<[f32]>, size: UVec2, extent: Vec2) -> Self {
        Self::heightfield_with_options(heights, size, extent, HeightfieldOptions::default())
    }

    /// A terrain chunk: a grid of `size.x * size.y` height samples spread over
    /// `extent` world units and centred on the origin in XZ.
    ///
    /// `heights[x + y * size.x]` is the sample at column `x` and row `y`, with rows
    /// running along +Z. The mesh has smooth normals from central differences
    /// (with a [`HeightfieldOptions::border`], the edge vertices use the
    /// neighbours' heights too, so chunks that share an edge share its normals),
    /// UVs from 0 to 1 and skirts that hang a tenth of the larger extent below
    /// the edges of the chunk to hide cracks between neighbouring chunks.
    /// Cells flagged in [`HeightfieldOptions::holes`] have no triangles and no
    /// skirt; [`HeightfieldOptions::hole_edge`] picks whether the outline of a
    /// hole is a staircase of whole cells or is cut along the outline. The skirt
    /// depth is not an option: a chunk without skirts shows cracks.
    ///
    /// [`Shape::bounds`] includes the skirts and [`Shape::surface_bounds`] does
    /// not; both ignore vertices that only touch holes.
    ///
    /// The shape is `Eq` and `Hash` by `size`, `extent`, the heights, the hole
    /// mask and the border, all compared by value: there is no key to keep in
    /// step, so changing anything that changes the mesh gives a different shape
    /// and a stale mesh can never be shared. The heights, mask and border are
    /// walked once, here, into a fingerprint, so hashing the shape afterwards
    /// costs the same at any size (a hash is taken on every
    /// [`MeshCache`](crate::MeshCache) lookup). Building the shape costs
    /// about 1 ns per sample (4 us for a 65 x 65 chunk); comparing two shapes
    /// that share the same `Arc` of heights is free, and comparing two equal
    /// but separate ones walks the heights once. A `size` below 2 in either axis, a
    /// `heights` slice, hole mask or border of the wrong length gives an empty
    /// mesh and a warning when built.
    pub fn heightfield_with_options(
        heights: Arc<[f32]>,
        size: UVec2,
        extent: Vec2,
        options: HeightfieldOptions,
    ) -> Self {
        let holes: Option<Arc<[bool]>> = options.holes.map(Arc::from);
        let hole_edge = options.hole_edge;
        let border = options.border.map(Arc::new);
        let colors: Option<Arc<[[f32; 4]]>> = options.colors.map(|cols| {
            cols.into_iter()
                .map(|c| {
                    let lin = c.to_linear();
                    [lin.red, lin.green, lin.blue, lin.alpha]
                })
                .collect::<Vec<_>>()
                .into()
        });
        let fingerprint = {
            use std::hash::Hasher;
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            heights.len().hash(&mut hasher);
            for h in heights.iter() {
                h.to_bits().hash(&mut hasher);
            }
            holes.hash(&mut hasher);
            hole_edge.hash(&mut hasher);
            border.as_deref().map(HeightfieldBorder::identity_bits).hash(&mut hasher);
            colors.as_deref().map(<[_]>::len).hash(&mut hasher);
            if let Some(cols) = &colors {
                for c in cols.iter() {
                    for v in c {
                        v.to_bits().hash(&mut hasher);
                    }
                }
            }
            hasher.finish()
        };
        let valid =
            geometry::heightfield_check(size, heights.len(), holes.as_deref(), border.as_deref()).is_ok();
        let bounds = if valid {
            geometry::heightfield_bounds(size, extent, &heights, holes.as_deref())
        } else {
            (ShapeBounds::default(), ShapeBounds::default())
        };
        Self {
            kind: ShapeKind::Heightfield {
                size,
                extent,
                heights,
                holes,
                hole_edge,
                border,
                colors,
                fingerprint,
                bounds,
            },
            detail: ShapeDetail::default(),
        }
    }

    fn anchored_transform(&self, anchor: Anchor, transform: Transform) -> Transform {
        let shift = match anchor {
            Anchor::Original => Vec3::ZERO,
            Anchor::Center => -self.bounds().center(),
            Anchor::Base => {
                let b = self.bounds();
                let c = b.center();
                Vec3::new(-c.x, -b.min.y, -c.z)
            }
        };
        if shift == Vec3::ZERO {
            transform
        } else {
            transform * Transform::from_translation(shift)
        }
    }

    /// Outline helper: see [`outline::arch`](crate::outline::arch).
    pub fn arch(width: f32, height: f32, segments: u32) -> Vec<Vec2> {
        crate::outline::arch(width, height, segments)
    }

    /// Outline helper: see [`outline::rounded_rectangle`](crate::outline::rounded_rectangle).
    pub fn rounded_rectangle(size: Vec2, radius: f32, segments: u32) -> Vec<Vec2> {
        crate::outline::rounded_rectangle(size, radius, segments)
    }

    /// Outline helper: see [`outline::blob`](crate::outline::blob).
    pub fn blob(radius: f32, wobble: f32, seed: u64) -> Vec<Vec2> {
        crate::outline::blob(radius, wobble, seed)
    }

    /// Axis-aligned bounds of the geometry [`Shape::build`] produces, in local
    /// space (before any `Transform`).
    ///
    /// The bounds are exact for every shape kind (rounded edges, partial tori,
    /// compounds, lathes and curves included). Shapes whose box has a closed
    /// form (sphere, ellipsoid, cuboid, cylinder, cone, capsule, rectangle, disc
    /// and ellipse), [`Shape::from_mesh`] and [`Shape::heightfield`] never build
    /// anything. For every other kind the mesh is built and measured on each call.
    pub fn bounds(&self) -> ShapeBounds {
        match &self.kind {
            ShapeKind::Mesh { bounds, .. } => *bounds,
            ShapeKind::Heightfield { bounds, .. } => bounds.1,
            kind => match closed_form_bounds(kind) {
                Some(bounds) => bounds,
                None => mesh_bounds(&self.build()),
            },
        }
    }

    /// Like [`Shape::bounds`], without the skirts of a heightfield: the bounds
    /// of the land itself. Every other shape returns what [`Shape::bounds`]
    /// does.
    pub fn surface_bounds(&self) -> ShapeBounds {
        match &self.kind {
            ShapeKind::Heightfield { bounds, .. } => bounds.0,
            _ => self.bounds(),
        }
    }

    /// Whether the shape's outline is round: spheres, ellipsoids, discs,
    /// ellipses and rings (and their rims). Useful for ray tests that
    /// approximate such shapes with an ellipsoid inside [`Shape::bounds`].
    pub fn is_round(&self) -> bool {
        if let ShapeKind::Mesh { round, .. } = &self.kind {
            return *round;
        }
        matches!(
            self.kind,
            ShapeKind::Sphere { .. }
                | ShapeKind::Ellipsoid { .. }
                | ShapeKind::Disc { .. }
                | ShapeKind::DiscRim { .. }
                | ShapeKind::Ellipse { .. }
                | ShapeKind::EllipseRim { .. }
                | ShapeKind::Ring { .. }
        )
    }

    /// Like [`Shape::bounds`], for the flat geometry of [`Shape::build_2d`].
    pub fn bounds_2d(&self) -> ShapeBounds {
        match &self.kind {
            ShapeKind::Mesh { bounds, .. } => *bounds,
            ShapeKind::Heightfield { bounds, .. } => bounds.1,
            // `build_2d` returns the ordinary mesh for these kinds.
            kind => match closed_form_bounds(kind) {
                Some(bounds) => bounds,
                None => mesh_bounds(&self.build_2d()),
            },
        }
    }

    /// Builds flat geometry for `Mesh2d`: in the XY plane, facing +Z, with
    /// gradient UVs and no billboarding. Pair it with
    /// [`GradMeshMaterial2d`](crate::GradMeshMaterial2d) (see [`Style::build_2d`](crate::Style::build_2d))
    /// and `Camera2d`.
    ///
    /// The 2D primitives (rectangle, disc, polygon, ring, star, wedge, rims,
    /// arbitrary polygons) return the same geometry as [`Shape::build`], which is
    /// already flat. Extruded polygons return their flat outline without depth,
    /// and compounds and planar-UV wrappers apply this to their parts. Solid 3D
    /// primitives have no flat form and return their ordinary mesh.
    ///
    /// Prefer [`Shape::as_flat`] and [`FlatShape::build_2d`], which refuse the solids
    /// instead of drawing them.
    ///
    /// `Transform` scale on the XY plane resizes the shape and
    /// `Transform.translation.z` orders it against other 2D meshes.
    pub fn build_2d(&self) -> Mesh {
        match &self.kind {
            ShapeKind::ExtrudedPolygon {
                outer,
                holes,
                colors,
                ..
            } => geometry::polygon_mesh(outer, colors.as_deref(), holes, 0.0, 0.0, 1),
            ShapeKind::Compound { parts } => {
                let built: Vec<_> = parts
                    .iter()
                    .map(|p| {
                        let shape = Shape {
                            kind: p.kind.clone(),
                            detail: p.detail,
                        };
                        let tf = shape.anchored_transform(p.anchor, p.transform);
                        (shape.build_2d(), tf, p.tint)
                    })
                    .collect();
                geometry::merge_meshes(&built)
            }
            _ => self.build(),
        }
    }

    /// Builds the shape into a Bevy `Mesh`.
    pub fn build(&self) -> Mesh {
        match &self.kind {
            ShapeKind::Sphere { radius } => build_sphere(*radius, self.detail),
            ShapeKind::Ellipsoid { size } => build_ellipsoid(*size, self.detail),
            ShapeKind::Cuboid { size, roundness } => build_cuboid(*size, *roundness, self.detail),
            ShapeKind::BoxFrame { size, thickness } => build_box_frame(*size, *thickness),
            ShapeKind::Cylinder {
                radius,
                height,
                roundness,
            } => build_cylinder(PolyPrismSpec {
                sides: 0,
                radius: *radius,
                height: *height,
                roundness: *roundness,
                detail: self.detail,
            }),
            ShapeKind::Cone {
                radius,
                height,
                roundness,
            } => {
                let spec = PolyPrismSpec {
                    sides: 0,
                    radius: *radius,
                    height: *height,
                    roundness: *roundness,
                    detail: self.detail,
                };
                if *roundness > 0.0 {
                    build_rounded_cone(spec)
                } else {
                    build_cone(spec)
                }
            }
            ShapeKind::Capsule { radius, height } => build_capsule(PolyPrismSpec {
                sides: 0,
                radius: *radius,
                height: *height,
                roundness: 0.0,
                detail: self.detail,
            }),
            ShapeKind::Hemisphere { radius, capped } => {
                build_hemisphere(*radius, *capped, self.detail)
            }
            ShapeKind::Torus {
                radius,
                thickness,
                start,
                span,
            } => build_torus(*radius, *thickness, *start, *span, self.detail),
            ShapeKind::RegularPrism {
                sides,
                radius,
                height,
                roundness,
            } => build_regular_prism(PolyPrismSpec {
                sides: *sides,
                radius: *radius,
                height: *height,
                roundness: *roundness,
                detail: self.detail,
            }),
            ShapeKind::Pyramid {
                sides,
                radius,
                height,
                roundness,
            } => {
                let spec = PolyPrismSpec {
                    sides: *sides,
                    radius: *radius,
                    height: *height,
                    roundness: *roundness,
                    detail: self.detail,
                };
                if *roundness > 0.0 {
                    build_rounded_pyramid(spec)
                } else {
                    build_pyramid(spec)
                }
            }
            // 2D shapes
            ShapeKind::Rectangle { size } => build_rectangle(*size, self.detail),
            ShapeKind::RectangleRim { size, rim_width } => {
                build_rectangle_rim(*size, *rim_width, self.detail)
            }
            ShapeKind::Disc { radius } => build_disc(*radius, self.detail),
            ShapeKind::DiscRim { radius, rim_width } => {
                build_disc_rim(*radius, *rim_width, self.detail)
            }
            ShapeKind::Polygon { sides, radius } => build_polygon(*sides, *radius, self.detail),
            ShapeKind::PolygonRim {
                sides,
                radius,
                rim_width,
            } => build_polygon_rim(*sides, *radius, *rim_width, self.detail),
            ShapeKind::Ellipse { radius } => build_ellipse(*radius, self.detail),
            ShapeKind::EllipseRim { radius, rim_width } => {
                build_ellipse_rim(*radius, *rim_width, self.detail)
            }
            ShapeKind::ArbitraryPolygon { vertices, colors } => {
                geometry::polygon_mesh(vertices, colors.as_deref(), &[], 0.0, 0.0, 1)
            }
            ShapeKind::Polyline3D {
                points,
                thickness,
                closed,
                segments,
            } => build_polyline3d(crate::polyline_gpu::PolylineConfig {
                points: points.clone(),
                thickness: *thickness,
                radii: None,
                closed: *closed,
                segments: *segments,
            }),
            ShapeKind::BezierCurve {
                control_points,
                thickness,
                segments,
            } => build_bezier_curve(control_points.clone(), *thickness, *segments),
            ShapeKind::CatmullRom3D {
                points,
                thickness,
                closed,
                segments,
            } => build_catmull_rom_3d(crate::polyline_gpu::PolylineConfig {
                points: points.clone(),
                thickness: *thickness,
                radii: None,
                closed: *closed,
                segments: *segments,
            }),
            ShapeKind::Star {
                points,
                outer_radius,
                inner_radius,
            } => build_star(*points, *outer_radius, *inner_radius, self.detail),
            ShapeKind::Ring {
                outer_radius,
                inner_radius,
            } => build_ring(*outer_radius, *inner_radius, self.detail),
            ShapeKind::Wedge { radius, angle } => build_wedge(*radius, *angle, self.detail),
            ShapeKind::TaperedCylinder {
                top_radius,
                bottom_radius,
                height,
            } => build_tapered_cylinder(*top_radius, *bottom_radius, *height, self.detail),
            ShapeKind::ExtrudedPolygon {
                outer,
                holes,
                colors,
                depth,
                roundness,
            } => geometry::polygon_mesh(
                outer,
                colors.as_deref(),
                holes,
                *depth,
                *roundness,
                bevel_steps(self.detail),
            ),
            ShapeKind::Compound { parts } => {
                let built: Vec<_> = parts
                    .iter()
                    .map(|p| {
                        let shape = Shape {
                            kind: p.kind.clone(),
                            detail: p.detail,
                        };
                        let tf = shape.anchored_transform(p.anchor, p.transform);
                        (shape.build(), tf, p.tint)
                    })
                    .collect();
                geometry::merge_meshes(&built)
            }
            ShapeKind::Lathe { profile, segments } => geometry::lathe_mesh(
                profile,
                if *segments == 0 {
                    self.detail.segments()
                } else {
                    *segments
                },
            ),
            ShapeKind::Polyline2D {
                points,
                thickness,
                closed,
                segments: _,
            } => geometry::polyline_2d_mesh(points, *thickness, *closed),
            ShapeKind::Ribbon2D {
                points,
                widths,
                closed,
                miter_limit,
            } => geometry::ribbon_2d_mesh(points, widths, *closed, *miter_limit),
            ShapeKind::Bezier2D {
                control_points,
                thickness,
                segments,
            } => geometry::polyline_2d_mesh(
                &geometry::bezier_2d_points(control_points, *segments),
                *thickness,
                false,
            ),
            ShapeKind::Mesh { mesh, .. } => Mesh::clone(mesh),
            ShapeKind::Sweep {
                profile,
                path,
                frames,
                options,
            } => geometry::sweep_mesh(profile, path, frames.as_deref(), options),
            ShapeKind::Heightfield {
                size,
                extent,
                heights,
                holes,
                hole_edge,
                border,
                colors,
                ..
            } => geometry::heightfield_mesh(
                *size,
                *extent,
                heights,
                holes.as_deref(),
                *hole_edge,
                border.as_deref(),
                colors.as_deref(),
            ),
        }
    }

    /// Blends this shape towards `other` by `t` (clamped to `0.0..=1.0`).
    ///
    /// * Two shapes of the **same kind** interpolate every continuous parameter
    ///   (radius, height, size, roundness, rim width, angles, point positions).
    /// * Integer counts (`sides`, `points`, `segments`), flags (`capped`,
    ///   `closed`) and the [`ShapeDetail`] snap to whichever endpoint is nearer.
    /// * Closed polygons and flat shapes of different kinds morph as outlines.
    /// * Other shapes of different kinds yield the nearer endpoint.
    #[must_use]
    pub fn lerp(&self, other: &Self, t: f32) -> Self {
        let t = if t.is_nan() { 0.0 } else { t.clamp(0.0, 1.0) };
        if t <= 0.0 {
            return self.clone();
        }
        if t >= 1.0 {
            return other.clone();
        }
        match super::lerp::lerp_shape_kind(&self.kind, self.detail, &other.kind, other.detail, t) {
            Some(kind) => Self {
                kind,
                detail: if t < 0.5 { self.detail } else { other.detail },
            },
            None if t < 0.5 => self.clone(),
            None => other.clone(),
        }
    }
}


/// The box of the kinds whose mesh is centred on the origin and reaches its
/// full size at every detail level (every [`ShapeDetail`] has a segment count
/// divisible by four, so the rings hit all four axis extremes). A test compares
/// each of them with the measured mesh.
pub(super) fn closed_form_bounds(kind: &ShapeKind) -> Option<ShapeBounds> {
    let centered = |half: Vec3| ShapeBounds {
        min: -half,
        max: half,
    };
    Some(match kind {
        ShapeKind::Sphere { radius } => centered(Vec3::splat(*radius)),
        ShapeKind::Ellipsoid { size } => centered(*size / 2.0),
        ShapeKind::Cuboid { size, .. } => centered(*size / 2.0),
        ShapeKind::BoxFrame { size, .. } => centered(size.abs() / 2.0),
        // Rounding blunts the apex and rim of a cone and the rim of a cylinder,
        // so only the sharp versions have this box.
        ShapeKind::Cylinder {
            radius,
            height,
            roundness,
        }
        | ShapeKind::Cone {
            radius,
            height,
            roundness,
        } if *roundness == 0.0 => centered(Vec3::new(*radius, *height / 2.0, *radius)),
        ShapeKind::Capsule { radius, height } => centered(Vec3::new(*radius, *height / 2.0, *radius)),
        ShapeKind::Rectangle { size } => centered(size.extend(0.0) / 2.0),
        ShapeKind::Disc { radius } => centered(Vec3::new(*radius, *radius, 0.0)),
        ShapeKind::Ellipse { radius } => centered(radius.extend(0.0)),
        _ => return None,
    })
}

/// Whether every vertex lies within about 5% of the ellipsoid inscribed in
/// `bounds`, which is how [`Shape::from_mesh`] guesses [`Shape::is_round`].
pub(super) fn mesh_is_round(mesh: &Mesh, bounds: &ShapeBounds) -> bool {
    use bevy::render::mesh::VertexAttributeValues;
    let Some(VertexAttributeValues::Float32x3(p)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION)
    else {
        return false;
    };
    let half = bounds.half_extents();
    if p.is_empty() || half.max_element() <= 0.0 {
        return false;
    }
    let center = bounds.center();
    let norm = |v: f32, h: f32| if h > 1e-6 { v / h } else { 0.0 };
    p.iter().all(|p| {
        let d = Vec3::from_array(*p) - center;
        let q = Vec3::new(norm(d.x, half.x), norm(d.y, half.y), norm(d.z, half.z));
        (q.length() - 1.0).abs() <= 0.05
    })
}

pub(super) fn merge_compound_parts(
    built: &[(Mesh, Transform, Option<Color>)],
    coplanar_epsilon: Option<f32>,
) -> (Mesh, Vec<PartSpan>) {
    geometry::merge_meshes_with_spans(built, coplanar_epsilon)
}

