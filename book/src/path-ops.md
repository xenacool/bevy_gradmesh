# 2D Path Booleans, Stroke Expansion & Offsetting

The `path-ops` feature (enabled by default) provides general-purpose 2D boolean clipping, stroke expansion, and polygon offsetting on arbitrary polylines and Bezier outlines. Every operation returns editable `Polygon2d` contours (a counter-clockwise outer ring and clockwise hole rings) that convert directly into flat 2D meshes or extruded 3D shapes.

## Building Paths with `Path2d`

`Path2d` holds one or more open or closed subpaths made of straight segments (`line_to`), quadratic Beziers (`quad_to`), cubic Beziers (`cubic_to`), and elliptical or circular arcs (`arc_to` using SVG `A` parameters, or `arc_from_bulge` using CAD/DXF bulge factors). You can also build one from an existing vertex slice (`Path2d::from_points`) or from a `Polygon2d` (`Path2d::from_polygon`).

```rust
use bevy::math::Vec2;
use bevy_gradmesh::path_ops::Path2d;

let mut leaf = Path2d::new();
leaf.move_to(Vec2::new(0.0, -40.0))
    .cubic_to(
        Vec2::new(50.0, -20.0),
        Vec2::new(50.0, 20.0),
        Vec2::new(0.0, 40.0),
    )
    .cubic_to(
        Vec2::new(-50.0, 20.0),
        Vec2::new(-50.0, -20.0),
        Vec2::new(0.0, -40.0),
    )
    .close();
```

When passed to boolean, stroke, or offset functions, curves are adaptively flattened using De Casteljau subdivision so every chord stays within your `tolerance` of the exact curve.

## Boolean Clipping (`Union`, `Intersect`, `Subtract`, `Xor`, `Divide`)

Use `boolean_paths` on `Path2d` inputs or `boolean_polygons` directly on `&[Polygon2d]`:

```rust
use bevy_gradmesh::path_ops::{BoolOp, FillRule, boolean_paths};
use bevy_gradmesh::ShapeDetail;

let pieces = boolean_paths(&path_a, &path_b, BoolOp::Divide, FillRule::NonZero, 0.5)?;
for poly in &pieces {
    // Editable vertices: poly.outer (CCW) and poly.holes (CW).
    let mesh_2d = poly.to_shape(ShapeDetail::Low).build_2d();
    let mesh_3d = poly.to_extruded_shape(0.5, 0.0, ShapeDetail::Low).build();
}
```

- `BoolOp::Union`: combines `A` and `B` into a single non-overlapping set of polygons.
- `BoolOp::Intersect`: keeps only the overlapping interior of `A` and `B`.
- `BoolOp::Subtract`: removes `B` from `A` (`A \ B`).
- `BoolOp::Xor`: keeps regions inside `A` or `B`, excluding their overlap.
- `BoolOp::Divide`: splits `A ∪ B` into all non-empty disjoint pieces (`A \ B`, `A ∩ B`, `B \ A`) from a single snapped overlay graph, so shared edges line up with zero gaps.
- `normalize_path`: resolves self-intersections in a single `Path2d` under `FillRule::EvenOdd` or `FillRule::NonZero`.

Run `cargo run --example path_booleans` to see all five operations animated live on two sweeping cubic Bezier shapes.

## Expanding Strokes & Direct Stroke Meshes

`expand_stroke` turns any open or closed `Path2d` into filled, non-self-intersecting `Polygon2d` contours. Closed loops produce an outer ring with an inner hole ring. Pass `with_dash_array([dash, gap])` and `with_dash_offset(offset)` on `StrokeOptions` to slice flattened paths into dashed intervals before applying caps and joins. When `dash_array` is `None`, solid strokes perform zero heap allocation.

```rust
use bevy_gradmesh::path_ops::{LineCap, LineJoin, StrokeOptions, expand_stroke, stroke_to_mesh};

let opts = StrokeOptions::new(16.0)
    .with_caps(LineCap::Round)
    .with_join(LineJoin::Miter(4.0))
    .with_tolerance(0.25)
    .with_dash_array([24.0, 12.0]);

let stroke_polys = expand_stroke(&curve, opts.clone())?;
// Or bypass boolean union and emit a flat XY triangle mesh directly:
let stroke_mesh = stroke_to_mesh(&curve, &opts)?;
```

- **Caps (open subpaths):** `LineCap::Butt`, `LineCap::Round`, `LineCap::Square` (can be set independently via `with_start_cap` and `with_end_cap`).
- **Joins:** `LineJoin::Bevel`, `LineJoin::Miter(limit)` (falls back to bevel on sharp spikes beyond `limit >= 1.0`), `LineJoin::Round`.

## Offsetting Polygons

`offset_polygons` and `offset_path` inflate (`delta > 0.0`) or deflate (`delta < 0.0`) closed contours, automatically resolving self-intersections, pinch-off splits, and hole merges.

```rust
use bevy_gradmesh::path_ops::{LineJoin, OffsetOptions, offset_polygons};

let inflated = offset_polygons(&polys, 12.0, OffsetOptions::new(LineJoin::Round))?;
let deflated = offset_polygons(&polys, -8.0, OffsetOptions::new(LineJoin::Miter(4.0)))?;
```

Deflating past a polygon's inradius returns an empty `Vec` cleanly. Run `cargo run --example path_stroke_offset` to compare all cap styles, join styles, closed-loop stroke rings, concentric inflation, pinch-off deflation, and holed polygon offsetting.

## Input Validation

All functions return `Result<Vec<Polygon2d>, PathOpError>`:

- `PathOpError::NonFinite`: a vertex coordinate or offset distance is `NaN` or infinite.
- `PathOpError::InvalidTolerance`: `tolerance <= 0.0` or non-finite.
- `PathOpError::InvalidWidth`: `width < 0.0` or non-finite.
- `PathOpError::InvalidMiterLimit`: `limit < 1.0` or non-finite.
- `PathOpError::InvalidDashPattern`: empty `dash_array`, negative or non-finite dash lengths, zero total period, or non-finite `dash_offset`.
