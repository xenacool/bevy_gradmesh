# Choosing a Backend

BevyGradmesh can draw its shapes through five render paths. They differ in what
they need from Bevy, what they can draw, and how they scale. Pick by the target
first (mobile or desktop, 2D or 3D), then by the number of shapes.

| Backend | Camera | Needs `bevy_pbr` | Lighting | Best for |
|---|---|---|---|---|
| Material (`GradMeshMaterial`) | 3D | yes | full PBR | A few to a few hundred lit shapes, picking, shadows, height bands |
| Instanced (`BatchRecorder`, `RetainedWorld`) | 3D | yes | PBR | Thousands of similar shapes, animated appearance |
| Standalone (`StandaloneRenderPlugin`) | 3D | no | none | Mobile GPUs, flat-shaded crowds, anything that must avoid PBR |
| Mesh2d gradient (`GradMeshMaterial2d`) | 2D | no | none | Any 2D shape from `Shape::build_2d` (polygons with holes, per-vertex colours, 2D stripes/noise hatching) |
| SDF 2D (`SdfMaterial2d`) | 2D | no | none | Discs, ellipses, rounded rects, polygons, stars, segments, quadratic Beziers, CSG, screen-space `px` widths, dashes, and hatching |
| Instanced SDF 2D (`Sdf2dBatchRecorder`) | 2D | no | none | Thousands of heterogeneous `Rect`/`Ellipse`/`Polygon`/`Star` SDFs in a single WebGL2-safe draw call |

## Material

`Shape::build()` plus `Style::build_material()` gives an ordinary Bevy
`Mesh3d` and `MeshMaterial3d`. The material extends `StandardMaterial`, so
shadows, fog, tonemapping and mesh picking all work. `MeshCache` and
`GradMeshMaterialPool` deduplicate meshes and materials.

Only this path has `Style::with_height_bands`.

## Instanced

`BatchRecorder` and `RetainedWorld` group instances by shape and draw each group
with one instanced draw call. Per-instance colour, appearance animation and
deformation live in the instance buffer. Lighting comes from Bevy's PBR
functions, so it needs the `pbr` feature.

## Standalone

`StandaloneRenderPlugin` draws the same batches without `bevy_pbr`: it uses its
own camera bind group and pipeline, and finds meshes through `MeshAllocator`.
It omits lighting, alpha blending, and culling. It is the path to use on
GPUs where the PBR pipeline is a problem (it was verified on a Mali-G715 with
Bevy's `PbrPlugin` disabled).

*Gradient shapes drawn with one shader pipeline, no PBR material and no lights. Run `cargo run --example standalone` to reproduce it.*

## Mesh2d gradient

`Shape::build_2d()` returns flat geometry in the XY plane. Pair it with
`Style::build_2d()` (a `GradMeshMaterial2d`) and `Camera2d`. Every shape kind
works, including procedural `Style::with_stripes` and `Style::with_noise` with
`fwidth`-calibrated anti-aliasing in both `DirectionSpace::Local` and
`DirectionSpace::World`, though each distinct parameter set is a distinct mesh.

### Solids and `build_2d`

`Shape::build_2d()` does not reject solids: a sphere or cuboid comes back as its
ordinary mesh, which is not a flat drawing of it. To have the compiler check that a
shape is flat, call `shape.as_flat()?.build_2d()`; `as_flat()` returns `Err(NotFlat)`
for solids, tubes and meshes.

## SDF 2D

`SdfMaterial2d` draws a shape from a signed distance field on one shared quad
(`unit_quad()`). Edges are anti-aliased from screen-space derivatives, so no MSAA
is needed. Radius, rim width, arc, gradient and dash are material floats: changing
them creates no mesh and no pipeline.

The SDF backend draws rectangles, ellipses, regular polygons (`polygon`), stars (`star`) and
polygons from up to 16 points (`polygon_from_points`). Rings and wedges are a disc with a rim or
an arc. Polygons with holes, polylines, Bézier curves and 3D solids need a mesh backend.

`Shape::as_flat()` proves a shape is flat and returns a `FlatShape` (or `NotFlat` for a solid, tube or
mesh). `FlatShape::sdf_2d()` then converts a rectangle, disc, ellipse, regular polygon and rim, star,
ring, wedge, or a polygon of up to 16 vertices into the matching `SdfMaterial2d`, so the same shape can
go to either 2D backend. It returns `Err(SdfConvertError)` saying why when the SDF backend cannot draw
the shape (degenerate size, holes, per-vertex colours, too many vertices, a curve or compound);
`FlatShape::build_2d()` draws all of those.

```rust
# use bevy::prelude::*;
# use bevy_gradmesh::{Dash2d, DashSnap, SdfMaterial2d, unit_quad};
# fn main() {}
fn spawn_disc(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<SdfMaterial2d>>,
) {
    let quad = meshes.add(unit_quad());
    let material = SdfMaterial2d::disc(80.0)
        .with_rim(10.0)
        .with_arc(0.0, std::f32::consts::PI * 1.5)
        .with_dash(Dash2d::by_length(14.0, 8.0).with_snap(DashSnap::EndToEnd))
        .with_colors(Color::srgb(1.0, 0.35, 0.25), Color::srgb(1.0, 0.9, 0.35));
    commands.spawn((
        Mesh2d(quad.clone()),
        Transform::from_scale(material.quad_scale()),
        MeshMaterial2d(materials.add(material)),
    ));
}
```

Gradients: `with_colors` (linear, along `with_gradient_direction`),
`with_radial_gradient()` (fitted to the shape bounds), `with_angular_gradient(start)`
(mirrored, no seam) and `with_angular_sweep(start)` (one turn, hard seam). All of
them blend in the chosen `MixSpace`.

Dashes (`Dash2d`) apply to rims of rectangles, ellipses, and `ArbitraryPolygon`s, as well as open `Segment` and `QuadraticBezier` strokes. Give a length and a gap in world units (`Dash2d::by_length`), logical screen pixels (`Dash2d::by_screen_px`), or a count and gap ratio (`Dash2d::by_count`). Use `with_screen_rim`, `with_screen_border`, and `with_screen_stroke` to keep line weights constant in logical pixels across orthographic zoom, and `with_hatch(SdfHatch::new(...))` for single-quad diagonal or cross-hatched fills. The snap mode decides how the pattern fits the outline:

* `Off` keeps the pattern as given and cuts it where the outline starts and ends.
* `Tiling` rounds the number of periods to a whole number and rescales the period,
  so a closed outline has no seam. It is the default.
* `EndToEnd` is like `Tiling` on a closed outline; on a partial arc the first dash
  starts at the arc start and the last dash ends at the arc end.

`examples/sdf_dash_gallery.rs` shows every mode on discs, an ellipse, rounded
rectangles and a partial arc. Two things to know: on an eccentric ellipse dashes
are spaced by angle (ignoring arc length), and at a sharp rectangle corner the
dashes meet in a mitre. `Transform` scale must be `SdfMaterial2d::quad_scale()`.

*Discs, ellipses, rounded rectangles, rims, animated arcs, polygons and stars on one shared quad. Run `cargo run --example sdf_2d` to reproduce it.*

*Dashed rims compared across `Off`, `Tiling`, `EndToEnd` and count-based snap modes. Run `cargo run --example sdf_dash_gallery` to reproduce it.*

*`FlatShape::sdf_2d()` conversion and `SdfMaterial2d::lerp` morphing discs into rounded rectangles, solid rims into dashed rims, stars and polygons on one shared quad. Run `cargo run --example sdf_lerp --no-default-features` to reproduce it.*

## Instanced SDF 2D

For scenes with hundreds or thousands of distinct 2D markers, ports, grid cells, or vector annotations, use `Sdf2dBatchRecorder` (powered by `InstancedSdf2dPlugin`, registered automatically with `GradMeshPlugin`). It batches heterogeneous `Rect`, `Ellipse`/`Disc`, `Polygon`, and `Star` shapes onto one shared `unit_quad()` in a single `Transparent2d` draw call with `RenderLayers`, alpha blending, and back-to-front `z` sorting, using only `@group(0)` view bindings so it runs on WebGL2 downlevel backends without dynamic UBO offsets. Run `cargo run --example instanced_2d` to see 1,200 heterogeneous SDF shapes rendered in one draw call.

## Without PBR: the `pbr` feature and `for_mobile()`

The crate has a `pbr` cargo feature that is on by default. It gates `material.rs`,
`instanced_render.rs`, `GradMeshExtension` and the PBR parts of `GradMeshPlugin`.
For a PBR-free app, switch default features off and add the mobile plugin:

```toml
bevy_gradmesh = { version = "0.4", default-features = false }
```

```rust
# use bevy::prelude::*;
# use bevy_gradmesh::GradMeshPlugin;
# fn main() {}
fn add_mobile_plugin(app: &mut App) {
    app.add_plugins(GradMeshPlugin::for_mobile());
}
```

`for_mobile()` registers the standalone pipeline, the Mesh2d gradient material and
`SdfMaterial2d`. Without `pbr` the Material and Instanced backends and
`RetainedWorld::flush` are not available. Check that none of your other
dependencies enables `bevy_pbr` again (`cargo tree -e features -i bevy_pbr`).
