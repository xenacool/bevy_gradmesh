# Migrating from 0.3 to 0.4

Version 0.4 removes duplicate free-function material presets and per-primitive recorder wrappers so every backend routes through `Shape`, `Style`, and `Transform`.

## Material Presets -> `Style`

The top-level material constructors (`opaque`, `transparent`, `additive`, `multiplicative`, `screen`, `dither`, `subtractive`, `lighten`, `color_dodge`, `linear_burn`, `color_burn`, `darken`, `dual_directional`, `dual_radial`, `dual_radial_alpha`, `dashed`, and `imm_*`) have been removed. Build materials from `Style` instead.

| 0.3 | 0.4 |
|---|---|
| `opaque(r, g, b)` | `Style::opaque(Color::srgb(r, g, b)).build()` |
| `transparent(r, g, b, a)` | `Style::transparent(Color::srgba(r, g, b, a)).build()` |
| `additive(r, g, b)` | `Style::opaque(Color::srgb(r, g, b)).with_blend_mode(BlendMode::Additive).build()` |
| `dual_directional(a, b, dir)` | `Style::dual_directional(Color::srgb(...), Color::srgb(...), Vec3::from_array(dir)).build()` |
| `dual_radial(a, b)` | `Style::dual_radial(Color::srgb(...), Color::srgb(...)).build()` |
| `dual_radial_alpha(a, b)` | `Style::dual_radial(Color::srgba(...), Color::srgba(...)).build()` |
| `dither(r, g, b, a)` | `Style::dither(Color::srgba(r, g, b, a)).build()` |
| `multiplicative(r, g, b)` / `screen(r, g, b)` | `Style::multiplicative(...).build()` / `Style::screen(...).build()` |
| `dashed(...)` | `Style::opaque(...).with_dash(Dash::fixed(count, spacing)).with_shape_type(ShapeType::Disc).build()` |
| `imm_opaque(...)` / `imm_transparent(...)` / `imm_additive(...)` / `imm_dual_directional(...)` | Same `Style::*(...).build()` calls |
| `GradMeshUniformBuffer::from(&style)` | `style.build_uniforms()` |
| `GradMeshMaterial::from(&style)` | `style.build()` |

Both the old `0.3` presets and `Style::build()` store sRGB channel values in the shader uniforms, so `Color::srgb` and `Color::srgba` match `0.3` colors bit-for-bit.

## `BatchRecorder`

Per-primitive methods (`sphere`, `cuboid`, `cylinder`, `cone`, `capsule`, `torus`, `pyramid`, `hemisphere`, `ellipsoid`, `regular_prism`, `sphere_dual_directional`, `cuboid_dual_directional`, `sphere_transparent`, `sphere_additive`) have been replaced by two methods:

```rust
# use bevy::prelude::*;
# use bevy_gradmesh::{BatchRecorder, Shape, ShapeDetail, Style};
# fn main() {}
fn record(recorder: &mut BatchRecorder) {
    recorder.begin();
    recorder.set_position(Vec3::ZERO);

    // Flat color
    recorder.draw(&Shape::sphere(0.5, ShapeDetail::Medium), [1.0, 0.3, 0.2, 1.0]);

    // Full Style (gradients, blend modes, mix space)
    let style = Style::dual_directional(
        Color::srgb(0.2, 0.2, 0.5),
        Color::srgb(0.9, 0.7, 0.4),
        Vec3::Y,
    );
    recorder.set_position(Vec3::X * 2.0);
    recorder.draw_styled(&Shape::cuboid(Vec3::ONE, 0.1, ShapeDetail::Medium), &style);
    recorder.end();
}
```

`BatchRecorder::add_instance_with_state` now accepts a `Transform` in place of separate `(position, rotation, scale)` arguments.

## `RetainedWorld`

Per-primitive spawn methods (`sphere`, `cuboid`, `cylinder`, `capsule`, `cone`, `torus`, `shape`) have been replaced by `spawn`, `spawn_styled`, and `spawn_with_properties`. None of them take `&mut Commands` or `&mut Assets<Mesh>` anymore.

```rust
# use bevy::prelude::*;
# use bevy_gradmesh::{RetainedWorld, Shape, ShapeDetail};
# fn main() {}
fn setup_retained() -> RetainedWorld {
    let mut world = RetainedWorld::new();
    let h = world.spawn(
        Shape::sphere(0.5, ShapeDetail::Medium),
        Transform::from_xyz(0.0, 1.0, 0.0),
        [1.0, 0.8, 0.4, 1.0],
    );
    world.set_transform(h, Transform::from_xyz(1.0, 1.0, 0.0).with_scale(Vec3::splat(1.2)));
    world
}
```

`RetainedWorld::set_transform` now takes `(handle, Transform)` instead of `(handle, position, rotation, scale)`.

## `ImmediateRecorder`

Per-primitive draw methods (`sphere`, `cuboid`, `disc`, `disc_rim`, `regular_polygon`, `polygon_rim`, `torus`, `pyramid`, `capsule`, etc.) have been replaced by `draw` (3D) and `draw_2d` (2D with `BillboardMode`). `line_3d` and `line_2d` are unchanged.

```rust
# use bevy::prelude::*;
# use bevy_gradmesh::{BillboardMode, GradMeshMaterial, ImmediateRecorder, Shape, ShapeDetail, Style};
# fn main() {}
fn draw_frame(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<GradMeshMaterial>>,
    recorder: &mut ImmediateRecorder,
) {
    recorder.begin(&mut commands);
    recorder.set_position(Vec3::ZERO);
    recorder.draw(
        &mut commands,
        &mut meshes,
        &mut materials,
        &Shape::sphere(0.5, ShapeDetail::Medium),
        Style::opaque(Color::srgb(0.9, 0.4, 0.3)).build(),
    );
    recorder.draw_2d(
        &mut commands,
        &mut meshes,
        &mut materials,
        &Shape::disc(0.4, ShapeDetail::Medium),
        Style::opaque(Color::srgb(0.3, 0.8, 0.9)).build(),
        BillboardMode::FaceCamera,
    );
}
```
