# Getting Started

## Installation

Add `bevy_gradmesh` to your `Cargo.toml`:

```toml
[dependencies]
bevy = "0.20"
bevy_gradmesh = "0.4"
```

## Your First Shape

```rust
use bevy::prelude::*;
use bevy_gradmesh::{GradMeshMaterial, GradMeshPlugin, Shape, ShapeDetail, Style};

fn main() {
    App::new()
        .add_plugins(DefaultPlugins)
        .add_plugins(GradMeshPlugin)
        .add_systems(Startup, setup)
        .run();
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<GradMeshMaterial>>,
) {
    // Camera
    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(0.0, 5.0, 10.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));

    // Light
    commands.spawn(DirectionalLight::default());

    // Generate a sphere mesh
    let mesh = meshes.add(Shape::sphere(1.0, ShapeDetail::Medium).build());

    // Create a dual-directional gradient material
    let mat = Style::dual_directional(
        Color::srgb(0.6, 0.4, 0.3),   // dark color
        Color::srgb(0.96, 0.8, 0.69), // light color
        Vec3::Y,                      // gradient direction (up)
    )
    .build_material(&mut materials);

    // Spawn the shape
    commands.spawn((Mesh3d(mesh), MeshMaterial3d(mat)));
}
```

*A single dual-directional gradient sphere matching the starter snippet above. Run `cargo run --example hello_sphere` to reproduce it.*

## Understanding the API

The core API has three main types:

1. **`Shape`** - Describes a procedural primitive. Call `.build()` to get a Bevy `Mesh`.
2. **`Style`** - Describes gradient material properties. Call `.build_material(&mut materials)` to get a `Handle<GradMeshMaterial>` (needs the `pbr` feature), or `.build_2d()` for a `GradMeshMaterial2d`.
3. **`GradMeshPlugin`** - Registers the custom material and mesh cache with Bevy.

## Features and Examples

The `pbr` and `path-ops` features are on by default. `pbr` enables the lit 3D backends (`GradMeshMaterial` and the instanced
PBR pipeline), and `path-ops` enables 2D boolean path clipping, stroke expansion, and polygon offsetting (`path_ops`). Turn them off for minimal PBR-free builds:

```toml
[dependencies]
bevy_gradmesh = { version = "0.4", default-features = false }
```

These examples run without default features (`cargo run --example <name> --no-default-features`): `mix_spaces`,
`curves`, `polyline`, `arbitrary_shapes`, `gradient_2d`, `sdf_2d`, `sdf_dash_gallery`, `sdf_lerp`,
`lerp_2d`, `standalone`, `instanced_2d` and `instanced_2d_dynamic`. `path_booleans` and `path_stroke_offset` need `path-ops` (no `pbr` required). The others need `pbr`, which Cargo enables by default.

## Detail Levels

Control mesh resolution with `ShapeDetail`:

```rust
# use bevy_gradmesh::{Shape, ShapeDetail};
# fn main() {}
fn detail_levels() {
    Shape::sphere(1.0, ShapeDetail::Minimal); // 8 segments
    Shape::sphere(1.0, ShapeDetail::Low); // 12 segments
    Shape::sphere(1.0, ShapeDetail::Medium); // 16 segments (default)
    Shape::sphere(1.0, ShapeDetail::High); // 24 segments
    Shape::sphere(1.0, ShapeDetail::Extreme); // 32 segments
}
```

## Next Steps

- Upgrading from `0.3`? Read the [0.3 to 0.4 Migration Guide](./migration.md)
- Learn about all available [Shapes](./shapes.md)
- Explore [Styles & Materials](./styles.md)
- Choose a [Rendering Mode](./modes.md) for your scene