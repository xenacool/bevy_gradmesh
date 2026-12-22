# Styles & Materials

## Dual-Directional Shading

Colors a surface with a smooth gradient between two colors along a direction vector.

```rust
# use bevy::prelude::*;
# use bevy_gradmesh::{GradMeshMaterial, Style};
# fn main() {}
fn directional_material() -> GradMeshMaterial {
    Style::dual_directional(
        Color::srgb(0.6, 0.4, 0.3),   // dark color
        Color::srgb(0.96, 0.8, 0.69), // light color
        Vec3::Y,                      // gradient direction
    )
    .build()
}
```

## Color Spaces

Gradients blend in OKLAB by default, which avoids the muddy midpoints that
RGB interpolation produces. Pick another space with `Style::with_mix_space`:

```rust
# use bevy::prelude::*;
# use bevy_gradmesh::{GradMeshMaterial, MixSpace, Style};
# fn main() {}
fn oklch_material() -> GradMeshMaterial {
    Style::dual_directional(
        Color::srgb(0.6, 0.4, 0.3),
        Color::srgb(0.96, 0.8, 0.69),
        Vec3::Y,
    )
    .with_mix_space(MixSpace::Oklch)
    .build()
}
```

| `MixSpace`     | Behaviour |
|----------------|-----------|
| `Oklab`        | Default. Perceptually uniform; steady lightness. |
| `Oklch`        | Sweeps hue along the shortest arc; stays vivid. |
| `LinearRgb`    | Physically correct light mixing. |
| `Srgb`         | Mixes the picker values directly; cheapest, greyest midpoints. |
| `KubelkaMunk`  | Subtractive pigment mixing (e.g. yellow + blue produces natural green). |

Multi-stop directional and radial color ramps (up to 4 `(position, Color)` stops) are supported via `Style::directional_ramp`, `Style::radial_ramp`, and `SdfMaterial2d::with_color_ramp`, all evaluated in the active `MixSpace`.

`Style` takes the same setting (`Style::with_mix_space`), and
`MixSpace::mix` / `Style::lerp` blend on the CPU in the same space, so an
animated blend matches the shader gradient.

*The same gradient compared across OKLAB, OKLCH, linear RGB, sRGB and Kubelka-Munk mix spaces. Run `cargo run --example mix_spaces` to reproduce it.*

## Blending Styles and Shapes

`Style::lerp(&other, t)` mixes colors in the style's space, interpolates
continuous values and snaps discrete ones (blend mode, dash count) to the
nearer end. `Shape::lerp(&other, t)` interpolates the parameters of two shapes
of the same kind and returns the nearer shape otherwise. Every distinct blended
shape is a distinct mesh, so for smooth animation prefer scaling a fixed shape.

Closed polygons (`arbitrary_polygon`, `extruded_polygon`, holes included) also
morph when their vertex counts differ. Both outlines grow to the larger vertex
count by splitting their longest edges. The second outline flips to match the
first's winding and rotates to the start vertex that moves points the least,
while per-vertex colors blend along (a missing color list counts as white).
Open point lists such as polylines and curves of different lengths snap to the
nearer shape.

*Animated `Style::lerp` transitions between matte and metallic gradients, noise and stripes, and directional and radial rim styles. Run `cargo run --example style_lerp` to reproduce it.*

## Reading Shape Bounds

`Shape::bounds()` returns a `ShapeBounds` (`min`, `max`, `center()`, `size()`,
`half_extents()`, `rect_xy()`) measured from the generated vertices, so it is
exact for every shape kind. `Shape::bounds_2d()` does the same for
`Shape::build_2d()`. Each call builds the mesh once; cache the result if you
read it every frame.

## Dual-Radial Shading

Gradient radiates from the center outward:

```rust
# use bevy::prelude::*;
# use bevy_gradmesh::{GradMeshMaterial, Style};
# fn main() {}
fn radial_material() -> GradMeshMaterial {
    Style::dual_radial(
        Color::srgb(0.6, 0.4, 0.3),   // inner color
        Color::srgb(0.96, 0.8, 0.69), // outer color
    )
    .build()
}
```

## Blend Modes

*Colour modes, blend modes, dash patterns and style presets. Each blend-mode shape sits on a slab that is light on one half and dark on the other, so you can see how it blends with what is behind it. The screenshot is lit by the PBR material; the blend and colour modes themselves also work on the standalone, `Mesh2d` and SDF 2D backends. Run `cargo run --example styles` to reproduce it.*

### Opaque
```rust
# use bevy::prelude::*;
# use bevy_gradmesh::{GradMeshMaterial, Style};
# fn main() {}
fn opaque_material() -> GradMeshMaterial {
    Style::opaque(Color::srgb(1.0, 0.0, 0.0)).build()
}
```

### Transparent
```rust
# use bevy::prelude::*;
# use bevy_gradmesh::{GradMeshMaterial, Style};
# fn main() {}
fn transparent_material() -> GradMeshMaterial {
    Style::transparent(Color::srgba(1.0, 0.0, 0.0, 0.5)).build()
}
```

### Additive (Glow Effect)
```rust
# use bevy::prelude::*;
# use bevy_gradmesh::{BlendMode, GradMeshMaterial, Style};
# fn main() {}
fn additive_material() -> GradMeshMaterial {
    Style::opaque(Color::srgb(1.0, 0.5, 0.0))
        .with_blend_mode(BlendMode::Additive)
        .build()
}
```

### Multiplicative
```rust
# use bevy::prelude::*;
# use bevy_gradmesh::{GradMeshMaterial, Style};
# fn main() {}
fn multiplicative_material() -> GradMeshMaterial {
    Style::multiplicative(Color::srgb(0.5, 0.5, 0.5)).build()
}
```

### Screen
```rust
# use bevy::prelude::*;
# use bevy_gradmesh::{GradMeshMaterial, Style};
# fn main() {}
fn screen_material() -> GradMeshMaterial {
    Style::screen(Color::srgb(1.0, 1.0, 0.0)).build()
}
```

### Dither
```rust
# use bevy::prelude::*;
# use bevy_gradmesh::{GradMeshMaterial, Style};
# fn main() {}
fn dither_material() -> GradMeshMaterial {
    Style::dither(Color::srgba(1.0, 0.0, 0.0, 0.5)).build()
}
```

### Dashed Outlines

Use `Style::with_dash` to add a dash pattern to any style:

```rust
# use bevy::prelude::*;
# use bevy_gradmesh::{Dash, Style};
# fn main() {}
fn dashed_style() -> Style {
    Style::opaque(Color::WHITE).with_dash(Dash::fixed(4, 0.2))
}
```

## Custom Shaders

Attach any Bevy shader:

```rust
# use bevy::prelude::*;
# use bevy_gradmesh::Style;
# fn main() {}
fn custom_style(my_shader_handle: Handle<Shader>) -> Style {
    Style::custom(my_shader_handle, Color::srgb(1.0, 0.0, 0.0))
}
```

## PBR Properties, Unlit Mode, and Face Culling

Materials built with `Style::build` / `Style::build_material` (the `pbr` feature) extend Bevy's `StandardMaterial`, so they support PBR roughness, metallic, emissive, unlit rendering, and face culling. The instanced, standalone, `Mesh2d` and SDF 2D backends have no lighting model and ignore PBR lighting fields:

```rust
# use bevy::prelude::*;
# use bevy::render::render_resource::Face;
# use bevy_gradmesh::{GradMeshMaterial, Style};
# fn main() {}
fn pbr_and_unlit_materials() -> (GradMeshMaterial, GradMeshMaterial) {
    let lit_style = Style::dual_directional(
        Color::srgb(0.2, 0.2, 0.8),
        Color::srgb(0.8, 0.2, 0.2),
        Vec3::Y,
    )
    .with_perceptual_roughness(0.1)
    .with_metallic(1.0)
    .with_emissive(Color::srgb(1.0, 0.0, 0.0).to_linear())
    .with_cull_mode(Some(Face::Back));
    let lit = lit_style.build();

    // Procedural micro-relief perturbs PBR normals from active Noise/Stripes without normal maps.
    let _tactile = lit_style.with_noise(6.0, 0.2).with_relief_strength(0.6).build();

    // Unlit bypasses PBR lighting while preserving gradients, patterns, dashes, and blend modes.
    let unlit = Style::dual_directional(
        Color::srgb(0.1, 0.6, 0.9),
        Color::srgb(0.95, 0.85, 0.2),
        Vec3::new(1.0, -1.0, 0.0),
    )
    .with_unlit(true)
    .build();

    (lit, unlit)
}
```

Pooled 3D gradients automatically derive per-instance bounds from each entity's `Transform` (including non-uniform scales and diagonal directions), so multiple entities at different positions can share a single `GradMeshMaterialPool` handle. Call `with_gradient_bounds` only when you want an explicit world-space override.

*Transparency, emissive glow, metallic surfaces and combinations. Run `cargo run --example pbr_effects` to reproduce it.*
