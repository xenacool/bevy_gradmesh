# Advanced Topics

## Frustum Culling

BevyGradmesh automatically culls instances outside the camera's view frustum. Each batch stores a local mesh AABB (`MeshAabb::get_aabb`), and per-instance transforms are tested directly against Bevy's `Frustum::intersects_obb` extracted from the view-projection matrix without per-frame allocations.

```rust
# use bevy::prelude::*;
# use bevy_gradmesh::InstancedStats;
# fn main() {}
// Culling is automatic - no configuration needed
// Check stats to see how many instances were culled
fn log_culling(stats: Res<InstancedStats>) {
    info!("Culled: {}/{} ({:.1}%)",
        stats.culled_instances,
        stats.total_instances_before_cull,
        stats.culled_instances as f32 / stats.total_instances_before_cull as f32 * 100.0
    );
}
```

*Live frustum culling and `InstancedStats` counts as the camera glides and pans across a batched field. Run `cargo run --example lod_and_culling` to reproduce it.*

## Mesh Caching

The `MeshCache` resource avoids regenerating identical geometry:

```rust
# use bevy::prelude::*;
# use bevy_gradmesh::MeshCache;
# fn main() {}
fn check_cache(cache: Res<MeshCache>) {
    info!("Cache hit rate: {:.1}%", cache.hit_rate() * 100.0);
}
```

## Render State Control

Control depth test, depth write, and render layer per-batch:

```rust
# use bevy_gradmesh::{BatchRecorder, DepthTest, DepthWrite, RenderState};
# fn main() {}
fn set_state(recorder: &mut BatchRecorder) {
    recorder.set_render_state(RenderState {
        layer: 0,
        depth_test: DepthTest::LessEqual,
        depth_write: DepthWrite::Enabled,
    });
}
```

## Custom Shader Passthrough

Use any Bevy shader with gradmesh shapes:

```rust
# use bevy::prelude::*;
# use bevy_gradmesh::Style;
# fn main() {}
fn custom_style(my_shader_handle: Handle<Shader>) -> Style {
    Style::custom(my_shader_handle, Color::srgb(1.0, 0.0, 0.0))
}
```

## Physics Integration

BevyGradmesh meshes work with any Bevy physics plugin. Read the vertices and
triangles from the built mesh and pass them to the plugin's trimesh or convex
hull constructor:

```rust
# use bevy::prelude::*;
# use bevy_gradmesh::Shape;
# fn main() {}
fn collider_data(shape: &Shape) -> Option<(Vec<Vec3>, Vec<[u32; 3]>)> {
    let mesh = shape.build();
    let positions = mesh.attribute(Mesh::ATTRIBUTE_POSITION)?.as_float3()?;
    let vertices: Vec<Vec3> = positions.iter().map(|p| Vec3::from(*p)).collect();
    let indices: Vec<u32> = mesh.indices()?.iter().map(|i| i as u32).collect();
    let triangles = indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
    Some((vertices, triangles))
}
```

## External Meshes & `MeshData` Bridge

External geometry crates can pass plain `glam` vertex and index buffers into `MeshData` and convert them to a `GradMeshMaterial`-ready Bevy `Mesh` in one call:

```rust
# use bevy::prelude::*;
# use bevy_gradmesh::{GradMeshMaterial, MeshData, Style};
# fn main() {}
fn spawn_custom_mesh(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<GradMeshMaterial>>,
    positions: &[Vec3],
    indices: &[u32],
) {
    let data = MeshData::from_slices(positions, &[], &[], indices);
    let mesh = data.try_to_bevy_mesh().expect("valid triangle mesh");
    let mat = Style::dual_directional_up(Color::srgb(0.2, 0.25, 0.5), Color::srgb(0.9, 0.7, 0.4))
        .build_material(&mut materials);
    commands.spawn((Mesh3d(meshes.add(mesh)), MeshMaterial3d(mat)));
}
```

When `normals`, `uvs`, or `tangents` are left empty, `to_bevy_mesh()` synthesizes area-weighted smooth normals, upright box-projected UVs (`apply_box_projected_uvs`), and analytic tangents (`compute_analytic_tangents`). Optional linear vertex colors (`with_colors`) are written to `ATTRIBUTE_COLOR`. Use `try_to_bevy_mesh()` when validating untrusted buffers, and `MeshData::try_from(&mesh)` to read a `TriangleList` `Mesh` back out.

## Headless & Idempotent Plugins

All public plugins (`GradMeshPlugin`, `GradMeshMobilePlugin`, `GradMesh2dPlugin`,
`SdfMaterial2dPlugin`, `StandaloneRenderPlugin`, and `InstancedRenderPlugin`)
are safe to register in headless apps and safe to register more than once:

- **Bare `App::new()` and `MinimalPlugins`:** When no `RenderApp` is present,
  GPU shader embedding, material render pipelines, and render-world extractors
  are skipped while `Assets<Mesh>`, `Assets<GradMeshMaterial2d>`,
  `Assets<SdfMaterial2d>`, `Assets<GradMeshMaterial>` (with `feature = "pbr"`),
  `MeshCache`, `InstancedStats`, `Deformation`, and `GradMeshMaterialPool` are
  still initialized with zero threads or disk I/O.
- **Asset preservation:** Pre-populated `Assets<T>` resources are kept intact
  rather than overwritten during plugin registration.
- **Idempotent registration:** Adding a plugin twice (for example from a library
  crate and an application crate) is a no-op on the second registration.

```rust
# use bevy::prelude::*;
# use bevy_gradmesh::GradMeshPlugin;
# fn main() {
let mut app = App::new();
app.add_plugins(GradMeshPlugin);
app.add_plugins(GradMeshPlugin); // safe duplicate registration
app.update();
# }
```

## Performance Tuning

1. **Use batched mode** for large numbers of similar shapes
2. **Enable LOD** for scenes with varying camera distances
3. **Check dirty tracking** to minimize GPU uploads
4. **Use appropriate detail levels** - don't use Extreme for distant objects
5. **Monitor InstancedStats** each frame during development

## Limitations

- No Order-Independent Transparency (OIT)
- No planar reflections
- No visual editor integration (Bevy has no editor)
- NURBS curves not supported (only cubic Bézier)
- No secondary LOD membership during transitions

## License

Dual-licensed under MIT or Apache-2.0.
