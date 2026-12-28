# Gallery

Screenshots for every example are packaged in a zip archive attached to each [GitHub Release](https://github.com/xenacool/bevy_gradmesh/releases).

| Example | Description |
|---|---|
| `hello_sphere` | Minimal getting-started sphere with a dual-directional gradient matching the book's starter snippet |
| `shapes` | Procedural primitives at every detail level, including `chamfered_cuboid` and `box_frame`, shaded by dual-directional gradients |
| `architecture` | Architectural 3D presets (`staircase`, `beveled_ramp`, `wall_with_openings`), `box_frame`, `Anchor::Base` + coplanar separation, and metric box-projected UVs |
| `character_creator` | Character parts built from gradient-shaded primitives |
| `styles` | Colour modes, unlit diagonal gradients, blend modes, dash patterns and style presets |
| `style_lerp` | Animated `Style::lerp` transitions between matte and metallic gradients, noise and stripes, and directional and radial rim styles |
| `ramps_and_relief` | 4-stop directional/radial color ramps, procedural micro-relief bump normals under an orbiting light, and `DirectionSpace::World` pattern continuity |
| `mix_spaces` | The same gradient in each `MixSpace` (OKLAB, OKLCH, linear RGB, sRGB, Kubelka-Munk) |
| `pbr_effects` | Transparency, emissive glow, metallic surfaces, and combined effects |
| `gradient_2d` | `Camera2d` and `Mesh2d` with gradient cards, a radial disc, a pulsing star, a dashed ring and a polygon with a hole |
| `sdf_2d` | One shared unit quad mesh: filled discs, ellipses, rounded rectangles, rims, animated partial arcs, radial and angular gradients |
| `sdf_dash_gallery` | Dashed rim outlines comparing `Off`, `Tiling`, `EndToEnd` and count-based snap modes |
| `sdf_lerp` | `FlatShape::sdf_2d()` conversion and `SdfMaterial2d::lerp` morphing discs, rounded rectangles, dashed rims, stars and polygons |
| `sdf_csg` | Single-pass `SdfMaterial2d::with_border`, `KubelkaMunk` ramps, analytic `segment` / `quadratic_bezier`, and smooth-boolean CSG (`SmoothUnion`, `Subtract`) |
| `immediate` | Per-frame animated particles, push/pop state stacking, billboarding, and line drawing |
| `retained` | Persistent shapes updated each frame via handles without recreating entities |
| `instanced` | 210 spheres rendered in a single GPU batch via `BatchRecorder` |
| `lod_and_culling` | Distance-based `LodConfig`, frustum culling, and live `InstancedStats` HUD |
| `standalone` | Gradient shapes drawn without any PBR material or lights: one shader pipeline, one bind group |
| `curves` | Bezier curves of every degree and a tapered 3D helix (`PolylineConfig::with_radii`) rendered as smooth tubes by the standalone pipeline |
| `animated_curves_3d` | Animated 3D `bezier_curve` and `catmull_rom_3d` tubes rebuilt per frame alongside open and closed `polyline3d` tubes |
| `polyline` | Flat 2D polylines and tapered `Shape::ribbon_2d` strokes with gradient colors, drawn as `Mesh2d` without PBR |
| `sweep` | Profiles swept along 3D paths: a wall with an arched gate and windows, a kerbed road, and a tapering pipe on a helix |
| `road` | Banked road using `Shape::sweep_frames` with width and roll channels |
| `spline_relax_and_twist` | `CatmullRomSpline::relaxed`, arc-length `sample_at_distance` tracking, and `SweepOptions::with_twist` + `with_caps` |
| `composed_shapes` | Compound tower, wall with arched opening, extruded cobbles, emissive torch, metallic rim gem, ghost preview and heightfield terrain |
| `terrain` | Heightfield chunks with shared edge normals, relative height bands, hole edges, and per-vertex `HeightfieldOptions::with_colors` heatmap |
| `deformation` | Vertex shader animations: wobble, pulse, and morph effects |
| `appearance` | Per-instance colour animation: static, pulse, cycle, and gradient shift |
| `arbitrary_shapes` | Custom polygons with per-vertex colors, star shapes, annular rings, pie-slice wedges, and the side profiles of tapered cylinders |
| `lerp` | Six animated shape morphs: disc↔star, rectangle↔ring, polygon↔disc rim, ring↔disc, disc rim↔rectangle, wedge↔disc |
| `lerp_2d` | 2D flat shape morphing via `Shape::lerp` and `Mesh2d` without PBR |
| `path_booleans` | Animated cubic-Bezier 2D boolean clipping (`Union`, `Intersect`, `Subtract`, `Xor`, and exploded `Divide`) rendered as `Mesh2d` |
| `path_stroke_offset` | `expand_stroke` caps/joins/closed rings and `offset_polygons` concentric inflate, pinch-off deflate, and holed polygon offsetting |
| `sdf_2d_patterns` | Screen-space (`px`) SDF widths, dashed segments/curves/polygons, 2D stripes/noise/hatch, `PathSegment::ArcTo`, and direct `stroke_to_mesh` |
| `instanced_2d` | 1,200 heterogeneous 2D SDF shapes batched into a single GPU instanced draw call via `Sdf2dBatchRecorder` |
| `instanced_2d_dynamic` | Dynamic 2D instanced SDF batches toggling `N -> 0 -> N` counts and despawn/respawn cycles through transient `Transparent2d` items |
| `instanced_mesh_swap` | Persistent PBR `InstancedBatchData` and `StandaloneBatchData` entities swapping in-place between 32-byte `Shape` meshes and 48-byte `MeshData` meshes with `N -> 0 -> N` hide/show |

Run any example with `cargo run --example <name>`. The examples listed under Features in [Getting Started](./getting-started.md) also run with `--no-default-features`.
