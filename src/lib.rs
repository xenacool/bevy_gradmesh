//! Procedural mesh generation and gradient materials for Bevy.
//!
//! Generates watertight meshes for common 3D primitives with configurable detail levels,
//! and provides gradient materials for lit 3D, unlit 3D, 2D and SDF rendering.
//!
//! # Quick Start
//!
//! ```ignore
//! use bevy::prelude::*;
//! use bevy_gradmesh::{GradMeshMaterial, GradMeshPlugin, Shape, ShapeDetail, Style};
//!
//! fn main() {
//!     App::new()
//!         .add_plugins(DefaultPlugins)
//!         .add_plugins(GradMeshPlugin)
//!         .add_systems(Startup, |mut commands: Commands, mut meshes: ResMut<Assets<Mesh>>,
//!                                  mut materials: ResMut<Assets<GradMeshMaterial>>| {
//!             // Camera
//!             commands.spawn((
//!                 Camera3d::default(),
//!                 Transform::from_xyz(0.0, 5.0, 10.0).looking_at(Vec3::ZERO, Vec3::Y),
//!             ));
//!             // Shape
//!             let mesh = meshes.add(Shape::sphere(1.0, ShapeDetail::Medium).build());
//!             let mat = materials.add(
//!                 Style::dual_directional(
//!                     Color::srgb(0.2, 0.2, 0.4),
//!                     Color::srgb(0.8, 0.6, 1.0),
//!                     Vec3::Y,
//!                 )
//!                 .build(),
//!             );
//!             commands.spawn((Mesh3d(mesh), MeshMaterial3d(mat)));
//!         })
//!         .run();
//! }
//! ```
//!
//! # Backends
//!
//! - **Material** (`GradMeshMaterial`): lit 3D with full PBR, shadows, and picking.
//! - **Instanced** (`BatchRecorder`, `RetainedWorld`): thousands of shapes in one draw call.
//! - **Standalone** (`StandaloneRenderPlugin`): unlit 3D without `bevy_pbr` (one shader, one bind group).
//! - **Mesh2d** (`GradMeshMaterial2d`): flat 2D shapes via `Shape::build_2d()` and `Camera2d`.
//! - **SDF 2D** (`SdfMaterial2d`): discs, ellipses, rounded rectangles, polygons and stars drawn
//!   from a signed distance field on a single shared quad.
//!
//! `Shape::as_flat()` proves a shape is flat (returns `Err(NotFlat)` for solids, tubes or meshes)
//! and yields a `FlatShape` that can go to either 2D backend.
//!
//! # Modes
//!
//! - **Direct**: Call `Shape::build()` and spawn `Mesh3d` entities manually.
//! - **Immediate**: Use `ImmediateRecorder` for per-frame draw/dispose patterns.
//! - **Retained**: Use `RetainedWorld` + `GradMeshHandle` for persistent shapes
//!   that you update per-frame.  Under the hood this uses batched instanced
//!   rendering so shapes with the same mesh share draw calls.
//! - **Batched**: Use `BatchRecorder` for manual per-frame batch accumulation.
//!   Call `render_batches()` to spawn entities from batches.

mod geometry;
pub mod material;
pub mod material2d;
mod mesh;
pub mod mix_space;
#[cfg(feature = "path-ops")]
pub mod path_ops;
pub mod plugin;
mod render;
pub mod sdf2d;
mod sdf2d_polygon;
pub mod shape;
mod standalone_pipeline;
pub mod style;

pub use mesh::{mesh_data, mesh_utils, outline, polyline_gpu, spline};
#[cfg(feature = "pbr")]
pub use render::{instanced_render, material_interning};
pub(crate) use render::render_pipeline;
pub use render::{appearance, batch, culling, deformation, immediate, instanced_2d, lod, retained};

pub use appearance::{AppearanceSnapshot, AppearanceType};
pub use batch::{
    Batch, BatchKey, BatchRecorder, InstanceProperties, InstanceRecord, InstanceTransform,
    group_instances,
};
pub use deformation::{Deformation, DeformationParams, DeformationType};
pub use immediate::{BillboardMode, DepthTest, DepthWrite, RenderState};
pub use instanced_2d::{
    InstancedSdf2dBatch, InstancedSdf2dPlugin, Sdf2dBatchRecorder, Sdf2dInstance,
};
#[cfg(feature = "pbr")]
pub use immediate::ImmediateRecorder;
#[cfg(feature = "pbr")]
pub use instanced_render::{InstancedBatchData, InstancedRenderPlugin};
pub use lod::{LOD_EXTREME, LOD_HIGH, LOD_LOW, LOD_MEDIUM, LOD_MINIMAL, LodConfig, LodResult};
#[cfg(feature = "pbr")]
pub use material::{
    GradMeshExtension, GradMeshMaterial, gradmesh_to_standard, with_gradient_bounds,
    with_mix_space,
};
pub use material::Vec4;
#[cfg(feature = "pbr")]
pub use material_interning::{
    GradMeshMaterialKey, GradMeshMaterialPool, MATERIAL_WARNING_THRESHOLD, MaterialWarning,
    warn_excessive_materials,
};
pub use material2d::{GradMesh2dPlugin, GradMeshMaterial2d};
pub use mesh_data::{MeshData, MeshDataError};
pub use mesh_utils::{apply_box_projected_uvs, compute_analytic_tangents, subdivide_mesh};
pub use mix_space::MixSpace;
pub use outline::{arch, blob, rounded_rectangle};
#[cfg(feature = "path-ops")]
pub use path_ops::{
    BoolOp, FillRule, FlattenedSubpath, LineCap, LineJoin, OffsetOptions, Path2d, PathOpError,
    PathSegment, Polygon2d, StrokeOptions, boolean_paths, boolean_polygons, expand_stroke,
    normalize_path, offset_path, offset_polygons, stroke_to_mesh,
};
pub use plugin::{GradMeshMobilePlugin, GradMeshPlugin, MeshCache};
pub use render_pipeline::InstancedStats;
pub use retained::{GradMeshHandle, RetainedWorld};
pub use sdf2d::{
    Dash2d, DashSnap, SdfCsgOp, SdfCsgPrimitive, SdfGradient, SdfHatch, SdfKind, SdfMaterial2d,
    SdfMaterial2dPlugin, SdfUnits, unit_quad,
};
pub use sdf2d_polygon::SdfPolygonError;
pub use shape::{
    Anchor, FlatShape, HeightfieldBorder, HeightfieldOptions, HoleEdge, NotFlat, PartSpan,
    SdfConvertError, Shape, ShapeBounds, ShapeDetail, ShapePart, SweepFrame, SweepOpening,
    SweepOptions, WallOpening,
};
pub use spline::{BakedSpline, CatmullRomSpline, SplineError, SplineFrame};
pub use standalone_pipeline::{
    StandaloneBatchData, StandaloneRenderPlugin, render_standalone_batches,
};
pub use style::{
    BlendMode, ColorMode, ColorRamp, Dash, DashType, DirectionSpace, MAX_RAMP_STOPS, Noise, Rim,
    ShapeType, Stripes, Style,
};

/// Internal leaf helpers for headless-safe and idempotent Bevy `App` setup.
pub(crate) mod app_support {
    use bevy::app::App;
    use bevy::asset::io::embedded::EmbeddedAssetRegistry;
    use bevy::asset::{Asset, AssetApp, AssetServer, Assets};
    use bevy::render::RenderApp;

    /// Ensures `Assets<A>` exists without overwriting a pre-populated store.
    ///
    /// - If `Assets<A>` is already registered, leaves it untouched.
    /// - Otherwise, if `AssetServer` is present, calls `app.init_asset::<A>()`.
    /// - Otherwise, initializes a bare `Assets<A>` resource with no I/O or threads.
    pub(crate) fn ensure_asset<A: Asset>(app: &mut App) {
        if app.world().contains_resource::<Assets<A>>() {
            return;
        }
        if app.world().contains_resource::<AssetServer>() {
            app.init_asset::<A>();
        } else {
            app.init_resource::<Assets<A>>();
        }
    }

    pub(crate) fn has_render_app(app: &App) -> bool {
        app.get_sub_app(RenderApp).is_some()
    }

    pub(crate) fn has_embedded_registry(app: &App) -> bool {
        app.world().contains_resource::<EmbeddedAssetRegistry>()
    }

    #[derive(bevy::ecs::prelude::Resource)]
    struct SharedShaderLibrariesLoaded;

    /// Embeds and permanently loads the shared `.wesl` library modules so all
    /// entry-point shaders can import `bevy_gradmesh::shader::{color, dash, blend, sdf_common}`.
    pub(crate) fn load_shared_shader_libraries(app: &mut App) {
        if !has_embedded_registry(app)
            || !app.world().contains_resource::<AssetServer>()
            || !app
                .world()
                .contains_resource::<Assets<bevy::prelude::Shader>>()
            || app.world().contains_resource::<SharedShaderLibrariesLoaded>()
        {
            return;
        }
        app.insert_resource(SharedShaderLibrariesLoaded);
        macro_rules! load_lib {
            ($path:literal) => {{
                bevy::asset::embedded_asset!(app, $path);
                let handle: bevy::asset::Handle<bevy::prelude::Shader> =
                    bevy::asset::load_embedded_asset!(app, $path);
                std::mem::forget(handle);
            }};
        }
        load_lib!("shader/color.wesl");
        load_lib!("shader/dash.wesl");
        load_lib!("shader/blend.wesl");
        load_lib!("shader/sdf_common.wesl");
    }

    #[cfg(feature = "pbr")]
    pub(crate) fn instanced_shader_path() -> bevy::asset::AssetPath<'static> {
        bevy::asset::AssetPath::from_path_buf(bevy::asset::embedded_path!("shader/instanced.wesl"))
            .with_source("embedded")
    }

    pub(crate) fn embed_instanced_sdf2d_shader(app: &mut App) {
        load_shared_shader_libraries(app);
        bevy::asset::embedded_asset!(app, "shader/instanced_sdf2d.wesl");
    }

    pub(crate) fn instanced_sdf2d_shader_path() -> bevy::asset::AssetPath<'static> {
        bevy::asset::AssetPath::from_path_buf(bevy::asset::embedded_path!(
            "shader/instanced_sdf2d.wesl"
        ))
        .with_source("embedded")
    }
}
