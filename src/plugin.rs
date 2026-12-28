//! BevyGradmesh Bevy Plugin.
//!
//! Provides `GradMeshPlugin` - a single entry point that registers the gradient
//! material extension and inserts a shared mesh cache resource.
//!
//! # Example
//!
//! ```ignore
//! use bevy::prelude::*;
//! use bevy_gradmesh::GradMeshPlugin;
//!
//! fn main() {
//!     App::new()
//!         .add_plugins(DefaultPlugins)
//!         .add_plugins(GradMeshPlugin)
//!         .run();
//! }
//! ```

use std::collections::HashMap;

use crate::deformation::Deformation;
#[cfg(feature = "pbr")]
use crate::material::GradMeshExtension;
#[cfg(feature = "pbr")]
use crate::material_interning::{GradMeshMaterialPool, warn_excessive_materials};
use crate::render_pipeline::InstancedStats;
use crate::shape::Shape;
use crate::standalone_pipeline::StandaloneRenderPlugin;
use bevy::app::Plugin;
use bevy::asset::{Assets, Handle};
use bevy::ecs::prelude::*;
#[cfg(feature = "pbr")]
use bevy::pbr::{ExtendedMaterial, MaterialPlugin, StandardMaterial};
use bevy::render::mesh::Mesh;

/// Shared mesh cache keyed by `Shape`.
///
/// When the plugin is active, call `MeshCache::get_or_build()` instead of
/// `Shape::build()` directly to avoid generating the same mesh geometry
/// multiple times.  The cache lives as a `Resource` so all systems share it.
#[derive(Resource, Default, Debug)]
pub struct MeshCache {
    inner: HashMap<Shape, Mesh>,
    /// Asset handles for shapes already added to `Assets<Mesh>`.
    handles: HashMap<Shape, Handle<Mesh>>,
    /// Successful cache lookups.
    hits: u64,
    /// Cache lookups that required building a new mesh.
    misses: u64,
    /// Bytes of vertex and index data in `inner`.
    bytes: usize,
    /// Meshes built since the last [`MeshCache::take_frame_builds`].
    frame_builds: u32,
    /// Microseconds spent building them.
    frame_build_micros: u64,
}

impl MeshCache {
    /// Returns a clone of the cached mesh for `shape`, building and caching it
    /// on a miss. Increments hit/miss counters.
    pub fn get_or_build(&mut self, shape: &Shape) -> &Mesh {
        use std::collections::hash_map::Entry;
        match self.inner.entry(shape.clone()) {
            Entry::Occupied(entry) => {
                self.hits += 1;
                entry.into_mut()
            }
            Entry::Vacant(entry) => {
                let start = bevy::platform::time::Instant::now();
                let mesh = shape.build();
                self.frame_build_micros += start.elapsed().as_micros() as u64;
                self.frame_builds += 1;
                self.misses += 1;
                self.bytes += mesh.get_vertex_buffer_size()
                    + mesh.get_index_buffer_bytes().map_or(0, <[u8]>::len);
                entry.insert(mesh)
            }
        }
    }

    /// Returns the `Handle<Mesh>` for `shape`, building the mesh and adding it
    /// to `meshes` on the first request.
    ///
    /// Equal `Shape` values always return the same handle, so repeated calls
    /// (for example once per frame while dragging) allocate no new mesh asset.
    pub fn get_or_build_handle(
        &mut self,
        shape: &Shape,
        meshes: &mut Assets<Mesh>,
    ) -> Handle<Mesh> {
        if let Some(handle) = self.handles.get(shape) {
            // A handle whose asset was removed (e.g. the `Assets` resource was
            // replaced) is rebuilt instead of returned dangling.
            if meshes.contains(handle.id()) {
                self.hits += 1;
                return handle.clone();
            }
        }
        let handle = meshes.add(self.get_or_build(shape).clone());
        self.handles.insert(shape.clone(), handle.clone());
        handle
    }

    /// Alias for [`MeshCache::get_or_build_handle`].
    pub fn get_or_insert(&mut self, shape: &Shape, assets: &mut Assets<Mesh>) -> Handle<Mesh> {
        self.get_or_build_handle(shape, assets)
    }

    /// Returns the number of cached meshes.
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Returns true if the cache is empty.
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Clears the cache.
    pub fn clear(&mut self) {
        self.inner.clear();
        self.handles.clear();
        self.hits = 0;
        self.misses = 0;
        self.bytes = 0;
    }

    /// Bytes of vertex and index data held by the cache.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Returns how many meshes were built, and the microseconds that took,
    /// since the last call. [`InstancedStats`] calls it once per frame, so
    /// leave it to the plugin when you read those statistics.
    pub fn take_frame_builds(&mut self) -> (u32, u64) {
        (
            std::mem::take(&mut self.frame_builds),
            std::mem::take(&mut self.frame_build_micros),
        )
    }

    /// Returns the number of cache hits.
    pub fn hits(&self) -> u64 {
        self.hits
    }

    /// Returns the number of cache misses.
    pub fn misses(&self) -> u64 {
        self.misses
    }

    /// Returns the cache hit rate as a float (0.0-1.0).
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

/// BevyGradmesh plugin - registers the gradient material and mesh cache.
///
/// Add this to your `App` instead of manually adding `MaterialPlugin`.
///
/// ```ignore
/// App::new()
///     .add_plugins(DefaultPlugins)
///     .add_plugins(GradMeshPlugin)
///     .run();
/// ```
pub struct GradMeshPlugin;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::ShapeDetail;

    #[test]
    fn mesh_cache_tracks_hits_and_misses() {
        let mut cache = MeshCache::default();
        let shape = Shape::sphere(1.0, ShapeDetail::Low);

        // First lookup is a miss
        let _mesh = cache.get_or_build(&shape);
        assert_eq!(cache.hits(), 0);
        assert_eq!(cache.misses(), 1);

        // Second lookup is a hit
        let _mesh = cache.get_or_build(&shape);
        assert_eq!(cache.hits(), 1);
        assert_eq!(cache.misses(), 1);

        // Third lookup is also a hit
        let _mesh = cache.get_or_build(&shape);
        assert_eq!(cache.hits(), 2);
        assert_eq!(cache.misses(), 1);
    }

    #[test]
    fn mesh_cache_counts_bytes_and_builds_per_frame() {
        let mut cache = MeshCache::default();
        let shape = Shape::sphere(1.0, ShapeDetail::Low);
        assert_eq!(cache.bytes(), 0);

        cache.get_or_build(&shape);
        let bytes = cache.bytes();
        assert!(bytes > 0);
        // A hit adds nothing.
        cache.get_or_build(&shape);
        assert_eq!(cache.bytes(), bytes);
        cache.get_or_build(&Shape::sphere(2.0, ShapeDetail::Low));
        assert_eq!(cache.bytes(), bytes * 2);

        // Two builds this frame, none in the next.
        assert_eq!(cache.take_frame_builds().0, 2);
        assert_eq!(cache.take_frame_builds(), (0, 0));
        cache.clear();
        assert_eq!(cache.bytes(), 0);
    }

    #[test]
    fn plugin_publishes_cache_numbers_into_the_stats() {
        let mut app = bevy::app::App::new();
        app.add_plugins(crate::render_pipeline::InstancedStatsPlugin)
            .init_resource::<MeshCache>()
            .add_systems(bevy::app::Last, publish_cache_stats);
        let shape = Shape::sphere(1.0, ShapeDetail::Low);
        {
            let mut cache = app.world_mut().resource_mut::<MeshCache>();
            cache.get_or_build(&shape);
            cache.get_or_build(&shape);
        }
        app.update();
        let stats = app.world().resource::<InstancedStats>();
        assert_eq!((stats.cache_hits, stats.cache_misses), (1, 1));
        assert_eq!(stats.cached_meshes, 1);
        assert_eq!(stats.mesh_builds, 1);
        assert!(stats.cached_mesh_bytes > 0);
        app.update();
        assert_eq!(app.world().resource::<InstancedStats>().mesh_builds, 0);
    }

    #[test]
    fn mesh_cache_hit_rate() {
        let mut cache = MeshCache::default();
        let shape = Shape::sphere(1.0, ShapeDetail::Low);

        // Empty cache has 0.0 hit rate
        assert_eq!(cache.hit_rate(), 0.0);

        // After one miss, hit rate is 0.0
        let _mesh = cache.get_or_build(&shape);
        assert_eq!(cache.hit_rate(), 0.0);

        // After one hit, hit rate is 50%
        let _mesh = cache.get_or_build(&shape);
        assert!((cache.hit_rate() - 0.5).abs() < f64::EPSILON);

        // After another hit, hit rate is ~66.7%
        let _mesh = cache.get_or_build(&shape);
        let expected = 2.0 / 3.0;
        assert!((cache.hit_rate() - expected).abs() < f64::EPSILON);
    }

    #[test]
    fn mesh_cache_clear_resets_counters() {
        let mut cache = MeshCache::default();
        let shape = Shape::sphere(1.0, ShapeDetail::Low);

        cache.get_or_build(&shape);
        cache.get_or_build(&shape);
        assert_eq!(cache.hits(), 1);
        assert_eq!(cache.misses(), 1);

        cache.clear();
        assert_eq!(cache.hits(), 0);
        assert_eq!(cache.misses(), 0);
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn mesh_cache_handle_is_shared_between_equal_shapes() {
        let mut cache = MeshCache::default();
        let mut meshes = Assets::<Mesh>::default();
        let a = cache.get_or_build_handle(&Shape::sphere(1.0, ShapeDetail::Low), &mut meshes);
        let b = cache.get_or_build_handle(&Shape::sphere(1.0, ShapeDetail::Low), &mut meshes);
        let c = cache.get_or_build_handle(&Shape::sphere(2.0, ShapeDetail::Low), &mut meshes);
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_eq!(meshes.len(), 2);
    }

    #[test]
    fn mesh_cache_different_shapes_are_misses() {
        let mut cache = MeshCache::default();
        let shape1 = Shape::sphere(1.0, ShapeDetail::Low);
        let shape2 = Shape::sphere(2.0, ShapeDetail::Low);

        cache.get_or_build(&shape1);
        cache.get_or_build(&shape2);
        assert_eq!(cache.misses(), 2);
        assert_eq!(cache.hits(), 0);
        assert_eq!(cache.len(), 2);
    }
}

/// Copies the mesh cache's numbers into [`InstancedStats`].
fn publish_cache_stats(mut cache: ResMut<MeshCache>, mut stats: ResMut<InstancedStats>) {
    let (builds, micros) = cache.take_frame_builds();
    stats.cache_hits = cache.hits();
    stats.cache_misses = cache.misses();
    stats.cached_meshes = cache.len();
    stats.cached_mesh_bytes = cache.bytes();
    stats.mesh_builds = builds;
    stats.mesh_build_micros = micros;
}

/// Copies the number of materials something still refers to into
/// [`InstancedStats`].
#[cfg(feature = "pbr")]
fn publish_material_stats(
    pool: Option<Res<GradMeshMaterialPool>>,
    assets: Option<Res<Assets<crate::material::GradMeshMaterial>>>,
    mut stats: ResMut<InstancedStats>,
) {
    if let (Some(pool), Some(assets)) = (pool, assets) {
        stats.live_materials = pool.live_len(&assets);
    }
}

#[derive(Resource)]
struct GradMeshCommonRegistered;

#[cfg(feature = "pbr")]
#[derive(Resource)]
struct GradMeshPbrRegistered;

/// Tick the deformation time resource each frame.
fn tick_deformation(mut deformation: ResMut<Deformation>, time: Option<Res<bevy::time::Time>>) {
    if let Some(time) = time {
        deformation.tick(time.delta().as_secs_f32());
    }
}

/// Registers everything that does not need `bevy_pbr`: the shared mesh cache,
/// the deformation clock, the standalone pipeline and the 2D material paths.
fn build_common(app: &mut bevy::app::App) {
    if app.world().contains_resource::<GradMeshCommonRegistered>() {
        return;
    }
    app.insert_resource(GradMeshCommonRegistered);

    crate::app_support::ensure_asset::<Mesh>(app);
    app.add_plugins(StandaloneRenderPlugin)
        .add_systems(bevy::app::Last, publish_cache_stats)
        .init_resource::<MeshCache>()
        .init_resource::<InstancedStats>()
        .init_resource::<Deformation>()
        .add_systems(bevy::app::Update, tick_deformation);

    // When `RenderApp` is absent, register the 2D plugins so their asset stores
    // are initialized headlessly. When `RenderApp` is present, only wire the 2D
    // render pipelines if Bevy's 2D mesh renderer is present.
    if !crate::app_support::has_render_app(app)
        || app.is_plugin_added::<bevy::sprite_render::Mesh2dRenderPlugin>()
    {
        app.add_plugins(crate::material2d::GradMesh2dPlugin);
        app.add_plugins(crate::sdf2d::SdfMaterial2dPlugin);
        app.add_plugins(crate::render::instanced_2d::InstancedSdf2dPlugin);
    }
}

impl GradMeshPlugin {
    /// Entry point for mobile and other PBR-free apps.
    ///
    /// Registers only the standalone pipeline and the 2D paths (`Mesh2d`
    /// gradients and SDF shapes). It never touches `StandardMaterial`, so it
    /// works with Bevy's `PbrPlugin` disabled and, with the `pbr` crate feature
    /// off, without `bevy_pbr` being compiled at all.
    #[must_use]
    pub fn for_mobile() -> GradMeshMobilePlugin {
        GradMeshMobilePlugin
    }
}

/// The PBR-free plugin returned by [`GradMeshPlugin::for_mobile`].
#[derive(Default, Clone, Copy, Debug)]
pub struct GradMeshMobilePlugin;

impl Plugin for GradMeshMobilePlugin {
    fn is_unique(&self) -> bool {
        false
    }

    fn build(&self, app: &mut bevy::app::App) {
        build_common(app);
    }
}

impl Plugin for GradMeshPlugin {
    fn is_unique(&self) -> bool {
        false
    }

    fn build(&self, app: &mut bevy::app::App) {
        build_common(app);

        #[cfg(feature = "pbr")]
        {
            if app.world().contains_resource::<GradMeshPbrRegistered>() {
                return;
            }
            app.insert_resource(GradMeshPbrRegistered);

            type PbrMaterial = ExtendedMaterial<StandardMaterial, GradMeshExtension>;

            app.add_systems(bevy::app::Last, publish_material_stats)
                .add_plugins(crate::instanced_render::InstancedRenderPlugin)
                .init_resource::<GradMeshMaterialPool>()
                .add_systems(bevy::app::Update, warn_excessive_materials);

            if crate::app_support::has_render_app(app) {
                if crate::app_support::has_embedded_registry(app) {
                    crate::app_support::load_shared_shader_libraries(app);
                    bevy::asset::embedded_asset!(app, "shader/gradmesh.wesl");
                    bevy::asset::embedded_asset!(app, "shader/instanced.wesl");
                }
                if !app.is_plugin_added::<MaterialPlugin<PbrMaterial>>() {
                    app.add_plugins(MaterialPlugin::<PbrMaterial>::default());
                }
            } else {
                crate::app_support::ensure_asset::<PbrMaterial>(app);
            }
        }
    }
}
