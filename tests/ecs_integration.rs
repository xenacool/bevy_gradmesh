//! Headless ECS tests: plugin registration, the shared mesh cache and retained-slot replay.
//!
//! The app is Bevy's default plugins with the GPU backend switched off and no window, so
//! these tests run on CI without a display or an adapter.

use bevy::ecs::system::RunSystemOnce;
use bevy::prelude::*;
use bevy::render::RenderPlugin;
use bevy::render::settings::WgpuSettings;
use bevy::window::ExitCondition;
use bevy::winit::WinitPlugin;
use bevy_gradmesh::{
    Deformation, GradMeshPlugin, InstancedStats, MeshCache, Shape, ShapeDetail,
};

/// Builds an app with `plugin` on top of the default plugins, without renderer or window.
fn headless_app(plugin: impl Plugin) -> App {
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(RenderPlugin {
                render_creation: WgpuSettings {
                    backends: None,
                    ..default()
                }
                .into(),
                ..default()
            })
            .set(WindowPlugin {
                primary_window: None,
                exit_condition: ExitCondition::DontExit,
                ..default()
            })
            .disable::<WinitPlugin>(),
    );
    app.add_plugins(plugin);
    app.finish();
    app.cleanup();
    app
}

fn assert_common_resources(app: &App) {
    assert!(app.world().contains_resource::<MeshCache>());
    assert!(app.world().contains_resource::<InstancedStats>());
    assert!(app.world().contains_resource::<Deformation>());
}

#[test]
fn default_plugin_registers_the_shared_resources() {
    let app = headless_app(GradMeshPlugin);
    assert_common_resources(&app);
    #[cfg(feature = "pbr")]
    assert!(
        app.world()
            .contains_resource::<bevy_gradmesh::GradMeshMaterialPool>()
    );
}

#[test]
fn mobile_plugin_registers_the_shared_resources_without_the_pbr_pool() {
    let app = headless_app(GradMeshPlugin::for_mobile());
    assert_common_resources(&app);
    #[cfg(feature = "pbr")]
    assert!(
        !app.world()
            .contains_resource::<bevy_gradmesh::GradMeshMaterialPool>(),
        "the PBR-free plugin must not register the material pool"
    );
}

#[test]
fn mesh_cache_builds_once_and_publishes_its_stats() {
    let mut app = headless_app(GradMeshPlugin::for_mobile());
    let shape = Shape::sphere(1.0, ShapeDetail::Low);

    {
        let mut cache = app.world_mut().resource_mut::<MeshCache>();
        cache.get_or_build(&shape);
        cache.get_or_build(&shape);
        cache.get_or_build(&Shape::sphere(2.0, ShapeDetail::Low));
    }
    app.update();

    let stats = app.world().resource::<InstancedStats>();
    assert_eq!(stats.cache_misses, 2, "two distinct shapes were built");
    assert_eq!(stats.cache_hits, 1, "the repeated shape was served from the cache");
    assert_eq!(stats.cached_meshes, 2);
    assert_eq!(stats.mesh_builds, 2);
    assert!(stats.cached_mesh_bytes > 0);

    // The per-frame build counter resets once it has been published.
    app.update();
    assert_eq!(app.world().resource::<InstancedStats>().mesh_builds, 0);
}

#[test]
fn mesh_cache_hands_out_one_asset_per_shape() {
    let mut app = headless_app(GradMeshPlugin::for_mobile());
    app.world_mut()
        .run_system_once(|mut cache: ResMut<MeshCache>, mut meshes: ResMut<Assets<Mesh>>| {
            let shape = Shape::cuboid(Vec3::ONE, 0.0, ShapeDetail::Low);
            let a = cache.get_or_build_handle(&shape, &mut meshes);
            let b = cache.get_or_build_handle(&shape, &mut meshes);
            assert_eq!(a, b);
        })
        .unwrap();
}

#[cfg(feature = "pbr")]
mod retained {
    use super::*;
    use bevy_gradmesh::{GradMeshHandle, InstancedBatchData, RetainedWorld};

    #[derive(Resource)]
    struct Retained {
        world: RetainedWorld,
        handles: Vec<GradMeshHandle>,
    }

    fn batch_entities(app: &mut App) -> usize {
        app.world_mut()
            .query::<&InstancedBatchData>()
            .iter(app.world())
            .count()
    }

    #[test]
    fn flush_replays_every_live_slot_into_shared_batches() {
        let mut app = headless_app(GradMeshPlugin);
        app.world_mut()
            .run_system_once(|mut commands: Commands| {
                let mut world = RetainedWorld::new();
                let handles: Vec<_> = (0..3)
                    .map(|i| {
                        world.spawn(
                            Shape::sphere(0.5, ShapeDetail::Low),
                            Transform::from_translation(Vec3::X * i as f32),
                            [1.0, 0.0, 0.0, 1.0],
                        )
                    })
                    .collect();
                assert_eq!(world.len(), 3);
                assert!(world.is_dirty());
                commands.insert_resource(Retained { world, handles });
            })
            .unwrap();

        app.world_mut()
            .run_system_once(
                |mut commands: Commands,
                 meshes: ResMut<Assets<Mesh>>,
                 mut retained: ResMut<Retained>| {
                    let spawned = retained.world.flush(&mut commands, meshes);
                    assert_eq!(spawned.len(), 1, "three equal spheres share one batch");
                    assert_eq!(retained.world.batch_count(), 1);
                    assert_eq!(retained.world.total_instances(), 3);
                    assert!(!retained.world.is_dirty());
                },
            )
            .unwrap();
        assert!(batch_entities(&mut app) >= 1);
    }

    #[test]
    fn removed_and_stale_handles_drop_out_of_the_next_flush() {
        let mut app = headless_app(GradMeshPlugin);
        app.world_mut()
            .run_system_once(|mut commands: Commands| {
                let mut world = RetainedWorld::new();
                let handles: Vec<_> = (0..4)
                    .map(|i| {
                        world.spawn(
                            Shape::sphere(0.5, ShapeDetail::Low),
                            Transform::from_translation(Vec3::X * i as f32),
                            [0.0, 1.0, 0.0, 1.0],
                        )
                    })
                    .collect();
                commands.insert_resource(Retained { world, handles });
            })
            .unwrap();

        app.world_mut()
            .run_system_once(
                |mut commands: Commands,
                 meshes: ResMut<Assets<Mesh>>,
                 mut retained: ResMut<Retained>| {
                    let removed = retained.handles[1];
                    let moved = retained.handles[2];
                    retained.world.remove(removed);
                    retained.world.set_position(moved, Vec3::new(9.0, 0.0, 0.0));
                    // Updating a removed handle is a harmless no-op, not a panic.
                    retained.world.set_position(removed, Vec3::ZERO);
                    retained.world.remove(removed);
                    assert!(retained.world.is_dirty());
                    assert_eq!(retained.world.len(), 3);

                    retained.world.flush(&mut commands, meshes);
                    assert_eq!(retained.world.total_instances(), 3);
                    assert_eq!(retained.world.batch_count(), 1);
                },
            )
            .unwrap();
    }

    #[test]
    fn a_reused_slot_does_not_revive_the_old_handle() {
        let mut app = headless_app(GradMeshPlugin);
        app.world_mut()
            .run_system_once(|| {
                let mut world = RetainedWorld::new();
                let old = world.spawn(
                    Shape::sphere(0.5, ShapeDetail::Low),
                    Transform::IDENTITY,
                    [1.0; 4],
                );
                world.remove(old);
                let new = world.spawn(
                    Shape::sphere(0.5, ShapeDetail::Low),
                    Transform::IDENTITY,
                    [1.0; 4],
                );
                assert_ne!(old, new, "a reused slot gets a new generation");
                // The stale handle must not move the new shape: only one instance lives.
                world.set_position(old, Vec3::splat(100.0));
                assert_eq!(world.len(), 1);
                world.remove(old);
                assert_eq!(world.len(), 1, "removing a stale handle removes nothing");
            })
            .unwrap();
    }
}

mod headless_and_idempotency {
    use super::*;
    use bevy_gradmesh::{
        GradMesh2dPlugin, GradMeshMaterial2d, GradMeshMobilePlugin, SdfMaterial2d,
        SdfMaterial2dPlugin, StandaloneRenderPlugin, Style,
    };
    use proptest::prelude::*;

    fn assert_headless_assets_and_resources(app: &App, expect_pbr: bool) {
        assert!(app.world().contains_resource::<MeshCache>());
        assert!(app.world().contains_resource::<InstancedStats>());
        assert!(app.world().contains_resource::<Deformation>());
        assert!(app.world().contains_resource::<Assets<Mesh>>());
        assert!(app.world().contains_resource::<Assets<GradMeshMaterial2d>>());
        assert!(app.world().contains_resource::<Assets<SdfMaterial2d>>());
        #[cfg(feature = "pbr")]
        {
            assert_eq!(
                app.world()
                    .contains_resource::<Assets<bevy_gradmesh::GradMeshMaterial>>(),
                expect_pbr
            );
            assert_eq!(
                app.world()
                    .contains_resource::<bevy_gradmesh::GradMeshMaterialPool>(),
                expect_pbr
            );
        }
        let _ = expect_pbr;
    }

    fn spawn_and_despawn_entities(app: &mut App, include_pbr: bool) {
        let mesh_handle = {
            let mut meshes = app.world_mut().resource_mut::<Assets<Mesh>>();
            meshes.add(Shape::sphere(0.5, ShapeDetail::Low).build())
        };
        let mat2d_handle = {
            let mut mats = app.world_mut().resource_mut::<Assets<GradMeshMaterial2d>>();
            mats.add(Style::opaque(Color::srgb(0.2, 0.7, 0.9)).build_2d())
        };
        let sdf_handle = {
            let mut sdfs = app.world_mut().resource_mut::<Assets<SdfMaterial2d>>();
            sdfs.add(SdfMaterial2d::disc(24.0))
        };

        let mut spawned = Vec::new();
        spawned.push(
            app.world_mut()
                .spawn((Mesh2d(mesh_handle.clone()), MeshMaterial2d(mat2d_handle)))
                .id(),
        );
        spawned.push(
            app.world_mut()
                .spawn((Mesh2d(mesh_handle.clone()), MeshMaterial2d(sdf_handle)))
                .id(),
        );

        let batch_root = app.world_mut().spawn_empty().id();
        spawned.push(batch_root);

        // Spawn standalone batch entities via the public `render_standalone_batches` API
        app.world_mut()
            .run_system_once(move |mut commands: Commands, meshes: ResMut<Assets<Mesh>>| {
                let mut recorder = bevy_gradmesh::BatchRecorder::new();
                recorder.draw(&Shape::sphere(0.5, ShapeDetail::Low), [0.3, 0.8, 0.4, 1.0]);
                bevy_gradmesh::render_standalone_batches(
                    &mut recorder,
                    &mut commands,
                    meshes,
                    Some(batch_root),
                );
            })
            .unwrap();

        #[cfg(feature = "pbr")]
        if include_pbr {
            let mat3d_handle = {
                let mut mats = app
                    .world_mut()
                    .resource_mut::<Assets<bevy_gradmesh::GradMeshMaterial>>();
                mats.add(Style::opaque(Color::srgb(0.9, 0.3, 0.2)).build())
            };
            spawned.push(
                app.world_mut()
                    .spawn((Mesh3d(mesh_handle.clone()), MeshMaterial3d(mat3d_handle)))
                    .id(),
            );
            app.world_mut()
                .run_system_once(move |mut commands: Commands, meshes: ResMut<Assets<Mesh>>| {
                    let mut recorder = bevy_gradmesh::BatchRecorder::new();
                    recorder.draw(&Shape::sphere(0.5, ShapeDetail::Low), [0.9, 0.4, 0.2, 1.0]);
                    recorder.render_batches(&mut commands, meshes, Some(batch_root));
                })
                .unwrap();
        }
        let _ = include_pbr;

        app.update();
        for e in spawned {
            app.world_mut().despawn(e);
        }
        app.update();
    }

    #[test]
    fn bare_app_runs_without_asset_plugin_or_time() {
        let mut app = App::new();
        app.add_plugins(GradMeshPlugin);
        app.finish();
        app.cleanup();
        assert_headless_assets_and_resources(&app, true);
        spawn_and_despawn_entities(&mut app, true);
    }

    #[test]
    fn minimal_plugins_without_asset_plugin() {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, GradMeshPlugin));
        app.finish();
        app.cleanup();
        assert_headless_assets_and_resources(&app, true);
        spawn_and_despawn_entities(&mut app, true);
    }

    #[test]
    fn minimal_plugins_with_asset_plugin() {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, AssetPlugin::default(), GradMeshPlugin));
        app.finish();
        app.cleanup();
        assert_headless_assets_and_resources(&app, true);
        spawn_and_despawn_entities(&mut app, true);
    }

    #[test]
    fn default_plugins_without_wgpu_backends_initializes_all_assets() {
        let mut app = headless_app(GradMeshPlugin);
        assert_headless_assets_and_resources(&app, true);
        spawn_and_despawn_entities(&mut app, true);
    }

    #[test]
    fn pre_populated_mesh_assets_are_preserved() {
        let mut app = App::new();
        let mut meshes = Assets::<Mesh>::default();
        let pre_handle = meshes.add(Shape::cuboid(Vec3::ONE, 0.0, ShapeDetail::Low).build());
        app.insert_resource(meshes);

        app.add_plugins(GradMeshPlugin);
        app.finish();
        app.cleanup();
        app.update();

        let store = app.world().resource::<Assets<Mesh>>();
        assert!(
            store.get(&pre_handle).is_some(),
            "pre-populated Assets<Mesh> handle must not be overwritten"
        );
    }

    #[test]
    fn all_public_plugins_are_idempotent() {
        let mut app = App::new();
        app.add_plugins((
            GradMeshMobilePlugin,
            GradMeshMobilePlugin,
            GradMeshPlugin,
            GradMeshPlugin,
            GradMesh2dPlugin,
            GradMesh2dPlugin,
            SdfMaterial2dPlugin,
            SdfMaterial2dPlugin,
            bevy_gradmesh::InstancedSdf2dPlugin,
            bevy_gradmesh::InstancedSdf2dPlugin,
            StandaloneRenderPlugin,
            StandaloneRenderPlugin,
        ));
        #[cfg(feature = "pbr")]
        app.add_plugins((
            bevy_gradmesh::InstancedRenderPlugin,
            bevy_gradmesh::InstancedRenderPlugin,
        ));
        app.finish();
        app.cleanup();
        assert_headless_assets_and_resources(&app, true);
        spawn_and_despawn_entities(&mut app, true);
    }

    #[test]
    fn instanced_sdf2d_batches_1200_heterogeneous_shapes_sorted_by_z_and_layers() {
        use bevy::camera::visibility::RenderLayers;
        use bevy_gradmesh::{InstancedSdf2dBatch, Sdf2dBatchRecorder, SdfMaterial2d};

        let mut app = App::new();
        app.add_plugins(GradMeshPlugin);
        app.finish();
        app.cleanup();

        let layers = RenderLayers::layer(2);
        let mut rec = Sdf2dBatchRecorder::new().with_render_layers(layers.clone());
        for i in 0..1200_u32 {
            let mat = match i % 4 {
                0 => SdfMaterial2d::rect(Vec2::new(16.0, 12.0)).with_corner_radius(3.0),
                1 => SdfMaterial2d::disc(8.0).with_rim(2.0),
                2 => SdfMaterial2d::polygon(6, 9.0),
                _ => SdfMaterial2d::star(5, 10.0, 0.45),
            };
            // Push in reverse z order to verify back-to-front sorting.
            let z = (1200 - i) as f32 * 0.01;
            rec.push(&mat, Vec2::new((i % 40) as f32 * 20.0, (i / 40) as f32 * 20.0), z, 0.1 * i as f32);
        }
        assert_eq!(rec.len(), 1200);

        let entity = {
            let world = app.world_mut();
            let quad = world
                .resource_mut::<Assets<Mesh>>()
                .add(bevy_gradmesh::unit_quad());
            let batch = rec.build_batch(quad);
            world.spawn((batch, layers.clone())).id()
        };

        let batch = app.world().get::<InstancedSdf2dBatch>(entity).unwrap();
        assert_eq!(batch.instances.len(), 1200);
        assert_eq!(batch.layers, layers);
        assert!(
            batch.instances.windows(2).all(|w| w[0].xform.z <= w[1].xform.z),
            "instances must be sorted back-to-front by z"
        );
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(32))]

        #[test]
        fn random_plugin_order_and_duplicate_registration_succeeds_headlessly(
            steps in prop::collection::vec(0u8..6, 1..12),
            pre_seed_mesh in any::<bool>(),
        ) {
            let mut app = App::new();
            let pre_handle = if pre_seed_mesh {
                let mut meshes = Assets::<Mesh>::default();
                let h = meshes.add(Shape::sphere(0.25, ShapeDetail::Low).build());
                app.insert_resource(meshes);
                Some(h)
            } else {
                None
            };

            let mut added_full = false;
            let mut added_common = false;
            for step in steps {
                match step {
                    0 => {
                        app.add_plugins(GradMeshPlugin);
                        added_full = true;
                        added_common = true;
                    }
                    1 => {
                        app.add_plugins(GradMeshMobilePlugin);
                        added_common = true;
                    }
                    2 => {
                        app.add_plugins(GradMesh2dPlugin);
                    }
                    3 => {
                        app.add_plugins(SdfMaterial2dPlugin);
                    }
                    4 => {
                        app.add_plugins(StandaloneRenderPlugin);
                    }
                    _ => {
                        #[cfg(feature = "pbr")]
                        app.add_plugins(bevy_gradmesh::InstancedRenderPlugin);
                    }
                }
            }
            app.finish();
            app.cleanup();
            app.update();

            if let Some(h) = pre_handle {
                prop_assert!(app.world().resource::<Assets<Mesh>>().get(&h).is_some());
            }
            if added_common {
                prop_assert!(app.world().contains_resource::<MeshCache>());
                prop_assert!(app.world().contains_resource::<Assets<Mesh>>());
                prop_assert!(app.world().contains_resource::<Assets<GradMeshMaterial2d>>());
                prop_assert!(app.world().contains_resource::<Assets<SdfMaterial2d>>());
            }
            #[cfg(feature = "pbr")]
            if added_full {
                prop_assert!(
                    app.world()
                        .contains_resource::<Assets<bevy_gradmesh::GradMeshMaterial>>()
                );
            }
            let _ = added_full;
        }
    }
}

mod single_threaded_visibility {
    use super::*;
    use bevy::ecs::schedule::SingleThreadedExecutor;
    use bevy_gradmesh::{BatchRecorder, render_standalone_batches};

    #[derive(Component)]
    struct FrameMarker;

    #[derive(Resource)]
    struct TestRecorder(BatchRecorder);

    fn single_threaded_headless_app() -> App {
        let mut app = App::new();
        app.add_plugins(
            DefaultPlugins
                .set(RenderPlugin {
                    render_creation: WgpuSettings {
                        backends: None,
                        ..default()
                    }
                    .into(),
                    ..default()
                })
                .set(WindowPlugin {
                    primary_window: None,
                    exit_condition: ExitCondition::DontExit,
                    ..default()
                })
                .disable::<WinitPlugin>(),
        );
        app.add_plugins(GradMeshPlugin);
        app.edit_schedule(Update, |schedule| {
            schedule.set_executor(SingleThreadedExecutor::new());
        });
        app.edit_schedule(PostUpdate, |schedule| {
            schedule.set_executor(SingleThreadedExecutor::new());
        });
        app.insert_resource(TestRecorder(BatchRecorder::new()));
        app.world_mut().spawn((
            Camera3d::default(),
            Transform::from_xyz(0.0, 4.0, 10.0).looking_at(Vec3::ZERO, Vec3::Y),
        ));
        app
    }

    fn despawn_and_respawn_standalone(
        mut commands: Commands,
        mut meshes: ResMut<Assets<Mesh>>,
        mut recorder: ResMut<TestRecorder>,
        prev: Query<Entity, With<FrameMarker>>,
    ) {
        for entity in &prev {
            commands.entity(entity).despawn();
        }

        // Standard Mesh3d entity (like examples/lerp.rs).
        let sphere_mesh = meshes.add(Shape::sphere(0.5, ShapeDetail::Low).build());
        commands.spawn((
            Mesh3d(sphere_mesh),
            Transform::from_xyz(-1.5, 0.0, 0.0),
            FrameMarker,
        ));

        // Standalone batch entity (like examples/standalone.rs).
        let sphere = Shape::sphere(0.5, ShapeDetail::Low);
        recorder.0.begin();
        recorder.0.set_position(Vec3::new(0.0, 0.0, 0.0));
        recorder.0.draw(&sphere, [0.8, 0.3, 0.4, 1.0]);
        recorder.0.end();
        for entity in render_standalone_batches(&mut recorder.0, &mut commands, meshes, None) {
            commands.entity(entity).insert(FrameMarker);
        }
    }

    #[cfg(feature = "pbr")]
    fn respawn_instanced(
        mut commands: Commands,
        meshes: ResMut<Assets<Mesh>>,
        mut recorder: ResMut<TestRecorder>,
    ) {
        // Instanced batch entity (like examples/instanced.rs, deformation.rs, etc.).
        let sphere = Shape::sphere(0.5, ShapeDetail::Low);
        recorder.0.begin();
        recorder.0.set_position(Vec3::new(1.5, 0.0, 0.0));
        recorder.0.draw(&sphere, [0.3, 0.8, 0.4, 1.0]);
        recorder.0.end();
        for entity in recorder.0.render_batches(&mut commands, meshes, None) {
            commands.entity(entity).insert(FrameMarker);
        }
    }

    #[test]
    fn update_spawned_entities_are_visible_and_propagated_on_single_threaded_executor() {
        let mut app = single_threaded_headless_app();
        #[cfg(feature = "pbr")]
        app.add_systems(Update, (despawn_and_respawn_standalone, respawn_instanced).chain());
        #[cfg(not(feature = "pbr"))]
        app.add_systems(Update, despawn_and_respawn_standalone);
        app.finish();
        app.cleanup();

        for frame in 0..3 {
            app.update();
            let mut query = app
                .world_mut()
                .query_filtered::<(&Transform, &GlobalTransform, &ViewVisibility), With<FrameMarker>>();
            let rows: Vec<_> = query
                .iter(app.world())
                .map(|(tf, gtf, vis)| (tf.translation, gtf.translation(), vis.get()))
                .collect();
            assert!(!rows.is_empty(), "frame {frame}: expected spawned entities");
            for (local, world, visible) in rows {
                assert!(
                    visible,
                    "frame {frame}: entity spawned in Update must have ViewVisibility == true on single-threaded executor"
                );
                assert!(
                    (local - world).length() < 1e-4,
                    "frame {frame}: GlobalTransform ({world}) must match Transform ({local})"
                );
            }
        }
    }
}

mod instanced_2d_startup {
    use super::*;
    use bevy::app::SubApp;
    use bevy::render::{RenderApp, RenderStartup};
    use bevy::sprite_render::Mesh2dRenderPlugin;
    use bevy_gradmesh::InstancedSdf2dPlugin;

    fn app_with_synthetic_render_app() -> App {
        use bevy::core_pipeline::core_2d::Transparent2d;
        use bevy::render::render_phase::DrawFunctions;

        let mut app = App::new();
        app.add_plugins((MinimalPlugins, AssetPlugin::default()));
        app.init_asset::<Shader>();
        let mut render_sub_app = SubApp::new();
        render_sub_app.add_schedule(Schedule::new(RenderStartup));
        render_sub_app.init_resource::<DrawFunctions<Transparent2d>>();
        app.insert_sub_app(RenderApp, render_sub_app);
        app
    }

    #[test]
    fn render_startup_orders_instanced_sdf2d_after_init_mesh_2d_pipeline() {
        use bevy::ecs::schedule::{IntoSystemSet, NodeId, SystemSet};
        use bevy::sprite_render::init_mesh_2d_pipeline;
        use std::collections::HashSet;

        let mut app = app_with_synthetic_render_app();
        app.add_plugins(Mesh2dRenderPlugin);

        let before_keys: HashSet<_> = app
            .sub_app_mut(RenderApp)
            .world_mut()
            .schedule_scope(RenderStartup, |world, schedule| {
                schedule
                    .initialize(world)
                    .expect("RenderStartup schedule must initialize");
                schedule
                    .systems()
                    .expect("schedule initialized")
                    .map(|(key, _)| key)
                    .collect()
            });

        app.add_plugins(InstancedSdf2dPlugin);

        let render_app = app.sub_app_mut(RenderApp);
        render_app
            .world_mut()
            .schedule_scope(RenderStartup, |world, schedule| {
                schedule
                    .initialize(world)
                    .expect("RenderStartup schedule must initialize");

                let mesh2d_keys = schedule
                    .graph()
                    .systems_in_set(init_mesh_2d_pipeline.into_system_set().intern())
                    .expect("Mesh2dRenderPlugin must register init_mesh_2d_pipeline");
                assert_eq!(mesh2d_keys.len(), 1);
                let mesh2d_node = NodeId::System(*mesh2d_keys.iter().next().unwrap());

                let graph = schedule.graph();
                let added_keys: Vec<_> = schedule
                    .systems()
                    .expect("schedule initialized")
                    .map(|(key, _)| key)
                    .filter(|key| {
                        !before_keys.contains(key)
                            && graph.hierarchy().contains_node(NodeId::System(*key))
                    })
                    .collect();
                assert_eq!(
                    added_keys.len(),
                    1,
                    "InstancedSdf2dPlugin must register exactly one RenderStartup system"
                );
                let instanced_node = NodeId::System(added_keys[0]);

                // Collect every node reachable from `init_mesh_2d_pipeline` via parent sets
                // (`hierarchy`) and ordering edges (`dependency`).
                let mut stack = vec![mesh2d_node];
                let mut reachable = HashSet::new();
                while let Some(node) = stack.pop() {
                    if !reachable.insert(node) {
                        continue;
                    }
                    for parent_set in graph
                        .hierarchy()
                        .neighbors_directed(node, bevy::ecs::schedule::graph::Direction::Incoming)
                    {
                        stack.push(parent_set);
                    }
                    for next in graph
                        .dependency()
                        .neighbors_directed(node, bevy::ecs::schedule::graph::Direction::Outgoing)
                    {
                        stack.push(next);
                    }
                }

                assert!(
                    reachable.contains(&instanced_node),
                    "init_instanced_sdf2d_pipeline must be ordered strictly after init_mesh_2d_pipeline in RenderStartup"
                );
            });
    }

    #[test]
    fn instanced_sdf2d_plugin_skips_render_wiring_without_mesh2d_render_plugin() {
        let mut app = app_with_synthetic_render_app();
        app.add_plugins(InstancedSdf2dPlugin);

        let render_app = app.sub_app_mut(RenderApp);
        let startup_systems = render_app
            .world_mut()
            .schedule_scope(RenderStartup, |world, schedule| {
                schedule
                    .initialize(world)
                    .expect("RenderStartup schedule must initialize");
                schedule.systems().expect("schedule initialized").count()
            });
        assert_eq!(
            startup_systems, 0,
            "InstancedSdf2dPlugin must not register RenderStartup pipeline wiring when Mesh2dRenderPlugin is absent"
        );
    }
}

mod mesh_data_and_external_instancing {
    use super::*;
    use bevy_gradmesh::{
        BatchRecorder, GradMeshMaterial2d, MeshData, StandaloneRenderPlugin, Style,
        render_standalone_batches,
    };
    #[cfg(feature = "pbr")]
    use bevy_gradmesh::RetainedWorld;

    fn sample_mesh_data() -> MeshData {
        MeshData::from_slices(
            &[
                Vec3::new(-1.0, -1.0, 0.0),
                Vec3::new(1.0, -1.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(-1.0, 1.0, 0.0),
            ],
            &[],
            &[],
            &[0, 1, 2, 0, 2, 3],
        )
    }

    #[test]
    fn mesh_data_spawns_with_gradmesh_materials_headlessly() {
        let mut app = headless_app(GradMeshPlugin);

        app.world_mut()
            .run_system_once(
                |mut commands: Commands,
                 mut meshes: ResMut<Assets<Mesh>>,
                 mut mat2d: ResMut<Assets<GradMeshMaterial2d>>| {
                    let mesh = sample_mesh_data()
                        .try_to_bevy_mesh()
                        .expect("valid MeshData converts");
                    let handle = meshes.add(mesh);
                    let style = Style::dual_directional(
                        Color::srgb(0.2, 0.3, 0.8),
                        Color::srgb(0.9, 0.5, 0.2),
                        Vec3::Y,
                    );
                    commands.spawn((Mesh2d(handle), MeshMaterial2d(mat2d.add(style.build_2d()))));
                },
            )
            .unwrap();
        app.update();
    }

    #[test]
    fn standalone_batches_reuse_external_mesh_handle_without_cloning() {
        let mut app = headless_app(StandaloneRenderPlugin);
        // Let DefaultPlugins settle any startup-only unreferenced mesh handles.
        app.update();

        let (external_id, assets_before) = app
            .world_mut()
            .run_system_once(|mut commands: Commands, mut meshes: ResMut<Assets<Mesh>>| {
                let handle = meshes.add(sample_mesh_data().to_bevy_mesh());
                let id = handle.id();
                let before = meshes.len();

                let mut recorder = BatchRecorder::new();
                let style = Style::dual_directional(
                    Color::srgb(0.1, 0.2, 0.3),
                    Color::srgb(0.9, 0.8, 0.7),
                    Vec3::Y,
                );
                recorder.begin();
                recorder.set_position(Vec3::new(1.0, 0.0, 0.0));
                recorder.draw_mesh_styled(&handle, &style);
                recorder.set_position(Vec3::new(3.0, 0.0, 0.0));
                recorder.draw_mesh_styled(&handle, &style);
                recorder.end();

                let spawned = render_standalone_batches(&mut recorder, &mut commands, meshes, None);
                assert_eq!(spawned.len(), 1);
                (id, before)
            })
            .unwrap();
        app.update();

        assert!(
            app.world().resource::<Assets<Mesh>>().contains(external_id),
            "spawned StandaloneMeshHandle must keep the external mesh alive across updates"
        );
        let assets_now = app.world().resource::<Assets<Mesh>>().len();
        assert_eq!(
            assets_now, assets_before,
            "external Handle<Mesh> flush must not add duplicate Mesh assets"
        );

        let mut q = app
            .world_mut()
            .query::<&bevy_gradmesh::StandaloneBatchData>();
        let batches: Vec<_> = q.iter(app.world()).collect();
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].mesh_id, external_id);
        assert_eq!(batches[0].instance_count, 2);
        assert!(batches[0].mesh_aabb.is_some());
        assert!(
            batches[0].properties.iter().all(|p| p.direction.w > 0.0),
            "gradient style on external mesh must populate direction.w from mesh AABB"
        );
    }

    #[cfg(feature = "pbr")]
    #[test]
    fn retained_world_mixes_shapes_and_external_mesh_handles_cleanly() {
        let mut app = headless_app(GradMeshPlugin);
        // Let DefaultPlugins settle any startup-only unreferenced mesh handles.
        app.update();

        let (external_id, handle_count_before) = app
            .world_mut()
            .run_system_once(|mut commands: Commands, mut meshes: ResMut<Assets<Mesh>>| {
                let ext = meshes.add(sample_mesh_data().to_bevy_mesh());
                let ext_id = ext.id();

                let mut world = RetainedWorld::new();
                let h1 = world.spawn_mesh(
                    ext.clone(),
                    Transform::from_xyz(0.0, 0.0, 0.0),
                    [1.0, 0.0, 0.0, 1.0],
                );
                let h2 = world.spawn_mesh(
                    ext,
                    Transform::from_xyz(2.0, 0.0, 0.0),
                    [0.0, 1.0, 0.0, 1.0],
                );
                let _shape_h = world.spawn(
                    Shape::sphere(0.5, ShapeDetail::Low),
                    Transform::from_xyz(-2.0, 0.0, 0.0),
                    [0.0, 0.0, 1.0, 1.0],
                );

                world.set_position(h1, Vec3::new(5.0, 0.0, 0.0));
                world.set_color(h2, [0.5, 0.5, 1.0, 1.0]);

                let before = meshes.len();
                let spawned = world.flush(&mut commands, meshes);
                assert_eq!(spawned.len(), 2, "one external mesh batch + one Shape batch");
                assert_eq!(world.batch_count(), 2);
                assert_eq!(world.total_instances(), 3);
                (ext_id, before)
            })
            .unwrap();
        app.update();

        // Only the 1 built-in Shape batch should have added a Mesh asset; external mesh adds 0.
        assert!(
            app.world().resource::<Assets<Mesh>>().contains(external_id),
            "spawned StandaloneMeshHandle must keep the external mesh alive across updates"
        );
        let assets_now = app.world().resource::<Assets<Mesh>>().len();
        assert_eq!(assets_now, handle_count_before + 1);

        let mut q = app.world_mut().query::<&bevy_gradmesh::InstancedBatchData>();
        let batches: Vec<_> = q.iter(app.world()).collect();
        let ext_batch = batches
            .iter()
            .find(|b| b.mesh_id == external_id)
            .expect("external Handle<Mesh> batch must preserve exact AssetId<Mesh>");
        assert_eq!(ext_batch.instance_count, 2);
        assert!((ext_batch.transforms[0].col3.x - 5.0).abs() < 1e-5);
        assert!((ext_batch.properties[1].color.z - 1.0).abs() < 1e-5);
    }

    #[cfg(feature = "pbr")]
    #[test]
    fn flushing_external_handle_removed_from_assets_does_not_panic() {
        let mut app = headless_app(GradMeshPlugin);

        app.world_mut()
            .run_system_once(|mut commands: Commands, mut meshes: ResMut<Assets<Mesh>>| {
                let ext = meshes.add(sample_mesh_data().to_bevy_mesh());
                let _ = meshes.remove(&ext);

                let mut world = RetainedWorld::new();
                world.spawn_mesh(ext, Transform::IDENTITY, [1.0, 1.0, 1.0, 1.0]);
                let spawned = world.flush(&mut commands, meshes);
                assert_eq!(spawned.len(), 1);
            })
            .unwrap();
        app.update();
    }
}
