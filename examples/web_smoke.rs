//! Minimal browser smoke scene exercising 2D gradients, 2D SDFs (dashed + hatched),
//! 2D GPU-instanced SDF batches, and 3D standalone rendering in one app.
//!
//! Used by `make verify-web` under both WebGPU and WebGL2.

use std::f32::consts::FRAC_PI_4;

use bevy::camera::ClearColorConfig;
use bevy::mesh::Mesh2d;
use bevy::prelude::*;
use bevy::render::RenderPlugin;
use bevy::sprite_render::MeshMaterial2d;
use bevy_gradmesh::{
    BatchRecorder, Dash2d, GradMeshMaterial2d, GradMeshPlugin, MeshCache, Sdf2dBatchRecorder,
    SdfHatch, SdfMaterial2d, Shape, ShapeDetail, Style, render_standalone_batches, unit_quad,
};

fn main() {
    App::new()
        .add_plugins(
            DefaultPlugins
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: "bevy_gradmesh web smoke".into(),
                        resolution: (640, 360).into(),
                        ..default()
                    }),
                    ..default()
                })
                .set(RenderPlugin {
                    synchronous_pipeline_compilation: true,
                    ..default()
                }),
        )
        .add_plugins(GradMeshPlugin)
        .insert_resource(ClearColor(Color::srgb(0.06, 0.07, 0.10)))
        .add_systems(Startup, setup)
        .add_systems(Update, signal_ready)
        .run();
}

fn setup(
    mut commands: Commands,
    mut cache: ResMut<MeshCache>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut grad_mats: ResMut<Assets<GradMeshMaterial2d>>,
    mut sdf_mats: ResMut<Assets<SdfMaterial2d>>,
) {
    // 3D camera (order 0) draws the standalone 3D batch.
    commands.spawn((
        Camera3d::default(),
        Camera {
            order: 0,
            ..default()
        },
        Msaa::Off,
        Transform::from_xyz(0.0, 2.2, 5.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));

    // 2D overlay camera (order 1) composites all 2D pipelines over the 3D scene.
    commands.spawn((
        Camera2d,
        Camera {
            order: 1,
            clear_color: ClearColorConfig::None,
            ..default()
        },
        Msaa::Off,
    ));

    // 1. GradMeshMaterial2d
    let card = Shape::arbitrary_polygon(
        Shape::rounded_rectangle(Vec2::new(1.0, 1.0), 0.16, 4),
        ShapeDetail::Medium,
    );
    let style = Style::dual_directional_up(
        Color::srgb(0.96, 0.45, 0.55),
        Color::srgb(0.35, 0.55, 0.96),
    );
    commands.spawn((
        Mesh2d(cache.get_or_build_handle(&card, &mut meshes)),
        MeshMaterial2d(grad_mats.add(style.build_2d())),
        Transform::from_xyz(-200.0, 0.0, 1.0).with_scale(Vec3::new(120.0, 120.0, 1.0)),
    ));

    // 2. SdfMaterial2d with dashed rim and hatching (exercises sdf2d.wesl uniformity paths)
    let quad = meshes.add(unit_quad());
    let sdf = SdfMaterial2d::rect(Vec2::new(120.0, 100.0))
        .with_corner_radius(14.0)
        .with_colors(Color::srgb(0.20, 0.80, 0.65), Color::srgb(0.15, 0.45, 0.85))
        .with_rim(6.0)
        .with_dash(Dash2d::by_length(14.0, 8.0))
        .with_hatch(SdfHatch::new(
            FRAC_PI_4,
            12.0,
            2.5,
            Color::srgba(1.0, 1.0, 1.0, 0.55),
        ));
    let sdf_scale = sdf.quad_scale();
    commands.spawn((
        Mesh2d(quad),
        MeshMaterial2d(sdf_mats.add(sdf)),
        Transform::from_xyz(0.0, 0.0, 2.0).with_scale(sdf_scale),
    ));

    // 3. InstancedSdf2dBatch (exercises instanced_sdf2d.wesl and RenderStartup ordering)
    let mut batch = Sdf2dBatchRecorder::new();
    for i in 0..6 {
        let y = (i as f32 - 2.5) * 38.0;
        let shape = if i % 2 == 0 {
            SdfMaterial2d::disc(14.0).with_colors(
                Color::srgb(0.98, 0.78, 0.25),
                Color::srgb(0.92, 0.35, 0.25),
            )
        } else {
            SdfMaterial2d::star(5, 16.0, 7.0).with_colors(
                Color::srgb(0.70, 0.45, 0.98),
                Color::srgb(0.30, 0.85, 0.95),
            )
        };
        batch.push(&shape, Vec2::new(200.0, y), 3.0 + i as f32 * 0.01, i as f32 * 0.2);
    }
    batch.spawn(&mut commands, &mut meshes);

    // 4. Standalone 3D batch (takes ResMut<Assets<Mesh>> by value)
    let mut recorder_3d = BatchRecorder::new();
    recorder_3d.begin();
    recorder_3d.draw(&Shape::sphere(0.9, ShapeDetail::Low), [0.3, 0.75, 0.95, 1.0]);
    let _ = recorder_3d.end();
    let _ = render_standalone_batches(&mut recorder_3d, &mut commands, meshes, None);
}

fn signal_ready(mut frames: Local<u32>) {
    *frames += 1;
    if *frames == 10 {
        info!("GRADMESH_WEB_SMOKE_READY");
    }
}
