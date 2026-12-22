//! Multi-stop color ramps, procedural micro-relief bump normals, and world-space pattern continuity.
//!
//! Run with: `cargo run --example ramps_and_relief`

mod common;

use bevy::prelude::*;
use bevy::render::RenderPlugin;
use bevy_gradmesh::{
    DirectionSpace, GradMeshMaterial, GradMeshPlugin, MixSpace, Shape, ShapeDetail, Style,
};
use common::screenshot::{AutoScreenshotPlugin, spawn_world_label};

/// Run this example. Called by the WASM runner.
pub fn run(app: &mut App) {
    app.add_plugins(
        DefaultPlugins
            .set(WindowPlugin {
                primary_window: Some(Window {
                    title: "BevyGradmesh Ramps & Micro-Relief".into(),
                    resolution: (1280, 720).into(),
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
    .add_plugins(
        AutoScreenshotPlugin::new("screenshot_ramps_and_relief.png")
            .animation(3.0)
            .with_title("Color Ramps, Micro-Relief & World Patterns")
            .with_description(
                "4-stop directional/radial ramps, Noise/Stripes bump normals under orbiting light, and World pattern space",
            ),
    )
    .insert_resource(ClearColor(Color::srgb(0.08, 0.09, 0.12)))
    .add_systems(Startup, setup)
    .add_systems(Update, orbit_light);
}

fn main() {
    let mut app = App::new();
    run(&mut app);
    app.run();
}

#[derive(Component)]
struct OrbitLight;

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<GradMeshMaterial>>,
) {
    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(0.0, 2.2, 10.5).looking_at(Vec3::new(0.0, 0.1, 0.0), Vec3::Y),
    ));

    // Orbiting key light makes micro-relief bump normals clearly visible
    commands.spawn((
        PointLight {
            intensity: 2_600_000.0,
            range: 30.0,
            color: Color::srgb(1.0, 0.96, 0.9),
            ..default()
        },
        Transform::from_xyz(5.0, 4.0, 6.0),
        OrbitLight,
    ));
    commands.insert_resource(GlobalAmbientLight {
        color: Color::srgb(0.45, 0.5, 0.62),
        brightness: 260.0,
        affects_lightmapped_meshes: false,
    });

    // Backdrop
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::new(Vec3::Z, Vec2::new(24.0, 14.0)))),
        MeshMaterial3d(materials.add(Style::opaque(Color::srgb(0.11, 0.12, 0.16)).build())),
        Transform::from_xyz(0.0, 0.0, -2.0),
    ));

    let sphere = meshes.add(Shape::sphere(0.85, ShapeDetail::High).build());
    let disc = meshes.add(Shape::disc(0.9, ShapeDetail::High).build());
    let block = meshes.add(Shape::cuboid(Vec3::new(0.85, 1.3, 0.85), 0.08, ShapeDetail::Medium).build());

    // --- Top row: Multi-stop color ramps (y = 1.6) ---
    let y_top = 1.6;
    let sunset = Style::directional_ramp(
        &[
            (0.0, Color::srgb(0.1, 0.12, 0.45)),
            (0.35, Color::srgb(0.75, 0.18, 0.35)),
            (0.7, Color::srgb(0.98, 0.58, 0.15)),
            (1.0, Color::srgb(1.0, 0.95, 0.65)),
        ],
        Vec3::Y,
    );
    commands.spawn((
        Mesh3d(sphere.clone()),
        MeshMaterial3d(materials.add(sunset.build())),
        Transform::from_xyz(-3.4, y_top, 0.0),
    ));
    spawn_world_label(&mut commands, "directional_ramp (4 stops)", Vec3::new(-3.4, y_top + 1.15, 0.0));

    let radial = Style::radial_ramp(&[
        (0.0, Color::srgb(1.0, 0.96, 0.7)),
        (0.35, Color::srgb(0.98, 0.42, 0.2)),
        (0.7, Color::srgb(0.45, 0.15, 0.68)),
        (1.0, Color::srgb(0.06, 0.08, 0.22)),
    ])
    .with_unlit(true);
    commands.spawn((
        Mesh3d(disc),
        MeshMaterial3d(materials.add(radial.build())),
        Transform::from_xyz(0.0, y_top, 0.0),
    ));
    spawn_world_label(&mut commands, "radial_ramp (unlit)", Vec3::new(0.0, y_top + 1.15, 0.0));

    let km_ramp = Style::directional_ramp(
        &[
            (0.0, Color::srgb(0.08, 0.18, 0.92)),
            (0.5, Color::srgb(0.98, 0.9, 0.12)),
            (1.0, Color::srgb(0.9, 0.15, 0.18)),
        ],
        Vec3::new(1.0, 1.0, 0.0),
    )
    .with_mix_space(MixSpace::KubelkaMunk);
    commands.spawn((
        Mesh3d(sphere.clone()),
        MeshMaterial3d(materials.add(km_ramp.build())),
        Transform::from_xyz(3.4, y_top, 0.0),
    ));
    spawn_world_label(&mut commands, "KubelkaMunk ramp", Vec3::new(3.4, y_top + 1.15, 0.0));

    // --- Bottom row: Procedural micro-relief & world-space pattern continuity (y = -1.35) ---
    let y_bot = -1.35;
    let base_clay = Style::opaque(Color::srgb(0.78, 0.56, 0.44))
        .with_perceptual_roughness(0.35)
        .with_noise(7.0, 0.16);

    commands.spawn((
        Mesh3d(sphere.clone()),
        MeshMaterial3d(materials.add(base_clay.clone().with_relief_strength(0.0).build())),
        Transform::from_xyz(-3.8, y_bot, 0.0),
    ));
    spawn_world_label(&mut commands, "relief = 0.0", Vec3::new(-3.8, y_bot - 1.15, 0.0));

    commands.spawn((
        Mesh3d(sphere.clone()),
        MeshMaterial3d(materials.add(base_clay.clone().with_relief_strength(0.6).build())),
        Transform::from_xyz(-1.5, y_bot, 0.0),
    ));
    spawn_world_label(&mut commands, "relief = 0.6 (Noise)", Vec3::new(-1.5, y_bot - 1.15, 0.0));

    let striped_relief = Style::opaque(Color::srgb(0.45, 0.68, 0.78))
        .with_perceptual_roughness(0.3)
        .with_stripes(Vec3::new(0.4, 1.0, 0.2), 4.0, 0.18)
        .with_relief_strength(0.85);
    commands.spawn((
        Mesh3d(sphere),
        MeshMaterial3d(materials.add(striped_relief.build())),
        Transform::from_xyz(0.9, y_bot, 0.0),
    ));
    spawn_world_label(&mut commands, "relief = 0.85 (Stripes)", Vec3::new(0.9, y_bot - 1.15, 0.0));

    // Adjacent blocks sharing seamless World-space stripes
    let world_stripes = materials.add(
        Style::opaque(Color::srgb(0.82, 0.76, 0.64))
            .with_stripes(Vec3::new(0.6, 1.0, 0.0), 2.0, 0.22)
            .with_pattern_space(DirectionSpace::World)
            .with_relief_strength(0.4)
            .build(),
    );
    commands.spawn((
        Mesh3d(block.clone()),
        MeshMaterial3d(world_stripes.clone()),
        Transform::from_xyz(3.15, y_bot, 0.0),
    ));
    commands.spawn((
        Mesh3d(block),
        MeshMaterial3d(world_stripes),
        Transform::from_xyz(4.02, y_bot, 0.0),
    ));
    spawn_world_label(&mut commands, "pattern_space::World", Vec3::new(3.58, y_bot - 1.15, 0.0));
}

fn orbit_light(time: Res<Time>, mut query: Query<&mut Transform, With<OrbitLight>>) {
    let a = time.elapsed_secs() * std::f32::consts::TAU / 3.0;
    for mut tf in &mut query {
        tf.translation = Vec3::new(6.0 * a.cos(), 2.5 + 2.5 * a.sin(), 5.5);
    }
}
