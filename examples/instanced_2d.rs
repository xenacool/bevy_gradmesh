//! 2D GPU-instanced SDF batching — 1,200 heterogeneous 2D SDF shapes in one draw call.
//!
//! Run with: `cargo run --example instanced_2d`

mod common;

use std::f32::consts::TAU;

use bevy::prelude::*;
use bevy::render::RenderPlugin;
use bevy_gradmesh::{GradMeshPlugin, Sdf2dBatchRecorder, SdfMaterial2d};
use common::screenshot::AutoScreenshotPlugin;

/// Run this example. Called by the WASM runner.
pub fn run(app: &mut App) {
    app.add_plugins(
        DefaultPlugins
            .set(WindowPlugin {
                primary_window: Some(Window {
                    title: "BevyGradmesh 2D Instanced SDF Batch (1,200 shapes)".into(),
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
        AutoScreenshotPlugin::new("screenshot_instanced_2d.png")
            .with_title("2D Instanced SDF Batch")
            .with_description("1,200 heterogeneous SDF shapes rendered in a single GPU instanced draw call"),
    )
    .insert_resource(ClearColor(Color::srgb(0.06, 0.07, 0.10)))
    .add_systems(Startup, setup);
}

fn main() {
    let mut app = App::new();
    run(&mut app);
    app.run();
}

fn setup(mut commands: Commands, mut meshes: ResMut<Assets<Mesh>>) {
    commands.spawn((Camera2d, Msaa::Off));

    let cols = 40;
    let rows = 30;
    let mut recorder = Sdf2dBatchRecorder::new();

    for row in 0..rows {
        for col in 0..cols {
            let idx = row * cols + col;
            let u = col as f32 / (cols - 1) as f32;
            let v = row as f32 / (rows - 1) as f32;
            let x = (u - 0.5) * 1160.0;
            let y = (v - 0.5) * 580.0 - 15.0;

            let c0 = Color::hsl(u * 290.0 + v * 70.0, 0.82, 0.52);
            let c1 = Color::hsl((u * 290.0 + v * 70.0 + 45.0) % 360.0, 0.88, 0.68);
            let mat = match idx % 4 {
                0 => SdfMaterial2d::rect(Vec2::new(18.0, 14.0))
                    .with_corner_radius(4.0)
                    .with_colors(c0, c1)
                    .with_border(1.5, Color::srgba(1.0, 1.0, 1.0, 0.45)),
                1 => SdfMaterial2d::disc(8.5)
                    .with_colors(c0, c1)
                    .with_radial_gradient(),
                2 => SdfMaterial2d::polygon(6, 9.5)
                    .with_colors(c0, c1)
                    .with_rim(2.5),
                _ => SdfMaterial2d::star(5, 10.5, 4.8)
                    .with_colors(c0, c1),
            };
            let rot = ((col * 7 + row * 11) as f32 * 0.13) % TAU;
            let z = idx as f32 * 0.001;
            recorder.push(&mat, Vec2::new(x, y), z, rot);
        }
    }

    recorder.spawn(&mut commands, &mut meshes);
}
