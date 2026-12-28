//! Dynamic 2D GPU-instanced SDF batching: hide/show (`N -> 0 -> N`), live instance
//! updates, and despawn/respawn cycles through transient `Transparent2d` phase items.
//!
//! Runs without PBR (`cargo run --example instanced_2d_dynamic --no-default-features`).
//!
//! Run with: `cargo run --example instanced_2d_dynamic`

mod common;

use std::f32::consts::TAU;

use bevy::prelude::*;
use bevy::render::RenderPlugin;
use bevy_gradmesh::{
    GradMeshPlugin, InstancedSdf2dBatch, Sdf2dBatchRecorder, SdfMaterial2d, unit_quad,
};
use common::screenshot::AutoScreenshotPlugin;

/// Run this example. Called by the WASM runner.
pub fn run(app: &mut App) {
    app.add_plugins(
        DefaultPlugins
            .set(WindowPlugin {
                primary_window: Some(Window {
                    title: "BevyGradmesh Dynamic 2D Instanced SDF".into(),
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
        AutoScreenshotPlugin::new("screenshot_instanced_2d_dynamic.png")
            .animation(3.0)
            .with_title("Dynamic 2D Instanced SDF Batches")
            .with_description(
                "Transient Transparent2d cleanup across N -> 0 -> N count updates and despawn/respawn cycles",
            ),
    )
    .insert_resource(ClearColor(Color::srgb(0.06, 0.07, 0.10)))
    .add_systems(Startup, setup)
    .add_systems(Update, animate_2d_batches);
}

fn main() {
    let mut app = App::new();
    run(&mut app);
    app.run();
}

#[derive(Resource)]
struct SharedQuad(Handle<Mesh>);

#[derive(Component)]
struct PersistentWaveBatch;

#[derive(Component)]
struct ToggleZeroBatch;

#[derive(Component)]
struct EphemeralRingBatch;

fn build_wave_instances(t: f32) -> Vec<bevy_gradmesh::Sdf2dInstance> {
    let mut rec = Sdf2dBatchRecorder::new();
    let cols = 12;
    let rows = 8;
    for r in 0..rows {
        for c in 0..cols {
            let u = c as f32 / (cols - 1) as f32;
            let v = r as f32 / (rows - 1) as f32;
            let phase = (u * TAU + t * 2.5).sin();
            // Drop instances below threshold so the count shrinks and grows every frame
            if phase < -0.55 {
                continue;
            }
            let x = -490.0 + u * 300.0;
            let y = -180.0 + v * 320.0 + phase * 14.0;
            let hue = (190.0 + u * 90.0 + t * 40.0) % 360.0;
            let mat = SdfMaterial2d::rect(Vec2::new(16.0, 16.0))
                .with_corner_radius(5.0)
                .with_colors(Color::hsl(hue, 0.85, 0.55), Color::hsl((hue + 40.0) % 360.0, 0.9, 0.72));
            rec.push(&mat, Vec2::new(x, y), 1.0 + v * 0.1, t + u * 2.0);
        }
    }
    rec.build_batch(Handle::default()).instances
}

fn build_toggle_instances(t: f32) -> Vec<bevy_gradmesh::Sdf2dInstance> {
    // Hidden for a clean window each cycle to verify N -> 0 -> N cleanup
    if (1.2..1.75).contains(&(t % 3.0)) {
        return Vec::new();
    }
    let mut rec = Sdf2dBatchRecorder::new();
    let count = 24;
    for i in 0..count {
        let frac = i as f32 / count as f32;
        let angle = frac * TAU + t * 1.4;
        let radius = 85.0 + 45.0 * (angle * 3.0).sin();
        let pos = Vec2::new(angle.cos() * radius, -20.0 + angle.sin() * radius);
        let hue = (30.0 + frac * 120.0) % 360.0;
        let mat = SdfMaterial2d::star(5, 16.0, 7.2)
            .with_colors(Color::hsl(hue, 0.9, 0.56), Color::hsl((hue + 50.0) % 360.0, 0.95, 0.75));
        rec.push(&mat, pos, 2.0 + frac * 0.1, angle);
    }
    rec.build_batch(Handle::default()).instances
}

fn build_ring_batch(quad: Handle<Mesh>, t: f32) -> InstancedSdf2dBatch {
    let mut rec = Sdf2dBatchRecorder::new();
    let rings = 3;
    for ring in 0..rings {
        let count = 10 + ring * 6;
        let radius = 55.0 + ring as f32 * 45.0;
        let dir = if ring % 2 == 0 { 1.0 } else { -1.0 };
        for i in 0..count {
            let frac = i as f32 / count as f32;
            let angle = frac * TAU + dir * t * (1.2 + ring as f32 * 0.4);
            let pos = Vec2::new(360.0 + angle.cos() * radius, -20.0 + angle.sin() * radius);
            let hue = (280.0 + ring as f32 * 35.0 + frac * 60.0) % 360.0;
            let mat = if ring % 2 == 0 {
                SdfMaterial2d::disc(11.0)
                    .with_colors(Color::hsl(hue, 0.85, 0.55), Color::hsl((hue + 35.0) % 360.0, 0.9, 0.72))
                    .with_radial_gradient()
            } else {
                SdfMaterial2d::polygon(6, 12.0)
                    .with_colors(Color::hsl(hue, 0.85, 0.55), Color::hsl((hue + 35.0) % 360.0, 0.9, 0.72))
                    .with_rim(3.0)
            };
            rec.push(&mat, pos, 3.0 + frac * 0.1, angle);
        }
    }
    rec.build_batch(quad)
}

fn setup(mut commands: Commands, mut meshes: ResMut<Assets<Mesh>>) {
    commands.spawn((Camera2d, Msaa::Off));

    let quad = meshes.add(unit_quad());
    commands.insert_resource(SharedQuad(quad.clone()));

    commands.spawn((
        PersistentWaveBatch,
        InstancedSdf2dBatch {
            mesh: quad.clone(),
            instances: build_wave_instances(0.0),
            layers: default(),
            sort_z: 1.0,
            dirty: true,
        },
    ));

    commands.spawn((
        ToggleZeroBatch,
        InstancedSdf2dBatch {
            mesh: quad.clone(),
            instances: build_toggle_instances(0.0),
            layers: default(),
            sort_z: 2.0,
            dirty: true,
        },
    ));

    commands.spawn((EphemeralRingBatch, build_ring_batch(quad, 0.0)));
}

fn animate_2d_batches(
    time: Res<Time>,
    mut commands: Commands,
    quad: Res<SharedQuad>,
    mut wave_q: Query<&mut InstancedSdf2dBatch, (With<PersistentWaveBatch>, Without<ToggleZeroBatch>)>,
    mut toggle_q: Query<&mut InstancedSdf2dBatch, (With<ToggleZeroBatch>, Without<PersistentWaveBatch>)>,
    ephemeral_q: Query<Entity, With<EphemeralRingBatch>>,
) {
    let t = time.elapsed_secs();

    for mut batch in &mut wave_q {
        batch.instances = build_wave_instances(t);
        batch.dirty = true;
    }

    for mut batch in &mut toggle_q {
        batch.instances = build_toggle_instances(t);
        batch.dirty = true;
    }

    // Despawn and respawn the right-hand batch every frame (skipping a brief window)
    // to verify zero stale Transparent2d items accumulate across frames.
    for entity in &ephemeral_q {
        commands.entity(entity).despawn();
    }
    if !(2.1..2.55).contains(&(t % 3.0)) {
        commands.spawn((EphemeralRingBatch, build_ring_batch(quad.0.clone(), t)));
    }
}
