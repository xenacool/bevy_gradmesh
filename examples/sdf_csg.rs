//! 2D SDF borders, analytic Segment/QuadraticBezier strokes, smooth-boolean CSG, and ramps.
//!
//! Runs with `--no-default-features` (no PBR required).
//! Run with: `cargo run --example sdf_csg`

mod common;

use bevy::prelude::*;
use bevy::render::RenderPlugin;
use bevy::sprite_render::MeshMaterial2d;
use bevy_gradmesh::{
    GradMeshPlugin, MixSpace, SdfCsgOp, SdfCsgPrimitive, SdfMaterial2d, unit_quad,
};
use common::screenshot::AutoScreenshotPlugin;

/// Run this example. Called by the WASM runner.
pub fn run(app: &mut App) {
    app.add_plugins(
        DefaultPlugins
            .set(WindowPlugin {
                primary_window: Some(Window {
                    title: "BevyGradmesh SDF CSG, Curves & Borders".into(),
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
        AutoScreenshotPlugin::new("screenshot_sdf_csg.png")
            .animation(3.0)
            .with_title("SDF2D Borders, Curves & Smooth CSG")
            .with_description(
                "Single-pass fill+border, Kubelka-Munk ramp, Segment/QuadraticBezier, SmoothUnion & Subtract",
            ),
    )
    .insert_resource(ClearColor(Color::srgb(0.09, 0.1, 0.13)))
    .add_systems(Startup, setup)
    .add_systems(Update, animate);
}

fn main() {
    let mut app = App::new();
    run(&mut app);
    app.run();
}

#[derive(Component)]
enum AnimatedSdf {
    BorderCard,
    BezierStroke,
    SmoothMetaballs,
    SubtractCutout,
}

fn label(commands: &mut Commands, text: &str, left: f32, top: f32) {
    commands.spawn((
        Text::new(text.to_string()),
        TextFont {
            font_size: FontSize::Px(15.0),
            ..default()
        },
        TextColor(Color::srgb(0.88, 0.92, 0.98)),
        Node {
            position_type: PositionType::Absolute,
            left: Val::Px(left),
            top: Val::Px(top),
            ..default()
        },
    ));
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<SdfMaterial2d>>,
) {
    commands.spawn((Camera2d, Msaa::Off));
    let quad = meshes.add(unit_quad());

    // 1. Top-left: Single-pass fill + border + 4-stop Kubelka-Munk ramp
    let card = SdfMaterial2d::rect(Vec2::new(260.0, 140.0))
        .with_corner_radius(22.0)
        .with_mix_space(MixSpace::KubelkaMunk)
        .with_color_ramp(&[
            (0.0, Color::srgb(0.08, 0.25, 0.92)),
            (0.5, Color::srgb(0.95, 0.88, 0.15)),
            (1.0, Color::srgb(0.92, 0.22, 0.25)),
        ])
        .with_gradient_direction(Vec2::X)
        .with_border(8.0, Color::srgb(0.98, 0.97, 0.92));
    commands.spawn((
        Mesh2d(quad.clone()),
        MeshMaterial2d(materials.add(card.clone())),
        Transform::from_xyz(-280.0, 125.0, 0.0).with_scale(card.quad_scale()),
        AnimatedSdf::BorderCard,
    ));
    label(&mut commands, "with_border + 3-stop Kubelka-Munk ramp", 190.0, 118.0);

    // 2. Top-right: Analytic Segment + animated QuadraticBezier stroke
    let seg = SdfMaterial2d::segment(Vec2::new(-110.0, -45.0), Vec2::new(110.0, -45.0), 10.0)
        .with_colors(Color::srgb(0.25, 0.8, 0.95), Color::srgb(0.6, 0.95, 0.7))
        .with_gradient_direction(Vec2::X);
    commands.spawn((
        Mesh2d(quad.clone()),
        MeshMaterial2d(materials.add(seg.clone())),
        Transform::from_xyz(280.0, 100.0, 0.0).with_scale(seg.quad_scale()),
    ));
    let bez = SdfMaterial2d::quadratic_bezier(
        Vec2::new(-115.0, -10.0),
        Vec2::new(0.0, 85.0),
        Vec2::new(115.0, -10.0),
        12.0,
    )
    .with_colors(Color::srgb(1.0, 0.45, 0.35), Color::srgb(1.0, 0.88, 0.28))
    .with_gradient_direction(Vec2::X);
    commands.spawn((
        Mesh2d(quad.clone()),
        MeshMaterial2d(materials.add(bez.clone())),
        Transform::from_xyz(280.0, 145.0, 1.0).with_scale(bez.quad_scale()),
        AnimatedSdf::BezierStroke,
    ));
    label(&mut commands, "SdfMaterial2d::segment & quadratic_bezier", 755.0, 118.0);

    // 3. Bottom-left: SmoothUnion CSG metaballs
    let meta = build_metaballs(0.0);
    commands.spawn((
        Mesh2d(quad.clone()),
        MeshMaterial2d(materials.add(meta.clone())),
        Transform::from_xyz(-280.0, -145.0, 0.0).with_scale(meta.quad_scale()),
        AnimatedSdf::SmoothMetaballs,
    ));
    label(&mut commands, "SdfMaterial2d::csg (SmoothUnion)", 225.0, 395.0);

    // 4. Bottom-right: CSG Subtract cutout with single-pass border
    let cut = build_subtract(0.0);
    commands.spawn((
        Mesh2d(quad),
        MeshMaterial2d(materials.add(cut.clone())),
        Transform::from_xyz(280.0, -145.0, 0.0).with_scale(cut.quad_scale()),
        AnimatedSdf::SubtractCutout,
    ));
    label(&mut commands, "SdfMaterial2d::csg (Subtract + border)", 760.0, 395.0);
}

fn build_metaballs(phase: f32) -> SdfMaterial2d {
    let sep = 42.0 + 38.0 * phase.sin();
    SdfMaterial2d::csg(&[
        (
            SdfCsgOp::Union,
            SdfCsgPrimitive::Circle {
                center: Vec2::new(-sep, 0.0),
                radius: 46.0,
            },
        ),
        (
            SdfCsgOp::SmoothUnion(34.0),
            SdfCsgPrimitive::Circle {
                center: Vec2::new(sep, 0.0),
                radius: 46.0,
            },
        ),
        (
            SdfCsgOp::SmoothUnion(24.0),
            SdfCsgPrimitive::Circle {
                center: Vec2::new(0.0, 26.0 * (phase * 2.0).cos()),
                radius: 30.0,
            },
        ),
    ])
    .with_colors(Color::srgb(0.25, 0.3, 0.95), Color::srgb(0.25, 0.95, 0.78))
    .with_radial_gradient()
}

fn build_subtract(phase: f32) -> SdfMaterial2d {
    let hole = Vec2::new(56.0 * phase.cos(), 24.0 * (phase * 2.0).sin());
    SdfMaterial2d::csg(&[
        (
            SdfCsgOp::Union,
            SdfCsgPrimitive::Rect {
                center: Vec2::ZERO,
                size: Vec2::new(230.0, 125.0),
                corner_radius: 20.0,
            },
        ),
        (
            SdfCsgOp::Subtract,
            SdfCsgPrimitive::Circle {
                center: hole,
                radius: 40.0,
            },
        ),
    ])
    .with_colors(Color::srgb(0.55, 0.28, 0.88), Color::srgb(0.98, 0.52, 0.74))
    .with_gradient_direction(Vec2::new(1.0, 1.0))
    .with_border(5.0, Color::srgb(0.98, 0.94, 0.85))
}

fn animate(
    time: Res<Time>,
    mut materials: ResMut<Assets<SdfMaterial2d>>,
    mut query: Query<(&AnimatedSdf, &MeshMaterial2d<SdfMaterial2d>, &mut Transform)>,
) {
    let t = time.elapsed_secs() * std::f32::consts::TAU / 3.0;
    for (kind, handle, mut tf) in &mut query {
        let Some(mut mat) = materials.get_mut(&handle.0) else {
            continue;
        };
        match kind {
            AnimatedSdf::BorderCard => {
                let w = 4.0 + 10.0 * (0.5 + 0.5 * t.sin());
                mat.uniform.params.z = w;
            }
            AnimatedSdf::BezierStroke => {
                let next = SdfMaterial2d::quadratic_bezier(
                    Vec2::new(-115.0, -10.0),
                    Vec2::new(45.0 * t.sin(), 85.0 * t.cos()),
                    Vec2::new(115.0, -10.0),
                    12.0,
                )
                .with_colors(Color::srgb(1.0, 0.45, 0.35), Color::srgb(1.0, 0.88, 0.28))
                .with_gradient_direction(Vec2::X);
                tf.scale = next.quad_scale();
                *mat = next;
            }
            AnimatedSdf::SmoothMetaballs => {
                let next = build_metaballs(t);
                tf.scale = next.quad_scale();
                *mat = next;
            }
            AnimatedSdf::SubtractCutout => {
                let next = build_subtract(t);
                tf.scale = next.quad_scale();
                *mat = next;
            }
        }
    }
}
