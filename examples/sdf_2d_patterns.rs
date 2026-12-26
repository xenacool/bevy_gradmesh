//! 2D SDF screen-space widths, dashed curves/polygons, 2D hatching, and path_ops arcs/dashes.
//!
//! Run with: `cargo run --example sdf_2d_patterns`

mod common;

use std::f32::consts::FRAC_PI_4;

use bevy::mesh::Mesh2d;
use bevy::prelude::*;
use bevy::render::RenderPlugin;
use bevy::sprite_render::MeshMaterial2d;
use bevy_gradmesh::path_ops::{
    FillRule, LineCap, LineJoin, Path2d, StrokeOptions, expand_stroke, normalize_path,
    stroke_to_mesh,
};
use bevy_gradmesh::{
    Dash2d, DashSnap, GradMeshMaterial2d, GradMeshPlugin, SdfHatch, SdfMaterial2d,
    Shape, ShapeDetail, Style, unit_quad,
};
use common::screenshot::AutoScreenshotPlugin;

/// Run this example. Called by the WASM runner.
pub fn run(app: &mut App) {
    app.add_plugins(
        DefaultPlugins
            .set(WindowPlugin {
                primary_window: Some(Window {
                    title: "BevyGradmesh 2D SDF Patterns & Path Arcs".into(),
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
        AutoScreenshotPlugin::new("screenshot_sdf_2d_patterns.png")
            .with_title("2D SDF Patterns, Hatching & Path Arcs")
            .with_description(
                "Screen-space px SDFs, dashed segments/curves/polygons, 2D stripes/hatch, ArcTo & direct stroke meshes",
            ),
    )
    .insert_resource(ClearColor(Color::srgb(0.07, 0.08, 0.11)))
    .add_systems(Startup, setup);
}

fn main() {
    let mut app = App::new();
    run(&mut app);
    app.run();
}

const PANELS: [(Vec2, &str); 6] = [
    (Vec2::new(-390.0, 155.0), "Screen-Space (px) SDF Widths"),
    (Vec2::new(0.0, 155.0), "Dashed Segment, Bezier & Polygon"),
    (Vec2::new(390.0, 155.0), "2D Stripes, Noise & SDF Hatch"),
    (Vec2::new(-390.0, -175.0), "PathSegment::ArcTo & Bulge"),
    (Vec2::new(0.0, -175.0), "Dashed expand_stroke (Polygon2d)"),
    (Vec2::new(390.0, -175.0), "Direct stroke_to_mesh"),
];

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut sdf_mats: ResMut<Assets<SdfMaterial2d>>,
    mut mesh_mats: ResMut<Assets<GradMeshMaterial2d>>,
) {
    commands.spawn((Camera2d, Msaa::Off));
    let quad = meshes.add(unit_quad());

    let mut spawn_sdf = |commands: &mut Commands, mat: SdfMaterial2d, pos: Vec2, z: f32| {
        let scale = mat.quad_scale();
        let h = sdf_mats.add(mat);
        commands.spawn((
            Mesh2d(quad.clone()),
            MeshMaterial2d(h),
            Transform::from_translation(pos.extend(z)).with_scale(scale),
        ));
    };

    // 1. Screen-space px border, rim, and dash widths (#42).
    spawn_sdf(
        &mut commands,
        SdfMaterial2d::rect(Vec2::new(150.0, 95.0))
            .with_corner_radius(16.0)
            .with_colors(Color::srgb(0.14, 0.24, 0.42), Color::srgb(0.24, 0.48, 0.78))
            .with_screen_border(3.0, Color::srgb(0.65, 0.95, 1.0)),
        PANELS[0].0 + Vec2::new(-45.0, 15.0),
        0.0,
    );
    spawn_sdf(
        &mut commands,
        SdfMaterial2d::disc(54.0)
            .with_color(Color::srgb(1.0, 0.78, 0.3))
            .with_screen_rim(3.0)
            .with_dash(Dash2d::by_screen_px(10.0, 6.0)),
        PANELS[0].0 + Vec2::new(65.0, -20.0),
        0.2,
    );

    // 2. Dashed Segment, QuadraticBezier, and ArbitraryPolygon (#43).
    spawn_sdf(
        &mut commands,
        SdfMaterial2d::segment(Vec2::new(-110.0, 55.0), Vec2::new(110.0, 75.0), 4.0)
            .with_colors(Color::srgb(0.98, 0.4, 0.35), Color::srgb(1.0, 0.85, 0.35))
            .with_dash(Dash2d::by_length(16.0, 10.0).with_snap(DashSnap::EndToEnd)),
        PANELS[1].0 + Vec2::new(0.0, 65.0),
        0.1,
    );
    spawn_sdf(
        &mut commands,
        SdfMaterial2d::quadratic_bezier(
            Vec2::new(-110.0, -5.0),
            Vec2::new(0.0, 60.0),
            Vec2::new(110.0, -10.0),
            4.5,
        )
        .with_colors(Color::srgb(0.25, 0.85, 0.92), Color::srgb(0.45, 0.45, 1.0))
        .with_dash(Dash2d::by_length(14.0, 8.0).with_snap(DashSnap::EndToEnd)),
        PANELS[1].0 + Vec2::new(0.0, 10.0),
        0.2,
    );
    if let Ok(poly_sdf) = SdfMaterial2d::polygon_from_points(&[
        Vec2::new(-90.0, -35.0),
        Vec2::new(0.0, -50.0),
        Vec2::new(90.0, -25.0),
        Vec2::new(65.0, 20.0),
        Vec2::new(-65.0, 15.0),
    ]) {
        spawn_sdf(
            &mut commands,
            poly_sdf
                .with_color(Color::srgb(0.55, 0.96, 0.62))
                .with_rim(5.0)
                .with_dash(Dash2d::by_length(16.0, 10.0).with_snap(DashSnap::Tiling)),
            PANELS[1].0 + Vec2::new(0.0, -55.0),
            0.3,
        );
    }

    // 3. Procedural 2D Stripes + Noise in GradMeshMaterial2d & SdfHatch (#44).
    let hatched_mesh = meshes.add(Shape::disc(56.0, ShapeDetail::High).build_2d());
    let striped_mat = mesh_mats.add(
        Style::dual_directional(
            Color::srgb(0.92, 0.35, 0.42),
            Color::srgb(1.0, 0.78, 0.35),
            Vec3::Y,
        )
        .with_stripes(Vec3::new(1.0, 1.0, 0.0), 10.0, 0.45)
        .with_noise(18.0, 0.12)
        .build_2d(),
    );
    commands.spawn((
        Mesh2d(hatched_mesh),
        MeshMaterial2d(striped_mat),
        Transform::from_translation((PANELS[2].0 + Vec2::new(-65.0, 0.0)).extend(0.0)),
    ));
    spawn_sdf(
        &mut commands,
        SdfMaterial2d::rect(Vec2::new(115.0, 105.0))
            .with_corner_radius(14.0)
            .with_color(Color::srgb(0.16, 0.28, 0.42))
            .with_border(2.5, Color::srgb(0.55, 0.88, 1.0))
            .with_hatch(
                SdfHatch::new(FRAC_PI_4, 14.0, 2.0, Color::srgba(0.55, 0.92, 1.0, 0.75))
                    .with_cross(true),
            ),
        PANELS[2].0 + Vec2::new(65.0, 0.0),
        0.1,
    );

    // 4. PathSegment::ArcTo & arc_from_bulge (#46).
    let mut slot = Path2d::new();
    slot.move_to(Vec2::new(-75.0, -45.0))
        .line_to(Vec2::new(75.0, -45.0))
        .arc_from_bulge(Vec2::new(75.0, 45.0), 1.0)
        .line_to(Vec2::new(-75.0, 45.0))
        .arc_to(Vec2::new(35.0, 45.0), 0.0, false, true, Vec2::new(-75.0, -45.0))
        .close();
    let slot_mat = mesh_mats.add(
        Style::dual_directional(
            Color::srgb(0.22, 0.55, 0.98),
            Color::srgb(0.45, 0.95, 0.88),
            Vec3::new(0.6, 0.8, 0.0).normalize(),
        )
        .build_2d(),
    );
    for poly in normalize_path(&slot, FillRule::NonZero, 0.5).unwrap() {
        let m = meshes.add(poly.to_shape(ShapeDetail::Low).build_2d());
        commands.spawn((
            Mesh2d(m),
            MeshMaterial2d(slot_mat.clone()),
            Transform::from_translation(PANELS[3].0.extend(0.0)),
        ));
    }

    // 5. Dashed expand_stroke (#43).
    let mut wave = Path2d::new();
    wave.move_to(Vec2::new(-115.0, -25.0))
        .cubic_to(
            Vec2::new(-45.0, 65.0),
            Vec2::new(45.0, -65.0),
            Vec2::new(115.0, 25.0),
        );
    let dash_mat = mesh_mats.add(
        Style::dual_directional(
            Color::srgb(0.95, 0.32, 0.55),
            Color::srgb(1.0, 0.72, 0.35),
            Vec3::X,
        )
        .build_2d(),
    );
    let dashed_polys = expand_stroke(
        &wave,
        StrokeOptions::new(14.0)
            .with_caps(LineCap::Round)
            .with_join(LineJoin::Round)
            .with_tolerance(0.5)
            .with_dash_array([28.0, 18.0]),
    )
    .unwrap();
    for poly in dashed_polys {
        let m = meshes.add(poly.to_shape(ShapeDetail::Low).build_2d());
        commands.spawn((
            Mesh2d(m),
            MeshMaterial2d(dash_mat.clone()),
            Transform::from_translation(PANELS[4].0.extend(0.0)),
        ));
    }

    // 6. Direct stroke_to_mesh (#46).
    let mut loop_path = Path2d::new();
    loop_path
        .move_to(Vec2::new(-85.0, -45.0))
        .line_to(Vec2::new(0.0, 55.0))
        .line_to(Vec2::new(85.0, -45.0))
        .close();
    let direct_mesh = stroke_to_mesh(
        &loop_path,
        &StrokeOptions::new(14.0)
            .with_caps(LineCap::Round)
            .with_join(LineJoin::Miter(4.0))
            .with_tolerance(0.4)
            .with_dash_array([24.0, 12.0]),
    )
    .unwrap();
    let direct_mat = mesh_mats.add(
        Style::dual_directional(
            Color::srgb(0.45, 0.92, 0.55),
            Color::srgb(0.25, 0.65, 0.98),
            Vec3::Y,
        )
        .build_2d(),
    );
    commands.spawn((
        Mesh2d(meshes.add(direct_mesh)),
        MeshMaterial2d(direct_mat),
        Transform::from_translation(PANELS[5].0.extend(0.0)),
    ));

    // Panel labels.
    for (center, title) in PANELS {
        let left = 640.0 + center.x - 145.0;
        let top = 360.0 - center.y - 135.0;
        commands.spawn((
            Text::new(title),
            TextFont {
                font_size: FontSize::Px(15.0),
                ..default()
            },
            TextColor(Color::srgb(0.86, 0.89, 0.95)),
            Node {
                position_type: PositionType::Absolute,
                left: Val::Px(left),
                top: Val::Px(top),
                ..default()
            },
        ));
    }
}
