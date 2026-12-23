//! 2D stroke expansion and polygon offsetting showcase.
//!
//! Top row: `expand_stroke` on open cubic Bezier caps (`Butt`, `Round`, `Square`),
//! sharp zigzag joins (`Bevel`, `Miter`, `Round`), and a closed cubic Bezier loop
//! expanded into a holed ring mesh.
//!
//! Bottom row: `offset_polygons` showing concentric outward inflation, inward
//! deflation with clean pinch-off splitting, and offsetting a holed polygon.
//!
//! Run with: `cargo run --example path_stroke_offset`

mod common;

use std::f32::consts::TAU;

use bevy::mesh::Mesh2d;
use bevy::prelude::*;
use bevy::render::RenderPlugin;
use bevy::sprite_render::MeshMaterial2d;
use bevy_gradmesh::path_ops::{
    FillRule, LineCap, LineJoin, OffsetOptions, Path2d, Polygon2d, StrokeOptions, expand_stroke,
    normalize_path, offset_polygons,
};
use bevy_gradmesh::{GradMeshMaterial2d, GradMeshPlugin, ShapeDetail, Style};
use common::screenshot::AutoScreenshotPlugin;

/// Run this example. Called by the WASM runner.
pub fn run(app: &mut App) {
    app.add_plugins(
        DefaultPlugins
            .set(WindowPlugin {
                primary_window: Some(Window {
                    title: "BevyGradmesh 2D Stroke Expansion & Offsetting".into(),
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
        AutoScreenshotPlugin::new("screenshot_path_stroke_offset.png")
            .with_title("2D Stroke Expansion & Offsetting")
            .with_description(
                "expand_stroke caps/joins/closed rings and offset_polygons inflate/deflate/holes",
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
    (Vec2::new(-390.0, 155.0), "Stroke Caps: Butt / Round / Square"),
    (Vec2::new(0.0, 155.0), "Stroke Joins: Bevel / Miter / Round"),
    (Vec2::new(390.0, 155.0), "Closed Bezier Expand Stroke"),
    (Vec2::new(-390.0, -175.0), "Concentric Inflate (+delta)"),
    (Vec2::new(0.0, -175.0), "Deflate Pinch-Off (-delta)"),
    (Vec2::new(390.0, -175.0), "Holed Polygon Inflate & Deflate"),
];

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<GradMeshMaterial2d>>,
) {
    commands.spawn((Camera2d, Msaa::Off));

    let mut make_mat = |c0: Color, c1: Color| {
        materials.add(
            Style::dual_directional(c0, c1, Vec3::new(0.5, 0.85, 0.0).normalize()).build_2d(),
        )
    };

    let m_coral = make_mat(Color::srgb(0.92, 0.28, 0.36), Color::srgb(1.0, 0.68, 0.42));
    let m_teal = make_mat(Color::srgb(0.14, 0.65, 0.68), Color::srgb(0.45, 0.96, 0.82));
    let m_blue = make_mat(Color::srgb(0.24, 0.45, 0.98), Color::srgb(0.45, 0.82, 1.0));
    let m_gold = make_mat(Color::srgb(0.95, 0.62, 0.14), Color::srgb(1.0, 0.92, 0.42));
    let m_violet = make_mat(Color::srgb(0.52, 0.24, 0.92), Color::srgb(0.96, 0.48, 0.86));
    let m_slate = make_mat(Color::srgb(0.18, 0.22, 0.30), Color::srgb(0.28, 0.34, 0.44));

    let mut spawn_polys = |polys: &[Polygon2d], origin: Vec2, z: f32, mat: &Handle<GradMeshMaterial2d>| {
        for poly in polys {
            let mesh = meshes.add(poly.to_shape(ShapeDetail::Low).build_2d());
            commands.spawn((
                Mesh2d(mesh),
                MeshMaterial2d(mat.clone()),
                Transform::from_translation(origin.extend(z)),
            ));
        }
    };

    // 1. Open cubic Bezier S-curve with Butt, Round, and Square caps.
    for (i, (cap, mat)) in [
        (LineCap::Butt, &m_coral),
        (LineCap::Round, &m_teal),
        (LineCap::Square, &m_blue),
    ]
    .into_iter()
    .enumerate()
    {
        let y_off = 65.0 - i as f32 * 65.0;
        let mut s_curve = Path2d::new();
        s_curve
            .move_to(Vec2::new(-110.0, y_off - 14.0))
            .cubic_to(
                Vec2::new(-35.0, y_off + 38.0),
                Vec2::new(35.0, y_off - 38.0),
                Vec2::new(110.0, y_off + 14.0),
            );
        let stroked = expand_stroke(
            &s_curve,
            StrokeOptions::new(22.0)
                .with_caps(cap)
                .with_join(LineJoin::Round)
                .with_tolerance(0.4),
        )
        .unwrap();
        spawn_polys(&stroked, PANELS[0].0, i as f32 * 0.1, mat);
    }

    // 2. Sharp zigzag comparing Bevel, Miter(4.0), and Round joins.
    for (i, (join, mat)) in [
        (LineJoin::Bevel, &m_coral),
        (LineJoin::Miter(4.0), &m_gold),
        (LineJoin::Round, &m_teal),
    ]
    .into_iter()
    .enumerate()
    {
        let y_off = 68.0 - i as f32 * 68.0;
        let zig = Path2d::from_points(
            &[
                Vec2::new(-115.0, y_off - 22.0),
                Vec2::new(-55.0, y_off + 24.0),
                Vec2::new(0.0, y_off - 22.0),
                Vec2::new(55.0, y_off + 24.0),
                Vec2::new(115.0, y_off - 22.0),
            ],
            false,
        );
        let stroked = expand_stroke(
            &zig,
            StrokeOptions::new(18.0)
                .with_caps(LineCap::Butt)
                .with_join(join)
                .with_tolerance(0.4),
        )
        .unwrap();
        spawn_polys(&stroked, PANELS[1].0, i as f32 * 0.1, mat);
    }

    // 3. Closed cubic Bezier trefoil expanded into a watertight holed ring.
    let mut trefoil = Path2d::new();
    let n = 6;
    let pts: Vec<Vec2> = (0..n)
        .map(|i| {
            let a = TAU * (i as f32) / (n as f32);
            let r = if i % 2 == 0 { 95.0 } else { 52.0 };
            Vec2::new(a.cos(), a.sin()) * r
        })
        .collect();
    trefoil.move_to(pts[0]);
    for i in 0..n {
        let p0 = pts[i];
        let p3 = pts[(i + 1) % n];
        let prev = pts[(i + n - 1) % n];
        let next = pts[(i + 2) % n];
        trefoil.cubic_to(p0 + (p3 - prev) * 0.25, p3 - (next - p0) * 0.25, p3);
    }
    trefoil.close();
    let fill = normalize_path(&trefoil, FillRule::NonZero, 0.5).unwrap();
    let ring = expand_stroke(
        &trefoil,
        StrokeOptions::new(20.0)
            .with_join(LineJoin::Round)
            .with_tolerance(0.5),
    )
    .unwrap();
    spawn_polys(&fill, PANELS[2].0, 0.0, &m_slate);
    spawn_polys(&ring, PANELS[2].0, 0.2, &m_violet);

    // 4. Concentric outward inflation (+delta) around a 5-point star.
    let star_outer: Vec<Vec2> = (0..10)
        .map(|i| {
            let a = TAU * (i as f32) / 10.0 - std::f32::consts::FRAC_PI_2;
            let r = if i % 2 == 0 { 62.0 } else { 28.0 };
            Vec2::new(a.cos(), a.sin()) * r
        })
        .collect();
    let star = vec![Polygon2d::new(star_outer)];
    let ring_outer = offset_polygons(&star, 36.0, OffsetOptions::new(LineJoin::Round).with_tolerance(0.5)).unwrap();
    let ring_mid = offset_polygons(&star, 18.0, OffsetOptions::new(LineJoin::Round).with_tolerance(0.5)).unwrap();
    spawn_polys(&ring_outer, PANELS[3].0, 0.0, &m_blue);
    spawn_polys(&ring_mid, PANELS[3].0, 0.1, &m_teal);
    spawn_polys(&star, PANELS[3].0, 0.2, &m_gold);

    // 5. Dumbbell inward deflation (-delta) pinching cleanly into two separate islands.
    let dumbbell = vec![Polygon2d::new(vec![
        Vec2::new(-115.0, -58.0),
        Vec2::new(-32.0, -58.0),
        Vec2::new(-22.0, -16.0),
        Vec2::new(22.0, -16.0),
        Vec2::new(32.0, -58.0),
        Vec2::new(115.0, -58.0),
        Vec2::new(115.0, 58.0),
        Vec2::new(32.0, 58.0),
        Vec2::new(22.0, 16.0),
        Vec2::new(-22.0, 16.0),
        Vec2::new(-32.0, 58.0),
        Vec2::new(-115.0, 58.0),
    ])];
    let inset_1 = offset_polygons(&dumbbell, -12.0, OffsetOptions::new(LineJoin::Round).with_tolerance(0.4)).unwrap();
    let inset_2 = offset_polygons(&dumbbell, -24.0, OffsetOptions::new(LineJoin::Round).with_tolerance(0.4)).unwrap();
    spawn_polys(&dumbbell, PANELS[4].0, 0.0, &m_slate);
    spawn_polys(&inset_1, PANELS[4].0, 0.1, &m_coral);
    spawn_polys(&inset_2, PANELS[4].0, 0.2, &m_gold);

    // 6. Holed polygon inflated (+14) and deflated (-12).
    let frame = vec![Polygon2d::with_holes(
        vec![
            Vec2::new(-85.0, -70.0),
            Vec2::new(85.0, -70.0),
            Vec2::new(85.0, 70.0),
            Vec2::new(-85.0, 70.0),
        ],
        vec![vec![
            Vec2::new(-36.0, -28.0),
            Vec2::new(-36.0, 28.0),
            Vec2::new(36.0, 28.0),
            Vec2::new(36.0, -28.0),
        ]],
    )];
    let frame_out = offset_polygons(&frame, 18.0, OffsetOptions::new(LineJoin::Round).with_tolerance(0.4)).unwrap();
    let frame_in = offset_polygons(&frame, -11.0, OffsetOptions::new(LineJoin::Miter(4.0)).with_tolerance(0.4)).unwrap();
    spawn_polys(&frame_out, PANELS[5].0, 0.0, &m_blue);
    spawn_polys(&frame, PANELS[5].0, 0.1, &m_slate);
    spawn_polys(&frame_in, PANELS[5].0, 0.2, &m_teal);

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
