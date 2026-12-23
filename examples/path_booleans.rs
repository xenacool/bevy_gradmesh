//! 2D boolean path clipping on arbitrary cubic Bezier outlines.
//!
//! Animates two freeform Bezier loops sweeping across each other and renders all
//! five `BoolOp` results (`Union`, `Intersect`, `Subtract`, `Xor`, and `Divide`)
//! as editable `Polygon2d` meshes with `GradMeshMaterial2d`.
//!
//! Run with: `cargo run --example path_booleans`

mod common;

use std::f32::consts::TAU;

use bevy::mesh::Mesh2d;
use bevy::prelude::*;
use bevy::render::RenderPlugin;
use bevy::sprite_render::MeshMaterial2d;
use bevy_gradmesh::path_ops::{BoolOp, FillRule, Path2d, Polygon2d, boolean_paths};
use bevy_gradmesh::{BlendMode, GradMeshMaterial2d, GradMeshPlugin, ShapeDetail, Style};
use common::screenshot::AutoScreenshotPlugin;

/// Run this example. Called by the WASM runner.
pub fn run(app: &mut App) {
    app.add_plugins(
        DefaultPlugins
            .set(WindowPlugin {
                primary_window: Some(Window {
                    title: "BevyGradmesh 2D Path Booleans".into(),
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
        AutoScreenshotPlugin::new("screenshot_path_booleans.png")
            .animation(3.5)
            .with_title("2D Path Booleans")
            .with_description(
                "Animated cubic-Bezier Union, Intersect, Subtract, Xor, and Divide",
            ),
    )
    .insert_resource(ClearColor(Color::srgb(0.07, 0.08, 0.11)))
    .init_resource::<DynamicMeshes>()
    .add_systems(Startup, setup)
    .add_systems(Update, animate_booleans);
}

fn main() {
    let mut app = App::new();
    run(&mut app);
    app.run();
}

#[derive(Resource, Default)]
struct DynamicMeshes {
    entities: Vec<Entity>,
    mat_a: Handle<GradMeshMaterial2d>,
    mat_b: Handle<GradMeshMaterial2d>,
    mat_union: Handle<GradMeshMaterial2d>,
    mat_intersect: Handle<GradMeshMaterial2d>,
    mat_subtract: Handle<GradMeshMaterial2d>,
    mat_xor: Handle<GradMeshMaterial2d>,
    mat_divide: Vec<Handle<GradMeshMaterial2d>>,
}

const PANELS: [(Vec2, &str); 6] = [
    (Vec2::new(-390.0, 155.0), "Inputs (Bezier A & B)"),
    (Vec2::new(0.0, 155.0), "Union (A U B)"),
    (Vec2::new(390.0, 155.0), "Intersect (A n B)"),
    (Vec2::new(-390.0, -175.0), "Subtract (A \\ B)"),
    (Vec2::new(0.0, -175.0), "Xor (A ^ B)"),
    (Vec2::new(390.0, -175.0), "Divide (exploded pieces)"),
];

fn setup(
    mut commands: Commands,
    mut materials: ResMut<Assets<GradMeshMaterial2d>>,
    mut dyn_meshes: ResMut<DynamicMeshes>,
) {
    commands.spawn((Camera2d, Msaa::Off));

    let make_mat = |materials: &mut Assets<GradMeshMaterial2d>, c0: Color, c1: Color| {
        materials.add(
            Style::dual_directional(c0, c1, Vec3::new(0.6, 0.8, 0.0).normalize()).build_2d(),
        )
    };

    dyn_meshes.mat_a = materials.add(
        Style::dual_directional(
            Color::srgba(0.95, 0.35, 0.3, 0.72),
            Color::srgba(1.0, 0.72, 0.3, 0.72),
            Vec3::Y,
        )
        .with_blend_mode(BlendMode::Transparent)
        .build_2d(),
    );
    dyn_meshes.mat_b = materials.add(
        Style::dual_directional(
            Color::srgba(0.22, 0.55, 0.98, 0.72),
            Color::srgba(0.35, 0.92, 0.95, 0.72),
            Vec3::Y,
        )
        .with_blend_mode(BlendMode::Transparent)
        .build_2d(),
    );
    dyn_meshes.mat_union = make_mat(
        &mut materials,
        Color::srgb(0.12, 0.65, 0.62),
        Color::srgb(0.45, 0.96, 0.75),
    );
    dyn_meshes.mat_intersect = make_mat(
        &mut materials,
        Color::srgb(0.95, 0.52, 0.12),
        Color::srgb(1.0, 0.92, 0.35),
    );
    dyn_meshes.mat_subtract = make_mat(
        &mut materials,
        Color::srgb(0.88, 0.22, 0.42),
        Color::srgb(1.0, 0.62, 0.48),
    );
    dyn_meshes.mat_xor = make_mat(
        &mut materials,
        Color::srgb(0.48, 0.25, 0.92),
        Color::srgb(0.96, 0.42, 0.85),
    );
    dyn_meshes.mat_divide = vec![
        make_mat(
            &mut materials,
            Color::srgb(0.92, 0.32, 0.38),
            Color::srgb(1.0, 0.68, 0.45),
        ),
        make_mat(
            &mut materials,
            Color::srgb(0.95, 0.78, 0.22),
            Color::srgb(0.65, 0.95, 0.42),
        ),
        make_mat(
            &mut materials,
            Color::srgb(0.22, 0.62, 0.98),
            Color::srgb(0.45, 0.92, 0.95),
        ),
        make_mat(
            &mut materials,
            Color::srgb(0.68, 0.38, 0.95),
            Color::srgb(0.98, 0.55, 0.82),
        ),
    ];

    // Panel header labels in screen space (1280x720 centered).
    for (center, title) in PANELS {
        let left = 640.0 + center.x - 135.0;
        let top = 360.0 - center.y - 135.0;
        commands.spawn((
            Text::new(title),
            TextFont {
                font_size: FontSize::Px(16.0),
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

/// Smooth 4-lobe organic cubic Bezier loop centered at `center`.
fn organic_bezier_blob(center: Vec2, radius: f32, phase: f32) -> Path2d {
    let n = 6;
    let anchors: Vec<Vec2> = (0..n)
        .map(|i| {
            let a = TAU * (i as f32) / (n as f32) + phase;
            let r = radius * (1.0 + 0.24 * (3.0 * a).sin());
            center + Vec2::new(a.cos(), a.sin()) * r
        })
        .collect();

    let mut path = Path2d::new();
    path.move_to(anchors[0]);
    for i in 0..n {
        let p0 = anchors[i];
        let p3 = anchors[(i + 1) % n];
        let prev = anchors[(i + n - 1) % n];
        let next = anchors[(i + 2) % n];
        let t0 = (p3 - prev) * 0.22;
        let t1 = (next - p0) * 0.22;
        path.cubic_to(p0 + t0, p3 - t1, p3);
    }
    path.close();
    path
}

/// Smooth rounded-diamond cubic Bezier loop centered at `center`.
fn bezier_lens(center: Vec2, rx: f32, ry: f32, rot: f32) -> Path2d {
    let rot_m = Mat2::from_angle(rot);
    let pt = |x: f32, y: f32| center + rot_m * Vec2::new(x, y);
    let k = 0.58;
    let mut path = Path2d::new();
    path.move_to(pt(rx, 0.0))
        .cubic_to(pt(rx, ry * k), pt(rx * k, ry), pt(0.0, ry))
        .cubic_to(pt(-rx * k, ry), pt(-rx, ry * k), pt(-rx, 0.0))
        .cubic_to(pt(-rx, -ry * k), pt(-rx * k, -ry), pt(0.0, -ry))
        .cubic_to(pt(rx * k, -ry), pt(rx, -ry * k), pt(rx, 0.0))
        .close();
    path
}

/// Shoelace area-weighted centroid of a polygon (outer ring minus holes).
fn polygon_centroid(poly: &Polygon2d) -> Vec2 {
    fn ring_moment(ring: &[Vec2]) -> (f32, Vec2) {
        let n = ring.len();
        if n < 3 {
            return (0.0, Vec2::ZERO);
        }
        let mut area2 = 0.0_f32;
        let mut moment = Vec2::ZERO;
        for i in 0..n {
            let a = ring[i];
            let b = ring[(i + 1) % n];
            let cross = a.x * b.y - b.x * a.y;
            area2 += cross;
            moment += (a + b) * cross;
        }
        (area2, moment)
    }

    let (mut area2, mut moment) = ring_moment(&poly.outer);
    for hole in &poly.holes {
        let (ha, hm) = ring_moment(hole);
        area2 += ha;
        moment += hm;
    }
    if area2.abs() < 1e-6 {
        return Vec2::ZERO;
    }
    moment / (3.0 * area2)
}

/// Ray-cast point-in-polygon check for stable region coloring of `Divide` pieces.
fn ring_contains(ring: &[Vec2], p: Vec2) -> bool {
    let n = ring.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let a = ring[i];
        let b = ring[j];
        if ((a.y > p.y) != (b.y > p.y))
            && (p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x)
        {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn polys_contain(polys: &[Polygon2d], p: Vec2) -> bool {
    polys.iter().any(|poly| {
        ring_contains(&poly.outer, p) && !poly.holes.iter().any(|h| ring_contains(h, p))
    })
}

/// Picks a point strictly inside `poly` (preferring centroid, falling back to an inward edge nudge).
fn interior_sample(poly: &Polygon2d, centroid: Vec2) -> Vec2 {
    if polys_contain(std::slice::from_ref(poly), centroid) {
        return centroid;
    }
    let n = poly.outer.len();
    for i in 0..n {
        let a = poly.outer[i];
        let b = poly.outer[(i + 1) % n];
        let edge = b - a;
        let len = edge.length();
        if len > 1e-3 {
            let inward = Vec2::new(-edge.y, edge.x) / len;
            let p = (a + b) * 0.5 + inward * 0.5;
            if polys_contain(std::slice::from_ref(poly), p) {
                return p;
            }
        }
    }
    centroid
}

fn animate_booleans(
    mut commands: Commands,
    time: Res<Time>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut dyn_meshes: ResMut<DynamicMeshes>,
) {
    for entity in dyn_meshes.entities.drain(..) {
        commands.entity(entity).despawn();
    }

    let t = time.elapsed_secs();
    let sweep = (t * TAU / 3.5).sin();
    let offset_a = Vec2::new(-32.0 + 18.0 * sweep, 10.0 * (t * TAU / 3.5).cos());
    let offset_b = Vec2::new(34.0 - 20.0 * sweep, -8.0 * (t * TAU / 3.5).cos());

    let path_a = organic_bezier_blob(offset_a, 78.0, 0.25 * t);
    let path_b = bezier_lens(offset_b, 86.0, 62.0, -0.35 * t);
    let tol = 0.8;

    let mut spawned = Vec::new();
    let mut spawn_polys = |polys: &[Polygon2d],
                           panel_center: Vec2,
                           z: f32,
                           mat: &Handle<GradMeshMaterial2d>,
                           explode: f32| {
        for (idx, poly) in polys.iter().enumerate() {
            let nudge = if explode > 0.0 {
                let c = polygon_centroid(poly);
                c.normalize_or_zero() * explode
            } else {
                Vec2::ZERO
            };
            let handle = meshes.add(poly.to_shape(ShapeDetail::Low).build_2d());
            let e = commands
                .spawn((
                    Mesh2d(handle),
                    MeshMaterial2d(mat.clone()),
                    Transform::from_translation((panel_center + nudge).extend(z + idx as f32 * 0.01)),
                ))
                .id();
            spawned.push(e);
        }
    };

    // Panel 0: raw translucent Bezier inputs A and B.
    let norm_a = bevy_gradmesh::path_ops::normalize_path(&path_a, FillRule::NonZero, tol)
        .unwrap_or_default();
    let norm_b = bevy_gradmesh::path_ops::normalize_path(&path_b, FillRule::NonZero, tol)
        .unwrap_or_default();
    spawn_polys(&norm_a, PANELS[0].0, 0.0, &dyn_meshes.mat_a, 0.0);
    spawn_polys(&norm_b, PANELS[0].0, 0.2, &dyn_meshes.mat_b, 0.0);

    // Panels 1..4: Union, Intersect, Subtract, Xor.
    let ops = [
        (BoolOp::Union, PANELS[1].0, &dyn_meshes.mat_union),
        (BoolOp::Intersect, PANELS[2].0, &dyn_meshes.mat_intersect),
        (BoolOp::Subtract, PANELS[3].0, &dyn_meshes.mat_subtract),
        (BoolOp::Xor, PANELS[4].0, &dyn_meshes.mat_xor),
    ];
    for (op, center, mat) in ops {
        if let Ok(res) = boolean_paths(&path_a, &path_b, op, FillRule::NonZero, tol) {
            spawn_polys(&res, center, 0.0, mat, 0.0);
        }
    }

    // Panel 5: Divide with smooth radial explode and stable per-region coloring.
    if let Ok(pieces) = boolean_paths(&path_a, &path_b, BoolOp::Divide, FillRule::NonZero, tol) {
        for (idx, poly) in pieces.iter().enumerate() {
            let centroid = polygon_centroid(poly);
            let sample = interior_sample(poly, centroid);
            let in_a = polys_contain(&norm_a, sample);
            let in_b = polys_contain(&norm_b, sample);
            let color_idx = match (in_a, in_b) {
                (true, false) => 0,
                (true, true) => 1,
                (false, true) => 2,
                (false, false) => 3,
            };
            let mat = &dyn_meshes.mat_divide[color_idx];
            let nudge = centroid * 0.24;
            let handle = meshes.add(poly.to_shape(ShapeDetail::Low).build_2d());
            let e = commands
                .spawn((
                    Mesh2d(handle),
                    MeshMaterial2d(mat.clone()),
                    Transform::from_translation((PANELS[5].0 + nudge).extend(idx as f32 * 0.01)),
                ))
                .id();
            spawned.push(e);
        }
    }
    dyn_meshes.entities = spawned;
}
