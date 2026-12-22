//! Style showcase example - demonstrates all blend modes, color modes, and dash patterns.
//!
//! Uses the `Style` builder API to create materials, showcasing varied shapes
//! (spheres, discs, cuboids) against a backdrop plane.
//!
//! Run with: `cargo run --example styles`

mod common;

use bevy::prelude::*;
use bevy::render::RenderPlugin;
use bevy_gradmesh::{
    BlendMode, Dash, GradMeshMaterial, GradMeshPlugin, MixSpace, Shape, ShapeDetail, ShapeType,
    Style,
};
use common::screenshot::AutoScreenshotPlugin;


/// Run this example. Called by the WASM runner.
pub fn run(app: &mut App) {
    app
        .add_plugins(
            DefaultPlugins
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: "BevyGradmesh Style Showcase".into(),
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
            AutoScreenshotPlugin::new("screenshot_styles.png")
                .with_title("Style Showcase")
                .with_description("Blend modes, color modes, dash patterns, and material presets"),
        )
        .insert_resource(ClearColor(Color::srgb(0.15, 0.15, 0.18)))
        .add_systems(Startup, setup)
        .add_systems(
            PostUpdate,
            position_labels.after(bevy::transform::TransformSystems::Propagate),
        )
        ;
}

fn main() {
    let mut app = App::new();
    run(&mut app);
    app.run();
}

#[derive(Component)]
struct WorldLabel(Vec3);

/// Labels float this far above a shape's centre, clear of its top even when it is tilted.
const LABEL_LIFT: f32 = 1.15;
/// Wide enough that the longest label ("Dual Radial (OKLAB)") stays on one line.
const LABEL_WIDTH: f32 = 200.0;

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<bevy::render::mesh::Mesh>>,
    mut materials: ResMut<Assets<GradMeshMaterial>>,
) {
    // Camera - angled top-down view to see all rows clearly
    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(0.0, 12.0, 11.5).looking_at(Vec3::new(0.0, 0.4, 0.4), Vec3::Y),
    ));

    // Lighting
    commands.spawn((
        DirectionalLight {
            illuminance: 15_000.0,
            ..default()
        },
        Transform::from_xyz(5.0, 8.0, 5.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.insert_resource(GlobalAmbientLight {
        color: Color::srgb(0.6, 0.6, 0.7),
        brightness: 300.0,
        affects_lightmapped_meshes: false,
    });

    // Ground plane
    let backdrop = meshes.add(Plane3d::new(Vec3::Y, Vec2::splat(28.0)));
    commands.spawn((
        Mesh3d(backdrop),
        MeshMaterial3d(materials.add(Style::opaque(Color::srgb(0.17, 0.16, 0.22)).build())),
        Transform::from_translation(Vec3::new(0.0, -0.01, 0.0)),
    ));

    // Blend modes only show against something to blend with, so each of them sits on a slab
    // that is light on one half and dark on the other.
    let light_half = meshes.add(Cuboid::new(1.3, 0.04, 2.2));
    let light_mat = materials.add(Style::opaque(Color::srgb(0.92, 0.90, 0.84)).build());
    let dark_mat = materials.add(Style::opaque(Color::srgb(0.05, 0.05, 0.08)).build());

    // Pre-built meshes for varied shapes
    let sphere = meshes.add(Shape::sphere(0.55, ShapeDetail::High).build());
    let disc = meshes.add(Shape::disc(0.55, ShapeDetail::High).build());
    let cuboid = meshes.add(Shape::cuboid(Vec3::splat(0.8), 0.15, ShapeDetail::High).build());
    // Disc rims give chevrons a visible width to form their V-shape
    let disc_rim = meshes.add(Shape::disc_rim(0.65, 0.2, ShapeDetail::High).build());
    // Flat rectangle rim: dashes run along the perimeter and stay readable
    let rect_rim = meshes.add(Shape::rectangle_rim(Vec2::new(1.5, 1.1), 0.24, ShapeDetail::High).build());

    let row_spacing = 3.0;
    let col_spacing = 2.9;
    let origin_y = 0.6;

    let z0 = -row_spacing * 1.5;
    let z1 = -row_spacing * 0.5;
    let z2 = row_spacing * 0.5;
    let z3 = row_spacing * 1.5;

    for &x in &r2_blend_xs(col_spacing) {
        for (dx, mat) in [(-0.65, &light_mat), (0.65, &dark_mat)] {
            commands.spawn((
                Mesh3d(light_half.clone()),
                MeshMaterial3d(mat.clone()),
                Transform::from_translation(Vec3::new(x + dx, 0.02, z1)),
            ));
        }
    }
    // The Blush preset is transparent as well.
    for (dx, mat) in [(-0.65, &light_mat), (0.65, &dark_mat)] {
        commands.spawn((
            Mesh3d(light_half.clone()),
            MeshMaterial3d(mat.clone()),
            Transform::from_translation(Vec3::new(col_spacing * -0.5 + dx, 0.02, z3)),
        ));
    }

    // --- Row 1: Color Modes ---
    let r1_xs = [
        -col_spacing * 2.5,
        -col_spacing * 1.5,
        -col_spacing * 0.5,
        col_spacing * 0.5,
        col_spacing * 1.5,
        col_spacing * 2.5,
    ];

    // Single (opaque)
    add_shape(
        &mut commands,
        &mut materials,
        &sphere,
        Style::opaque(Color::srgb(0.98, 0.55, 0.62)),
        Vec3::new(r1_xs[0], origin_y, z0),
        "Single",
    );

    // Dual Directional
    add_shape(
        &mut commands,
        &mut materials,
        &sphere,
        Style::dual_directional(
            Color::srgb(0.1, 0.3, 0.95),
            Color::srgb(1.0, 0.85, 0.1),
            Vec3::Y,
        )
        .with_mix_space(MixSpace::Srgb),
        Vec3::new(r1_xs[1], origin_y, z0),
        "Dual Dir (sRGB)",
    );

    // Dual Directional (OKLAB is the default space)
    add_shape(
        &mut commands,
        &mut materials,
        &sphere,
        Style::dual_directional(
            Color::srgb(0.1, 0.3, 0.95),
            Color::srgb(1.0, 0.85, 0.1),
            Vec3::Y,
        ),
        Vec3::new(r1_xs[2], origin_y, z0),
        "Dual Dir (OKLAB)",
    );

    // Unlit diagonal directional gradient (verifies #11 diagonal + #14 unlit)
    add_shape(
        &mut commands,
        &mut materials,
        &sphere,
        Style::dual_directional(
            Color::srgb(0.1, 0.3, 0.95),
            Color::srgb(1.0, 0.85, 0.1),
            Vec3::new(1.0, -1.0, 0.0),
        )
        .with_unlit(true),
        Vec3::new(r1_xs[3], origin_y, z0),
        "Unlit Diagonal",
    );

    // Dual Radial
    add_shape(
        &mut commands,
        &mut materials,
        &disc,
        Style::dual_radial(Color::srgb(0.45, 0.3, 0.75), Color::srgb(1.0, 0.8, 0.9)),
        Vec3::new(r1_xs[4], origin_y, z0),
        "Radial (OKLAB)",
    );

    // Dual Radial OKLCH
    add_shape(
        &mut commands,
        &mut materials,
        &disc,
        Style::dual_radial(Color::srgb(0.45, 0.3, 0.75), Color::srgb(1.0, 0.8, 0.9))
            .with_mix_space(MixSpace::Oklch),
        Vec3::new(r1_xs[5], origin_y, z0),
        "Radial (OKLCH)",
    );

    // --- Row 2: Blend Modes ---
    let r2_xs = [
        -col_spacing * 2.5,
        -col_spacing * 1.5,
        -col_spacing * 0.5,
        col_spacing * 0.5,
        col_spacing * 1.5,
        col_spacing * 2.5,
    ];

    // Opaque
    add_shape(
        &mut commands,
        &mut materials,
        &cuboid,
        Style::opaque(Color::srgb(0.3, 0.8, 0.3)),
        Vec3::new(r2_xs[0], origin_y, z1),
        "Opaque",
    );

    // Transparent
    add_shape(
        &mut commands,
        &mut materials,
        &sphere,
        Style::transparent(Color::srgba(1.0, 0.4, 0.4, 0.4)),
        Vec3::new(r2_xs[1], origin_y, z1),
        "Transparent",
    );

    // Additive
    add_shape(
        &mut commands,
        &mut materials,
        &sphere,
        Style::opaque(Color::srgb(1.0, 0.9, 0.2)).with_blend_mode(BlendMode::Additive),
        Vec3::new(r2_xs[2], origin_y, z1),
        "Additive",
    );

    // Multiplicative
    add_shape(
        &mut commands,
        &mut materials,
        &cuboid,
        Style::multiplicative(Color::srgb(0.2, 0.4, 0.8)),
        Vec3::new(r2_xs[3], origin_y, z1),
        "Multiplicative",
    );

    // Screen
    add_shape(
        &mut commands,
        &mut materials,
        &sphere,
        Style::screen(Color::srgb(0.9, 0.3, 0.6)),
        Vec3::new(r2_xs[4], origin_y, z1),
        "Screen",
    );

    // Dither
    add_shape(
        &mut commands,
        &mut materials,
        &disc,
        Style::dither(Color::srgba(0.3, 0.9, 0.5, 0.5)),
        Vec3::new(r2_xs[5], origin_y, z1),
        "Dither",
    );

    // --- Row 3: Dash Patterns ---
    let r3_xs = r2_xs;

    // Normal dash on disc rim
    add_shape_tilted(
        &mut commands,
        &mut materials,
        &disc_rim,
        Style::opaque(Color::srgb(1.0, 0.8, 0.45))
            .with_shape_type(ShapeType::Disc)
            .with_dash(Dash::fixed(8, 0.35)),
        Vec3::new(r3_xs[0], origin_y, z2),
        "Dash Normal",
    );

    // Chevron dash on disc rim - V-shapes visible across rim width
    add_shape_tilted(
        &mut commands,
        &mut materials,
        &disc_rim,
        Style::opaque(Color::srgb(0.6, 0.82, 1.0))
            .with_shape_type(ShapeType::Disc)
            .with_dash(Dash::chevron(8, 0.35)),
        Vec3::new(r3_xs[1], origin_y, z2),
        "Dash Chevron",
    );

    // Rounded dash on disc rim
    add_shape_tilted(
        &mut commands,
        &mut materials,
        &disc_rim,
        Style::opaque(Color::srgb(1.0, 0.65, 0.8))
            .with_shape_type(ShapeType::Disc)
            .with_dash(Dash::rounded(8, 0.35)),
        Vec3::new(r3_xs[2], origin_y, z2),
        "Dash Rounded",
    );

    add_shape_tilted(
        &mut commands,
        &mut materials,
        &rect_rim,
        Style::opaque(Color::srgb(0.6, 0.93, 0.78))
            .with_shape_type(ShapeType::Rectangle)
            .with_dash(Dash::fixed(6, 0.4)),
        Vec3::new(r3_xs[3], origin_y, z2),
        "Rect Dash",
    );

    add_shape_tilted(
        &mut commands,
        &mut materials,
        &rect_rim,
        Style::opaque(Color::srgb(0.98, 0.9, 0.55))
            .with_shape_type(ShapeType::Rectangle)
            .with_dash(Dash::chevron(6, 0.4)),
        Vec3::new(r3_xs[4], origin_y, z2),
        "Rect Chevron",
    );

    add_shape_tilted(
        &mut commands,
        &mut materials,
        &rect_rim,
        Style::opaque(Color::srgb(0.75, 0.68, 0.98))
            .with_shape_type(ShapeType::Rectangle)
            .with_dash(Dash::rounded(6, 0.4)),
        Vec3::new(r3_xs[5], origin_y, z2),
        "Rect Rounded",
    );

    // --- Row 4: Material Presets ---
    let r4_xs = r2_xs;

    // Skin tone
    add_shape(
        &mut commands,
        &mut materials,
        &sphere,
        Style::dual_directional_up(Color::srgb(0.74, 0.62, 0.53), Color::srgb(0.96, 0.80, 0.69)),
        Vec3::new(r4_xs[0], origin_y, z3),
        "Skin",
    );

    // Hair
    add_shape(
        &mut commands,
        &mut materials,
        &sphere,
        Style::dual_directional_up(Color::srgb(0.30, 0.18, 0.10), Color::srgb(0.58, 0.38, 0.22)),
        Vec3::new(r4_xs[1], origin_y, z3),
        "Hair",
    );

    // Eye iris
    add_shape(
        &mut commands,
        &mut materials,
        &disc,
        Style::dual_radial(Color::srgb(0.1, 0.25, 0.5), Color::srgb(0.18, 0.38, 0.68)),
        Vec3::new(r4_xs[2], origin_y, z3),
        "Eye Iris",
    );

    // Blush
    add_shape(
        &mut commands,
        &mut materials,
        &sphere,
        Style::transparent(Color::srgba(1.0, 0.5, 0.5, 0.35)),
        Vec3::new(r4_xs[3], origin_y, z3),
        "Blush",
    );

    // Metal
    add_shape(
        &mut commands,
        &mut materials,
        &cuboid,
        Style::dual_directional_up(Color::srgb(0.3, 0.32, 0.35), Color::srgb(0.85, 0.87, 0.9)),
        Vec3::new(r4_xs[4], origin_y, z3),
        "Metal",
    );

    // Neon glow
    add_shape(
        &mut commands,
        &mut materials,
        &sphere,
        Style::dual_directional(
            Color::srgb(0.0, 0.8, 0.2),
            Color::srgb(0.3, 1.0, 0.5),
            Vec3::Y,
        ),
        Vec3::new(r4_xs[5], origin_y, z3),
        "Neon",
    );
}

/// X positions of the blend-mode row.
fn r2_blend_xs(col_spacing: f32) -> [f32; 6] {
    [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5].map(|k| col_spacing * k)
}

fn add_shape(
    commands: &mut Commands,
    materials: &mut Assets<GradMeshMaterial>,
    mesh: &Handle<bevy::render::mesh::Mesh>,
    style: Style,
    position: Vec3,
    label: &str,
) {
    let mat = style.build_material(materials);
    commands.spawn((
        Mesh3d(mesh.clone()),
        MeshMaterial3d(mat),
        Transform::from_translation(position),
    ));
    spawn_label(commands, label, position + Vec3::new(0.0, LABEL_LIFT, 0.0));
}

fn add_shape_tilted(
    commands: &mut Commands,
    materials: &mut Assets<GradMeshMaterial>,
    mesh: &Handle<bevy::render::mesh::Mesh>,
    style: Style,
    position: Vec3,
    label: &str,
) {
    let mat = style.build_material(materials);
    commands.spawn((
        Mesh3d(mesh.clone()),
        MeshMaterial3d(mat),
        Transform::from_translation(position).with_rotation(Quat::from_axis_angle(Vec3::X, -0.3)),
    ));
    spawn_label(commands, label, position + Vec3::new(0.0, LABEL_LIFT, 0.0));
}

fn spawn_label(commands: &mut Commands, text: &str, position: Vec3) {
    commands.spawn((
        Text::new(text.to_string()),
        TextFont {
            font_size: FontSize::Px(12.5),
            ..default()
        },
        TextColor(Color::srgb(0.88, 0.91, 0.98)),
        Node {
            position_type: PositionType::Absolute,
            left: Val::Px(0.0),
            top: Val::Px(0.0),
            width: Val::Px(LABEL_WIDTH),
            height: Val::Px(20.0),
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            ..default()
        },
        WorldLabel(position),
    ));
}

fn position_labels(
    camera: Query<(&Camera, &GlobalTransform), With<Camera3d>>,
    mut labels: Query<(&WorldLabel, &mut Node)>,
) {
    let Ok((camera, camera_transform)) = camera.single() else {
        return;
    };
    for (label, mut node) in &mut labels {
        if let Ok(viewport) = camera.world_to_viewport(camera_transform, label.0) {
            node.left = Val::Px(viewport.x - LABEL_WIDTH / 2.0);
            node.top = Val::Px(viewport.y - 10.0);
            node.display = Display::Flex;
        } else {
            node.display = Display::None;
        }
    }
}
