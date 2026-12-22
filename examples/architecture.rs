//! Architectural 3D presets, compound anchors/coplanar separation, and metric box-projected UVs.
//!
//! Run with: `cargo run --example architecture`

mod common;

use bevy::asset::RenderAssetUsages;
use bevy::image::{ImageAddressMode, ImageSampler, ImageSamplerDescriptor};
use bevy::prelude::*;
use bevy::render::RenderPlugin;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use bevy_gradmesh::{
    Anchor, DirectionSpace, GradMeshMaterial, GradMeshPlugin, Shape, ShapeDetail, ShapePart,
    Style, WallOpening, apply_box_projected_uvs, compute_analytic_tangents,
};
use common::screenshot::{AutoScreenshotPlugin, spawn_world_label};

/// Run this example. Called by the WASM runner.
pub fn run(app: &mut App) {
    app.add_plugins(
        DefaultPlugins
            .set(WindowPlugin {
                primary_window: Some(Window {
                    title: "BevyGradmesh Architecture".into(),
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
        AutoScreenshotPlugin::new("screenshot_architecture.png")
            .with_title("Architecture & Mesh Utilities")
            .with_description(
                "Staircase, beveled ramp, pierced wall, box frame, Anchor::Base + coplanar sep, and metric box UVs",
            )
            .wait_frames(3),
    )
    .insert_resource(ClearColor(Color::srgb(0.11, 0.12, 0.15)))
    .add_systems(Startup, setup);
}

fn main() {
    let mut app = App::new();
    run(&mut app);
    app.run();
}

fn checker_texture() -> Image {
    let size = 64u32;
    let mut data = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..size {
        for x in 0..size {
            let dark = ((x / 16) + (y / 16)) % 2 == 0;
            let c: [u8; 4] = if dark {
                [52, 62, 78, 255]
            } else {
                [215, 224, 238, 255]
            };
            data.extend_from_slice(&c);
        }
    }
    let mut img = Image::new(
        Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    );
    img.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        ..default()
    });
    img
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<GradMeshMaterial>>,
    mut std_materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
) {
    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(0.0, 5.2, 11.2).looking_at(Vec3::new(0.0, 1.1, 0.0), Vec3::Y),
    ));

    commands.spawn((
        DirectionalLight {
            illuminance: 14_000.0,
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(6.0, 10.0, 7.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.insert_resource(GlobalAmbientLight {
        color: Color::srgb(0.62, 0.66, 0.76),
        brightness: 420.0,
        affects_lightmapped_meshes: false,
    });

    // Ground plane
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::new(Vec3::Y, Vec2::splat(20.0)))),
        MeshMaterial3d(materials.add(Style::opaque(Color::srgb(0.18, 0.2, 0.24)).build())),
        Transform::from_xyz(0.0, 0.0, 0.0),
    ));

    // 1. Pierced wall with arch doorway and rectangular window (center back)
    let wall = Shape::wall_with_openings(
        4.4,
        2.6,
        0.36,
        &[
            WallOpening::Arch {
                center: Vec2::new(-0.9, -0.45),
                width: 1.0,
                height: 1.7,
                segments: 14,
            },
            WallOpening::Rect {
                center: Vec2::new(1.0, 0.15),
                size: Vec2::new(1.0, 0.9),
            },
        ],
    );
    let wall_mat = materials.add(
        Style::dual_directional_up(Color::srgb(0.68, 0.62, 0.55), Color::srgb(0.92, 0.87, 0.78))
            .with_noise(4.0, 0.12)
            .with_relief_strength(0.35)
            .build(),
    );
    commands.spawn((
        Mesh3d(meshes.add(wall.build())),
        MeshMaterial3d(wall_mat),
        Transform::from_xyz(0.0, 1.3, -1.6),
    ));
    spawn_world_label(&mut commands, "wall_with_openings", Vec3::new(0.0, 2.95, -1.6));

    // 2. Staircase (left)
    let stairs = Shape::staircase(1.8, 1.5, 2.4, 6);
    let stairs_mat = materials.add(
        Style::dual_directional_up(Color::srgb(0.75, 0.48, 0.3), Color::srgb(0.96, 0.76, 0.52))
            .build(),
    );
    commands.spawn((
        Mesh3d(meshes.add(stairs.build())),
        MeshMaterial3d(stairs_mat),
        Transform::from_xyz(-3.8, 0.75, -0.6).with_rotation(Quat::from_rotation_y(0.45)),
    ));
    spawn_world_label(&mut commands, "Shape::staircase", Vec3::new(-3.8, 2.0, -0.6));

    // 3. Beveled ramp (right)
    let ramp = Shape::beveled_ramp(1.8, 1.35, 2.3, 0.08);
    let ramp_mat = materials.add(
        Style::dual_directional_up(Color::srgb(0.28, 0.45, 0.72), Color::srgb(0.58, 0.78, 0.96))
            .build(),
    );
    commands.spawn((
        Mesh3d(meshes.add(ramp.build())),
        MeshMaterial3d(ramp_mat),
        Transform::from_xyz(3.8, 0.675, -0.6).with_rotation(Quat::from_rotation_y(-0.45)),
    ));
    spawn_world_label(&mut commands, "Shape::beveled_ramp", Vec3::new(3.8, 1.9, -0.6));

    // 4. Watertight Box Frame (front-left)
    let frame = Shape::box_frame(Vec3::new(1.5, 1.2, 1.2), 0.12);
    let frame_mat = materials.add(
        Style::dual_directional_up(Color::srgb(0.14, 0.62, 0.58), Color::srgb(0.45, 0.94, 0.85))
            .build(),
    );
    commands.spawn((
        Mesh3d(meshes.add(frame.build())),
        MeshMaterial3d(frame_mat),
        Transform::from_xyz(-3.2, 0.6, 2.2).with_rotation(Quat::from_rotation_y(0.4)),
    ));
    spawn_world_label(&mut commands, "Shape::box_frame", Vec3::new(-3.2, 1.65, 2.2));

    // 5. Compound Anchor::Base + coplanar separation (front-center)
    let (compound_mesh, _spans) = Shape::build_compound_with_parts(
        &[
            ShapePart::new(Shape::cuboid(Vec3::new(1.6, 0.55, 1.1), 0.0, ShapeDetail::Minimal))
                .with_anchor(Anchor::Base)
                .with_tint(Color::srgb(0.85, 0.45, 0.4)),
            ShapePart::new(Shape::cuboid(Vec3::new(0.85, 1.05, 1.1), 0.0, ShapeDetail::Minimal))
                .with_anchor(Anchor::Base)
                .with_transform(Transform::from_xyz(0.2, 0.0, 0.0))
                .with_tint(Color::srgb(0.95, 0.82, 0.42)),
        ],
        Some(2e-3),
    );
    let compound_mat = materials.add(
        Style::opaque(Color::WHITE)
            .with_stripes(Vec3::Y, 3.0, 0.15)
            .with_pattern_space(DirectionSpace::World)
            .build(),
    );
    commands.spawn((
        Mesh3d(meshes.add(compound_mesh)),
        MeshMaterial3d(compound_mat),
        Transform::from_xyz(0.0, 0.0, 2.2).with_rotation(Quat::from_rotation_y(-0.25)),
    ));
    spawn_world_label(
        &mut commands,
        "Anchor::Base + coplanar_sep",
        Vec3::new(0.0, 1.55, 2.2),
    );

    // 6. Metric box-projected UVs + analytic tangents on non-cubic slab (front-right)
    let mut slab = Shape::cuboid(Vec3::new(2.2, 0.28, 1.0), 0.0, ShapeDetail::Minimal).build();
    apply_box_projected_uvs(&mut slab, 0.5, Vec3::ONE);
    compute_analytic_tangents(&mut slab, Vec3::ONE);
    let checker_handle = images.add(checker_texture());
    let checker_mat = std_materials.add(StandardMaterial {
        base_color_texture: Some(checker_handle),
        perceptual_roughness: 0.45,
        ..default()
    });
    commands.spawn((
        Mesh3d(meshes.add(slab)),
        MeshMaterial3d(checker_mat),
        Transform::from_xyz(3.2, 0.42, 2.2).with_rotation(Quat::from_euler(
            EulerRot::YXZ,
            -0.45,
            0.35,
            0.0,
        )),
    ));
    spawn_world_label(
        &mut commands,
        "apply_box_projected_uvs",
        Vec3::new(3.2, 1.25, 2.2),
    );
}
