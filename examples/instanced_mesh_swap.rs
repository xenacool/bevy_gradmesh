//! In-place mesh swap and hide/show demo for `InstancedBatchData` and `StandaloneBatchData`.
//!
//! Demonstrates persistent batch entities swapping `mesh_id` in-place between a
//! 32-byte `Shape::cone` vertex layout and a 48-byte `MeshData::to_bevy_mesh()`
//! layout carrying `ATTRIBUTE_TANGENT`, alongside `instance_count` transitions
//! (`N -> 0 -> N`), without leaving stale bins in `Opaque3d::non_mesh_items`.
//!
//! Run with: `cargo run --example instanced_mesh_swap`

mod common;

use std::f32::consts::TAU;

use bevy::prelude::*;
use bevy::render::RenderPlugin;
use bevy_gradmesh::culling::AABB;
use bevy_gradmesh::{
    GradMeshPlugin, InstanceProperties, InstanceTransform, InstancedBatchData, MeshData,
    RenderState, Shape, ShapeDetail, StandaloneBatchData, Style,
};
use common::screenshot::{AutoScreenshotPlugin, spawn_world_label};

/// Run this example. Called by the WASM runner.
pub fn run(app: &mut App) {
    app.add_plugins(
        DefaultPlugins
            .set(WindowPlugin {
                primary_window: Some(Window {
                    title: "BevyGradmesh In-Place Instanced Mesh Swap".into(),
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
        AutoScreenshotPlugin::new("screenshot_instanced_mesh_swap.png")
            .animation(3.0)
            .with_title("In-Place Instanced Mesh Swap & Hide/Show")
            .with_description(
                "32-byte Shape <-> 48-byte MeshData swaps and N -> 0 -> N transitions on persistent PBR & Standalone batches",
            ),
    )
    .insert_resource(ClearColor(Color::srgb(0.07, 0.08, 0.11)))
    .add_systems(Startup, setup)
    .add_systems(Update, animate_swaps);
}

fn main() {
    let mut app = App::new();
    run(&mut app);
    app.run();
}

#[derive(Resource)]
struct SwapMeshes {
    cone_32b: Handle<Mesh>,
    cone_aabb: Option<AABB>,
    crystal_48b: Handle<Mesh>,
    crystal_aabb: Option<AABB>,
}

#[derive(Component)]
enum SwapGroup {
    PbrRing,
    CenterCluster,
    StandaloneRing,
}

fn build_crystal_mesh_data() -> Mesh {
    // Elongated octahedron converted through MeshData::to_bevy_mesh(), emitting
    // POSITION + NORMAL + UV_0 + TANGENT (48-byte vertex stride).
    let positions = [
        Vec3::new(0.0, 0.72, 0.0),
        Vec3::new(0.45, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 0.45),
        Vec3::new(-0.45, 0.0, 0.0),
        Vec3::new(0.0, 0.0, -0.45),
        Vec3::new(0.0, -0.52, 0.0),
    ];
    let indices = [
        0, 2, 1, 0, 3, 2, 0, 4, 3, 0, 1, 4, 5, 1, 2, 5, 2, 3, 5, 3, 4, 5, 4, 1,
    ];
    MeshData::from_slices(&positions, &[], &[], &indices).to_bevy_mesh()
}

fn ring_instances(
    center: Vec3,
    radius: f32,
    count: usize,
    angle_offset: f32,
    hue_base: f32,
) -> (Vec<InstanceTransform>, Vec<InstanceProperties>) {
    let mut transforms = Vec::with_capacity(count);
    let mut properties = Vec::with_capacity(count);
    for i in 0..count {
        let frac = i as f32 / count as f32;
        let theta = frac * TAU + angle_offset;
        let pos = center
            + Vec3::new(
                theta.cos() * radius,
                0.75 + (theta * 2.0).sin() * 0.22,
                theta.sin() * radius,
            );
        let rot = Quat::from_rotation_y(-theta) * Quat::from_rotation_z(0.18 * (theta * 3.0).sin());
        transforms.push(InstanceTransform::from_trs(pos, rot, Vec3::ONE));

        let c0 = Color::hsl((hue_base + frac * 110.0) % 360.0, 0.85, 0.56).to_srgba();
        let c1 = Color::hsl((hue_base + 55.0 + frac * 110.0) % 360.0, 0.90, 0.72).to_srgba();
        let style = Style::dual_directional(
            Color::srgba(c0.red, c0.green, c0.blue, 1.0),
            Color::srgba(c1.red, c1.green, c1.blue, 1.0),
            Vec3::Y,
        );
        properties.push(InstanceProperties::from_uniform(&style.build_uniforms()));
    }
    (transforms, properties)
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<bevy_gradmesh::GradMeshMaterial>>,
) {
    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(0.0, 6.2, 13.0).looking_at(Vec3::new(0.0, 0.6, 0.0), Vec3::Y),
    ));

    commands.spawn((
        DirectionalLight {
            illuminance: 16_000.0,
            ..default()
        },
        Transform::from_xyz(6.0, 10.0, 8.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.insert_resource(GlobalAmbientLight {
        color: Color::srgb(0.6, 0.65, 0.75),
        brightness: 950.0,
        affects_lightmapped_meshes: false,
    });

    let ground = meshes.add(Plane3d::new(Vec3::Y, Vec2::splat(24.0)));
    commands.spawn((
        Mesh3d(ground),
        MeshMaterial3d(materials.add(Style::opaque(Color::srgb(0.10, 0.11, 0.14)).build())),
        Transform::from_translation(Vec3::new(0.0, -0.05, 0.0)),
    ));

    let cone_mesh = Shape::cone(0.38, 1.05, ShapeDetail::Medium).build();
    let cone_aabb = AABB::from_mesh(&cone_mesh);
    let cone_32b = meshes.add(cone_mesh);

    let crystal_mesh = build_crystal_mesh_data();
    let crystal_aabb = AABB::from_mesh(&crystal_mesh);
    let crystal_48b = meshes.add(crystal_mesh);

    let (pbr_t, pbr_p) = ring_instances(Vec3::new(-4.1, 0.0, 0.0), 1.65, 10, 0.0, 195.0);
    commands.spawn((
        SwapGroup::PbrRing,
        Mesh3d(cone_32b.clone()),
        InstancedBatchData {
            mesh_id: cone_32b.id(),
            instance_count: pbr_t.len() as u32,
            transforms: pbr_t,
            properties: pbr_p,
            dirty: true,
            render_state: RenderState::default(),
            mesh_aabb: cone_aabb,
            lod_level: 1,
            lod_transition_weight: 0.0,
            custom_shader: None,
        },
        Transform::default(),
        GlobalTransform::default(),
    ));

    let (mid_t, mid_p) = ring_instances(Vec3::ZERO, 1.25, 7, 0.4, 35.0);
    commands.spawn((
        SwapGroup::CenterCluster,
        Mesh3d(crystal_48b.clone()),
        InstancedBatchData {
            mesh_id: crystal_48b.id(),
            instance_count: mid_t.len() as u32,
            transforms: mid_t,
            properties: mid_p,
            dirty: true,
            render_state: RenderState::default(),
            mesh_aabb: crystal_aabb,
            lod_level: 1,
            lod_transition_weight: 0.0,
            custom_shader: None,
        },
        Transform::default(),
        GlobalTransform::default(),
    ));

    let (std_t, std_p) = ring_instances(Vec3::new(4.1, 0.0, 0.0), 1.65, 10, 0.0, 290.0);
    commands.spawn((
        SwapGroup::StandaloneRing,
        StandaloneBatchData {
            mesh_id: crystal_48b.id(),
            instance_count: std_t.len() as u32,
            transforms: std_t,
            properties: std_p,
            dirty: true,
            mesh_aabb: crystal_aabb,
            lod_level: 1,
        },
        Transform::default(),
        GlobalTransform::default(),
    ));

    spawn_world_label(&mut commands, "PBR Instanced: 32B <-> 48B", Vec3::new(-4.1, 2.3, 0.0));
    spawn_world_label(&mut commands, "Rapid Swap Cluster", Vec3::new(0.0, 2.3, 0.0));
    spawn_world_label(&mut commands, "Standalone: 48B <-> 32B", Vec3::new(4.1, 2.3, 0.0));

    commands.insert_resource(SwapMeshes {
        cone_32b,
        cone_aabb,
        crystal_48b,
        crystal_aabb,
    });
}

fn animate_swaps(
    time: Res<Time>,
    swap_meshes: Res<SwapMeshes>,
    mut pbr_batches: Query<(&SwapGroup, &mut Mesh3d, &mut InstancedBatchData)>,
    mut standalone_batches: Query<(&SwapGroup, &mut StandaloneBatchData)>,
) {
    let t = time.elapsed_secs() % 3.0;

    for (group, mut mesh3d, mut batch) in &mut pbr_batches {
        match group {
            SwapGroup::PbrRing => {
                // 0.0..1.0: 32B cone, 1.0..2.1: 48B crystal, 2.1..2.45: hidden (count=0), 2.45..3.0: 48B crystal
                let use_crystal = t >= 1.0;
                let visible = !(2.1..2.45).contains(&t);
                let (handle, aabb) = if use_crystal {
                    (&swap_meshes.crystal_48b, swap_meshes.crystal_aabb)
                } else {
                    (&swap_meshes.cone_32b, swap_meshes.cone_aabb)
                };
                mesh3d.0 = handle.clone();
                batch.mesh_id = handle.id();
                batch.mesh_aabb = aabb;
                let (transforms, properties) =
                    ring_instances(Vec3::new(-4.1, 0.0, 0.0), 1.65, 10, t * 1.4, 195.0);
                batch.instance_count = if visible { transforms.len() as u32 } else { 0 };
                batch.transforms = transforms;
                batch.properties = properties;
                batch.dirty = true;
            }
            SwapGroup::CenterCluster => {
                // Swap every 0.75s across the 3.0s loop
                let use_crystal = ((t / 0.75) as u32).is_multiple_of(2);
                let (handle, aabb) = if use_crystal {
                    (&swap_meshes.crystal_48b, swap_meshes.crystal_aabb)
                } else {
                    (&swap_meshes.cone_32b, swap_meshes.cone_aabb)
                };
                mesh3d.0 = handle.clone();
                batch.mesh_id = handle.id();
                batch.mesh_aabb = aabb;
                let (transforms, properties) =
                    ring_instances(Vec3::ZERO, 1.25, 7, -t * 1.8, 35.0);
                batch.instance_count = transforms.len() as u32;
                batch.transforms = transforms;
                batch.properties = properties;
                batch.dirty = true;
            }
            SwapGroup::StandaloneRing => {}
        }
    }

    for (group, mut batch) in &mut standalone_batches {
        if !matches!(group, SwapGroup::StandaloneRing) {
            continue;
        }
        // 0.0..1.0: 48B crystal, 1.0..2.1: 32B cone, 2.1..2.45: hidden (count=0), 2.45..3.0: 32B cone
        let use_cone = t >= 1.0;
        let visible = !(2.1..2.45).contains(&t);
        let (handle, aabb) = if use_cone {
            (&swap_meshes.cone_32b, swap_meshes.cone_aabb)
        } else {
            (&swap_meshes.crystal_48b, swap_meshes.crystal_aabb)
        };
        batch.mesh_id = handle.id();
        batch.mesh_aabb = aabb;
        let (transforms, properties) =
            ring_instances(Vec3::new(4.1, 0.0, 0.0), 1.65, 10, -t * 1.4, 290.0);
        batch.instance_count = if visible { transforms.len() as u32 } else { 0 };
        batch.transforms = transforms;
        batch.properties = properties;
        batch.dirty = true;
    }
}
