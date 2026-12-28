//! Regression and state-machine tests for retained render phases across
//! `InstancedRenderPlugin`, `StandaloneRenderPlugin`, and `InstancedSdf2dPlugin`.

#![cfg(not(target_arch = "wasm32"))]

use std::collections::BTreeMap;

use bevy::camera::visibility::RenderLayers;
use bevy::core_pipeline::core_2d::Transparent2d;
use bevy::core_pipeline::core_3d::{Opaque3d, Opaque3dBatchSetKey, Opaque3dBinKey};
use bevy::ecs::system::RunSystemOnce;
use bevy::mesh::{BaseMeshPipelineKey, Indices, MeshVertexBufferLayouts};
use bevy::prelude::*;
use bevy::render::batching::gpu_preprocessing::GpuPreprocessingMode;
use bevy::render::camera::ExtractedCamera;
use bevy::render::mesh::allocator::MeshSlabs;
use bevy::render::mesh::{RenderMesh, RenderMeshBufferInfo};
use bevy::render::render_asset::RenderAssets;
use bevy::render::render_phase::{
    BinnedRenderPhaseType, DrawFunctionId, InputUniformIndex, ViewBinnedRenderPhases,
    ViewSortedRenderPhases,
};
use bevy::render::render_resource::{CachedRenderPipelineId, IndexFormat, TextureFormat};
use bevy::render::sync_world::MainEntity;
use bevy::render::view::{ColorGrading, ExtractedView, Msaa, RetainedViewEntity};
use proptest::prelude::*;

use crate::batch::{InstanceProperties, InstanceTransform};
use crate::culling::AABB;
use crate::instanced_2d::{
    InstancedSdf2dBatch, Sdf2dBatchRecorder, queue_instanced_sdf2d_batches_with,
};
use crate::mesh_data::MeshData;
use crate::render_pipeline::{InstancedStats, QueuedOpaque3dEntities};
use crate::sdf2d::SdfMaterial2d;
use crate::shape::{Shape, ShapeDetail};
use crate::standalone_pipeline::{StandaloneBatchData, queue_standalone_batches_with};

#[cfg(feature = "pbr")]
use bevy::pbr::{MeshPipelineKey, ViewKeyCache};
#[cfg(feature = "pbr")]
use crate::instanced_render::{InstancedBatchData, queue_instanced_batches_with};

const FOREIGN_DRAW_FN: DrawFunctionId = DrawFunctionId(99);
const PIPELINE_DRAW_FN: DrawFunctionId = DrawFunctionId(7);

fn pipeline_32b() -> CachedRenderPipelineId {
    CachedRenderPipelineId::new(100)
}
fn pipeline_48b() -> CachedRenderPipelineId {
    CachedRenderPipelineId::new(200)
}
fn foreign_pipeline() -> CachedRenderPipelineId {
    CachedRenderPipelineId::new(999)
}

fn test_mesh_id(id: u128) -> AssetId<Mesh> {
    AssetId::Uuid {
        uuid: bevy_asset::uuid::Uuid::from_u128(id),
    }
}

fn build_32b_shape_mesh() -> Mesh {
    Shape::cone(0.5, 1.2, ShapeDetail::Low).build()
}

fn build_48b_mesh_data_mesh() -> Mesh {
    let positions = [
        Vec3::new(0.0, 0.75, 0.0),
        Vec3::new(0.75, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 0.75),
        Vec3::new(-0.75, 0.0, 0.0),
        Vec3::new(0.0, 0.0, -0.75),
        Vec3::new(0.0, -0.75, 0.0),
    ];
    let indices = [
        0, 2, 1, 0, 3, 2, 0, 4, 3, 0, 1, 4, 5, 1, 2, 5, 2, 3, 5, 3, 4, 5, 4, 1,
    ];
    MeshData::from_slices(&positions, &[], &[], &indices).to_bevy_mesh()
}

fn make_render_mesh(mesh: &Mesh, layouts: &mut MeshVertexBufferLayouts) -> RenderMesh {
    let layout = mesh.get_mesh_vertex_buffer_layout(layouts);
    let buffer_info = match mesh.indices() {
        Some(Indices::U16(idx)) => RenderMeshBufferInfo::Indexed {
            count: idx.len() as u32,
            index_format: IndexFormat::Uint16,
        },
        Some(Indices::U32(idx)) => RenderMeshBufferInfo::Indexed {
            count: idx.len() as u32,
            index_format: IndexFormat::Uint32,
        },
        None => RenderMeshBufferInfo::NonIndexed,
    };
    RenderMesh {
        vertex_count: mesh.count_vertices() as u32,
        aabb_center: Vec3::ZERO,
        buffer_info,
        key_bits: BaseMeshPipelineKey::from_primitive_topology_and_strip_index(
            mesh.primitive_topology(),
            None,
        ),
        layout,
    }
}

fn pipeline_for_stride(mesh: &RenderMesh) -> Option<CachedRenderPipelineId> {
    match mesh.layout.0.layout().array_stride {
        32 => Some(pipeline_32b()),
        48 => Some(pipeline_48b()),
        other => Some(CachedRenderPipelineId::new(other as usize)),
    }
}

fn make_extracted_view(retained_view_entity: RetainedViewEntity) -> ExtractedView {
    let view_transform =
        GlobalTransform::from(Transform::from_xyz(0.0, 0.0, 10.0).looking_at(Vec3::ZERO, Vec3::Y));
    let clip_from_view = bevy::math::proj::perspective_infinite_reverse(
        std::f32::consts::FRAC_PI_4,
        16.0 / 9.0,
        0.1,
    );
    let clip_from_world = clip_from_view * Mat4::from(view_transform.affine().inverse());
    ExtractedView {
        retained_view_entity,
        clip_from_view,
        world_from_view: view_transform,
        clip_from_world: Some(clip_from_world),
        target_format: TextureFormat::Rgba8UnormSrgb,
        viewport: UVec4::new(0, 0, 1280, 720),
        color_grading: ColorGrading::default(),
        invert_culling: false,
    }
}

#[derive(Resource, Default)]
struct TestQueued(QueuedOpaque3dEntities);

struct Opaque3dFixture {
    world: World,
    view: RetainedViewEntity,
    mesh_32_id: AssetId<Mesh>,
    mesh_48_id: AssetId<Mesh>,
    mesh_32: RenderMesh,
    foreign_main: MainEntity,
    foreign_mesh_id: AssetId<Mesh>,
}

fn setup_opaque3d_fixture(seed_foreign: bool) -> Opaque3dFixture {
    let mut layouts = MeshVertexBufferLayouts::default();
    let mesh_32 = make_render_mesh(&build_32b_shape_mesh(), &mut layouts);
    let mesh_48 = make_render_mesh(&build_48b_mesh_data_mesh(), &mut layouts);
    assert_eq!(mesh_32.layout.0.layout().array_stride, 32);
    assert_eq!(mesh_48.layout.0.layout().array_stride, 48);

    let mesh_32_id = test_mesh_id(1);
    let mesh_48_id = test_mesh_id(2);
    let foreign_mesh_id = test_mesh_id(99);

    let mut world = World::new();
    let mut render_meshes = RenderAssets::<RenderMesh>::default();
    render_meshes.insert(mesh_32_id, mesh_32.clone());
    render_meshes.insert(mesh_48_id, mesh_48);
    world.insert_resource(render_meshes);
    world.init_resource::<ViewBinnedRenderPhases<Opaque3d>>();
    world.init_resource::<TestQueued>();
    world.init_resource::<InstancedStats>();

    let view = RetainedViewEntity::new(MainEntity::from(Entity::from_raw_u32(1).unwrap()), None, 0);
    #[cfg(feature = "pbr")]
    {
        let mut view_key_cache = ViewKeyCache::default();
        view_key_cache.insert(view, MeshPipelineKey::empty());
        world.insert_resource(view_key_cache);
    }
    world.spawn((make_extracted_view(view), Msaa::Off));

    let foreign_main = MainEntity::from(Entity::from_raw_u32(900).unwrap());
    if seed_foreign {
        let foreign_render = world.spawn_empty().id();
        let mut phases = world.resource_mut::<ViewBinnedRenderPhases<Opaque3d>>();
        phases.prepare_for_new_frame(view, GpuPreprocessingMode::None);
        phases.get_mut(&view).unwrap().add(
            Opaque3dBatchSetKey {
                draw_function: FOREIGN_DRAW_FN,
                pipeline: foreign_pipeline(),
                material_bind_group_index: None,
                lightmap_slab: None,
                slabs: MeshSlabs::default(),
            },
            Opaque3dBinKey {
                asset_id: foreign_mesh_id.untyped(),
            },
            (foreign_render, foreign_main),
            InputUniformIndex::default(),
            BinnedRenderPhaseType::NonMesh,
        );
    }

    Opaque3dFixture {
        world,
        view,
        mesh_32_id,
        mesh_48_id,
        mesh_32,
        foreign_main,
        foreign_mesh_id,
    }
}

fn bins_for_entity(
    phases: &ViewBinnedRenderPhases<Opaque3d>,
    view: RetainedViewEntity,
    main_entity: MainEntity,
) -> Vec<(CachedRenderPipelineId, AssetId<Mesh>)> {
    phases
        .get(&view)
        .expect("view phase exists")
        .non_mesh_items
        .iter()
        .filter_map(|((batch_set_key, bin_key), entities)| {
            entities
                .entities
                .contains_key(&main_entity)
                .then_some((batch_set_key.pipeline, bin_key.asset_id.typed::<Mesh>()))
        })
        .collect()
}

fn sample_transforms(count: usize, visible: bool) -> Vec<InstanceTransform> {
    (0..count)
        .map(|i| {
            let pos = if visible {
                Vec3::new((i as f32 - 1.0) * 1.2, 0.0, 0.0)
            } else {
                Vec3::new(0.0, 0.0, 500.0)
            };
            InstanceTransform::from_trs(pos, Quat::IDENTITY, Vec3::ONE)
        })
        .collect()
}

fn solid_props(count: usize) -> Vec<InstanceProperties> {
    vec![InstanceProperties::solid_color([0.9, 0.35, 0.2, 1.0]); count]
}

fn make_standalone_batch(mesh_id: AssetId<Mesh>, count: u32, visible: bool) -> StandaloneBatchData {
    let n = count as usize;
    StandaloneBatchData {
        mesh_id,
        instance_count: count,
        transforms: sample_transforms(n, visible),
        properties: solid_props(n),
        dirty: true,
        mesh_aabb: Some(AABB::from_min_max(Vec3::splat(-0.75), Vec3::splat(0.75))),
        lod_level: 0,
    }
}

#[cfg(feature = "pbr")]
fn make_instanced_batch(mesh_id: AssetId<Mesh>, count: u32, visible: bool) -> InstancedBatchData {
    let n = count as usize;
    InstancedBatchData {
        mesh_id,
        instance_count: count,
        transforms: sample_transforms(n, visible),
        properties: solid_props(n),
        dirty: true,
        render_state: crate::RenderState::default(),
        mesh_aabb: Some(AABB::from_min_max(Vec3::splat(-0.75), Vec3::splat(0.75))),
        lod_level: 0,
        lod_transition_weight: 0.0,
        custom_shader: None,
    }
}

fn run_standalone_queue_frame(world: &mut World, view: RetainedViewEntity) {
    world
        .resource_mut::<ViewBinnedRenderPhases<Opaque3d>>()
        .prepare_for_new_frame(view, GpuPreprocessingMode::None);
    world
        .run_system_once(
            |meshes: Res<RenderAssets<RenderMesh>>,
             batches: Query<(Entity, &MainEntity, &StandaloneBatchData)>,
             mut phases: ResMut<ViewBinnedRenderPhases<Opaque3d>>,
             mut queued: ResMut<TestQueued>,
             views: Query<(&ExtractedView, &Msaa)>,
             mut stats: ResMut<InstancedStats>| {
                queued.0.clear_all(&mut phases);
                queue_standalone_batches_with(
                    PIPELINE_DRAW_FN,
                    &meshes,
                    &batches,
                    &mut phases,
                    &mut queued.0,
                    &views,
                    &mut stats,
                    |_key, mesh| pipeline_for_stride(mesh),
                );
            },
        )
        .unwrap();
}

#[cfg(feature = "pbr")]
fn run_instanced_queue_frame(world: &mut World, view: RetainedViewEntity) {
    world
        .resource_mut::<ViewBinnedRenderPhases<Opaque3d>>()
        .prepare_for_new_frame(view, GpuPreprocessingMode::None);
    world
        .run_system_once(
            |meshes: Res<RenderAssets<RenderMesh>>,
             mut batches: Query<(Entity, &MainEntity, &mut InstancedBatchData)>,
             mut phases: ResMut<ViewBinnedRenderPhases<Opaque3d>>,
             mut queued: ResMut<TestQueued>,
             views: Query<&ExtractedView>,
             view_key_cache: Res<ViewKeyCache>,
             mut stats: ResMut<InstancedStats>| {
                queued.0.clear_all(&mut phases);
                queue_instanced_batches_with(
                    PIPELINE_DRAW_FN,
                    &meshes,
                    &mut batches,
                    &mut phases,
                    &mut queued.0,
                    &views,
                    &view_key_cache,
                    &mut stats,
                    None,
                    |_key, mesh| pipeline_for_stride(mesh),
                );
            },
        )
        .unwrap();
}

// --- Deterministic headless regression tests ---

#[test]
fn standalone_inplace_mesh_swap_and_cleanup_leave_no_stale_bins() {
    let mut fx = setup_opaque3d_fixture(true);
    let main_a = MainEntity::from(Entity::from_raw_u32(21).unwrap());
    let entity_a = fx
        .world
        .spawn((main_a, make_standalone_batch(fx.mesh_32_id, 3, true)))
        .id();
    let main_b = MainEntity::from(Entity::from_raw_u32(22).unwrap());
    let entity_b = fx
        .world
        .spawn((main_b, make_standalone_batch(fx.mesh_32_id, 2, true)))
        .id();

    // Frame 1: 32-byte Shape::cone mesh
    run_standalone_queue_frame(&mut fx.world, fx.view);
    {
        let phases = fx.world.resource::<ViewBinnedRenderPhases<Opaque3d>>();
        assert_eq!(bins_for_entity(phases, fx.view, main_a), vec![(pipeline_32b(), fx.mesh_32_id)]);
        assert_eq!(bins_for_entity(phases, fx.view, main_b), vec![(pipeline_32b(), fx.mesh_32_id)]);
        assert_eq!(
            bins_for_entity(phases, fx.view, fx.foreign_main),
            vec![(foreign_pipeline(), fx.foreign_mesh_id)]
        );
    }

    // Frame 2: In-place swap entity_a to 48-byte MeshData mesh (only 1 bin for entity_a)
    fx.world
        .get_mut::<StandaloneBatchData>(entity_a)
        .unwrap()
        .mesh_id = fx.mesh_48_id;
    run_standalone_queue_frame(&mut fx.world, fx.view);
    {
        let phases = fx.world.resource::<ViewBinnedRenderPhases<Opaque3d>>();
        assert_eq!(bins_for_entity(phases, fx.view, main_a), vec![(pipeline_48b(), fx.mesh_48_id)]);
        assert_eq!(bins_for_entity(phases, fx.view, main_b), vec![(pipeline_32b(), fx.mesh_32_id)]);
    }

    // Frame 3: instance_count -> 0 removes entity_a
    fx.world
        .get_mut::<StandaloneBatchData>(entity_a)
        .unwrap()
        .instance_count = 0;
    run_standalone_queue_frame(&mut fx.world, fx.view);
    assert!(
        bins_for_entity(fx.world.resource::<ViewBinnedRenderPhases<Opaque3d>>(), fx.view, main_a)
            .is_empty()
    );

    // Frame 4: frustum-cull entity_a (visible_count == 0)
    *fx.world.get_mut::<StandaloneBatchData>(entity_a).unwrap() =
        make_standalone_batch(fx.mesh_32_id, 3, false);
    run_standalone_queue_frame(&mut fx.world, fx.view);
    assert!(
        bins_for_entity(fx.world.resource::<ViewBinnedRenderPhases<Opaque3d>>(), fx.view, main_a)
            .is_empty()
    );

    // Frame 5: missing mesh removes both batches, then restore mesh
    *fx.world.get_mut::<StandaloneBatchData>(entity_a).unwrap() =
        make_standalone_batch(fx.mesh_32_id, 3, true);
    run_standalone_queue_frame(&mut fx.world, fx.view);
    fx.world
        .resource_mut::<RenderAssets<RenderMesh>>()
        .remove(fx.mesh_32_id);
    run_standalone_queue_frame(&mut fx.world, fx.view);
    assert!(
        bins_for_entity(fx.world.resource::<ViewBinnedRenderPhases<Opaque3d>>(), fx.view, main_a)
            .is_empty()
    );
    assert!(
        bins_for_entity(fx.world.resource::<ViewBinnedRenderPhases<Opaque3d>>(), fx.view, main_b)
            .is_empty()
    );

    // Frame 6: restore, then remove component on entity_a and despawn entity_b
    fx.world
        .resource_mut::<RenderAssets<RenderMesh>>()
        .insert(fx.mesh_32_id, fx.mesh_32);
    run_standalone_queue_frame(&mut fx.world, fx.view);
    fx.world
        .entity_mut(entity_a)
        .remove::<StandaloneBatchData>();
    fx.world.despawn(entity_b);
    run_standalone_queue_frame(&mut fx.world, fx.view);

    let phases = fx.world.resource::<ViewBinnedRenderPhases<Opaque3d>>();
    assert!(bins_for_entity(phases, fx.view, main_a).is_empty());
    assert!(bins_for_entity(phases, fx.view, main_b).is_empty());
    assert_eq!(
        bins_for_entity(phases, fx.view, fx.foreign_main),
        vec![(foreign_pipeline(), fx.foreign_mesh_id)],
        "foreign Opaque3d items must never be disturbed"
    );
    assert_eq!(phases.get(&fx.view).unwrap().non_mesh_items.len(), 1);
}

#[cfg(feature = "pbr")]
#[test]
fn instanced_inplace_mesh_swap_zero_and_despawn_leave_no_stale_bins() {
    let mut fx = setup_opaque3d_fixture(false);
    let batch_main = MainEntity::from(Entity::from_raw_u32(30).unwrap());
    let batch_entity = fx
        .world
        .spawn((batch_main, make_instanced_batch(fx.mesh_32_id, 4, true)))
        .id();

    run_instanced_queue_frame(&mut fx.world, fx.view);
    let phases = fx.world.resource::<ViewBinnedRenderPhases<Opaque3d>>();
    assert_eq!(phases.get(&fx.view).unwrap().non_mesh_items.len(), 1);
    assert_eq!(bins_for_entity(phases, fx.view, batch_main), vec![(pipeline_32b(), fx.mesh_32_id)]);

    fx.world
        .get_mut::<InstancedBatchData>(batch_entity)
        .unwrap()
        .mesh_id = fx.mesh_48_id;
    run_instanced_queue_frame(&mut fx.world, fx.view);
    let phases = fx.world.resource::<ViewBinnedRenderPhases<Opaque3d>>();
    assert_eq!(phases.get(&fx.view).unwrap().non_mesh_items.len(), 1);
    assert_eq!(bins_for_entity(phases, fx.view, batch_main), vec![(pipeline_48b(), fx.mesh_48_id)]);

    fx.world
        .get_mut::<InstancedBatchData>(batch_entity)
        .unwrap()
        .instance_count = 0;
    run_instanced_queue_frame(&mut fx.world, fx.view);
    assert!(
        fx.world
            .resource::<ViewBinnedRenderPhases<Opaque3d>>()
            .get(&fx.view)
            .unwrap()
            .non_mesh_items
            .is_empty()
    );

    fx.world
        .get_mut::<InstancedBatchData>(batch_entity)
        .unwrap()
        .instance_count = 2;
    run_instanced_queue_frame(&mut fx.world, fx.view);
    assert_eq!(
        bins_for_entity(fx.world.resource::<ViewBinnedRenderPhases<Opaque3d>>(), fx.view, batch_main),
        vec![(pipeline_48b(), fx.mesh_48_id)]
    );

    fx.world.despawn(batch_entity);
    run_instanced_queue_frame(&mut fx.world, fx.view);
    assert!(
        fx.world
            .resource::<ViewBinnedRenderPhases<Opaque3d>>()
            .get(&fx.view)
            .unwrap()
            .non_mesh_items
            .is_empty()
    );
}

// --- Differential state-machine property tests ---

#[derive(Debug, Clone, Copy)]
enum SlotOp {
    SpawnOrUpdate {
        slot: usize,
        mesh_kind: u8, // 0 = 32B Shape, 1 = 48B MeshData, 2 = missing mesh
        count: u32,
        visible: bool,
    },
    RemoveComponent {
        slot: usize,
    },
    Despawn {
        slot: usize,
    },
}

fn arb_slot_op() -> impl Strategy<Value = SlotOp> {
    prop_oneof![
        (0usize..4, 0u8..3, 0u32..=4, any::<bool>()).prop_map(
            |(slot, mesh_kind, count, visible)| SlotOp::SpawnOrUpdate {
                slot,
                mesh_kind,
                count,
                visible,
            }
        ),
        (0usize..4).prop_map(|slot| SlotOp::RemoveComponent { slot }),
        (0usize..4).prop_map(|slot| SlotOp::Despawn { slot }),
    ]
}

fn run_state_machine_oracle<C: Component>(
    ops: Vec<SlotOp>,
    make_batch: fn(AssetId<Mesh>, u32, bool) -> C,
    run_frame: fn(&mut World, RetainedViewEntity),
) -> Result<(), TestCaseError> {
    let mut fx = setup_opaque3d_fixture(true);
    let missing_id = test_mesh_id(3);
    let mut slots: [Option<(Entity, MainEntity)>; 4] = [None; 4];
    let mut expected: BTreeMap<MainEntity, (CachedRenderPipelineId, AssetId<Mesh>)> =
        BTreeMap::new();
    expected.insert(fx.foreign_main, (foreign_pipeline(), fx.foreign_mesh_id));
    let mut next_main_raw = 50u32;

    for op in ops {
        match op {
            SlotOp::SpawnOrUpdate {
                slot,
                mesh_kind,
                count,
                visible,
            } => {
                let (mesh_id, expected_pipe) = match mesh_kind {
                    0 => (fx.mesh_32_id, Some(pipeline_32b())),
                    1 => (fx.mesh_48_id, Some(pipeline_48b())),
                    _ => (missing_id, None),
                };
                let data = make_batch(mesh_id, count, visible);
                let main = if let Some((entity, main)) = slots[slot] {
                    fx.world.entity_mut(entity).insert(data);
                    main
                } else {
                    let main = MainEntity::from(Entity::from_raw_u32(next_main_raw).unwrap());
                    next_main_raw += 1;
                    let entity = fx.world.spawn((main, data)).id();
                    slots[slot] = Some((entity, main));
                    main
                };
                if count > 0 && visible && let Some(pipe) = expected_pipe {
                    expected.insert(main, (pipe, mesh_id));
                } else {
                    expected.remove(&main);
                }
            }
            SlotOp::RemoveComponent { slot } => {
                if let Some((entity, main)) = slots[slot] {
                    fx.world.entity_mut(entity).remove::<C>();
                    expected.remove(&main);
                }
            }
            SlotOp::Despawn { slot } => {
                if let Some((entity, main)) = slots[slot].take() {
                    fx.world.despawn(entity);
                    expected.remove(&main);
                }
            }
        }

        run_frame(&mut fx.world, fx.view);
        let phase = fx
            .world
            .resource::<ViewBinnedRenderPhases<Opaque3d>>()
            .get(&fx.view)
            .expect("view phase exists");
        let mut observed: BTreeMap<MainEntity, Vec<(CachedRenderPipelineId, AssetId<Mesh>)>> =
            BTreeMap::new();
        for ((batch_set_key, bin_key), non_mesh) in &phase.non_mesh_items {
            prop_assert!(!non_mesh.entities.is_empty());
            for &main_entity in non_mesh.entities.keys() {
                observed
                    .entry(main_entity)
                    .or_default()
                    .push((batch_set_key.pipeline, bin_key.asset_id.typed::<Mesh>()));
            }
        }
        prop_assert_eq!(observed.len(), expected.len());
        for (main_entity, &expected_bin) in &expected {
            prop_assert_eq!(
                observed.get(main_entity).map(Vec::as_slice),
                Some(&[expected_bin][..])
            );
        }
    }
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn prop_standalone_phase_matches_reference_model(
        ops in prop::collection::vec(arb_slot_op(), 1..25),
    ) {
        run_state_machine_oracle(ops, make_standalone_batch, run_standalone_queue_frame)?;
    }

    #[cfg(feature = "pbr")]
    #[test]
    fn prop_instanced_phase_matches_reference_model(
        ops in prop::collection::vec(arb_slot_op(), 1..25),
    ) {
        run_state_machine_oracle(ops, make_instanced_batch, run_instanced_queue_frame)?;
    }
}

// --- 2D Instanced SDF Transparent2d transient cleanup test ---

#[test]
fn instanced_sdf2d_uses_transient_transparent2d_items_that_clear_next_frame() {
    use bevy::camera::{CameraOutputMode, ClearColorConfig, MsaaWriteback};
    use bevy::core_pipeline::tonemapping::{DebandDither, Tonemapping};
    use bevy::ecs::schedule::ScheduleLabel;
    use bevy::render::view::ResolvedCompositingSpace;

    let mut layouts = MeshVertexBufferLayouts::default();
    let quad_mesh = crate::sdf2d::unit_quad();
    let quad_render = make_render_mesh(&quad_mesh, &mut layouts);
    let mut meshes = Assets::<Mesh>::default();
    let quad_handle = meshes.add(quad_mesh);

    let mut world = World::new();
    let mut render_meshes = RenderAssets::<RenderMesh>::default();
    render_meshes.insert(quad_handle.id(), quad_render);
    world.insert_resource(render_meshes);
    world.init_resource::<ViewSortedRenderPhases<Transparent2d>>();

    let view = RetainedViewEntity::new(MainEntity::from(Entity::from_raw_u32(3).unwrap()), None, 0);
    let camera = ExtractedCamera {
        target: None,
        physical_viewport_size: Some(UVec2::new(1280, 720)),
        physical_target_size: Some(UVec2::new(1280, 720)),
        viewport: None,
        schedule: Main.intern(),
        order: 0,
        output_mode: CameraOutputMode::default(),
        msaa_writeback: MsaaWriteback::default(),
        clear_color: ClearColorConfig::default(),
        sorted_camera_index_for_target: 0,
        exposure: 1.0,
        hdr: false,
    };
    world.spawn((make_extracted_view(view), camera, Msaa::Off));

    let foreign_render = world.spawn_empty().id();
    let foreign_main = MainEntity::from(Entity::from_raw_u32(777).unwrap());
    world
        .resource_mut::<ViewSortedRenderPhases<Transparent2d>>()
        .prepare_for_new_frame(view);
    world
        .resource_mut::<ViewSortedRenderPhases<Transparent2d>>()
        .get_mut(&view)
        .unwrap()
        .add_retained(Transparent2d {
            sort_key: bevy::math::FloatOrd(0.0),
            entity: (foreign_render, foreign_main),
            pipeline: foreign_pipeline(),
            draw_function: FOREIGN_DRAW_FN,
            batch_range: 0..1,
            extra_index: bevy::render::render_phase::PhaseItemExtraIndex::None,
            extracted_index: usize::MAX,
            indexed: true,
        });

    let mut rec = Sdf2dBatchRecorder::new();
    rec.push(&SdfMaterial2d::disc(16.0), Vec2::ZERO, 1.0, 0.0);
    let batch_main = MainEntity::from(Entity::from_raw_u32(44).unwrap());
    let batch_entity = world.spawn((batch_main, rec.build_batch(quad_handle.clone()))).id();

    let run_frame = |world: &mut World| {
        world
            .resource_mut::<ViewSortedRenderPhases<Transparent2d>>()
            .prepare_for_new_frame(view);
        world
            .run_system_once(
                |render_meshes: Res<RenderAssets<RenderMesh>>,
                 batches: Query<(Entity, &MainEntity, &InstancedSdf2dBatch)>,
                 mut phases: ResMut<ViewSortedRenderPhases<Transparent2d>>,
                 views: Query<(
                    &ExtractedView,
                    &ExtractedCamera,
                    &Msaa,
                    Option<&RenderLayers>,
                    Option<&Tonemapping>,
                    Option<&DebandDither>,
                    Option<&ResolvedCompositingSpace>,
                )>| {
                    queue_instanced_sdf2d_batches_with(
                        PIPELINE_DRAW_FN,
                        &render_meshes,
                        &batches,
                        &mut phases,
                        &views,
                        |_key, _mesh| Some(pipeline_32b()),
                    );
                },
            )
            .unwrap();
    };

    run_frame(&mut world);
    assert_eq!(
        world
            .resource::<ViewSortedRenderPhases<Transparent2d>>()
            .get(&view)
            .unwrap()
            .items
            .len(),
        2
    );

    world
        .get_mut::<InstancedSdf2dBatch>(batch_entity)
        .unwrap()
        .instances
        .clear();
    run_frame(&mut world);
    {
        let phase = world
            .resource::<ViewSortedRenderPhases<Transparent2d>>()
            .get(&view)
            .unwrap();
        assert_eq!(phase.items.len(), 1);
        assert!(phase.items.contains_key(&(foreign_render, foreign_main)));
    }

    let mut rec2 = Sdf2dBatchRecorder::new();
    rec2.push(&SdfMaterial2d::disc(16.0), Vec2::ZERO, 1.0, 0.0);
    world
        .get_mut::<InstancedSdf2dBatch>(batch_entity)
        .unwrap()
        .instances = rec2.build_batch(quad_handle).instances;
    run_frame(&mut world);
    assert_eq!(
        world
            .resource::<ViewSortedRenderPhases<Transparent2d>>()
            .get(&view)
            .unwrap()
            .items
            .len(),
        2
    );

    world.despawn(batch_entity);
    run_frame(&mut world);
    let phase = world
        .resource::<ViewSortedRenderPhases<Transparent2d>>()
        .get(&view)
        .unwrap();
    assert_eq!(phase.items.len(), 1);
    assert!(phase.items.contains_key(&(foreign_render, foreign_main)));
}

// --- Live GPU offscreen rendering tests (run with `cargo test -- --ignored`) ---

#[cfg(test)]
mod live_gpu {
    use super::*;
    use std::sync::{Arc, Mutex};

    use bevy::camera::RenderTarget;
    use bevy::render::gpu_readback::{Readback, ReadbackComplete};
    use bevy::render::pipelined_rendering::PipelinedRenderingPlugin;
    use bevy::render::render_resource::TextureUsages;
    use bevy::render::{RenderApp, RenderPlugin};
    use bevy::window::ExitCondition;
    use bevy::winit::WinitPlugin;

    use crate::GradMeshPlugin;
    use crate::instanced_2d::InstancedSdf2dGpuBuffer;
    use crate::standalone_pipeline::{StandaloneGpuBuffers, StandaloneMeshHandle};
    #[cfg(feature = "pbr")]
    use crate::instanced_render::InstancedGpuBuffers;

    fn offscreen_gpu_app() -> (App, Handle<Image>, Arc<Mutex<Option<Vec<u8>>>>) {
        let mut app = App::new();
        app.add_plugins(
            DefaultPlugins
                .set(RenderPlugin {
                    synchronous_pipeline_compilation: true,
                    ..default()
                })
                .set(WindowPlugin {
                    primary_window: None,
                    exit_condition: ExitCondition::DontExit,
                    ..default()
                })
                .disable::<WinitPlugin>()
                .disable::<PipelinedRenderingPlugin>(),
        );
        app.add_plugins(GradMeshPlugin);
        app.insert_resource(ClearColor(Color::srgb(0.0, 0.0, 0.0)));

        let mut target = Image::new_target_texture(128, 128, TextureFormat::Rgba8UnormSrgb, None);
        target.texture_descriptor.usage |= TextureUsages::COPY_SRC;
        let target_handle = app.world_mut().resource_mut::<Assets<Image>>().add(target);

        let latest_pixels: Arc<Mutex<Option<Vec<u8>>>> = Arc::new(Mutex::new(None));
        let sink = Arc::clone(&latest_pixels);
        app.world_mut()
            .spawn(Readback::texture(target_handle.clone()))
            .observe(move |ev: On<ReadbackComplete>| {
                *sink.lock().unwrap() = Some(ev.data.clone());
            });

        app.finish();
        app.cleanup();
        (app, target_handle, latest_pixels)
    }

    fn pump_frames_for_readback(
        app: &mut App,
        latest_pixels: &Arc<Mutex<Option<Vec<u8>>>>,
        min_frames: usize,
    ) -> Vec<u8> {
        for _ in 0..min_frames {
            app.update();
        }
        *latest_pixels.lock().unwrap() = None;
        for _ in 0..30 {
            app.update();
            if let Some(bytes) = latest_pixels.lock().unwrap().clone() {
                return bytes;
            }
        }
        panic!("GPU readback did not complete within frame budget");
    }

    fn count_non_black_pixels(rgba: &[u8]) -> (usize, usize) {
        let mut total_lit = 0usize;
        let mut corner_lit = 0usize;
        for y in 0..128usize {
            for x in 0..128usize {
                let idx = (y * 128 + x) * 4;
                if rgba[idx] > 15 || rgba[idx + 1] > 15 || rgba[idx + 2] > 15 {
                    total_lit += 1;
                    if (x < 8 || x >= 120) && (y < 8 || y >= 120) {
                        corner_lit += 1;
                    }
                }
            }
        }
        (total_lit, corner_lit)
    }

    fn render_world_bins_for(
        app: &App,
        main_entity: MainEntity,
    ) -> Vec<(CachedRenderPipelineId, AssetId<Mesh>)> {
        let render_world = app.sub_app(RenderApp).world();
        let phases = render_world.resource::<ViewBinnedRenderPhases<Opaque3d>>();
        let mut out = Vec::new();
        for phase in phases.values() {
            for ((batch_set_key, bin_key), non_mesh) in &phase.non_mesh_items {
                if non_mesh.entities.contains_key(&main_entity) {
                    out.push((batch_set_key.pipeline, bin_key.asset_id.typed::<Mesh>()));
                }
            }
        }
        out
    }

    fn verify_3d_gpu_lifecycle(
        spawn_batch: impl FnOnce(&mut World, Handle<Mesh>) -> Entity,
        swap_mesh: impl FnOnce(&mut World, Entity, Handle<Mesh>),
        set_count: impl Fn(&mut World, Entity, u32, bool),
        read_gpu_counts: impl Fn(&mut World, MainEntity) -> Vec<u32>,
    ) {
        let (mut app, target_handle, latest_pixels) = offscreen_gpu_app();
        app.world_mut().spawn((
            Camera3d::default(),
            RenderTarget::Image(target_handle.into()),
            Transform::from_xyz(0.0, 0.0, 6.0).looking_at(Vec3::ZERO, Vec3::Y),
        ));

        let (cone_handle, meshdata_handle) = {
            let mut meshes = app.world_mut().resource_mut::<Assets<Mesh>>();
            (
                meshes.add(build_32b_shape_mesh()),
                meshes.add(build_48b_mesh_data_mesh()),
            )
        };
        let cone_id = cone_handle.id();
        let meshdata_id = meshdata_handle.id();

        let batch_entity = spawn_batch(app.world_mut(), cone_handle);
        let main_entity = MainEntity::from(batch_entity);

        // 1. Initial 32-byte Shape::cone render
        let pixels_cone = pump_frames_for_readback(&mut app, &latest_pixels, 4);
        let bins_cone = render_world_bins_for(&app, main_entity);
        assert_eq!(bins_cone.len(), 1);
        assert_eq!(bins_cone[0].1, cone_id);
        let (lit_cone, corner_cone) = count_non_black_pixels(&pixels_cone);
        assert!(lit_cone > 40, "32-byte cone should render visible pixels (got {lit_cone})");
        assert_eq!(corner_cone, 0, "32-byte cone should not explode into corners");

        // 2. In-place swap to 48-byte MeshData mesh (with ATTRIBUTE_TANGENT)
        swap_mesh(app.world_mut(), batch_entity, meshdata_handle);
        let pixels_swapped = pump_frames_for_readback(&mut app, &latest_pixels, 4);
        let bins_swapped = render_world_bins_for(&app, main_entity);
        assert_eq!(bins_swapped.len(), 1, "in-place swap must leave 1 bin in Opaque3d::non_mesh_items");
        assert_eq!(bins_swapped[0].1, meshdata_id);
        assert_ne!(bins_swapped[0].0, bins_cone[0].0);
        let (lit_swapped, corner_swapped) = count_non_black_pixels(&pixels_swapped);
        assert!(lit_swapped > 40, "48-byte MeshData should render cleanly (got {lit_swapped})");
        assert_eq!(corner_swapped, 0, "swapped 48-byte MeshData must not explode into corners");

        // 3. Transition instance_count N -> 0 (even with dirty = false)
        set_count(app.world_mut(), batch_entity, 0, false);
        let pixels_zero = pump_frames_for_readback(&mut app, &latest_pixels, 4);
        assert!(render_world_bins_for(&app, main_entity).is_empty());
        assert_eq!(
            read_gpu_counts(app.sub_app_mut(RenderApp).world_mut(), main_entity),
            vec![0]
        );
        assert_eq!(count_non_black_pixels(&pixels_zero).0, 0);

        // 4. Restore to 1 instance, then despawn
        set_count(app.world_mut(), batch_entity, 1, false);
        let pixels_restored = pump_frames_for_readback(&mut app, &latest_pixels, 4);
        assert_eq!(render_world_bins_for(&app, main_entity).len(), 1);
        assert!(count_non_black_pixels(&pixels_restored).0 > 40);

        app.world_mut().despawn(batch_entity);
        let pixels_despawned = pump_frames_for_readback(&mut app, &latest_pixels, 4);
        assert!(render_world_bins_for(&app, main_entity).is_empty());
        assert_eq!(count_non_black_pixels(&pixels_despawned).0, 0);
    }

    #[cfg(feature = "pbr")]
    #[test]
    #[ignore = "requires a live GPU adapter (run with --ignored)"]
    fn live_gpu_instanced_swap_zero_and_despawn() {
        verify_3d_gpu_lifecycle(
            |world, cone| {
                let id = cone.id();
                world
                    .spawn((
                        Mesh3d(cone),
                        make_instanced_batch(id, 1, true),
                        Transform::default(),
                        GlobalTransform::default(),
                    ))
                    .id()
            },
            |world, entity, next| {
                let next_id = next.id();
                let mut e = world.entity_mut(entity);
                *e.get_mut::<Mesh3d>().unwrap() = Mesh3d(next);
                let mut data = e.get_mut::<InstancedBatchData>().unwrap();
                data.mesh_id = next_id;
                data.dirty = true;
            },
            |world, entity, count, dirty| {
                let mut data = world.get_mut::<InstancedBatchData>(entity).unwrap();
                data.instance_count = count;
                data.dirty = dirty;
            },
            |render_world, main_entity| {
                render_world
                    .query::<(&MainEntity, &InstancedGpuBuffers)>()
                    .iter(render_world)
                    .filter(|(m, _)| **m == main_entity)
                    .map(|(_, g)| g.instance_count())
                    .collect()
            },
        );
    }

    #[test]
    #[ignore = "requires a live GPU adapter (run with --ignored)"]
    fn live_gpu_standalone_swap_zero_and_despawn() {
        verify_3d_gpu_lifecycle(
            |world, cone| {
                let id = cone.id();
                world
                    .spawn((
                        make_standalone_batch(id, 1, true),
                        StandaloneMeshHandle(cone),
                        Transform::default(),
                        GlobalTransform::default(),
                    ))
                    .id()
            },
            |world, entity, next| {
                let next_id = next.id();
                let mut e = world.entity_mut(entity);
                e.get_mut::<StandaloneMeshHandle>().unwrap().0 = next;
                let mut data = e.get_mut::<StandaloneBatchData>().unwrap();
                data.mesh_id = next_id;
                data.dirty = true;
            },
            |world, entity, count, dirty| {
                let mut data = world.get_mut::<StandaloneBatchData>(entity).unwrap();
                data.instance_count = count;
                data.dirty = dirty;
            },
            |render_world, main_entity| {
                render_world
                    .query::<(&MainEntity, &StandaloneGpuBuffers)>()
                    .iter(render_world)
                    .filter(|(m, _)| **m == main_entity)
                    .map(|(_, g)| g.instance_count())
                    .collect()
            },
        );
    }

    #[test]
    #[ignore = "requires a live GPU adapter (run with --ignored)"]
    fn live_gpu_instanced_2d_transient_zero_and_despawn() {
        let (mut app, target_handle, latest_pixels) = offscreen_gpu_app();
        app.world_mut().spawn((
            Camera2d,
            Msaa::Off,
            RenderTarget::Image(target_handle.into()),
        ));

        let quad = app
            .world_mut()
            .resource_mut::<Assets<Mesh>>()
            .add(crate::sdf2d::unit_quad());
        let mut rec = Sdf2dBatchRecorder::new();
        rec.push(
            &SdfMaterial2d::disc(24.0).with_color(Color::srgb(0.9, 0.3, 0.2)),
            Vec2::ZERO,
            1.0,
            0.0,
        );
        let batch_entity = app.world_mut().spawn(rec.build_batch(quad)).id();
        let main_entity = MainEntity::from(batch_entity);

        let pixels_on = pump_frames_for_readback(&mut app, &latest_pixels, 4);
        assert!(count_non_black_pixels(&pixels_on).0 > 40);

        app.world_mut()
            .get_mut::<InstancedSdf2dBatch>(batch_entity)
            .unwrap()
            .instances
            .clear();
        let pixels_zero = pump_frames_for_readback(&mut app, &latest_pixels, 4);
        assert_eq!(count_non_black_pixels(&pixels_zero).0, 0);
        {
            let render_world = app.sub_app_mut(RenderApp).world_mut();
            let phases = render_world.resource::<ViewSortedRenderPhases<Transparent2d>>();
            for phase in phases.values() {
                assert!(!phase.items.keys().any(|(_, m)| *m == main_entity));
            }
            let counts: Vec<u32> = render_world
                .query::<(&MainEntity, &InstancedSdf2dGpuBuffer)>()
                .iter(render_world)
                .filter(|(m, _)| **m == main_entity)
                .map(|(_, g)| g.count())
                .collect();
            assert_eq!(counts, vec![0]);
        }

        app.world_mut().despawn(batch_entity);
        let _ = pump_frames_for_readback(&mut app, &latest_pixels, 4);
        let render_world = app.sub_app(RenderApp).world();
        for phase in render_world
            .resource::<ViewSortedRenderPhases<Transparent2d>>()
            .values()
        {
            assert!(!phase.items.keys().any(|(_, m)| *m == main_entity));
        }
    }
}
