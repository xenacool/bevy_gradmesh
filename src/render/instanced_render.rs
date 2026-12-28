//! GPU instanced rendering pipeline for BevyGradmesh.
//!
//! Replaces the entity-per-instance fallback with a custom render phase that
//! issues `draw_indexed` instanced calls via the `instanced.wesl` shader.
//!
//! # Architecture
//!
//! 1. **Batch Data Extraction** - Each frame, `InstancedBatch` components are
//!    extracted to the render world via `ExtractComponent`.
//! 2. **GPU Buffers** - Per-batch transform and property data are uploaded to
//!    GPU vertex buffers with `VertexStepMode::Instance`.
//! 3. **Render Phase** - Batches are queued as `Opaque3d` phase items and
//!    rendered with a single `draw_indexed` call per batch.
//! 4. **Dirty Tracking** - Only dirty batches re-upload GPU data each frame.

use std::mem::size_of;

use bevy::core_pipeline::core_3d::{Opaque3d, Opaque3dBatchSetKey, Opaque3dBinKey};
use bevy::ecs::system::{SystemParamItem, lifetimeless::*};
use bevy::mesh::{MeshVertexBufferLayoutRef, VertexBufferLayout};
use bevy::pbr::{
    MeshPipeline, MeshPipelineKey, SetMeshViewBindGroup, SetMeshViewBindingArrayBindGroup,
    ViewKeyCache,
};
use bevy::prelude::*;
use bevy::render::extract_component::{ExtractComponent, ExtractComponentPlugin};
use bevy::render::mesh::allocator::MeshSlabs;
use bevy::render::mesh::{RenderMesh, RenderMeshBufferInfo, allocator::MeshAllocator};
use bevy::render::render_asset::RenderAssets;
use bevy::render::render_phase::{
    AddRenderCommand, DrawFunctions, PhaseItem, RenderCommand, RenderCommandResult,
    SetItemPipeline, TrackedRenderPass, ViewBinnedRenderPhases,
};
use bevy::render::render_resource::*;
use bevy::render::renderer::RenderDevice;
use bevy::render::sync_world::MainEntity;
use bevy::render::view::ExtractedView;
use bevy::render::{Render, RenderApp, RenderStartup, RenderSystems};

use bevy::prelude::Shader;

use crate::batch::{InstanceProperties, InstanceTransform};
use crate::culling::{self, AABB};
use crate::lod::LodConfig;
use crate::render_pipeline::{
    InstanceBuffer, InstancedStats, QueuedOpaque3dEntities, effective_instance_count,
    new_instance_buffer, upload_instances,
};

// --- Extracted Batch Data ---

/// Extracted batch data for the render world. Contains the mesh handle,
/// instance count, and per-instance transform and property data.
#[derive(Clone, Component, ExtractComponent)]
#[extract_app(RenderApp)]
pub struct InstancedBatchData {
    /// Mesh asset ID.
    pub mesh_id: AssetId<Mesh>,
    /// Number of instances.
    pub instance_count: u32,
    /// One transform per instance.
    pub transforms: Vec<InstanceTransform>,
    /// One set of properties per instance.
    pub properties: Vec<InstanceProperties>,
    /// Whether this batch needs GPU upload this frame.
    pub dirty: bool,
    /// Render state for depth settings.
    pub render_state: crate::RenderState,
    /// Mesh AABB in local space for frustum culling.
    pub mesh_aabb: Option<AABB>,
    /// LOD level index (0=Minimal, 1=Low, 2=Medium, 3=High, 4=Extreme).
    pub lod_level: u8,
    /// LOD transition weight for dither cross-fade (0.0 = fully current, 1.0 = fully next).
    pub lod_transition_weight: f32,
    /// Optional custom shader handle for fragment rendering.
    pub custom_shader: Option<Handle<Shader>>,
}

/// GPU buffers for a single instanced batch.
#[doc(hidden)]
#[derive(Component)]
pub struct InstancedGpuBuffers {
    /// Vertex buffer with one transform-plus-properties record per instance.
    buffer: InstanceBuffer,
    /// Number of instances.
    instance_count: u32,
}

impl InstancedGpuBuffers {
    /// Current GPU instance count recorded for this batch.
    #[cfg(test)]
    pub(crate) fn instance_count(&self) -> u32 {
        self.instance_count
    }
}

/// Render-world tracker of `MainEntity` entries queued by [`InstancedRenderPlugin`].
#[derive(Resource, Default)]
struct InstancedQueuedEntities(QueuedOpaque3dEntities);

// --- Pipeline ---

/// The specialized pipeline for instanced GradMesh rendering.
#[doc(hidden)]
#[derive(Resource)]
pub struct InstancedPipeline {
    /// The base mesh pipeline for specialization.
    mesh_pipeline: MeshPipeline,
    /// Shader handle for the instanced WGSL shader.
    shader: Handle<Shader>,
}

impl InstancedPipeline {
    pub fn new(mesh_pipeline: MeshPipeline, shader: Handle<Shader>) -> Self {
        Self {
            mesh_pipeline,
            shader,
        }
    }
}

/// Specialized pipelines cache for instanced rendering.
#[doc(hidden)]
pub type InstancedPipelineCache = SpecializedMeshPipelines<InstancedPipeline>;

// --- Draw Command ---

/// The draw command tuple for instanced batches.
///
/// `instanced.wesl` reads per-instance transforms and properties from vertex buffer 1 and
/// uses only `@group(0)` (`MeshViewBindGroup::main`) and `@group(1)`
/// (`MeshViewBindGroup::binding_array`) for PBR lighting—never `@group(2)` (`MeshBindGroup`).
/// Dropping `@group(2)` avoids the dynamic UBO offset that `SetMeshBindGroup` requires on
/// WebGL2 downlevel backends when batches are queued as `BinnedRenderPhaseType::NonMesh`.
#[doc(hidden)]
pub type DrawInstancedBatch = (
    SetItemPipeline,
    SetMeshViewBindGroup<0>,
    SetMeshViewBindingArrayBindGroup<1>,
    DrawInstancedBatchImpl,
);

/// Implements the actual draw call for instanced batches.
#[doc(hidden)]
pub struct DrawInstancedBatchImpl;

impl<P: PhaseItem> RenderCommand<P> for DrawInstancedBatchImpl {
    type Param = (SRes<RenderAssets<RenderMesh>>, SRes<MeshAllocator>);
    type ViewQuery = ();
    type ItemQuery = (Read<InstancedGpuBuffers>, Read<InstancedBatchData>);

    #[inline]
    fn render<'w>(
        _item: &P,
        _view: (),
        item_query: Option<(&'w InstancedGpuBuffers, &'w InstancedBatchData)>,
        (meshes, mesh_allocator): SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let mesh_allocator = mesh_allocator.into_inner();

        let Some((gpu_buffers, batch_data)) = item_query else {
            return RenderCommandResult::Skip;
        };
        let draw_count = gpu_buffers.instance_count.min(batch_data.instance_count);
        if draw_count == 0 {
            return RenderCommandResult::Skip;
        }
        let mesh_asset_id = batch_data.mesh_id;

        let Some(gpu_mesh) = meshes.into_inner().get(mesh_asset_id) else {
            return RenderCommandResult::Skip;
        };

        let Some(vertex_buffer_slice) = mesh_allocator.mesh_vertex_slice(&mesh_asset_id) else {
            return RenderCommandResult::Skip;
        };

        // Bind the mesh vertex buffer at location 0
        pass.set_vertex_buffer(0, vertex_buffer_slice.buffer.slice(..));

        // Bind the instanced data buffer at location 1
        let Some(instance_buffer) = gpu_buffers.buffer.buffer() else {
            return RenderCommandResult::Skip;
        };
        pass.set_vertex_buffer(1, instance_buffer.slice(..));

        match &gpu_mesh.buffer_info {
            RenderMeshBufferInfo::Indexed {
                index_format,
                count,
            } => {
                let Some(index_buffer_slice) = mesh_allocator.mesh_index_slice(&mesh_asset_id)
                else {
                    return RenderCommandResult::Skip;
                };

                pass.set_index_buffer(index_buffer_slice.buffer.slice(..), *index_format);

                // Issue the instanced draw call
                pass.draw_indexed(
                    index_buffer_slice.range.start..(index_buffer_slice.range.start + count),
                    vertex_buffer_slice.range.start as i32,
                    0..draw_count,
                );
            }
            RenderMeshBufferInfo::NonIndexed => {
                pass.draw(vertex_buffer_slice.range, 0..draw_count);
            }
        }

        RenderCommandResult::Success
    }
}

// --- Buffer Preparation ---

/// Prepare GPU buffers for instanced batches. Uploads dirty batch data.
fn prepare_instanced_buffers(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    render_queue: Res<bevy::render::renderer::RenderQueue>,
    new_batches: Query<(Entity, &InstancedBatchData), Without<InstancedGpuBuffers>>,
    mut dirty_batches: Query<(&InstancedBatchData, &mut InstancedGpuBuffers)>,
    mut stats: ResMut<InstancedStats>,
) {
    // Create buffers for new batches
    for (entity, batch_data) in &new_batches {
        let effective_count = effective_instance_count(
            batch_data.instance_count,
            &batch_data.transforms,
            &batch_data.properties,
        );
        if effective_count == 0 {
            continue;
        }

        let mut buffer = new_instance_buffer("instanced batch data buffer");
        let uploaded = upload_instances(
            &mut buffer,
            &batch_data.transforms,
            &batch_data.properties,
            effective_count,
            &render_device,
            &render_queue,
            &mut stats,
        );
        commands.entity(entity).insert(InstancedGpuBuffers {
            buffer,
            instance_count: uploaded,
        });
    }

    // Re-upload dirty batches and zero hidden batches
    for (batch_data, mut gpu_buffers) in &mut dirty_batches {
        let effective_count = effective_instance_count(
            batch_data.instance_count,
            &batch_data.transforms,
            &batch_data.properties,
        );
        if effective_count == 0 {
            gpu_buffers.instance_count = 0;
            continue;
        }
        if !batch_data.dirty && gpu_buffers.instance_count == effective_count {
            continue;
        }

        // The buffer vector grows its GPU buffer when the batch got bigger; the draw call
        // always uses the batch's current count.
        let uploaded = upload_instances(
            &mut gpu_buffers.buffer,
            &batch_data.transforms,
            &batch_data.properties,
            effective_count,
            &render_device,
            &render_queue,
            &mut stats,
        );
        gpu_buffers.instance_count = uploaded;
    }
}

// --- Queue System ---

/// Queue instanced batches into the opaque render phase with frustum culling and LOD.
fn queue_instanced_batches(
    opaque_draw_functions: Res<DrawFunctions<Opaque3d>>,
    instanced_pipeline: Option<Res<InstancedPipeline>>,
    mut pipelines: ResMut<InstancedPipelineCache>,
    pipeline_cache: Res<PipelineCache>,
    meshes: Res<RenderAssets<RenderMesh>>,
    mut instanced_batches: Query<(Entity, &MainEntity, &mut InstancedBatchData)>,
    mut opaque_render_phases: ResMut<ViewBinnedRenderPhases<Opaque3d>>,
    mut queued: ResMut<InstancedQueuedEntities>,
    views: Query<&ExtractedView>,
    view_key_cache: Res<ViewKeyCache>,
    mut stats: ResMut<InstancedStats>,
    lod_config: Option<Res<LodConfig>>,
) {
    queued.0.clear_all(&mut opaque_render_phases);

    let Some(instanced_pipeline) = instanced_pipeline else {
        return;
    };
    let draw_instanced = opaque_draw_functions.read().id::<DrawInstancedBatch>();

    queue_instanced_batches_with(
        draw_instanced,
        &meshes,
        &mut instanced_batches,
        &mut opaque_render_phases,
        &mut queued.0,
        &views,
        &view_key_cache,
        &mut stats,
        lod_config.as_deref(),
        |key, mesh| {
            pipelines
                .specialize(&pipeline_cache, &instanced_pipeline, key, &mesh.layout)
                .ok()
        },
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn queue_instanced_batches_with(
    draw_instanced: bevy::render::render_phase::DrawFunctionId,
    meshes: &RenderAssets<RenderMesh>,
    instanced_batches: &mut Query<(Entity, &MainEntity, &mut InstancedBatchData)>,
    opaque_render_phases: &mut ViewBinnedRenderPhases<Opaque3d>,
    queued: &mut QueuedOpaque3dEntities,
    views: &Query<&ExtractedView>,
    view_key_cache: &ViewKeyCache,
    stats: &mut InstancedStats,
    lod_config: Option<&LodConfig>,
    mut specialize: impl FnMut(MeshPipelineKey, &RenderMesh) -> Option<CachedRenderPipelineId>,
) {
    let mut first_view = true;
    for view in views {
        let Some(opaque_phase) = opaque_render_phases.get_mut(&view.retained_view_entity) else {
            continue;
        };

        let Some(&view_key) = view_key_cache.get(&view.retained_view_entity) else {
            continue;
        };
        stats.view_count += 1;
        let counts_lod_changes = std::mem::take(&mut first_view);

        // Extract frustum planes from the view-projection matrix for culling
        let clip_from_world = view.clip_from_world.unwrap_or_else(|| {
            view.clip_from_view * bevy::math::Mat4::from(view.world_from_view.affine().inverse())
        });
        let frustum = culling::FrustumPlanes::from_view_projection(&clip_from_world);

        // Camera world position for LOD distance computation
        let camera_world_pos = view.world_from_view.translation();

        for (render_entity, &main_entity, mut batch_data) in instanced_batches.iter_mut() {
            let instance_count = effective_instance_count(
                batch_data.instance_count,
                &batch_data.transforms,
                &batch_data.properties,
            ) as usize;
            if instance_count == 0 {
                continue;
            }

            let Some(mesh) = meshes.get(batch_data.mesh_id) else {
                continue;
            };

            // Compute LOD from camera distance if LodConfig is available
            if let Some(lod_cfg) = lod_config {
                // Estimate batch distance from the first instance's transformed center.
                let avg_pos = if let (Some(mesh_aabb), Some(first)) =
                    (batch_data.mesh_aabb.as_ref(), batch_data.transforms.first())
                {
                    let mat = Mat4::from_cols(first.col0, first.col1, first.col2, first.col3);
                    mat.transform_point3(mesh_aabb.center)
                } else {
                    camera_world_pos
                };

                let distance = LodConfig::distance_from_camera(&camera_world_pos, &avg_pos);
                let (computed_lod, transition_weight) =
                    lod_cfg.compute_lod(distance, Some(batch_data.lod_level));

                // Update LOD level and transition weight
                if counts_lod_changes && computed_lod != batch_data.lod_level {
                    stats.lod_changed_batches += 1;
                }
                batch_data.lod_level = computed_lod;
                batch_data.lod_transition_weight = transition_weight;
            }

            // Specialize the pipeline for this mesh
            let key = view_key
                | MeshPipelineKey::from_primitive_topology_and_strip_index(
                    mesh.primitive_topology(),
                    mesh.index_format(),
                );

            let Some(pipeline) = specialize(key, mesh) else {
                continue;
            };

            // Perform frustum culling if mesh bounds are available
            let (visible_count, culled_count) = if let Some(ref mesh_aabb) = batch_data.mesh_aabb {
                let visible = culling::count_visible_instances(
                    &frustum,
                    mesh_aabb,
                    &batch_data.transforms[..instance_count],
                );
                (visible, instance_count - visible)
            } else {
                (instance_count, 0)
            };

            // Update stats
            stats.total_instances_before_cull += instance_count;
            stats.culled_instances += culled_count;
            stats.total_instances += visible_count;
            stats.batch_count += 1;
            // Track LOD distribution
            let lod_idx = batch_data.lod_level as usize;
            if lod_idx < 5 {
                stats.lod_distribution[lod_idx] += visible_count;
            }
            if batch_data.lod_transition_weight > 0.0 && batch_data.lod_transition_weight < 1.0 {
                stats.lod_transitioning_instances += visible_count;
            }

            // Skip batches where all instances are culled
            if visible_count == 0 {
                stats.skipped_batches += 1;
                continue;
            }
            stats.draw_calls += 1;
            stats.visible_triangles +=
                visible_count as u64 * crate::render_pipeline::triangles_per_instance(mesh);

            // Add to the opaque render phase and record for next-frame cleanup
            queued.add(
                view.retained_view_entity,
                opaque_phase,
                Opaque3dBatchSetKey {
                    draw_function: draw_instanced,
                    pipeline,
                    material_bind_group_index: None,
                    lightmap_slab: None,
                    slabs: MeshSlabs::default(),
                },
                Opaque3dBinKey {
                    asset_id: batch_data.mesh_id.untyped(),
                },
                (render_entity, main_entity),
            );
        }
    }
}

// --- Plugin ---

#[derive(Resource)]
struct InstancedRenderRegistered;

/// Plugin that wires the GPU instanced pipeline into Bevy's render graph.
pub struct InstancedRenderPlugin;

impl Plugin for InstancedRenderPlugin {
    fn is_unique(&self) -> bool {
        false
    }

    fn build(&self, app: &mut App) {
        if app.world().contains_resource::<InstancedRenderRegistered>() {
            return;
        }
        app.insert_resource(InstancedRenderRegistered);

        if !app.is_plugin_added::<crate::render_pipeline::InstancedStatsPlugin>() {
            app.add_plugins(crate::render_pipeline::InstancedStatsPlugin);
        }

        crate::app_support::load_shared_shader_libraries(app);

        // Without a render sub-app (a headless app or a test), skip
        // `ExtractComponentPlugin` (which attaches a render-world removal observer)
        // and render-graph setup.
        if !crate::app_support::has_render_app(app) {
            return;
        }

        app.add_plugins(ExtractComponentPlugin::<InstancedBatchData>::default());

        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .add_render_command::<Opaque3d, DrawInstancedBatch>()
            .init_resource::<InstancedPipelineCache>()
            .init_resource::<InstancedQueuedEntities>()
            .init_resource::<InstancedStats>()
            .add_systems(
                RenderStartup,
                init_instanced_pipeline.after(bevy::pbr::MeshPipelineSystems),
            )
            .add_systems(
                Render,
                (
                    prepare_instanced_buffers.in_set(RenderSystems::PrepareResources),
                    queue_instanced_batches.in_set(RenderSystems::Queue),
                ),
            );
    }
}

/// Initialize the instanced pipeline resource.
/// Gracefully skips if MeshPipeline is not available (e.g., when bevy_pbr is not loaded).
fn init_instanced_pipeline(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    mesh_pipeline: Option<Res<MeshPipeline>>,
) {
    let Some(mesh_pipeline) = mesh_pipeline else {
        return;
    };
    let path = crate::app_support::instanced_shader_path();
    let shader = asset_server.load(path);
    commands.insert_resource(InstancedPipeline::new(mesh_pipeline.clone(), shader));
}

// --- Pipeline Specialization ---

/// Rewrites a `MeshPipeline`-specialized descriptor into the cross-backend instanced
/// pipeline descriptor used on native, WebGPU, and WebGL2.
///
/// 1. Drops `@group(2)` (`mesh_layout`, unused by `instanced.wesl`), keeping only
///    `[view_main_layout, view_binding_array_layout]` so WebGL2 downlevel targets never
///    demand a dynamic uniform offset on `BinnedRenderPhaseType::NonMesh` items.
/// 2. Restricts vertex buffer 0 to `[POSITION(0), NORMAL(1), optional UV_0(2)]` so extra
///    mesh attributes (vertex colours, tangents, UV1) never collide with per-instance
///    attributes at locations `3..=13`.
fn finalize_instanced_descriptor(
    descriptor: &mut RenderPipelineDescriptor,
    shader: &Handle<Shader>,
    layout: &MeshVertexBufferLayoutRef,
) -> Result<(), SpecializedMeshPipelineError> {
    // Keep only group 0 (`SetMeshViewBindGroup<0>`) and group 1
    // (`SetMeshViewBindingArrayBindGroup<1>`). Group 2 (`MeshBindGroup`) is unused by
    // `instanced.wesl` and requires a dynamic UBO offset on WebGL2 downlevel backends.
    descriptor.layout.truncate(2);

    let mut mesh_attributes = vec![
        Mesh::ATTRIBUTE_POSITION.at_shader_location(0),
        Mesh::ATTRIBUTE_NORMAL.at_shader_location(1),
    ];
    if layout.0.contains(Mesh::ATTRIBUTE_UV_0) {
        mesh_attributes.push(Mesh::ATTRIBUTE_UV_0.at_shader_location(2));
    }
    let mesh_buffer_layout = layout.0.get_layout(&mesh_attributes)?;

    // Use the instanced shader for both vertex and fragment
    descriptor.vertex.shader = shader.clone();
    descriptor.vertex.entry_point = Some("instanced_vertex".into());
    descriptor.label = Some("instanced gradmesh pipeline".into());

    // Add the instanced vertex buffer layout
    // This buffer contains interleaved InstanceTransform + InstanceProperties per instance
    let transform_stride = size_of::<InstanceTransform>() as u64; // 64 bytes = 4xvec4
    let property_stride = size_of::<InstanceProperties>() as u64; // 112 bytes = 7xvec4 (includes deformation + appearance)

    let instance_buffer_layout = VertexBufferLayout {
        array_stride: transform_stride + property_stride,
        step_mode: VertexStepMode::Instance,
        attributes: [
            // InstanceTransform: 4xvec4 at locations 3-6
            (3u32, 0u64, VertexFormat::Float32x4),
            (
                4u32,
                VertexFormat::Float32x4.size(),
                VertexFormat::Float32x4,
            ),
            (
                5u32,
                VertexFormat::Float32x4.size() * 2,
                VertexFormat::Float32x4,
            ),
            (
                6u32,
                VertexFormat::Float32x4.size() * 3,
                VertexFormat::Float32x4,
            ),
            // InstanceProperties: 7xvec4 at locations 7-13 (color, secondary, direction, flags, dash, deformation, appearance)
            (7u32, transform_stride, VertexFormat::Float32x4),
            (
                8u32,
                transform_stride + VertexFormat::Float32x4.size(),
                VertexFormat::Float32x4,
            ),
            (
                9u32,
                transform_stride + VertexFormat::Float32x4.size() * 2,
                VertexFormat::Float32x4,
            ),
            (
                10u32,
                transform_stride + VertexFormat::Float32x4.size() * 3,
                VertexFormat::Float32x4,
            ),
            (
                11u32,
                transform_stride + VertexFormat::Float32x4.size() * 4,
                VertexFormat::Float32x4,
            ),
            (
                12u32,
                transform_stride + VertexFormat::Float32x4.size() * 5,
                VertexFormat::Float32x4,
            ),
            (
                13u32,
                transform_stride + VertexFormat::Float32x4.size() * 6,
                VertexFormat::Float32x4,
            ),
        ]
        .map(|(loc, offset, fmt)| VertexAttribute {
            shader_location: loc,
            format: fmt,
            offset,
        })
        .to_vec(),
    };

    descriptor.vertex.buffers = vec![mesh_buffer_layout, instance_buffer_layout];

    if let Some(fragment) = descriptor.fragment.as_mut() {
        fragment.shader = shader.clone();
        fragment.entry_point = Some("instanced_fragment".into());
    }

    Ok(())
}

impl SpecializedMeshPipeline for InstancedPipeline {
    type Key = MeshPipelineKey;

    fn specialize(
        &self,
        key: Self::Key,
        layout: &MeshVertexBufferLayoutRef,
    ) -> Result<RenderPipelineDescriptor, SpecializedMeshPipelineError> {
        let mut descriptor = self.mesh_pipeline.specialize(key, layout)?;
        finalize_instanced_descriptor(&mut descriptor, &self.shader, layout)?;
        Ok(descriptor)
    }
}

impl crate::batch::BatchRecorder {
    /// Spawns entities with [`InstancedBatchData`] components from the collected
    /// batches. Each batch becomes one entity that the GPU instanced render
    /// pipeline draws with a single `draw_indexed` call.
    ///
    /// Returns the spawned entities so the caller can manage their lifecycle.
    pub fn render_batches(
        &mut self,
        commands: &mut bevy::ecs::system::Commands,
        mut meshes: bevy::ecs::system::ResMut<bevy::asset::Assets<Mesh>>,
        parent: Option<bevy::prelude::Entity>,
    ) -> Vec<bevy::prelude::Entity> {
        use crate::render_pipeline::resolve_batch_mesh;
        use crate::style::BlendMode;

        let mut spawned = Vec::new();

        for (key, batch) in self.non_empty_batches() {
            let (mesh_handle, mesh_aabb, lod_level, buffer_data) =
                resolve_batch_mesh(batch, &mut meshes);
            let custom_shader = match &key.blend_mode {
                BlendMode::Custom(handle) => Some(handle.clone()),
                _ => None,
            };
            let mesh_id = mesh_handle.id();

            let entity_id = commands
                .spawn((
                    Mesh3d(mesh_handle),
                    InstancedBatchData {
                        mesh_id,
                        instance_count: buffer_data.instance_count,
                        transforms: buffer_data.transforms,
                        properties: buffer_data.properties,
                        dirty: batch.is_dirty(),
                        render_state: key.render_state,
                        mesh_aabb,
                        lod_level,
                        lod_transition_weight: 0.0,
                        custom_shader,
                    },
                    Transform::default(),
                    GlobalTransform::default(),
                ))
                .id();

            if let Some(p) = parent {
                commands.entity(p).add_child(entity_id);
            }

            spawned.push(entity_id);
        }

        self.acknowledge_all();
        spawned
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch::InstanceData;
    use crate::shape::{Shape, ShapeDetail, ShapePart};
    use bevy::mesh::MeshVertexBufferLayouts;
    use bevy::render::render_resource::binding_types::{texture_2d, uniform_buffer_sized};
    use std::collections::HashSet;
    use std::num::NonZero;

    fn mock_webgl2_mesh_pipeline_descriptor() -> RenderPipelineDescriptor {
        // Mirrors Bevy 0.20's `MeshPipeline::specialize` on WebGL2 downlevel:
        // - group 0: view main layout (dynamic-offset view + lights UBOs, bound by SetMeshViewBindGroup<0>)
        // - group 1: view binding-array layout (no dynamic offsets, bound by SetMeshViewBindingArrayBindGroup<1>)
        // - group 2: per-mesh UBO layout WITH `has_dynamic_offset: true` (breaks NonMesh phase items if kept!)
        let group0 = BindGroupLayoutDescriptor::new(
            "mock_view_main_layout",
            &BindGroupLayoutEntries::sequential(
                ShaderStages::VERTEX_FRAGMENT,
                (
                    uniform_buffer_sized(true, NonZero::new(64)),
                    uniform_buffer_sized(true, NonZero::new(64)),
                ),
            ),
        );
        let group1 = BindGroupLayoutDescriptor::new(
            "mock_view_binding_array_layout",
            &BindGroupLayoutEntries::single(
                ShaderStages::FRAGMENT,
                texture_2d(TextureSampleType::Float { filterable: true }),
            ),
        );
        let group2_webgl2_mesh_ubo = BindGroupLayoutDescriptor::new(
            "mock_webgl2_mesh_ubo_dynamic_offset",
            &BindGroupLayoutEntries::single(
                ShaderStages::VERTEX_FRAGMENT,
                uniform_buffer_sized(true, NonZero::new(128)),
            ),
        );

        RenderPipelineDescriptor {
            label: Some("opaque_mesh_pipeline".into()),
            layout: vec![group0, group1, group2_webgl2_mesh_ubo],
            vertex: VertexState {
                shader: Handle::default(),
                entry_point: Some("vertex".into()),
                ..default()
            },
            fragment: Some(FragmentState {
                shader: Handle::default(),
                entry_point: Some("fragment".into()),
                targets: vec![None],
                ..default()
            }),
            ..default()
        }
    }

    fn has_dynamic_offset(entry: &BindGroupLayoutEntry) -> bool {
        matches!(
            entry.ty,
            BindingType::Buffer {
                has_dynamic_offset: true,
                ..
            }
        )
    }

    #[test]
    fn webgl2_downlevel_specialization_drops_dynamic_offset_mesh_bind_group() {
        let mut layouts = MeshVertexBufferLayouts::default();
        let mesh = Shape::sphere(1.0, ShapeDetail::Low).build();
        let layout_ref = mesh.get_mesh_vertex_buffer_layout(&mut layouts);

        let mut descriptor = mock_webgl2_mesh_pipeline_descriptor();
        assert_eq!(descriptor.layout.len(), 3);
        assert!(descriptor.layout[2].entries.iter().any(has_dynamic_offset));

        finalize_instanced_descriptor(&mut descriptor, &Handle::default(), &layout_ref)
            .expect("specialization should succeed");

        // Group 2 (mesh UBO with dynamic offset) must be stripped so NonMesh phase items
        // never fail WebGL2 dynamic-offset validation.
        assert_eq!(
            descriptor.layout.len(),
            2,
            "instanced pipeline must bind only group 0 (view main) and group 1 (view binding array)"
        );
        assert_eq!(descriptor.layout[0].label, "mock_view_main_layout");
        assert_eq!(descriptor.layout[1].label, "mock_view_binding_array_layout");
        assert!(
            !descriptor.layout[1].entries.iter().any(has_dynamic_offset),
            "group 1 bound by SetMeshViewBindingArrayBindGroup<1> must require zero dynamic offsets"
        );
        assert_eq!(descriptor.vertex.entry_point.as_deref(), Some("instanced_vertex"));
        assert_eq!(
            descriptor.fragment.as_ref().and_then(|f| f.entry_point.as_deref()),
            Some("instanced_fragment")
        );
    }

    #[test]
    fn vertex_attributes_never_collide_or_exceed_webgl2_limit() {
        const WEBGL2_MAX_VERTEX_ATTRIBUTES: usize = 16;
        let mut layouts = MeshVertexBufferLayouts::default();

        // 1. Standard mesh with UVs
        let standard = Shape::cuboid(Vec3::ONE, 0.0, ShapeDetail::Low).build();
        // 2. Mesh without UVs
        let mut no_uv = Shape::cuboid(Vec3::ONE, 0.0, ShapeDetail::Low).build();
        no_uv.remove_attribute(Mesh::ATTRIBUTE_UV_0);
        // 3. Compound tinted mesh with tangents + UV1 (carries ATTRIBUTE_COLOR, TANGENT, UV_1
        //    which MeshPipeline::specialize normally maps to locations 3, 4, 5!)
        let mut rich = Shape::compound(vec![
            ShapePart::new(Shape::sphere(0.5, ShapeDetail::Low)).with_tint(Color::srgb(1.0, 0.2, 0.2)),
        ])
        .build();
        let vcount = rich.count_vertices();
        rich.insert_attribute(Mesh::ATTRIBUTE_TANGENT, vec![[1.0f32, 0.0, 0.0, 1.0]; vcount]);
        rich.insert_attribute(Mesh::ATTRIBUTE_UV_1, vec![[0.0f32, 0.0]; vcount]);

        for (label, mesh, expected_mesh_attrs) in [
            ("standard_uv", &standard, 3usize),
            ("no_uv", &no_uv, 2usize),
            ("rich_compound_tinted", &rich, 3usize),
        ] {
            let layout_ref = mesh.get_mesh_vertex_buffer_layout(&mut layouts);
            let mut descriptor = mock_webgl2_mesh_pipeline_descriptor();
            finalize_instanced_descriptor(&mut descriptor, &Handle::default(), &layout_ref)
                .unwrap_or_else(|e| panic!("{label}: specialize failed: {e:?}"));

            assert_eq!(descriptor.vertex.buffers.len(), 2, "{label}: expected 2 vertex buffers");
            assert_eq!(
                descriptor.vertex.buffers[0].attributes.len(),
                expected_mesh_attrs,
                "{label}: unexpected mesh buffer attribute count"
            );
            assert_eq!(
                descriptor.vertex.buffers[1].array_stride,
                size_of::<InstanceData>() as u64,
                "{label}: instance buffer stride must match InstanceData"
            );

            let mut seen_locations = HashSet::new();
            for buf in &descriptor.vertex.buffers {
                for attr in &buf.attributes {
                    assert!(
                        seen_locations.insert(attr.shader_location),
                        "{label}: duplicate shader_location {}",
                        attr.shader_location
                    );
                }
            }
            assert!(
                seen_locations.len() <= WEBGL2_MAX_VERTEX_ATTRIBUTES,
                "{label}: {} vertex attributes exceed WebGL2 limit of {WEBGL2_MAX_VERTEX_ATTRIBUTES}",
                seen_locations.len()
            );
        }
    }

    #[test]
    fn instanced_shader_never_references_group_2_or_mesh_bindings() {
        let src = include_str!("../shader/instanced.wesl");
        assert!(
            !src.contains("mesh_bindings") && !src.contains("mesh_functions"),
            "instanced.wesl must not import per-entity mesh_bindings/mesh_functions"
        );
        assert!(
            !src.contains("@group(2)") && !src.contains("@group(3)"),
            "instanced.wesl must only rely on view bind groups 0 and 1"
        );
        assert!(src.contains("fn instanced_vertex("));
        assert!(src.contains("fn instanced_fragment("));
    }
}
