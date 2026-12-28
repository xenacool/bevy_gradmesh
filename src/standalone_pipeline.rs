//! Standalone GradMesh render pipeline - no PBR dependency.
//!
//! This module provides a complete render pipeline for GradMesh that bypasses
//! Bevy's PBR system entirely. Unlike the `ExtendedMaterial` path which inherits
//! the full PBR pipeline (lighting, shadows, prepass, deferred rendering), this
//! standalone pipeline uses a simple vertex+fragment shader that only performs
//! gradient shading and blend modes.
//!
//! # Key Benefits
//!
//! - **Zero descriptor pool pressure**: One pipeline, one bind group layout,
//!   one descriptor set. All material variation via per-instance vertex attributes.
//! - **No PBR overhead**: No prepass, no shadows, no deferred rendering.
//! - **Mobile-friendly**: Works on Mali-G715, Adreno, and any GPU with limited
//!   descriptor pool capacity.
//! - **Faster compilation**: One shader pipeline instead of N specializations.
//!
//! # Architecture
//!
//! The standalone pipeline reuses the `Opaque3d` binned render phase (like the
//! existing `InstancedRenderPlugin`) but replaces the PBR-dependent shader with
//! a pure shader (`standalone.wesl`) that only imports `bevy_render::view::View`.
//! The pipeline is specialized only on view state (MSAA, target format) and mesh
//! topology, never on material, so all batches share a single specialization.
//!
//! This module depends on `bevy_render` and `bevy_core_pipeline` only - nothing
//! from `bevy_pbr`. The camera is bound through its own `ViewUniform` bind group
//! and meshes are bound straight from the `MeshAllocator`.
//!
//! ```text
//! StandalonePipeline
//! |-- One bind group: the camera `ViewUniform` (dynamic offset)
//! |-- Reuses Opaque3d binned render phase
//! |-- Per-batch vertex buffer (transforms + properties)
//! +-- Standalone shader (no PBR imports)
//! ```

use std::mem::size_of;

use bevy::core_pipeline::core_3d::CORE_3D_DEPTH_FORMAT;
use bevy::core_pipeline::core_3d::{Opaque3d, Opaque3dBatchSetKey, Opaque3dBinKey};
use bevy::ecs::system::{SystemParamItem, lifetimeless::*};
use bevy::mesh::{MeshVertexBufferLayoutRef, VertexBufferLayout};
use bevy::prelude::*;
use bevy::render::extract_component::{ExtractComponent, ExtractComponentPlugin};
use bevy::render::mesh::allocator::MeshSlabs;
use bevy::render::mesh::{RenderMesh, RenderMeshBufferInfo, allocator::MeshAllocator};
use bevy::render::render_asset::RenderAssets;
use bevy::render::render_phase::{
    AddRenderCommand, DrawFunctions, PhaseItem, RenderCommand, RenderCommandResult,
    SetItemPipeline, TrackedRenderPass, ViewBinnedRenderPhases,
};
use bevy::render::render_resource::binding_types::uniform_buffer;
use bevy::render::render_resource::*;
use bevy::render::renderer::RenderDevice;
use bevy::render::sync_world::MainEntity;
use bevy::render::view::{ExtractedView, Msaa, ViewUniform, ViewUniformOffset, ViewUniforms};
use bevy::render::{Render, RenderApp, RenderStartup, RenderSystems};

use crate::batch::{InstanceProperties, InstanceTransform};
use crate::culling::{self, AABB};
use crate::render_pipeline::{
    InstanceBuffer, InstancedStats, QueuedOpaque3dEntities, effective_instance_count,
    new_instance_buffer, upload_instances,
};

// --- Extracted Batch Data ---

/// Extracted batch data for the standalone render world.
#[derive(Clone, Component, ExtractComponent)]
#[extract_app(RenderApp)]
pub struct StandaloneBatchData {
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
    /// Mesh AABB in local space for frustum culling.
    pub mesh_aabb: Option<AABB>,
    /// LOD level index.
    pub lod_level: u8,
}

/// Keeps a batch's mesh asset alive for as long as the batch entity exists.
///
/// Only the asset id travels to the render world, so without this strong handle the mesh is
/// freed as soon as `render_standalone_batches` returns and a batch that is spawned once
/// would never be drawn.
#[doc(hidden)]
#[derive(Component)]
pub struct StandaloneMeshHandle(#[allow(dead_code)] pub Handle<Mesh>);

/// GPU buffers for a single standalone instanced batch.
#[doc(hidden)]
#[derive(Component)]
pub struct StandaloneGpuBuffers {
    /// Vertex buffer with one transform-plus-properties record per instance.
    buffer: InstanceBuffer,
    /// Number of instances.
    instance_count: u32,
}

impl StandaloneGpuBuffers {
    /// Current GPU instance count recorded for this batch.
    #[cfg(test)]
    pub(crate) fn instance_count(&self) -> u32 {
        self.instance_count
    }
}

/// Render-world tracker of `MainEntity` entries queued by [`StandaloneRenderPlugin`].
#[derive(Resource, Default)]
struct StandaloneQueuedEntities(QueuedOpaque3dEntities);

// --- Pipeline ---

/// The standalone pipeline for GradMesh rendering (no PBR).
#[doc(hidden)]
#[derive(Resource, Clone)]
pub struct StandalonePipeline {
    /// Layout of the camera bind group (group 0).
    view_layout: BindGroupLayoutDescriptor,
    /// Shader handle for the standalone shader.
    shader: Handle<Shader>,
}

impl StandalonePipeline {
    pub fn new(shader: Handle<Shader>) -> Self {
        let view_layout = BindGroupLayoutDescriptor::new(
            "standalone gradmesh view layout",
            &BindGroupLayoutEntries::single(
                ShaderStages::VERTEX_FRAGMENT,
                uniform_buffer::<ViewUniform>(true),
            ),
        );
        Self {
            view_layout,
            shader,
        }
    }
}

/// Camera bind group shared by every standalone batch.
#[doc(hidden)]
#[derive(Resource)]
pub struct StandaloneViewBindGroup(BindGroup);

/// Specialized pipelines cache for standalone rendering.
#[doc(hidden)]
pub type StandalonePipelineCache = SpecializedMeshPipelines<StandalonePipeline>;

/// Pipeline key - depends only on view state and mesh topology, never on
/// material, so all standalone batches on a view share the same pipeline.
#[doc(hidden)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct StandalonePipelineKey {
    /// MSAA sample count of the view.
    pub msaa_samples: u32,
    /// Colour target format of the view.
    pub target_format: TextureFormat,
    /// Primitive topology of the mesh.
    pub topology: PrimitiveTopology,
    /// Index format, required by wgpu for strip topologies.
    pub strip_index_format: Option<IndexFormat>,
}

impl StandalonePipelineKey {
    /// Build a key from the view's MSAA and target format plus a mesh's topology.
    pub fn new(
        msaa_samples: u32,
        target_format: TextureFormat,
        topology: PrimitiveTopology,
        index_format: Option<IndexFormat>,
    ) -> Self {
        Self {
            msaa_samples,
            target_format,
            topology,
            strip_index_format: if topology.is_strip() {
                index_format
            } else {
                None
            },
        }
    }
}

impl SpecializedMeshPipeline for StandalonePipeline {
    type Key = StandalonePipelineKey;

    fn specialize(
        &self,
        key: Self::Key,
        layout: &MeshVertexBufferLayoutRef,
    ) -> Result<RenderPipelineDescriptor, SpecializedMeshPipelineError> {
        // Per-vertex mesh buffer: position, normal, uv at locations 0-2.
        let mesh_buffer_layout = layout.0.get_layout(&[
            Mesh::ATTRIBUTE_POSITION.at_shader_location(0),
            Mesh::ATTRIBUTE_NORMAL.at_shader_location(1),
            Mesh::ATTRIBUTE_UV_0.at_shader_location(2),
        ])?;

        let mut descriptor = RenderPipelineDescriptor {
            label: Some("standalone gradmesh pipeline".into()),
            layout: vec![self.view_layout.clone()],
            vertex: VertexState {
                shader: self.shader.clone(),
                entry_point: Some("vs_standalone".into()),
                buffers: vec![mesh_buffer_layout],
                ..default()
            },
            fragment: Some(FragmentState {
                shader: self.shader.clone(),
                entry_point: Some("fs_standalone".into()),
                targets: vec![Some(ColorTargetState {
                    format: key.target_format,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                })],
                ..default()
            }),
            primitive: PrimitiveState {
                topology: key.topology,
                strip_index_format: key.strip_index_format,
                front_face: FrontFace::Ccw,
                cull_mode: None,
                ..default()
            },
            depth_stencil: Some(DepthStencilState {
                format: CORE_3D_DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(CompareFunction::Greater),
                stencil: StencilState::default(),
                bias: DepthBiasState::default(),
            }),
            multisample: MultisampleState {
                count: key.msaa_samples,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            ..default()
        };

        // Add the instanced vertex buffer layout
        let transform_stride = size_of::<InstanceTransform>() as u64;
        let property_stride = size_of::<InstanceProperties>() as u64;

        descriptor.vertex.buffers.push(VertexBufferLayout {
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
                // InstanceProperties: 7xvec4 at locations 7-13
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
        });

        Ok(descriptor)
    }
}

// --- Draw Command ---

/// The draw command tuple for standalone batches.
#[doc(hidden)]
pub type DrawStandaloneBatch = (
    SetItemPipeline,
    SetStandaloneViewBindGroup<0>,
    DrawStandaloneBatchImpl,
);

/// Binds the camera `ViewUniform` bind group at group `I`.
pub struct SetStandaloneViewBindGroup<const I: usize>;

impl<P: PhaseItem, const I: usize> RenderCommand<P> for SetStandaloneViewBindGroup<I> {
    type Param = SRes<StandaloneViewBindGroup>;
    type ViewQuery = Read<ViewUniformOffset>;
    type ItemQuery = ();

    #[inline]
    fn render<'w>(
        _item: &P,
        view_uniform_offset: &'w ViewUniformOffset,
        _entity: Option<()>,
        view_bind_group: SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        pass.set_bind_group(
            I,
            &view_bind_group.into_inner().0,
            &[view_uniform_offset.offset],
        );
        RenderCommandResult::Success
    }
}

/// Implements the actual draw call for standalone batches.
#[doc(hidden)]
pub struct DrawStandaloneBatchImpl;

impl<P: PhaseItem> RenderCommand<P> for DrawStandaloneBatchImpl {
    type Param = (SRes<RenderAssets<RenderMesh>>, SRes<MeshAllocator>);
    type ViewQuery = ();
    type ItemQuery = (Read<StandaloneGpuBuffers>, Read<StandaloneBatchData>);

    #[inline]
    fn render<'w>(
        _item: &P,
        _view: (),
        item_query: Option<(&'w StandaloneGpuBuffers, &'w StandaloneBatchData)>,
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

/// Prepare GPU buffers for standalone instanced batches.
fn prepare_standalone_buffers(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    render_queue: Res<bevy::render::renderer::RenderQueue>,
    new_batches: Query<(Entity, &StandaloneBatchData), Without<StandaloneGpuBuffers>>,
    mut dirty_batches: Query<(&StandaloneBatchData, &mut StandaloneGpuBuffers)>,
    mut stats: ResMut<InstancedStats>,
) {
    for (entity, batch_data) in &new_batches {
        let effective_count = effective_instance_count(
            batch_data.instance_count,
            &batch_data.transforms,
            &batch_data.properties,
        );
        if effective_count == 0 {
            continue;
        }

        let mut buffer = new_instance_buffer("standalone instanced batch data buffer");
        let uploaded = upload_instances(
            &mut buffer,
            &batch_data.transforms,
            &batch_data.properties,
            effective_count,
            &render_device,
            &render_queue,
            &mut stats,
        );
        commands.entity(entity).insert(StandaloneGpuBuffers {
            buffer,
            instance_count: uploaded,
        });
    }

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

/// Queue standalone batches into the opaque render phase.
fn queue_standalone_batches(
    opaque_draw_functions: Res<DrawFunctions<Opaque3d>>,
    standalone_pipeline: Option<Res<StandalonePipeline>>,
    mut pipelines: ResMut<StandalonePipelineCache>,
    pipeline_cache: Res<PipelineCache>,
    meshes: Res<RenderAssets<RenderMesh>>,
    standalone_batches: Query<(Entity, &MainEntity, &StandaloneBatchData)>,
    mut opaque_render_phases: ResMut<ViewBinnedRenderPhases<Opaque3d>>,
    mut queued: ResMut<StandaloneQueuedEntities>,
    views: Query<(&ExtractedView, &Msaa)>,
    mut stats: ResMut<InstancedStats>,
) {
    queued.0.clear_all(&mut opaque_render_phases);

    let Some(standalone_pipeline) = standalone_pipeline else {
        return;
    };
    let draw_standalone = opaque_draw_functions.read().id::<DrawStandaloneBatch>();

    queue_standalone_batches_with(
        draw_standalone,
        &meshes,
        &standalone_batches,
        &mut opaque_render_phases,
        &mut queued.0,
        &views,
        &mut stats,
        |key, mesh| {
            pipelines
                .specialize(&pipeline_cache, &standalone_pipeline, key, &mesh.layout)
                .ok()
        },
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn queue_standalone_batches_with(
    draw_standalone: bevy::render::render_phase::DrawFunctionId,
    meshes: &RenderAssets<RenderMesh>,
    standalone_batches: &Query<(Entity, &MainEntity, &StandaloneBatchData)>,
    opaque_render_phases: &mut ViewBinnedRenderPhases<Opaque3d>,
    queued: &mut QueuedOpaque3dEntities,
    views: &Query<(&ExtractedView, &Msaa)>,
    stats: &mut InstancedStats,
    mut specialize: impl FnMut(StandalonePipelineKey, &RenderMesh) -> Option<CachedRenderPipelineId>,
) {
    for (view, msaa) in views {
        let Some(opaque_phase) = opaque_render_phases.get_mut(&view.retained_view_entity) else {
            continue;
        };
        stats.view_count += 1;

        let clip_from_world = view.clip_from_world.unwrap_or_else(|| {
            view.clip_from_view * bevy::math::Mat4::from(view.world_from_view.affine().inverse())
        });
        let frustum = culling::FrustumPlanes::from_view_projection(&clip_from_world);

        for (render_entity, &main_entity, batch_data) in standalone_batches {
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

            // Specialize the pipeline on view state and mesh topology only.
            let key = StandalonePipelineKey::new(
                msaa.samples(),
                view.target_format,
                mesh.primitive_topology(),
                mesh.index_format(),
            );

            let Some(pipeline) = specialize(key, mesh) else {
                continue;
            };

            // Frustum culling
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

            stats.total_instances_before_cull += instance_count;
            stats.culled_instances += culled_count;
            stats.total_instances += visible_count;
            stats.batch_count += 1;
            // No distance-based LOD here: record the level fixed at spawn time.
            if let Some(slot) = stats.lod_distribution.get_mut(batch_data.lod_level as usize) {
                *slot += visible_count;
            }

            if visible_count == 0 {
                stats.skipped_batches += 1;
                continue;
            }
            stats.draw_calls += 1;
            stats.visible_triangles +=
                visible_count as u64 * crate::render_pipeline::triangles_per_instance(mesh);

            queued.add(
                view.retained_view_entity,
                opaque_phase,
                Opaque3dBatchSetKey {
                    draw_function: draw_standalone,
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
struct StandaloneRenderRegistered;

/// Plugin that wires the standalone GPU instanced pipeline into Bevy's render graph.
///
/// This bypasses Bevy's PBR system entirely, using a simple vertex+fragment shader
/// that only performs gradient shading and blend modes. Ideal for mobile GPUs with
/// limited descriptor pool capacity.
pub struct StandaloneRenderPlugin;

impl Plugin for StandaloneRenderPlugin {
    fn is_unique(&self) -> bool {
        false
    }

    fn build(&self, app: &mut App) {
        if app
            .world()
            .contains_resource::<StandaloneRenderRegistered>()
        {
            return;
        }
        app.insert_resource(StandaloneRenderRegistered);

        if !app.is_plugin_added::<crate::render_pipeline::InstancedStatsPlugin>() {
            app.add_plugins(crate::render_pipeline::InstancedStatsPlugin);
        }

        // Without a render sub-app (a headless app or a test), skip shader embedding,
        // `ExtractComponentPlugin` (which attaches a render-world removal observer),
        // and render-graph setup.
        if !crate::app_support::has_render_app(app) {
            return;
        }

        if crate::app_support::has_embedded_registry(app) {
            crate::app_support::load_shared_shader_libraries(app);
            bevy::asset::embedded_asset!(app, "shader/standalone.wesl");
        }
        app.add_plugins(ExtractComponentPlugin::<StandaloneBatchData>::default());

        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .add_render_command::<Opaque3d, DrawStandaloneBatch>()
            .init_resource::<StandalonePipelineCache>()
            .init_resource::<StandaloneQueuedEntities>()
            // Also initialised by `InstancedRenderPlugin`; `init_resource` is a no-op
            // when it already exists, so the standalone plugin works on its own.
            .init_resource::<InstancedStats>()
            .add_systems(RenderStartup, init_standalone_pipeline)
            .add_systems(
                Render,
                (
                    prepare_standalone_buffers.in_set(RenderSystems::PrepareResources),
                    prepare_standalone_view_bind_group.in_set(RenderSystems::PrepareBindGroups),
                    queue_standalone_batches.in_set(RenderSystems::Queue),
                ),
            );
    }
}

/// Initialize the standalone pipeline resource.
fn init_standalone_pipeline(mut commands: Commands, asset_server: Res<AssetServer>) {
    use bevy::asset::AssetPath;
    let path = AssetPath::from_path_buf(bevy::asset::embedded_path!("shader/standalone.wesl"))
        .with_source("embedded");
    let shader = asset_server.load(path);
    commands.insert_resource(StandalonePipeline::new(shader));
}

/// Build the camera bind group from the shared `ViewUniforms` buffer.
fn prepare_standalone_view_bind_group(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    pipeline_cache: Res<PipelineCache>,
    view_uniforms: Res<ViewUniforms>,
    standalone_pipeline: Option<Res<StandalonePipeline>>,
) {
    let Some(standalone_pipeline) = standalone_pipeline else {
        return;
    };
    let Some(view_binding) = view_uniforms.uniforms.binding() else {
        return;
    };
    let bind_group = render_device.create_bind_group(
        "standalone gradmesh view bind group",
        &pipeline_cache.get_bind_group_layout(&standalone_pipeline.view_layout),
        &BindGroupEntries::single(view_binding),
    );
    commands.insert_resource(StandaloneViewBindGroup(bind_group));
}

// --- Spawn API ---

/// Spawn standalone batch entities from a `BatchRecorder`.
///
/// This is the standalone equivalent of `BatchRecorder::render_batches()`.
/// Instead of using `InstancedBatchData` (which goes through the PBR pipeline),
/// it uses `StandaloneBatchData` which goes through the standalone pipeline.
pub fn render_standalone_batches(
    recorder: &mut crate::batch::BatchRecorder,
    commands: &mut bevy::ecs::system::Commands,
    mut meshes: bevy::ecs::system::ResMut<bevy::asset::Assets<Mesh>>,
    parent: Option<bevy::prelude::Entity>,
) -> Vec<bevy::prelude::Entity> {
    use crate::render_pipeline::resolve_batch_mesh;

    let mut spawned = Vec::new();

    for (_, batch) in recorder.non_empty_batches() {
        let (mesh_handle, mesh_aabb, lod_level, buffer_data) =
            resolve_batch_mesh(batch, &mut meshes);
        let mesh_id = mesh_handle.id();

        let entity_id = commands
            .spawn((
                StandaloneBatchData {
                    mesh_id,
                    instance_count: buffer_data.instance_count,
                    transforms: buffer_data.transforms,
                    properties: buffer_data.properties,
                    dirty: batch.is_dirty(),
                    mesh_aabb,
                    lod_level,
                },
                StandaloneMeshHandle(mesh_handle),
                Transform::default(),
                GlobalTransform::default(),
            ))
            .id();

        if let Some(p) = parent {
            commands.entity(p).add_child(entity_id);
        }

        spawned.push(entity_id);
    }

    recorder.acknowledge_all();

    spawned
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standalone_pipeline_key_depends_only_on_view_and_topology() {
        let a = StandalonePipelineKey::new(
            4,
            TextureFormat::Rgba8UnormSrgb,
            PrimitiveTopology::TriangleList,
            Some(IndexFormat::Uint32),
        );
        let b = StandalonePipelineKey::new(
            4,
            TextureFormat::Rgba8UnormSrgb,
            PrimitiveTopology::TriangleList,
            Some(IndexFormat::Uint16),
        );
        // Index format only matters for strip topologies.
        assert_eq!(a, b);

        let strip_a = StandalonePipelineKey::new(
            1,
            TextureFormat::Rgba8UnormSrgb,
            PrimitiveTopology::TriangleStrip,
            Some(IndexFormat::Uint32),
        );
        let strip_b = StandalonePipelineKey::new(
            1,
            TextureFormat::Rgba8UnormSrgb,
            PrimitiveTopology::TriangleStrip,
            Some(IndexFormat::Uint16),
        );
        assert_ne!(strip_a, strip_b);
        assert_ne!(a, strip_a);
    }
}
