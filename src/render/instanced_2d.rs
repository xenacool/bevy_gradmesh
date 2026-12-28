//! 2D GPU instanced batching for [`SdfMaterial2d`] shapes on one shared unit quad.
//!
//! Batches thousands of heterogeneous 2D SDF shapes (rectangles, ellipses, discs,
//! polygons, stars, rims, arcs, borders, gradients) into a single `Transparent2d`
//! instanced draw call using only `@group(0)` (`Mesh2dViewBindGroup`) and a
//! per-instance vertex buffer (`VertexStepMode::Instance`) for full WebGL2
//! downlevel compatibility.

use std::mem::size_of;

use bevy::camera::visibility::RenderLayers;
use bevy::core_pipeline::core_2d::Transparent2d;
use bevy::core_pipeline::tonemapping::{DebandDither, Tonemapping};
use bevy::ecs::system::{SystemParamItem, lifetimeless::*};
use bevy::math::FloatOrd;
use bevy::mesh::{MeshVertexBufferLayoutRef, VertexBufferLayout};
use bevy::prelude::*;
use bevy::render::camera::ExtractedCamera;
use bevy::render::extract_component::{ExtractComponent, ExtractComponentPlugin};
use bevy::render::mesh::allocator::MeshAllocator;
use bevy::render::mesh::{RenderMesh, RenderMeshBufferInfo};
use bevy::render::render_asset::RenderAssets;
use bevy::render::render_phase::{
    AddRenderCommand, DrawFunctions, PhaseItem, RenderCommand, RenderCommandResult,
    SetItemPipeline, TrackedRenderPass, ViewSortedRenderPhases,
};
use bevy::render::render_resource::*;
use bevy::render::renderer::{RenderDevice, RenderQueue};
use bevy::render::sync_world::MainEntity;
use bevy::render::view::{ExtractedView, Msaa, ResolvedCompositingSpace};
use bevy::render::{Render, RenderApp, RenderStartup, RenderSystems};
use bevy::shader::ShaderDefVal;
use bevy::sprite_render::{
    Mesh2dPipeline, Mesh2dPipelineKey, Mesh2dRenderPlugin, SetMesh2dViewBindGroup,
    init_mesh_2d_pipeline, tonemapping_pipeline_key,
};

use crate::sdf2d::{SdfMaterial2d, unit_quad};

/// Per-instance GPU record uploaded via `VertexStepMode::Instance` (144 bytes).
#[derive(Debug, Clone, Copy, Default, ShaderType)]
pub struct Sdf2dInstance {
    /// `(tx, ty, tz, rotation_z_radians)`.
    pub xform: Vec4,
    /// Primary sRGB colour + alpha.
    pub color: Vec4,
    /// Secondary sRGB colour + alpha.
    pub secondary_color: Vec4,
    /// Border sRGB colour + alpha.
    pub border_color: Vec4,
    /// `(kind_code, rim_width, arc_start, arc_span)`.
    pub shape: Vec4,
    /// `(size.x, size.y, corner_radius, padding)`.
    pub size: Vec4,
    /// `(dir.x, dir.y, mode, mix_space)`.
    pub gradient: Vec4,
    /// `(len_or_count, gap, offset, snap)`.
    pub dash: Vec4,
    /// `(sides, inner_ratio, border_width, unit_flags)`.
    pub params: Vec4,
}

impl Sdf2dInstance {
    /// Builds an instance record from a [`SdfMaterial2d`], 2D position, `z` layer,
    /// and Z-axis rotation in radians.
    #[must_use]
    pub fn from_material(material: &SdfMaterial2d, position: Vec2, z: f32, rotation_z: f32) -> Self {
        let u = material.uniform;
        Self {
            xform: Vec4::new(position.x, position.y, z, rotation_z),
            color: u.color,
            secondary_color: u.secondary_color,
            border_color: u.border_color,
            shape: u.shape,
            size: u.size,
            gradient: u.gradient,
            dash: u.dash,
            params: Vec4::new(u.params.x, u.params.y, u.params.z, u.flags.x),
        }
    }
}

/// CPU-side builder for collecting heterogeneous 2D SDF instances and spawning
/// a single instanced [`InstancedSdf2dBatch`] entity.
#[derive(Debug, Clone, Default)]
pub struct Sdf2dBatchRecorder {
    instances: Vec<Sdf2dInstance>,
    layers: RenderLayers,
    sort_z: f32,
}

impl Sdf2dBatchRecorder {
    /// Creates an empty 2D SDF batch recorder on default layer 0.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Assigns [`RenderLayers`] for the spawned batch entity.
    #[must_use]
    pub fn with_render_layers(mut self, layers: RenderLayers) -> Self {
        self.layers = layers;
        self
    }

    /// Overrides the batch's `Transparent2d` sort key `z`.
    #[must_use]
    pub fn with_sort_z(mut self, z: f32) -> Self {
        self.sort_z = z;
        self
    }

    /// Appends one [`SdfMaterial2d`] instance at `(position, z)` with `rotation_z` radians.
    ///
    /// Supports `Rect`, `Ellipse`/`Disc`, `Polygon`, and `Star` shapes (with rims,
    /// arcs, borders, gradients, and screen-space rim/border widths). Vertex-array
    /// kinds (`ArbitraryPolygon`, `Segment`, `QuadraticBezier`, `Csg`) fall back
    /// to a rounded rectangle because per-shape vertex tables do not fit in the
    /// 144-byte per-instance stride.
    pub fn push(&mut self, material: &SdfMaterial2d, position: Vec2, z: f32, rotation_z: f32) {
        self.instances
            .push(Sdf2dInstance::from_material(material, position, z, rotation_z));
    }

    /// Appends a pre-built [`Sdf2dInstance`].
    pub fn push_instance(&mut self, instance: Sdf2dInstance) {
        self.instances.push(instance);
    }

    /// Number of recorded instances.
    #[must_use]
    pub fn len(&self) -> usize {
        self.instances.len()
    }

    /// Returns `true` if no instances have been recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.instances.is_empty()
    }

    /// Clears recorded instances while retaining allocated capacity.
    pub fn clear(&mut self) {
        self.instances.clear();
    }

    /// Finalizes the batch, sorting instances back-to-front by `z` so alpha
    /// blending composites deterministically inside the single draw call.
    #[must_use]
    pub fn build_batch(&self, quad_mesh: Handle<Mesh>) -> InstancedSdf2dBatch {
        let mut sorted = self.instances.clone();
        sorted.sort_by(|a, b| a.xform.z.total_cmp(&b.xform.z));
        let sort_z = sorted.last().map_or(self.sort_z, |last| last.xform.z.max(self.sort_z));
        InstancedSdf2dBatch {
            mesh: quad_mesh,
            instances: sorted,
            sort_z,
            layers: self.layers.clone(),
            dirty: true,
        }
    }

    /// Spawns a single entity holding the instanced 2D SDF batch.
    pub fn spawn(
        &self,
        commands: &mut Commands,
        meshes: &mut Assets<Mesh>,
    ) -> Entity {
        let quad = meshes.add(unit_quad());
        let batch = self.build_batch(quad);
        commands.spawn((batch, self.layers.clone())).id()
    }
}

/// Extracted component holding one GPU-instanced 2D SDF batch.
#[derive(Clone, Component, ExtractComponent)]
#[extract_app(RenderApp)]
pub struct InstancedSdf2dBatch {
    /// Strong handle to the shared unit quad mesh so the asset stays alive.
    pub mesh: Handle<Mesh>,
    /// Per-instance SDF records (drawn back-to-front in slice order).
    pub instances: Vec<Sdf2dInstance>,
    /// `Transparent2d` phase sort key.
    pub sort_z: f32,
    /// Camera render layers allowed to draw this batch.
    pub layers: RenderLayers,
    /// Set to `true` when `instances` changed and need GPU re-upload.
    pub dirty: bool,
}

#[doc(hidden)]
#[derive(Component)]
pub struct InstancedSdf2dGpuBuffer {
    buffer: BufferVec<Sdf2dInstance>,
    count: u32,
}

impl InstancedSdf2dGpuBuffer {
    #[cfg(test)]
    pub(crate) fn count(&self) -> u32 {
        self.count
    }
}

#[doc(hidden)]
#[derive(Resource)]
pub struct InstancedSdf2dPipeline {
    mesh2d_pipeline: Mesh2dPipeline,
    shader: Handle<Shader>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[doc(hidden)]
pub struct InstancedSdf2dPipelineKey(pub Mesh2dPipelineKey);

fn fragment_shader_defs(key: Mesh2dPipelineKey) -> Vec<ShaderDefVal> {
    let mut shader_defs = Vec::new();
    if key.contains(Mesh2dPipelineKey::TONEMAP_IN_SHADER) {
        shader_defs.push("TONEMAP_IN_SHADER".into());
        shader_defs.push(ShaderDefVal::UInt(
            "TONEMAPPING_LUT_TEXTURE_BINDING_INDEX".into(),
            2,
        ));
        shader_defs.push(ShaderDefVal::UInt(
            "TONEMAPPING_LUT_SAMPLER_BINDING_INDEX".into(),
            3,
        ));

        let method = key.intersection(Mesh2dPipelineKey::TONEMAP_METHOD_RESERVED_BITS);
        match method {
            Mesh2dPipelineKey::TONEMAP_METHOD_LINEAR => {
                shader_defs.push("TONEMAP_METHOD_LINEAR".into());
            }
            Mesh2dPipelineKey::TONEMAP_METHOD_REINHARD => {
                shader_defs.push("TONEMAP_METHOD_REINHARD".into());
            }
            Mesh2dPipelineKey::TONEMAP_METHOD_REINHARD_LUMINANCE => {
                shader_defs.push("TONEMAP_METHOD_REINHARD_LUMINANCE".into());
            }
            Mesh2dPipelineKey::TONEMAP_METHOD_ACES_FITTED => {
                shader_defs.push("TONEMAP_METHOD_ACES_FITTED".into());
            }
            Mesh2dPipelineKey::TONEMAP_METHOD_AGX => {
                shader_defs.push("TONEMAP_METHOD_AGX".into());
            }
            Mesh2dPipelineKey::TONEMAP_METHOD_SOMEWHAT_BORING_DISPLAY_TRANSFORM => {
                shader_defs.push("TONEMAP_METHOD_SOMEWHAT_BORING_DISPLAY_TRANSFORM".into());
            }
            Mesh2dPipelineKey::TONEMAP_METHOD_BLENDER_FILMIC => {
                shader_defs.push("TONEMAP_METHOD_BLENDER_FILMIC".into());
            }
            Mesh2dPipelineKey::TONEMAP_METHOD_TONY_MC_MAPFACE => {
                shader_defs.push("TONEMAP_METHOD_TONY_MC_MAPFACE".into());
            }
            Mesh2dPipelineKey::TONEMAP_METHOD_PBR_NEUTRAL => {
                shader_defs.push("TONEMAP_METHOD_PBR_NEUTRAL".into());
            }
            _ => {}
        }
        if key.contains(Mesh2dPipelineKey::DEBAND_DITHER) {
            shader_defs.push("DEBAND_DITHER".into());
        }
    }
    if key.contains(Mesh2dPipelineKey::SRGB_COMPOSITING) {
        shader_defs.push("SRGB_OUTPUT".into());
    }
    if key.contains(Mesh2dPipelineKey::OKLAB_COMPOSITING) {
        shader_defs.push("OKLAB_OUTPUT".into());
    }
    shader_defs
}

impl SpecializedMeshPipeline for InstancedSdf2dPipeline {
    type Key = InstancedSdf2dPipelineKey;

    fn specialize(
        &self,
        key: Self::Key,
        layout: &MeshVertexBufferLayoutRef,
    ) -> Result<RenderPipelineDescriptor, SpecializedMeshPipelineError> {
        let vertex_layout = layout.0.get_layout(&[
            Mesh::ATTRIBUTE_POSITION.at_shader_location(0),
            Mesh::ATTRIBUTE_UV_0.at_shader_location(1),
        ])?;

        let instance_layout = VertexBufferLayout {
            array_stride: size_of::<Sdf2dInstance>() as BufferAddress,
            step_mode: VertexStepMode::Instance,
            attributes: vec![
                VertexAttribute { format: VertexFormat::Float32x4, offset: 0, shader_location: 2 },
                VertexAttribute { format: VertexFormat::Float32x4, offset: 16, shader_location: 3 },
                VertexAttribute { format: VertexFormat::Float32x4, offset: 32, shader_location: 4 },
                VertexAttribute { format: VertexFormat::Float32x4, offset: 48, shader_location: 5 },
                VertexAttribute { format: VertexFormat::Float32x4, offset: 64, shader_location: 6 },
                VertexAttribute { format: VertexFormat::Float32x4, offset: 80, shader_location: 7 },
                VertexAttribute { format: VertexFormat::Float32x4, offset: 96, shader_location: 8 },
                VertexAttribute { format: VertexFormat::Float32x4, offset: 112, shader_location: 9 },
                VertexAttribute { format: VertexFormat::Float32x4, offset: 128, shader_location: 10 },
            ],
        };

        let fragment_defs = fragment_shader_defs(key.0);

        Ok(RenderPipelineDescriptor {
            label: Some("instanced_sdf2d_pipeline".into()),
            layout: vec![self.mesh2d_pipeline.view_layout.clone()],
            vertex: VertexState {
                shader: self.shader.clone(),
                shader_defs: Vec::new(),
                entry_point: Some("vertex".into()),
                buffers: vec![vertex_layout, instance_layout],
                ..default()
            },
            fragment: Some(FragmentState {
                shader: self.shader.clone(),
                shader_defs: fragment_defs,
                entry_point: Some("fragment".into()),
                targets: vec![Some(ColorTargetState {
                    format: key.0.target_format(),
                    blend: Some(BlendState::ALPHA_BLENDING),
                    write_mask: ColorWrites::ALL,
                })],
                ..default()
            }),
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                ..default()
            },
            depth_stencil: Some(DepthStencilState {
                format: TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(CompareFunction::GreaterEqual),
                stencil: StencilState::default(),
                bias: DepthBiasState::default(),
            }),
            multisample: MultisampleState {
                count: key.0.msaa_samples(),
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            immediate_size: 0,
            zero_initialize_workgroup_memory: false,
        })
    }
}

type DrawInstancedSdf2d = (
    SetItemPipeline,
    SetMesh2dViewBindGroup<0>,
    DrawInstancedSdf2dImpl,
);

struct DrawInstancedSdf2dImpl;

impl<P: PhaseItem> RenderCommand<P> for DrawInstancedSdf2dImpl {
    type Param = (SRes<RenderAssets<RenderMesh>>, SRes<MeshAllocator>);
    type ViewQuery = ();
    type ItemQuery = (Read<InstancedSdf2dGpuBuffer>, Read<InstancedSdf2dBatch>);

    #[inline]
    fn render<'w>(
        _item: &P,
        _view: (),
        item_query: Option<(&'w InstancedSdf2dGpuBuffer, &'w InstancedSdf2dBatch)>,
        (meshes, mesh_allocator): SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let Some((gpu, batch)) = item_query else {
            return RenderCommandResult::Skip;
        };
        #[allow(clippy::cast_possible_truncation)]
        let draw_count = gpu.count.min(batch.instances.len() as u32);
        if draw_count == 0 {
            return RenderCommandResult::Skip;
        }
        let mesh_id = batch.mesh.id();
        let Some(render_mesh) = meshes.into_inner().get(mesh_id) else {
            return RenderCommandResult::Skip;
        };
        let mesh_allocator = mesh_allocator.into_inner();
        let Some(vertex_slice) = mesh_allocator.mesh_vertex_slice(&mesh_id) else {
            return RenderCommandResult::Skip;
        };
        let Some(instance_buf) = gpu.buffer.buffer() else {
            return RenderCommandResult::Skip;
        };

        pass.set_vertex_buffer(0, vertex_slice.buffer.slice(..));
        pass.set_vertex_buffer(1, instance_buf.slice(..));

        match &render_mesh.buffer_info {
            RenderMeshBufferInfo::Indexed { count, index_format } => {
                let Some(index_slice) = mesh_allocator.mesh_index_slice(&mesh_id) else {
                    return RenderCommandResult::Skip;
                };
                pass.set_index_buffer(index_slice.buffer.slice(..), *index_format);
                pass.draw_indexed(
                    index_slice.range.start..(index_slice.range.start + *count),
                    vertex_slice.range.start as i32,
                    0..draw_count,
                );
            }
            RenderMeshBufferInfo::NonIndexed => {
                pass.draw(vertex_slice.range, 0..draw_count);
            }
        }
        RenderCommandResult::Success
    }
}

fn init_instanced_sdf2d_pipeline(
    mut commands: Commands,
    mesh2d_pipeline: Option<Res<Mesh2dPipeline>>,
    asset_server: Res<AssetServer>,
) {
    let Some(mesh2d_pipeline) = mesh2d_pipeline else {
        return;
    };
    let shader = asset_server.load(crate::app_support::instanced_sdf2d_shader_path());
    commands.insert_resource(InstancedSdf2dPipeline {
        mesh2d_pipeline: mesh2d_pipeline.clone(),
        shader,
    });
    commands.init_resource::<SpecializedMeshPipelines<InstancedSdf2dPipeline>>();
}

fn prepare_instanced_sdf2d_buffers(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    mut query: Query<(Entity, &InstancedSdf2dBatch, Option<&mut InstancedSdf2dGpuBuffer>)>,
) {
    for (entity, batch, gpu) in &mut query {
        #[allow(clippy::cast_possible_truncation)]
        let count = batch.instances.len() as u32;
        match gpu {
            Some(mut existing) => {
                if count == 0 {
                    existing.count = 0;
                } else if batch.dirty || existing.count != count {
                    existing.buffer.clear();
                    for &inst in &batch.instances {
                        existing.buffer.push(inst);
                    }
                    existing.buffer.write_buffer(&render_device, &render_queue);
                    existing.count = count;
                }
            }
            None => {
                if count == 0 {
                    continue;
                }
                let mut buffer = BufferVec::<Sdf2dInstance>::new(BufferUsages::VERTEX);
                buffer.set_label(Some("instanced_sdf2d_buffer"));
                for &inst in &batch.instances {
                    buffer.push(inst);
                }
                buffer.write_buffer(&render_device, &render_queue);
                commands.entity(entity).insert(InstancedSdf2dGpuBuffer { buffer, count });
            }
        }
    }
}

fn queue_instanced_sdf2d_batches(
    draw_functions: Res<DrawFunctions<Transparent2d>>,
    pipeline: Option<Res<InstancedSdf2dPipeline>>,
    mut pipelines: Option<ResMut<SpecializedMeshPipelines<InstancedSdf2dPipeline>>>,
    pipeline_cache: Res<PipelineCache>,
    render_meshes: Res<RenderAssets<RenderMesh>>,
    batches: Query<(Entity, &MainEntity, &InstancedSdf2dBatch)>,
    mut transparent_phases: ResMut<ViewSortedRenderPhases<Transparent2d>>,
    views: Query<(
        &ExtractedView,
        &ExtractedCamera,
        &Msaa,
        Option<&RenderLayers>,
        Option<&Tonemapping>,
        Option<&DebandDither>,
        Option<&ResolvedCompositingSpace>,
    )>,
) {
    let (Some(pipeline), Some(pipelines)) = (pipeline, pipelines.as_mut()) else {
        return;
    };
    let draw_fn = draw_functions.read().id::<DrawInstancedSdf2d>();
    queue_instanced_sdf2d_batches_with(
        draw_fn,
        &render_meshes,
        &batches,
        &mut transparent_phases,
        &views,
        |key, mesh| {
            pipelines
                .specialize(&pipeline_cache, &pipeline, key, &mesh.layout)
                .ok()
        },
    );
}

#[allow(clippy::type_complexity)]
pub(crate) fn queue_instanced_sdf2d_batches_with(
    draw_fn: bevy::render::render_phase::DrawFunctionId,
    render_meshes: &RenderAssets<RenderMesh>,
    batches: &Query<(Entity, &MainEntity, &InstancedSdf2dBatch)>,
    transparent_phases: &mut ViewSortedRenderPhases<Transparent2d>,
    views: &Query<(
        &ExtractedView,
        &ExtractedCamera,
        &Msaa,
        Option<&RenderLayers>,
        Option<&Tonemapping>,
        Option<&DebandDither>,
        Option<&ResolvedCompositingSpace>,
    )>,
    mut specialize: impl FnMut(InstancedSdf2dPipelineKey, &RenderMesh) -> Option<CachedRenderPipelineId>,
) {
    for (view, camera, msaa, view_layers, tonemapping, dither, resolved_space) in views {
        let Some(phase) = transparent_phases.get_mut(&view.retained_view_entity) else {
            continue;
        };
        let default_layers = RenderLayers::default();
        let view_layers = view_layers.unwrap_or(&default_layers);

        let mut mesh2d_key = Mesh2dPipelineKey::from_msaa_samples(msaa.samples())
            | Mesh2dPipelineKey::from_target_format(view.target_format)
            | Mesh2dPipelineKey::from_compositing_space(ResolvedCompositingSpace::space(
                resolved_space,
            ));
        if !camera.hdr
            && let Some(tonemapping) = tonemapping
            && tonemapping.is_enabled()
        {
            mesh2d_key |= Mesh2dPipelineKey::TONEMAP_IN_SHADER;
            mesh2d_key |= tonemapping_pipeline_key(*tonemapping);
            if let Some(DebandDither::Enabled) = dither {
                mesh2d_key |= Mesh2dPipelineKey::DEBAND_DITHER;
            }
        }
        let key = InstancedSdf2dPipelineKey(mesh2d_key);

        for (render_entity, main_entity, batch) in batches {
            if batch.instances.is_empty() || !view_layers.intersects(&batch.layers) {
                continue;
            }
            let Some(render_mesh) = render_meshes.get(batch.mesh.id()) else {
                continue;
            };
            let Some(pipeline_id) = specialize(key, render_mesh) else {
                continue;
            };
            phase.add_transient(Transparent2d {
                sort_key: FloatOrd(batch.sort_z),
                entity: (render_entity, *main_entity),
                pipeline: pipeline_id,
                draw_function: draw_fn,
                batch_range: 0..1,
                extra_index: bevy::render::render_phase::PhaseItemExtraIndex::None,
                extracted_index: usize::MAX,
                indexed: matches!(render_mesh.buffer_info, RenderMeshBufferInfo::Indexed { .. }),
            });
        }
    }
}

#[derive(Resource)]
struct InstancedSdf2dRegistered;

/// Registers the 2D GPU-instanced SDF render pipeline.
///
/// Automatically added by [`GradMeshPlugin`](crate::GradMeshPlugin) when
/// Bevy's 2D mesh renderer is present. Safe to add headlessly or multiple times.
pub struct InstancedSdf2dPlugin;

impl Plugin for InstancedSdf2dPlugin {
    fn is_unique(&self) -> bool {
        false
    }

    fn build(&self, app: &mut App) {
        if app.world().contains_resource::<InstancedSdf2dRegistered>() {
            return;
        }
        app.insert_resource(InstancedSdf2dRegistered);

        if !crate::app_support::has_render_app(app) || !app.is_plugin_added::<Mesh2dRenderPlugin>() {
            return;
        }
        if crate::app_support::has_embedded_registry(app) {
            crate::app_support::embed_instanced_sdf2d_shader(app);
        }
        app.add_plugins(ExtractComponentPlugin::<InstancedSdf2dBatch>::default());

        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .add_render_command::<Transparent2d, DrawInstancedSdf2d>()
            .add_systems(
                RenderStartup,
                init_instanced_sdf2d_pipeline.after(init_mesh_2d_pipeline),
            )
            .add_systems(
                Render,
                (
                    prepare_instanced_sdf2d_buffers.in_set(RenderSystems::PrepareResources),
                    queue_instanced_sdf2d_batches.in_set(RenderSystems::Queue),
                ),
            );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::camera::CompositingSpace;

    #[test]
    fn fragment_shader_defs_forward_compositing_and_tonemapping() {
        let linear_key = Mesh2dPipelineKey::from_compositing_space(Some(CompositingSpace::Linear));
        assert!(fragment_shader_defs(linear_key).is_empty());

        let srgb_key = Mesh2dPipelineKey::from_compositing_space(Some(CompositingSpace::Srgb));
        assert_eq!(fragment_shader_defs(srgb_key), vec!["SRGB_OUTPUT".into()]);

        let oklab_key = Mesh2dPipelineKey::from_compositing_space(Some(CompositingSpace::Oklab));
        assert_eq!(fragment_shader_defs(oklab_key), vec!["OKLAB_OUTPUT".into()]);

        let tonemap_key = Mesh2dPipelineKey::TONEMAP_IN_SHADER
            | tonemapping_pipeline_key(Tonemapping::TonyMcMapface)
            | Mesh2dPipelineKey::DEBAND_DITHER
            | Mesh2dPipelineKey::from_compositing_space(Some(CompositingSpace::Srgb));
        let defs = fragment_shader_defs(tonemap_key);
        assert!(defs.contains(&"TONEMAP_IN_SHADER".into()));
        assert!(defs.contains(&ShaderDefVal::UInt(
            "TONEMAPPING_LUT_TEXTURE_BINDING_INDEX".into(),
            2,
        )));
        assert!(defs.contains(&ShaderDefVal::UInt(
            "TONEMAPPING_LUT_SAMPLER_BINDING_INDEX".into(),
            3,
        )));
        assert!(defs.contains(&"TONEMAP_METHOD_TONY_MC_MAPFACE".into()));
        assert!(defs.contains(&"DEBAND_DITHER".into()));
        assert!(defs.contains(&"SRGB_OUTPUT".into()));
    }

    #[test]
    fn embedded_shader_path_has_no_parent_segments() {
        let asset_path = crate::app_support::instanced_sdf2d_shader_path();
        let path_str = asset_path.path().to_string_lossy();
        assert!(
            !path_str.contains(".."),
            "embedded shader path must not contain '..': {path_str}"
        );
        assert!(
            path_str.ends_with("bevy_gradmesh/shader/instanced_sdf2d.wesl"),
            "unexpected embedded shader path: {path_str}"
        );
    }
}
