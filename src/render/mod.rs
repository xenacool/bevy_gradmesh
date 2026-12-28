//! Rendering support, instancing, batching, culling, LOD, and animation modules.

pub mod appearance;
pub mod batch;
pub mod culling;
pub mod deformation;
pub mod immediate;
pub mod instanced_2d;
#[cfg(feature = "pbr")]
pub mod instanced_render;
pub mod lod;
#[cfg(feature = "pbr")]
pub mod material_interning;
pub(crate) mod render_pipeline;
pub mod retained;

#[cfg(test)]
mod phase_tests;
