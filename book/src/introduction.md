# Introduction

BevyGradmesh is a procedural mesh generation library for [Bevy](https://bevyengine.org/). It builds 2D and 3D primitives at runtime with gradient shading inspired by Freya Holmér's work.

## What It Solves

BevyGradmesh generates watertight geometry at runtime with outward normals and UVs, so you can build stylized characters, props, terrain, and UI shapes without external mesh files. Pair those meshes with dual-directional or radial gradient materials to get shaded 3D forms out of the box.

*Every procedural primitive with dual-directional gradient shading. Run `cargo run --example shapes` to reproduce it.*

## Core Concepts

- **Shapes**: Procedural primitives (spheres, cuboids, cylinders, etc.) generated at runtime
- **Styles**: Gradient materials with dual-directional or dual-radial shading
- **Modes**: Four rendering modes (direct, immediate, retained, batched) for different use cases
- **Performance**: GPU instancing, LOD, frustum culling, and dirty tracking for rendering thousands of shapes

## Design Philosophy

BevyGradmesh follows these principles:

1. **Zero external assets**: Everything is generated procedurally
2. **Bevy-native**: Outputs standard `Mesh` assets and Bevy materials (`GradMeshMaterial` extends `StandardMaterial`; the 2D, SDF and standalone backends need no PBR)
3. **Performance-first**: GPU instancing and dirty tracking minimize draw calls
4. **Flexible**: Multiple rendering modes for different patterns

## Glossary

- **Gradient direction**: A 3D vector defining which axis the gradient runs along. Vertices on one side of the shape get the dark color; vertices on the opposite side get the light color.
- **OKLAB**: A color space designed so that equal distances correspond to equal perceived color differences. Gradients in OKLAB look smoother and more natural than linear RGB interpolation. OKLCH is the same space in polar form (lightness, chroma, hue), so blends sweep around the hue wheel.
- **Blend mode**: Controls how a shape's color combines with what sits behind it. Modes include *opaque* (solid), *transparent* (alpha-blended), *additive* (adds light for glow), *multiplicative* (darkens), *screen* (lightens), and *dither* (uses a Bayer pattern for order-independent translucency).
- **PBR (Physically-Based Rendering)**: A shading model that simulates how light interacts with real-world materials. Parameters include *roughness* (how smooth or rough a surface is), *metallicity* (whether a surface is metallic or dielectric), and *emissive* (light the material emits on its own, like a glowing screen).
- **Detail level**: Controls the number of vertices and triangles in a generated mesh. Higher detail produces smoother curves but uses more GPU memory and processing.

## Compatibility

| bevy_gradmesh | Bevy | Rust |
|---------------|------|------|
| 0.4.x         | 0.20 | 1.87+|
| 0.3.x         | 0.20 | 1.87+|
