// BevyGradmesh standalone shader - no `bevy_pbr` dependency.
//
// This shader implements gradient shading using only `bevy_render`'s `View`
// uniform (group 0, binding 0) for the world-to-clip transformation.
// All material variation comes from per-instance vertex attributes, not
// shader specialization. No PBR material or mesh bindings are needed.
//
// Entry points:
//   - vs_standalone: vertex shader with per-instance transforms and properties
//   - fs_standalone: fragment shader with gradient shading and blend modes

import bevy_render::view::View;
import bevy_gradmesh::shader::{
    blend::{apply_blend_mode, apply_deformation},
    color::{mix_colors, srgb_to_linear},
    dash::{compute_across, compute_perimeter_progress, dash_segment_mask},
};

@group(0) @binding(0) var<uniform> view: View;

// --- Vertex input ---

struct VertexInput {
    @location(0) position: vec4<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    // Per-instance transform (4xvec4)
    @location(3) instance_col0: vec4<f32>,
    @location(4) instance_col1: vec4<f32>,
    @location(5) instance_col2: vec4<f32>,
    @location(6) instance_col3: vec4<f32>,
    // Per-instance properties (7xvec4)
    @location(7) instance_color: vec4<f32>,
    @location(8) instance_secondary_color: vec4<f32>,
    @location(9) instance_direction: vec4<f32>,
    @location(10) instance_flags: vec4<f32>,
    @location(11) instance_dash: vec4<f32>,
    @location(12) instance_deformation: vec4<f32>,
    @location(13) instance_appearance: vec4<f32>,
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec4<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) @interpolate(flat) color: vec4<f32>,
    @location(4) @interpolate(flat) secondary_color: vec4<f32>,
    @location(5) @interpolate(flat) direction: vec4<f32>,
    @location(6) @interpolate(flat) flags: vec4<f32>,
    @location(7) @interpolate(flat) dash: vec4<f32>,
    @location(8) @interpolate(flat) appearance: vec4<f32>,
    // World-space origin of the instance; gradients are measured from here.
    @location(9) @interpolate(flat) origin: vec3<f32>,
}

@vertex
fn vs_standalone(input: VertexInput) -> VertexOutput {
    // Reconstruct instance transform matrix
    let instanceMatrix = mat4x4<f32>(
        input.instance_col0,
        input.instance_col1,
        input.instance_col2,
        input.instance_col3,
    );

    // Transform normal
    let normalMatrix = mat3x3<f32>(
        input.instance_col0.xyz,
        input.instance_col1.xyz,
        input.instance_col2.xyz,
    );
    let worldNormal = normalize(normalMatrix * input.normal);

    // Apply deformation in local space
    let localPos = apply_deformation(
        input.position.xyz,
        input.normal,
        input.instance_deformation,
        0.0 // Time will be passed via uniform in the future
    );

    // Transform to world space
    let worldPosition = instanceMatrix * vec4<f32>(localPos, 1.0);

    var out: VertexOutput;
    out.clip_position = view.clip_from_world * vec4<f32>(worldPosition.xyz, 1.0);
    out.world_position = worldPosition;
    out.world_normal = worldNormal;
    out.uv = input.uv;
    out.color = input.instance_color;
    out.secondary_color = input.instance_secondary_color;
    out.direction = input.instance_direction;
    out.flags = input.instance_flags;
    out.dash = input.instance_dash;
    out.appearance = input.instance_appearance;
    out.origin = input.instance_col3.xyz;
    return out;
}

@fragment
fn fs_standalone(in: VertexOutput) -> @location(0) vec4<f32> {
    let color_mode = i32(in.flags.x);
    let blend_mode = i32(in.flags.y);

    // `direction.w` carries the shape's half-extent in world units (0 = a unit shape),
    // exactly as in the instanced shader.
    let half_extent = select(0.5, in.direction.w, in.direction.w > 0.0);
    let local_pos = in.world_position.xyz - in.origin;

    // Compute gradient progress, measured from the instance origin
    var progress = 0.0;
    if (color_mode == 1) {
        // Directional gradient across the shape's extent along the direction
        let normalized_dir = normalize(in.direction.xyz);
        let half_range = max(abs(dot(normalized_dir, vec3<f32>(half_extent))), 0.00001);
        progress = clamp(dot(local_pos, normalized_dir) / (2.0 * half_range) + 0.5, 0.0, 1.0);
    } else if (color_mode == 2) {
        // Radial gradient: distance from the origin, normalised by the half-extent
        progress = clamp(length(local_pos) / (half_extent * 1.41421356), 0.0, 1.0);
    }

    // Interpolate colors
    var base_color = srgb_to_linear(in.color.rgb);
    if (color_mode > 0) {
        base_color = mix_colors(in.color.rgb, in.secondary_color.rgb, progress, in.flags.w);
    }

    // Evaluate dash mask outside `if (dash.x > 0.0)` so `fwidth` stays in uniform control flow.
    let dash = in.dash;
    let perimeter_progress = compute_perimeter_progress(in.uv, in.flags.z);
    let across = compute_across(in.uv, in.flags.z);
    let dash_mask = dash_segment_mask(perimeter_progress, across, dash);
    if (dash.x > 0.0 && dash_mask < 0.5) {
        discard;
    }

    // Apply blend mode
    let result = apply_blend_mode(base_color, in.clip_position.xy, in.flags, in.color.w);

    return result;
}
