// Instanced rendering shader - self-contained, no PBR dependency.
//
// GPU-instanced path that reads per-instance transforms and properties
// from vertex attributes, supporting gradient shading, dash patterns,
// blend modes, deformation, and LOD dither cross-fade.
//
// Note: Float comparisons use epsilon thresholds. Boolean flags stored as 0.0/1.0
// are compared with > 0.5 to avoid precision issues.

import bevy_pbr::render::{
    mesh_view_bindings::{view, globals},
    pbr_functions::{apply_pbr_lighting, calculate_view, main_pass_post_lighting_processing},
    pbr_types::pbr_input_new,
    view_transformations::position_world_to_clip,
};

import bevy_gradmesh::shader::{
    blend::{apply_blend_mode, apply_deformation},
    color::{TAU, hue_rotate, mix_colors, srgb_to_linear},
    dash::{compute_across, compute_perimeter_progress, dash_segment_mask},
};

// ===============================================================================
// Instanced rendering - vertex + fragment shaders
// ===============================================================================

/// Instanced vertex output - self-contained, no PBR dependency.
/// Passes per-instance properties from vertex to fragment via interpolation.
struct InstancedVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec4<f32>,
    @location(1) world_normal: vec3<f32>,
    @if(VERTEX_UVS_A)
    @location(2) uv: vec2<f32>,
    @location(3) @interpolate(flat) color: vec4<f32>,
    @location(4) @interpolate(flat) secondary_color: vec4<f32>,
    @location(5) @interpolate(flat) direction: vec4<f32>,
    @location(6) @interpolate(flat) flags: vec4<f32>,
    @location(7) @interpolate(flat) dash: vec4<f32>,
    @location(8) @interpolate(flat) appearance: vec4<f32>,
    // Instance centre in world space, for gradients measured from the shape's middle.
    @location(9) @interpolate(flat) center: vec3<f32>,
}

// --- Vertex input ---

struct InstancedVertex {
    @location(0) position: vec4<f32>,
    @location(1) normal: vec3<f32>,
    @if(VERTEX_UVS_A)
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

@vertex
fn instanced_vertex(input: InstancedVertex) -> InstancedVertexOutput {
    // Reconstruct instance transform matrix from per-instance attributes
    let instanceMatrix = mat4x4<f32>(
        input.instance_col0,
        input.instance_col1,
        input.instance_col2,
        input.instance_col3,
    );

    // Transform normal (use upper-left 3x3 of instance matrix)
    let normalMatrix = mat3x3<f32>(
        input.instance_col0.xyz,
        input.instance_col1.xyz,
        input.instance_col2.xyz,
    );
    let worldNormal = normalize(normalMatrix * input.normal);

    // Apply deformation in local space before world transform
    let localPos = apply_deformation(
        input.position.xyz,
        input.normal,
        input.instance_deformation,
        globals.time
    );

    // Transform deformed vertex position by instance matrix
    let worldPosition = instanceMatrix * vec4<f32>(localPos, 1.0);

    var out: InstancedVertexOutput;
    out.clip_position = position_world_to_clip(worldPosition.xyz);
    out.world_position = worldPosition;
    out.world_normal = worldNormal;
@if(VERTEX_UVS_A) {
    out.uv = input.uv;
}
    out.color = input.instance_color;
    out.secondary_color = input.instance_secondary_color;
    out.direction = input.instance_direction;
    out.flags = input.instance_flags;
    out.dash = input.instance_dash;
    out.appearance = input.instance_appearance;
    out.center = input.instance_col3.xyz;
    return out;
}

@fragment
fn instanced_fragment(
    in: InstancedVertexOutput,
    @builtin(front_facing) is_front: bool,
) -> @location(0) vec4<f32> {
    let color_mode = i32(in.flags.x);
    let blend_mode = i32(in.flags.y);

    // Appearance animation: x = speed, y = phase, z = type
    // (0 static, 1 colour pulse, 2 colour cycle, 3 gradient shift).
    let anim_speed = in.appearance.x;
    let anim_type = i32(round(in.appearance.z));
    let animated = anim_speed > 0.0;
    let anim_angle = (globals.time * anim_speed + in.appearance.y) * TAU;

    let half_extent = select(0.5, in.direction.w, in.direction.w > 0.0);

    // Compute gradient progress
    var progress = 0.0;
    if (color_mode == 1) {
        // Directional gradient, measured from the instance centre and normalised by the
        // shape's half-extent (`direction.w`, 0 = a unit shape), as in the material path.
        var dir = in.direction.xyz;
        if (animated && anim_type == 3) {
            // Turn the gradient direction around the Y axis.
            let cs = cos(anim_angle);
            let sn = sin(anim_angle);
            dir = vec3<f32>(dir.x * cs + dir.z * sn, dir.y, dir.z * cs - dir.x * sn);
        }
        let normalized_dir = normalize(dir);
        let object_pos = in.world_position.xyz - in.center;
        let half_range = max(abs(dot(normalized_dir, vec3<f32>(half_extent))), 0.00001);
        progress = clamp(dot(object_pos, normalized_dir) / (2.0 * half_range) + 0.5, 0.0, 1.0);
    } else if (color_mode == 2) {
        // Radial gradient: distance from the instance centre, normalised by the half-extent.
        let dist = length(in.world_position.xyz - in.center);
        progress = clamp(dist / (half_extent * 1.41421356), 0.0, 1.0);
    }

    // Interpolate colors
    var base_color = srgb_to_linear(in.color.rgb);
    if (color_mode > 0) {
        base_color = mix_colors(in.color.rgb, in.secondary_color.rgb, progress, in.flags.w);
    }

    if (animated && anim_type == 1) {
        // Colour pulse: swing towards the secondary colour and back.
        let k = 0.5 + 0.5 * sin(anim_angle);
        base_color = mix(base_color, srgb_to_linear(in.secondary_color.rgb), k);
    } else if (animated && anim_type == 2) {
        // Colour cycle: walk around the hue wheel.
        base_color = hue_rotate(base_color, anim_angle);
    }

    // Apply dash pattern if enabled (requires UV attributes on the mesh).
    // Evaluate outside `if (dash.x > 0.0)` so `fwidth` stays in uniform control flow.
@if(VERTEX_UVS_A) {
    let dash = in.dash;
    let perimeter_progress = compute_perimeter_progress(in.uv, in.flags.z);
    let across = compute_across(in.uv, in.flags.z);
    let dash_mask = dash_segment_mask(perimeter_progress, across, dash);
    if (dash.x > 0.0 && dash_mask < 0.5) {
        discard;
    }
}

    // Light the gradient colour with Bevy's PBR lighting (directional, point and
    // spot lights, ambient light) so shapes read as 3D rather than flat colour.
    var pbr_input = pbr_input_new();
    pbr_input.frag_coord = in.clip_position;
    pbr_input.world_position = in.world_position;
    pbr_input.is_orthographic = view.clip_from_view[3].w == 1.0;
    pbr_input.V = calculate_view(in.world_position, pbr_input.is_orthographic);
    var normal = normalize(in.world_normal);
    if (!is_front) {
        normal = -normal;
    }
    pbr_input.world_normal = normal;
    pbr_input.N = normal;
    pbr_input.material.base_color = vec4<f32>(base_color, in.color.w);
    pbr_input.material.perceptual_roughness = 0.7;

    let lit = apply_pbr_lighting(pbr_input);

    // Apply blend mode on the lit colour, then fog / tonemapping.
    var result = apply_blend_mode(lit.rgb, in.clip_position.xy, in.flags, in.color.w);
    result = main_pass_post_lighting_processing(pbr_input, result);

    return result;
}
