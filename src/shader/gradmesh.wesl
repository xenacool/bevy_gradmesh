// BevyGradmesh unified shader - material extension + instanced rendering.
//
// This single .wesl file contains all shader entry points:
//
// 1. **Material extension** (fragment shader) - extends Bevy's StandardMaterial
//    with dual-directional gradient shading, OKLAB color interpolation, dash
//    patterns, and blend modes. Uses `@if(PREPASS_PIPELINE)` for deferred
//    rendering support.
//
// 2. **Instanced rendering** (vertex + fragment shaders) - GPU-instanced path
//    that reads per-instance transforms and properties from vertex attributes,
//    supporting deformation and LOD dither cross-fade.
//
// Note: Float comparisons use epsilon thresholds. Boolean flags stored as 0.0/1.0
// are compared with > 0.5 to avoid precision issues.

import bevy_pbr::render::{
    mesh_functions,
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::alpha_discard,
    pbr_types::STANDARD_MATERIAL_FLAGS_UNLIT_BIT,
    view_transformations::position_world_to_clip,
};

@if(PREPASS_PIPELINE)
import bevy_pbr::{
    prepass::io::{VertexOutput, FragmentOutput},
    deferred::functions::deferred_output,
};
@else
import bevy_pbr::render::{
    forward_io::{VertexOutput, FragmentOutput},
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
};

import bevy_gradmesh::shader::{
    blend::apply_blend_mode,
    color::{TAU, mix_colors, srgb_to_linear},
    dash::{compute_across, compute_perimeter_progress, dash_segment_mask},
};

// ===============================================================================
// Material extension - fragment shader
// ===============================================================================

/// GPU uniform for GradMesh material extension.
///
/// 15 Vec4 fields = 240 bytes total, bound at slot 100.
struct GradMeshUniform {
    color: vec4<f32>,
    secondary_color: vec4<f32>,
    direction: vec4<f32>,
    flags: vec4<f32>,
    dash: vec4<f32>,
    world_center: vec4<f32>,
    // Procedural noise and pattern space: (scale, amount, pattern_space, 0).
    // `pattern_space`: 0 = local (default), 1 = world (shared across adjacent meshes).
    noise: vec4<f32>,
    // Procedural stripes: (direction.xyz, frequency).
    stripes: vec4<f32>,
    // (stripe amount, 0, 0, 0).
    stripes_amount: vec4<f32>,
    // Rim light: (linear rgb, power).
    rim: vec4<f32>,
    // Height-band colours (linear rgba), lowest band first (colour mode 3).
    bands: array<vec4<f32>, 4>,
    // Height each band starts at; unused slots hold a huge value.
    band_heights: vec4<f32>,
}

@group(3) @binding(100)
var<uniform> gradmesh: GradMeshUniform;
// Note: MATERIAL_BIND_GROUP_INDEX = 3 in Bevy 0.20
// Using literal group number instead of constants::MATERIAL_BIND_GROUP
// because the shader def is injected at pipeline specialization time.

/// Compute gradient progress for the material extension path.
/// Computes gradient in object space relative to each shape's center,
/// normalized by the shape's half-extent along the gradient direction.
fn compute_gradient_progress_material(in: VertexOutput) -> f32 {
    let color_mode = i32(gradmesh.flags.x);
    var dir = gradmesh.direction.xyz;

    if (color_mode == 0) {
        return 0.0;
    }

    let world_from_local = mesh_functions::get_world_from_local(in.instance_index);

    // `direction.w` selects the direction space: 0 = world (fixed), 1 = local
    // (rotated by the entity's world-from-local transform, so the gradient
    // follows rotated meshes).
    if (gradmesh.direction.w > 0.5) {
        let rotated = mat3x3<f32>(
            world_from_local[0].xyz,
            world_from_local[1].xyz,
            world_from_local[2].xyz,
        ) * dir;
        dir = normalize(rotated);
    }

    let has_explicit_bounds = !all(gradmesh.world_center == vec4<f32>(0.0));

    if (color_mode == 1 || color_mode == 4) {
        // Directional gradient: project object-space position onto the gradient
        // direction, normalized by the shape's half-extent along `normalized_dir`.
        let normalized_dir = normalize(dir);
        var object_pos: vec3<f32>;
        var half_range: f32;
        if (has_explicit_bounds) {
            object_pos = in.world_position.xyz - gradmesh.world_center.xyz;
            let half_extent = select(0.5, gradmesh.world_center.w, gradmesh.world_center.w > 0.0);
            half_range = max(dot(abs(normalized_dir), vec3<f32>(half_extent, half_extent, half_extent)), 0.00001);
        } else {
            object_pos = in.world_position.xyz - world_from_local[3].xyz;
            half_range = max(
                0.5 * (
                    abs(dot(world_from_local[0].xyz, normalized_dir))
                    + abs(dot(world_from_local[1].xyz, normalized_dir))
                    + abs(dot(world_from_local[2].xyz, normalized_dir))
                ),
                0.00001,
            );
        }
        let progress = dot(object_pos, normalized_dir) / (2.0 * half_range) + 0.5;
        return clamp(progress, 0.0, 1.0);
    } else if (color_mode == 2 || color_mode == 5) {
        // Radial gradient: distance from shape center, normalized by half-extent.
        if (has_explicit_bounds) {
            let object_pos = in.world_position.xyz - gradmesh.world_center.xyz;
            let half_extent = select(0.5, gradmesh.world_center.w, gradmesh.world_center.w > 0.0);
            let dist = length(object_pos);
            return clamp(dist / (half_extent * 1.41421356), 0.0, 1.0);
        } else {
            let dist = length(local_position(in));
            return clamp(dist / (0.5 * 1.41421356), 0.0, 1.0);
        }
    }

    return 0.5;
}

// --- Procedural surface detail ---

/// Cheap 3D hash in [0, 1).
fn hash13(p3: vec3<f32>) -> f32 {
    var p = fract(p3 * 0.1031);
    p += dot(p, p.zyx + 31.32);
    return fract((p.x + p.y) * p.z);
}

/// Smooth trilinear value noise in [0, 1].
fn value_noise(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let n000 = hash13(i);
    let n100 = hash13(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hash13(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hash13(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hash13(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hash13(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hash13(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hash13(i + vec3<f32>(1.0, 1.0, 1.0));
    return mix(
        mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y),
        mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y),
        u.z,
    );
}

/// Fragment position in the entity's local space (undoes rotation and scale),
/// so procedural patterns stick to the entity as it moves, turns and resizes.
fn local_position(in: VertexOutput) -> vec3<f32> {
    let m = mesh_functions::get_world_from_local(in.instance_index);
    let p = in.world_position.xyz - m[3].xyz;
    let cx = m[0].xyz;
    let cy = m[1].xyz;
    let cz = m[2].xyz;
    return vec3<f32>(
        dot(p, cx) / max(dot(cx, cx), 0.00000001),
        dot(p, cy) / max(dot(cy, cy), 0.00000001),
        dot(p, cz) / max(dot(cz, cz), 0.00000001),
    );
}

/// Colour (linear rgba) of the height band a world-space `y` falls in: a band
/// holds from its height up to the next one, and the first band holds below.
fn height_band_color(y: f32) -> vec4<f32> {
    let h = gradmesh.band_heights;
    var c = gradmesh.bands[0];
    if (y >= h.y) {
        c = gradmesh.bands[1];
    }
    if (y >= h.z) {
        c = gradmesh.bands[2];
    }
    if (y >= h.w) {
        c = gradmesh.bands[3];
    }
    return c;
}

/// Evaluates a 4-stop color ramp (sRGB + alpha in `stops`, ascending positions in `pos`)
/// in `space_code`, returning linear RGB + interpolated alpha.
fn eval_color_ramp(
    t: f32,
    stops: array<vec4<f32>, 4>,
    pos: vec4<f32>,
    space_code: f32,
) -> vec4<f32> {
    if (t <= pos.x) {
        return vec4<f32>(srgb_to_linear(stops[0].rgb), stops[0].a);
    }
    if (t <= pos.y) {
        let u = clamp((t - pos.x) / max(pos.y - pos.x, 0.00001), 0.0, 1.0);
        return vec4<f32>(mix_colors(stops[0].rgb, stops[1].rgb, u, space_code), mix(stops[0].a, stops[1].a, u));
    }
    if (t <= pos.z) {
        let u = clamp((t - pos.y) / max(pos.z - pos.y, 0.00001), 0.0, 1.0);
        return vec4<f32>(mix_colors(stops[1].rgb, stops[2].rgb, u, space_code), mix(stops[1].a, stops[2].a, u));
    }
    if (t <= pos.w) {
        let u = clamp((t - pos.z) / max(pos.w - pos.z, 0.00001), 0.0, 1.0);
        return vec4<f32>(mix_colors(stops[2].rgb, stops[3].rgb, u, space_code), mix(stops[2].a, stops[3].a, u));
    }
    return vec4<f32>(srgb_to_linear(stops[3].rgb), stops[3].a);
}

/// Scalar height field used for procedural micro-relief normal perturbation.
fn eval_relief_height(p: vec3<f32>) -> f32 {
    var h = 0.0;
    let has_noise = gradmesh.noise.y > 0.0;
    let has_stripes = gradmesh.stripes_amount.x > 0.0;
    if (has_noise) {
        h += value_noise(p * max(gradmesh.noise.x, 0.0001)) * gradmesh.noise.y;
    }
    if (has_stripes) {
        let phase = dot(p, gradmesh.stripes.xyz) * gradmesh.stripes.w * TAU;
        h += 0.5 * sin(phase) * gradmesh.stripes_amount.x;
    }
    if (!has_noise && !has_stripes) {
        h = value_noise(p * 4.0);
    }
    return h;
}

@fragment
fn fragment(
    in: VertexOutput,
    @builtin(front_facing) is_front: bool,
) -> FragmentOutput {
    var pbr_input = pbr_input_from_standard_material(in, is_front);

    let progress = compute_gradient_progress_material(in);

    let color_mode = i32(round(gradmesh.flags.x));
    let by_height = color_mode == 3;
    let by_ramp = color_mode == 4 || color_mode == 5;
    let band = height_band_color(in.world_position.y);
    var ramp_sample = vec4<f32>(0.0);
    if (by_ramp) {
        ramp_sample = eval_color_ramp(progress, gradmesh.bands, gradmesh.band_heights, gradmesh.flags.w);
    }

    var base_color = srgb_to_linear(gradmesh.color.rgb);
    if (by_height) {
        base_color = band.rgb;
    } else if (by_ramp) {
        base_color = ramp_sample.rgb;
    } else if (gradmesh.flags.x > 0.5) {
        base_color = mix_colors(
            gradmesh.color.rgb,
            gradmesh.secondary_color.rgb,
            progress,
            gradmesh.flags.w,
        );
    }

    // Per-vertex colours (compound part tints, coloured polygons) multiply the
    // gradient, so the gradient stays on top of the tint.
@if(VERTEX_COLORS) {
    base_color = base_color * in.color.rgb;
}

    // Procedural noise and stripes vary the tint in local space (default) or world space.
    if (gradmesh.noise.y > 0.0 || gradmesh.stripes_amount.x > 0.0) {
        var pattern_pos = in.world_position.xyz;
        if (gradmesh.noise.z <= 0.5) {
            pattern_pos = local_position(in);
        }
        var factor = 1.0;
        if (gradmesh.noise.y > 0.0) {
            let n = value_noise(pattern_pos * max(gradmesh.noise.x, 0.0001));
            factor = factor * (1.0 + gradmesh.noise.y * (n * 2.0 - 1.0));
        }
        if (gradmesh.stripes_amount.x > 0.0) {
            let phase = dot(pattern_pos, gradmesh.stripes.xyz) * gradmesh.stripes.w * TAU;
            factor = factor * (1.0 + gradmesh.stripes_amount.x * sin(phase));
        }
        base_color = base_color * max(factor, 0.0);
    }

    // Apply dash pattern if enabled (requires UV attributes on the mesh)
@if(VERTEX_UVS_A) {
    let dash = gradmesh.dash;
    if (dash.x > 0.0) {
        let uv = in.uv;
        let shape_type = gradmesh.flags.z;
        let perimeter_progress = compute_perimeter_progress(uv, shape_type);
        let across = compute_across(uv, shape_type);
        let dash_mask = dash_segment_mask(perimeter_progress, across, dash);
        // Gaps are cut out rather than painted black so dashes read as real dashes.
        if (dash_mask < 0.5) {
            discard;
        }
    }
}

    pbr_input.material.base_color = vec4<f32>(base_color, pbr_input.material.base_color.a);

    // Procedural micro-relief normal perturbation (`stripes_amount.y` = relief_strength).
    if (gradmesh.stripes_amount.y > 0.0) {
        var relief_pos = in.world_position.xyz;
        if (gradmesh.noise.z <= 0.5) {
            relief_pos = local_position(in);
        }
        let eps = 0.015 / max(gradmesh.noise.x, 1.0);
        let h0 = eval_relief_height(relief_pos);
        let hx = eval_relief_height(relief_pos + vec3<f32>(eps, 0.0, 0.0));
        let hy = eval_relief_height(relief_pos + vec3<f32>(0.0, eps, 0.0));
        let hz = eval_relief_height(relief_pos + vec3<f32>(0.0, 0.0, eps));
        let grad = vec3<f32>(hx - h0, hy - h0, hz - h0) / eps;
        let n = normalize(pbr_input.N);
        let g_tan = grad - n * dot(grad, n);
        pbr_input.N = normalize(n - g_tan * gradmesh.stripes_amount.y);
    }

    // Rim light: emission that grows towards the silhouette.
    if (gradmesh.rim.w > 0.0) {
        let n_dot_v = clamp(dot(normalize(pbr_input.N), normalize(pbr_input.V)), 0.0, 1.0);
        let rim_factor = pow(1.0 - n_dot_v, gradmesh.rim.w);
        pbr_input.material.emissive = vec4<f32>(
            pbr_input.material.emissive.rgb + gradmesh.rim.rgb * rim_factor,
            pbr_input.material.emissive.a,
        );
    }

    pbr_input.material.base_color = alpha_discard(
        pbr_input.material.flags,
        pbr_input.material.alpha_cutoff,
        pbr_input.material.base_color
    );

    var out: FragmentOutput;
@if(PREPASS_PIPELINE) {
    out = deferred_output(in, pbr_input);
} @else {
    if ((pbr_input.material.flags & STANDARD_MATERIAL_FLAGS_UNLIT_BIT) == 0u) {
        out.color = apply_pbr_lighting(pbr_input);
    } else {
        out.color = vec4<f32>(
            pbr_input.material.base_color.rgb + pbr_input.material.emissive.rgb,
            pbr_input.material.base_color.a,
        );
    }

    // Gradient alpha blends between both colours along the gradient.
    var alpha_w = gradmesh.color.w;
    if (by_height) {
        alpha_w = band.a;
    } else if (by_ramp) {
        alpha_w = ramp_sample.a;
    } else if (gradmesh.flags.x > 0.5) {
        alpha_w = mix(gradmesh.color.w, gradmesh.secondary_color.w, progress);
    }
@if(VERTEX_COLORS) {
    alpha_w = alpha_w * in.color.a;
}
    let blended = apply_blend_mode(out.color.rgb, in.position.xy, gradmesh.flags, alpha_w);
    out.color = blended;

    out.color = main_pass_post_lighting_processing(pbr_input, out.color);
}

    return out;
}
