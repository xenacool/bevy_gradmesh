// BevyGradmesh 2D shader - unlit gradient material for `Mesh2d` / `Material2d`.
//
// Evaluates the same dual-directional and dual-radial gradients, colour mix
// spaces and dash patterns as `gradmesh.wesl`, but from the mesh UVs instead of
// world positions and without any PBR lighting. Keep the shared helper sections
// below in sync with `gradmesh.wesl`.

import bevy_sprite_render::mesh2d::{
    vertex_output::VertexOutput,
    view_bindings::{view, globals},
};

@if(TONEMAP_IN_SHADER)
import bevy_core_pipeline::tonemapping;
@if(SRGB_OUTPUT)
import bevy_render::color_operations::linear_to_srgb;
@if(OKLAB_OUTPUT)
import bevy_render::color_operations::linear_rgb_to_oklab;

import bevy_gradmesh::shader::{
    color::{TAU, hue_rotate, mix_colors, srgb_to_linear},
    dash::{compute_across, compute_perimeter_progress, dash_segment_mask},
};


// ===============================================================================
// 2D fragment shader - unlit gradients for `Mesh2d`
// ===============================================================================

/// Material uniform: same layout as the 3D `GradMeshUniformBuffer`.
///   color / secondary_color: sRGB components + alpha
///   direction.xy:            gradient direction in the mesh's UV frame (+Y = towards the top)
///   flags:                   x = colour mode (0 single, 1 directional, 2 radial),
///                            y = blend (0 opaque, otherwise alpha blended),
///                            z = shape type for dashes, w = mix space
///   dash:                    count, type code, gap ratio, offset
struct GradMesh2dUniform {
    color: vec4<f32>,
    secondary_color: vec4<f32>,
    direction: vec4<f32>,
    flags: vec4<f32>,
    dash: vec4<f32>,
    world_center: vec4<f32>,
    noise: vec4<f32>,
    stripes: vec4<f32>,
    stripes_amount: vec4<f32>,
    rim: vec4<f32>,
    bands: array<vec4<f32>, 4>,
    band_heights: vec4<f32>,
}

// Material2d bind group is group 2 (view = 0, mesh = 1).
@group(2) @binding(0)
var<uniform> gradmesh: GradMesh2dUniform;

/// Appearance animation: x = speed, y = phase, z = type
/// (0 static, 1 colour pulse, 2 colour cycle, 3 gradient shift).
@group(2) @binding(1)
var<uniform> appearance: vec4<f32>;

fn eval_color_ramp_2d(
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

/// Gradient progress from the mesh UVs, so it follows `Transform` scale and
/// rotation automatically.
fn gradient_progress_2d(uv: vec2<f32>, anim_angle: f32) -> f32 {
    let color_mode = i32(round(gradmesh.flags.x));
    if (color_mode == 0) {
        return 0.0;
    }
    let p = uv * 2.0 - 1.0;
    if (color_mode == 1 || color_mode == 4) {
        var dir = gradmesh.direction.xy;
        if (i32(round(appearance.z)) == 3) {
            let cs = cos(anim_angle);
            let sn = sin(anim_angle);
            dir = vec2<f32>(dir.x * cs - dir.y * sn, dir.x * sn + dir.y * cs);
        }
        let len = length(dir);
        if (len < 0.00001) {
            return 0.5;
        }
        dir = dir / len;
        let half_range = max(abs(dir.x) + abs(dir.y), 0.00001);
        return clamp(dot(p, dir) / (2.0 * half_range) + 0.5, 0.0, 1.0);
    }
    return clamp(length(p), 0.0, 1.0);
}

fn hash_2d(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(127.1, 311.7));
    let d = dot(q, q + vec2<f32>(19.19, 47.37));
    return fract((q.x + q.y) * d);
}

fn value_noise_2d(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash_2d(i);
    let b = hash_2d(i + vec2<f32>(1.0, 0.0));
    let c = hash_2d(i + vec2<f32>(0.0, 1.0));
    let d = hash_2d(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn eval_stripes_2d(coord: vec2<f32>, dir_xy: vec2<f32>, freq: f32, cross: bool) -> f32 {
    let len = length(dir_xy);
    let d = select(vec2<f32>(0.0, 1.0), dir_xy / max(len, 0.00001), len > 0.00001);
    let phase = dot(coord, d) * freq;
    let aa = max(fwidth(phase), 0.00001);
    let s1 = abs(fract(phase) - 0.5) - 0.25;
    let m1 = clamp(0.5 - s1 / aa, 0.0, 1.0);
    if (!cross) {
        return m1;
    }
    let perp = vec2<f32>(-d.y, d.x);
    let phase2 = dot(coord, perp) * freq;
    let aa2 = max(fwidth(phase2), 0.00001);
    let s2 = abs(fract(phase2) - 0.5) - 0.25;
    let m2 = clamp(0.5 - s2 / aa2, 0.0, 1.0);
    return max(m1, m2);
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let speed = appearance.x;
    let anim_angle = (globals.time * speed + appearance.y) * TAU;
    let anim_type = i32(round(appearance.z));
    let animated = speed > 0.0;

    let progress = gradient_progress_2d(in.uv, select(0.0, anim_angle, animated));

    let color_mode = i32(round(gradmesh.flags.x));
    var rgb = srgb_to_linear(gradmesh.color.rgb);
    var alpha = gradmesh.color.w;
    if (color_mode == 4 || color_mode == 5) {
        let ramp = eval_color_ramp_2d(progress, gradmesh.bands, gradmesh.band_heights, gradmesh.flags.w);
        rgb = ramp.rgb;
        alpha = ramp.a;
    } else if (gradmesh.flags.x > 0.5) {
        rgb = mix_colors(gradmesh.color.rgb, gradmesh.secondary_color.rgb, progress, gradmesh.flags.w);
        alpha = mix(gradmesh.color.w, gradmesh.secondary_color.w, progress);
    }

    if (animated && anim_type == 1) {
        let k = 0.5 + 0.5 * sin(anim_angle);
        rgb = mix(rgb, srgb_to_linear(gradmesh.secondary_color.rgb), k);
    } else if (animated && anim_type == 2) {
        rgb = hue_rotate(rgb, anim_angle);
    }

    // Procedural Noise and Stripes (2D hatching) with fwidth-calibrated AA.
    let pat_coord = select(in.uv, in.world_position.xy, gradmesh.noise.z > 0.5);
    if (gradmesh.noise.y > 0.0) {
        let n = value_noise_2d(pat_coord * max(gradmesh.noise.x, 0.0001));
        rgb = rgb * (1.0 + (n - 0.5) * 2.0 * gradmesh.noise.y);
    }
    if (gradmesh.stripes_amount.x > 0.0) {
        let stripe_mask = eval_stripes_2d(
            pat_coord,
            gradmesh.stripes.xy,
            max(gradmesh.stripes.w, 0.0001),
            gradmesh.stripes_amount.y > 0.5,
        );
        let stripe_factor = mix(1.0 - gradmesh.stripes_amount.x, 1.0, stripe_mask);
        rgb = rgb * stripe_factor;
    }

@if(VERTEX_COLORS) {
    // Per-vertex colours multiply the gradient.
    rgb = rgb * in.color.rgb;
    alpha = alpha * in.color.a;
}

    let dash = gradmesh.dash;
    if (dash.x > 0.0) {
        let shape_type = gradmesh.flags.z;
        let perimeter_progress = compute_perimeter_progress(in.uv, shape_type);
        let across = compute_across(in.uv, shape_type);
        // Gaps are cut out so dashes read as real dashes.
        if (dash_segment_mask(perimeter_progress, across, dash) < 0.5) {
            discard;
        }
    }

    if (i32(round(gradmesh.flags.y)) == 0) {
        alpha = 1.0;
    }

    var output_color = vec4<f32>(rgb, alpha);
@if(TONEMAP_IN_SHADER)
    output_color = tonemapping::tone_mapping(output_color, view.color_grading);
@if(SRGB_OUTPUT)
    output_color = vec4<f32>(linear_to_srgb(output_color.rgb), output_color.a);
@if(OKLAB_OUTPUT)
    output_color = vec4<f32>(linear_rgb_to_oklab(output_color.rgb), output_color.a);
    return output_color;
}
