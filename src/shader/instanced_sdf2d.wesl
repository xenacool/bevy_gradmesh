// BevyGradmesh 2D instanced SDF shader - renders thousands of heterogeneous
// 2D SDF shapes onto one shared unit quad in a single draw call.
//
// Uses only `@group(0)` (`Mesh2dViewBindGroup`) and per-instance vertex buffer
// attributes (`@location(2)..@location(10)`), avoiding `@group(2)` dynamic UBO
// offsets for full WebGL2 downlevel compatibility.

import bevy_sprite_render::mesh2d::view_bindings::view;
import bevy_gradmesh::shader::{
    color::{TAU, mix_colors, srgb_to_linear},
    sdf_common::{
        arc_inside_distance, sd_ellipse, sd_regular_polygon, sd_rounded_rect, sd_star, wrap_to,
    },
};

@if(TONEMAP_IN_SHADER)
import bevy_core_pipeline::tonemapping;
@if(SRGB_OUTPUT)
import bevy_render::color_operations::linear_to_srgb;
@if(OKLAB_OUTPUT)
import bevy_render::color_operations::linear_rgb_to_oklab;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) i_xform: vec4<f32>,     // tx, ty, tz, rot_z
    @location(3) i_color: vec4<f32>,     // primary sRGB + alpha
    @location(4) i_secondary: vec4<f32>, // secondary sRGB + alpha
    @location(5) i_border: vec4<f32>,    // border sRGB + alpha
    @location(6) i_shape: vec4<f32>,     // kind, rim_width, arc_start, arc_span
    @location(7) i_size: vec4<f32>,      // size.x, size.y, corner_radius, padding
    @location(8) i_gradient: vec4<f32>,  // dir.x, dir.y, mode, mix_space
    @location(9) i_dash: vec4<f32>,      // len_or_count, gap, offset, snap
    @location(10) i_params: vec4<f32>,   // sides, inner_ratio, border_width, unit_flags
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) local_pos: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) secondary_color: vec4<f32>,
    @location(3) border_color: vec4<f32>,
    @location(4) shape: vec4<f32>,
    @location(5) size: vec4<f32>,
    @location(6) gradient: vec4<f32>,
    @location(7) dash: vec4<f32>,
    @location(8) params: vec4<f32>,
}

@vertex
fn vertex(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let extent = in.i_size.xy + vec2<f32>(in.i_size.w * 2.0);
    let lp = vec2<f32>(in.uv.x - 0.5, 0.5 - in.uv.y) * extent;
    let cs = cos(in.i_xform.w);
    let sn = sin(in.i_xform.w);
    let rot_xy = vec2<f32>(lp.x * cs - lp.y * sn, lp.x * sn + lp.y * cs);
    let world_pos = vec4<f32>(in.i_xform.xy + rot_xy, in.i_xform.z, 1.0);

    out.clip_position = view.clip_from_world * world_pos;
    out.local_pos = lp;
    out.color = in.i_color;
    out.secondary_color = in.i_secondary;
    out.border_color = in.i_border;
    out.shape = in.i_shape;
    out.size = in.i_size;
    out.gradient = in.i_gradient;
    out.dash = in.i_dash;
    out.params = in.i_params;
    return out;
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let p = in.local_pos;
    let half_size = in.size.xy * 0.5;
    let pixel = max(
        sqrt(0.5 * (dot(dpdx(p), dpdx(p)) + dot(dpdy(p), dpdy(p)))),
        0.00001,
    );

    let unit_bits = u32(round(max(in.params.w, 0.0)));
    let rim_scale = select(1.0, pixel, (unit_bits & 1u) != 0u);
    let border_scale = select(1.0, pixel, (unit_bits & 2u) != 0u);

    let kind = i32(round(in.shape.x));
    var d: f32;
    if (kind == 1) {
        d = sd_ellipse(p, half_size);
    } else if (kind == 2) {
        d = sd_regular_polygon(p, half_size.x, max(in.params.x, 3.0));
    } else if (kind == 3) {
        d = sd_star(p, half_size.x, in.params.y, max(in.params.x, 3.0));
    } else {
        d = sd_rounded_rect(p, half_size, in.size.z);
    }

    let rim_width = in.shape.y * rim_scale;
    if (rim_width > 0.0) {
        d = max(d, -(d + rim_width));
    }

    let span = in.shape.w;
    if (span < TAU - 0.0001) {
        d = max(d, -arc_inside_distance(p, in.shape.z, span));
    }

    let coverage = clamp(0.5 - d / pixel, 0.0, 1.0);
    if (coverage <= 0.0) {
        discard;
    }

    let mode = i32(round(in.gradient.z));
    var progress = 0.0;
    let pn = p / max(half_size, vec2<f32>(0.00001));
    if (mode == 1) {
        var dir = in.gradient.xy;
        let len = length(dir);
        if (len < 0.00001) {
            progress = 0.5;
        } else {
            dir = dir / len;
            let half_range = max(abs(dir.x) + abs(dir.y), 0.00001);
            progress = clamp(dot(pn, dir) / (2.0 * half_range) + 0.5, 0.0, 1.0);
        }
    } else if (mode == 2) {
        progress = clamp(length(pn), 0.0, 1.0);
    } else if (mode >= 3) {
        let turn = wrap_to(atan2(p.y, p.x) - in.gradient.x, TAU) / TAU;
        progress = select(turn, abs(2.0 * turn - 1.0), mode == 3);
    }

    var rgb = srgb_to_linear(in.color.rgb);
    var alpha = in.color.w;
    if (mode >= 1) {
        rgb = mix_colors(in.color.rgb, in.secondary_color.rgb, progress, in.gradient.w);
        alpha = mix(in.color.w, in.secondary_color.w, progress);
    }

    let border_width = in.params.z * border_scale;
    if (border_width > 0.0 && rim_width <= 0.0) {
        let border_mix = clamp(0.5 + (d + border_width) / pixel, 0.0, 1.0);
        rgb = mix(rgb, srgb_to_linear(in.border_color.rgb), border_mix);
        alpha = mix(alpha, in.border_color.w, border_mix);
    }

    var output_color = vec4<f32>(rgb, alpha * coverage);
@if(TONEMAP_IN_SHADER)
    output_color = tonemapping::tone_mapping(output_color, view.color_grading);
@if(SRGB_OUTPUT)
    output_color = vec4<f32>(linear_to_srgb(output_color.rgb), output_color.a);
@if(OKLAB_OUTPUT)
    output_color = vec4<f32>(linear_rgb_to_oklab(output_color.rgb), output_color.a);
    return output_color;
}
