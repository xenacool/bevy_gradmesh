// BevyGradmesh 2D instanced SDF shader - renders thousands of heterogeneous
// 2D SDF shapes onto one shared unit quad in a single draw call.
//
// Uses only `@group(0)` (`Mesh2dViewBindGroup`) and per-instance vertex buffer
// attributes (`@location(2)..@location(10)`), avoiding `@group(2)` dynamic UBO
// offsets for full WebGL2 downlevel compatibility.

import bevy_sprite_render::mesh2d::view_bindings::view;

@if(TONEMAP_IN_SHADER)
import bevy_core_pipeline::tonemapping;
@if(SRGB_OUTPUT)
import bevy_render::color_operations::linear_to_srgb;
@if(OKLAB_OUTPUT)
import bevy_render::color_operations::linear_rgb_to_oklab;

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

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

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn oklab_to_linear(c: vec3<f32>) -> vec3<f32> {
    let lms_in = vec3<f32>(
        c.x + 0.3963377774 * c.y + 0.2158037573 * c.z,
        c.x - 0.1055613458 * c.y - 0.0638541728 * c.z,
        c.x - 0.0894841775 * c.y - 1.2914855480 * c.z,
    );
    let lms_cubed = lms_in * lms_in * lms_in;
    return vec3<f32>(
        4.0767416621 * lms_cubed.x - 3.3077115913 * lms_cubed.y + 0.2309699292 * lms_cubed.z,
        -1.2684380046 * lms_cubed.x + 2.6097574011 * lms_cubed.y - 0.3413193965 * lms_cubed.z,
        -0.0041960863 * lms_cubed.x - 0.7034186147 * lms_cubed.y + 1.7076147010 * lms_cubed.z,
    );
}

fn linear_to_oklab(c: vec3<f32>) -> vec3<f32> {
    let lms_in = vec3<f32>(
        0.4122214708 * c.x + 0.5363325363 * c.y + 0.0514459929 * c.z,
        0.2119034982 * c.x + 0.6806995451 * c.y + 0.1073969566 * c.z,
        0.0883024619 * c.x + 0.2817188376 * c.y + 0.6299787005 * c.z,
    );
    let lms_cbrt = pow(lms_in, vec3<f32>(1.0 / 3.0));
    return vec3<f32>(
        0.2104542553 * lms_cbrt.x + 0.7936177850 * lms_cbrt.y - 0.0040720468 * lms_cbrt.z,
        1.9779984951 * lms_cbrt.x - 2.4285922050 * lms_cbrt.y + 0.4505937099 * lms_cbrt.z,
        0.0259040371 * lms_cbrt.x + 0.7827717662 * lms_cbrt.y - 0.8086757660 * lms_cbrt.z,
    );
}

fn oklab_mix(c1: vec3<f32>, c2: vec3<f32>, t: f32) -> vec3<f32> {
    return oklab_to_linear(mix(linear_to_oklab(c1), linear_to_oklab(c2), t));
}

fn mix_colors(a_srgb: vec3<f32>, b_srgb: vec3<f32>, t: f32, space_code: f32) -> vec3<f32> {
    let space = i32(round(space_code));
    if (space == 3) {
        return srgb_to_linear(mix(a_srgb, b_srgb, t));
    }
    let a = srgb_to_linear(a_srgb);
    let b = srgb_to_linear(b_srgb);
    if (space == 2) {
        return mix(a, b, t);
    }
    return oklab_mix(a, b, t);
}

fn wrap_to(x: f32, period: f32) -> f32 {
    return x - period * floor(x / period);
}

fn sd_rounded_rect(p: vec2<f32>, half_size: vec2<f32>, radius: f32) -> f32 {
    let r = min(radius, min(half_size.x, half_size.y));
    let q = abs(p) - half_size + vec2<f32>(r, r);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

fn sd_ellipse(p: vec2<f32>, radii: vec2<f32>) -> f32 {
    let k0 = length(p / radii);
    let k1 = length(p / (radii * radii));
    if (k1 < 0.000001) {
        return -min(radii.x, radii.y);
    }
    return k0 * (k0 - 1.0) / k1;
}

fn sd_regular_polygon(p: vec2<f32>, radius: f32, sides: f32) -> f32 {
    let sector = TAU / sides;
    let angle = atan2(p.x, p.y);
    let fold = wrap_to(angle, sector) - 0.5 * sector;
    let q = length(p) * vec2<f32>(cos(fold), abs(sin(fold)));
    let apothem = radius * cos(PI / sides);
    let half_edge = radius * sin(PI / sides);
    let dx = q.x - apothem;
    let dy = max(q.y - half_edge, 0.0);
    return length(vec2<f32>(dx, dy)) * select(1.0, -1.0, dx < 0.0);
}

fn sd_star(p: vec2<f32>, outer: f32, ratio: f32, points: f32) -> f32 {
    let sector = TAU / points;
    let angle = atan2(p.x, p.y);
    let fold = abs(wrap_to(angle + 0.5 * sector, sector) - 0.5 * sector);
    let q = length(p) * vec2<f32>(cos(fold), sin(fold));
    let tip = vec2<f32>(outer, 0.0);
    let notch = outer * ratio * vec2<f32>(cos(0.5 * sector), sin(0.5 * sector));
    let edge = notch - tip;
    let w = q - tip;
    let t = clamp(dot(w, edge) / max(dot(edge, edge), 0.000001), 0.0, 1.0);
    let dist = length(w - edge * t);
    let side = edge.x * w.y - edge.y * w.x;
    return select(dist, -dist, side > 0.0);
}

fn arc_inside_distance(p: vec2<f32>, start: f32, span: f32) -> f32 {
    var delta = atan2(p.y, p.x) - start;
    delta = delta - TAU * floor(delta / TAU);
    if (delta > 0.5 * (span + TAU)) {
        delta = delta - TAU;
    }
    return min(delta, span - delta) * length(p);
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
