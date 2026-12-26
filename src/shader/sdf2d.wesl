// BevyGradmesh SDF 2D shader - shapes evaluated per pixel on one shared quad.
//
// The quad is a 1x1 centred `Mesh2d` scaled to (size + 2 * padding) by `Transform`.
// The fragment shader reconstructs the local position in world units from the UVs
// and evaluates a signed distance function (rounded rectangle, ellipse, regular
// polygon, star or arbitrary polygon), an optional rim and an optional angular
// sector. Edges are anti-aliased from the screen-space size of one pixel, so no
// MSAA is required.
//
// The colour helpers below are shared with `gradmesh2d.wesl`; keep them in sync.

import bevy_sprite_render::mesh2d::{
    functions::{get_world_from_local, mesh2d_position_local_to_clip, mesh2d_position_local_to_world},
    vertex_output::VertexOutput,
    view_bindings::view,
};

@if(TONEMAP_IN_SHADER)
import bevy_core_pipeline::tonemapping;
@if(SRGB_OUTPUT)
import bevy_render::color_operations::linear_to_srgb;
@if(OKLAB_OUTPUT)
import bevy_render::color_operations::linear_rgb_to_oklab;

// --- OKLAB color space conversion ---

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
    let lab1 = linear_to_oklab(c1);
    let lab2 = linear_to_oklab(c2);
    let lab = mix(lab1, lab2, t);
    return oklab_to_linear(lab);
}

/// Convert an sRGB-encoded colour (as supplied by users / `Color::srgb`) to linear.
/// Material and instance colours are stored as sRGB components, while the render
/// targets and lighting expect linear values.
fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

// --- Gradient mixing in a selectable colour space ---
// `flags.w` carries the space: 0 = OKLAB (default), 1 = OKLCH, 2 = linear RGB, 3 = sRGB.
// Keep in sync with `MixSpace::gpu_code` in `src/mix_space.rs`.

const TAU: f32 = 6.28318530718;

fn oklch_mix(c1: vec3<f32>, c2: vec3<f32>, t: f32) -> vec3<f32> {
    let lab1 = linear_to_oklab(c1);
    let lab2 = linear_to_oklab(c2);
    let chroma1 = length(lab1.yz);
    let chroma2 = length(lab2.yz);
    var hue1 = atan2(lab1.z, lab1.y);
    var hue2 = atan2(lab2.z, lab2.y);
    // An achromatic end has no hue of its own; borrow the other end's hue.
    if (chroma1 < 0.0001) {
        hue1 = hue2;
    } else if (chroma2 < 0.0001) {
        hue2 = hue1;
    }
    // Shortest arc around the hue wheel.
    var delta = hue2 - hue1;
    delta = delta - TAU * round(delta / TAU);
    let hue = hue1 + delta * t;
    let lightness = mix(lab1.x, lab2.x, t);
    let chroma = mix(chroma1, chroma2, t);
    return oklab_to_linear(vec3<f32>(lightness, chroma * cos(hue), chroma * sin(hue)));
}

fn km_r_to_ks3(r: vec3<f32>) -> vec3<f32> {
    let rc = clamp(r, vec3<f32>(0.01), vec3<f32>(0.999));
    let d = vec3<f32>(1.0) - rc;
    return (d * d) / (2.0 * rc);
}

fn km_ks_to_r3(ks: vec3<f32>) -> vec3<f32> {
    return clamp(vec3<f32>(1.0) + ks - sqrt(ks * ks + 2.0 * ks), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn km_lift_lo(c: vec3<f32>) -> vec3<f32> {
    let r = clamp(c.x, 0.0, 1.0);
    let g = clamp(c.y, 0.0, 1.0);
    let b = clamp(c.z, 0.0, 1.0);
    return vec3<f32>(
        b,
        0.45 * g + 0.55 * b,
        0.05 * r + 0.80 * g + 0.15 * b,
    );
}

fn km_lift_hi(c: vec3<f32>) -> vec3<f32> {
    let r = clamp(c.x, 0.0, 1.0);
    let g = clamp(c.y, 0.0, 1.0);
    return vec3<f32>(
        0.50 * r + 0.50 * g,
        0.85 * r + 0.15 * g,
        r,
    );
}

fn km_integrate(lo: vec3<f32>, hi: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        0.20 * hi.x + 0.35 * hi.y + 0.45 * hi.z,
        0.30 * lo.y + 0.45 * lo.z + 0.25 * hi.x,
        0.65 * lo.x + 0.30 * lo.y + 0.05 * lo.z,
    );
}

fn kubelka_munk_mix(a: vec3<f32>, b: vec3<f32>, t: f32) -> vec3<f32> {
    let sa_lo = km_lift_lo(a);
    let sa_hi = km_lift_hi(a);
    let sb_lo = km_lift_lo(b);
    let sb_hi = km_lift_hi(b);
    let sm_lo = km_ks_to_r3(mix(km_r_to_ks3(sa_lo), km_r_to_ks3(sb_lo), t));
    let sm_hi = km_ks_to_r3(mix(km_r_to_ks3(sa_hi), km_r_to_ks3(sb_hi), t));
    let km = km_integrate(sm_lo, sm_hi);
    let err_a = a - km_integrate(sa_lo, sa_hi);
    let err_b = b - km_integrate(sb_lo, sb_hi);
    return clamp(km + mix(err_a, err_b, t), vec3<f32>(0.0), vec3<f32>(1.0));
}

/// Mixes two sRGB-encoded colours in `space_code` and returns linear RGB.
fn mix_colors(a_srgb: vec3<f32>, b_srgb: vec3<f32>, t: f32, space_code: f32) -> vec3<f32> {
    let space = i32(round(space_code));
    if (space == 3) {
        return srgb_to_linear(mix(a_srgb, b_srgb, t));
    }
    let a = srgb_to_linear(a_srgb);
    let b = srgb_to_linear(b_srgb);
    if (space == 4) {
        return kubelka_munk_mix(a, b, t);
    }
    if (space == 2) {
        return mix(a, b, t);
    }
    if (space == 1) {
        return oklch_mix(a, b, t);
    }
    return oklab_mix(a, b, t);
}


// ===============================================================================
// SDF shapes
// ===============================================================================

struct SdfUniform {
    color: vec4<f32>,
    secondary_color: vec4<f32>,
    // x kind (0 rect, 1 ellipse, 2 polygon, 3 star, 4 arbitrary polygon), y rim width,
    // z arc start, w arc span
    shape: vec4<f32>,
    // xy size, z corner radius, w padding per side
    size: vec4<f32>,
    // xy gradient direction (x = start angle for angular modes), z colour mode
    // (0 single, 1 linear, 2 radial, 3 angular mirrored, 4 angular sweep),
    // w mix-space code
    gradient: vec4<f32>,
    // x dash length (> 0) or minus the dash count (< 0), 0 = no dashes;
    // y gap (world units, or 0..1 ratio in count mode), z offset (0..1 of a
    // period), w snap code (0 off, 1 tiling, 2 end to end)
    dash: vec4<f32>,
    // x side or point count (or Segment radius), y inner radius ratio (star),
    // z border width (0 = none), w vertex / CSG primitive count
    params: vec4<f32>,
    // Up to 16 arbitrary polygon vertices, or Segment / QuadraticBezier / CSG data.
    vertices: array<vec4<f32>, 8>,
    // Single-pass border colour (sRGB + alpha) used when params.z > 0.0.
    border_color: vec4<f32>,
    // Optional 4-stop colour ramp (sRGB + alpha) when ramp_stops.w >= 0.0.
    ramp_colors: array<vec4<f32>, 4>,
    // Ascending ramp stop positions in [0, 1]; w < 0 disables the ramp.
    ramp_stops: vec4<f32>,
    // x: unit bitmask (1=screen rim, 2=screen border, 4=screen stroke, 8=screen dash),
    // y: extra screen-space quad padding in logical px, z/w: reserved.
    flags: vec4<f32>,
    // x: hatch angle (rad), y: spacing (world units, 0 = off), z: stroke width, w: cross-hatch (>0.5).
    hatch_params: vec4<f32>,
    // Hatch line colour (sRGB + alpha).
    hatch_color: vec4<f32>,
}

// Material2d bind group is group 2 (view = 0, mesh = 1).
@group(2) @binding(0)
var<uniform> sdf: SdfUniform;

struct SdfVertexInput {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
}

@vertex
fn vertex(in: SdfVertexInput) -> VertexOutput {
    var out: VertexOutput;
    var local_pos = in.position;
    var uv = in.uv;
    let extra_px = sdf.flags.y;
    if (extra_px > 0.0) {
        let px_per_world = 0.5 * abs(view.clip_from_world[0][0]) * max(view.viewport.z, 1.0);
        let world_per_px = 1.0 / max(px_per_world, 0.00001);
        let extent = max(sdf.size.xy + vec2<f32>(sdf.size.w * 2.0), vec2<f32>(0.0001));
        let pad_world = extra_px * world_per_px;
        let ratio = (extent + vec2<f32>(pad_world * 2.0)) / extent;
        local_pos = vec3<f32>(local_pos.x * ratio.x, local_pos.y * ratio.y, local_pos.z);
        uv = (uv - vec2<f32>(0.5, 0.5)) * ratio + vec2<f32>(0.5, 0.5);
    }
    let world_from_local = get_world_from_local(in.instance_index);
    out.world_position = mesh2d_position_local_to_world(world_from_local, vec4<f32>(local_pos, 1.0));
    out.position = mesh2d_position_local_to_clip(world_from_local, vec4<f32>(local_pos, 1.0));
    out.world_normal = in.normal;
    out.uv = uv;
    return out;
}

/// Signed distance to a rounded rectangle with half extents `half_size`.
fn sd_rounded_rect(p: vec2<f32>, half_size: vec2<f32>, radius: f32) -> f32 {
    let r = min(radius, min(half_size.x, half_size.y));
    let q = abs(p) - half_size + vec2<f32>(r, r);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

/// Analytic signed distance to a line segment `a`..`b` (subtract radius for a capsule).
fn sd_segment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 0.000001), 0.0, 1.0);
    return length(pa - ba * h);
}

/// Analytic unsigned distance and closest parameter `t` to a quadratic Bézier curve `A` -> `B` -> `C`.
fn sd_quadratic_bezier_with_t(pos: vec2<f32>, A: vec2<f32>, B: vec2<f32>, C: vec2<f32>) -> vec2<f32> {
    let a = B - A;
    let b = A - 2.0 * B + C;
    let c = a * 2.0;
    let d = A - pos;
    let bb = dot(b, b);
    if (bb < 0.000001) {
        let pa = pos - A;
        let ba = C - A;
        let h = clamp(dot(pa, ba) / max(dot(ba, ba), 0.000001), 0.0, 1.0);
        return vec2<f32>(length(pa - ba * h), h);
    }
    let kk = 1.0 / bb;
    let kx = kk * dot(a, b);
    let ky = kk * (2.0 * dot(a, a) + dot(d, b)) / 3.0;
    let kz = kk * dot(d, a);
    var res = 0.0;
    var best_t = 0.0;
    let p = ky - kx * kx;
    let p3 = p * p * p;
    let q = kx * (2.0 * kx * kx - 3.0 * ky) + kz;
    var h = q * q + 4.0 * p3;
    if (h >= 0.0) {
        h = sqrt(h);
        let x = (vec2<f32>(h, -h) - vec2<f32>(q)) * 0.5;
        let uv = sign(x) * pow(abs(x), vec2<f32>(1.0 / 3.0));
        best_t = clamp(uv.x + uv.y - kx, 0.0, 1.0);
        let qv = d + (c + b * best_t) * best_t;
        res = dot(qv, qv);
    } else {
        let z = sqrt(-p);
        let v = acos(clamp(q / (p * z * 2.0), -1.0, 1.0)) / 3.0;
        let m = cos(v);
        let n = sin(v) * 1.732050808;
        let t = clamp(vec3<f32>(m + m, -n - m, n - m) * z - vec3<f32>(kx), vec3<f32>(0.0), vec3<f32>(1.0));
        let q0 = d + (c + b * t.x) * t.x;
        let q1 = d + (c + b * t.y) * t.y;
        let d0 = dot(q0, q0);
        let d1 = dot(q1, q1);
        if (d0 <= d1) {
            res = d0;
            best_t = t.x;
        } else {
            res = d1;
            best_t = t.y;
        }
    }
    return vec2<f32>(sqrt(res), best_t);
}

fn eval_quad_bezier(A: vec2<f32>, B: vec2<f32>, C: vec2<f32>, t: f32) -> vec2<f32> {
    let u = 1.0 - t;
    return A * (u * u) + B * (2.0 * u * t) + C * (t * t);
}

/// Piecewise 4-chord arc-length `(s(t), total_len)` for a quadratic Bézier (zero local arrays).
fn quad_bezier_arc_length(A: vec2<f32>, B: vec2<f32>, C: vec2<f32>, t_target: f32) -> vec2<f32> {
    let p0 = A;
    let p1 = eval_quad_bezier(A, B, C, 0.25);
    let p2 = eval_quad_bezier(A, B, C, 0.50);
    let p3 = eval_quad_bezier(A, B, C, 0.75);
    let p4 = C;
    let l0 = length(p1 - p0);
    let l1 = length(p2 - p1);
    let l2 = length(p3 - p2);
    let l3 = length(p4 - p3);
    let total = l0 + l1 + l2 + l3;
    let s0 = l0 * clamp(t_target * 4.0, 0.0, 1.0);
    let s1 = l1 * clamp((t_target - 0.25) * 4.0, 0.0, 1.0);
    let s2 = l2 * clamp((t_target - 0.50) * 4.0, 0.0, 1.0);
    let s3 = l3 * clamp((t_target - 0.75) * 4.0, 0.0, 1.0);
    return vec2<f32>(s0 + s1 + s2 + s3, total);
}

fn op_smooth_union(d1: f32, d2: f32, k: f32) -> f32 {
    if (k <= 0.00001) {
        return min(d1, d2);
    }
    let h = clamp(0.5 + 0.5 * (d2 - d1) / k, 0.0, 1.0);
    return mix(d2, d1, h) - k * h * (1.0 - h);
}

fn sd_csg(p: vec2<f32>, count: i32) -> f32 {
    var acc = 1e6;
    let n = min(count, 4);
    for (var i = 0; i < n; i = i + 1) {
        let geom = sdf.vertices[i * 2];
        let info = sdf.vertices[i * 2 + 1];
        let lp = p - geom.xy;
        var dp: f32;
        if (info.x > 0.5) {
            dp = sd_ellipse(lp, max(geom.zw, vec2<f32>(0.0001)));
        } else {
            dp = sd_rounded_rect(lp, geom.zw, info.w);
        }
        if (i == 0) {
            acc = dp;
        } else {
            let op = i32(round(info.y));
            if (op == 1) {
                acc = op_smooth_union(acc, dp, info.z);
            } else if (op == 2) {
                acc = max(acc, -dp);
            } else if (op == 3) {
                acc = max(acc, dp);
            } else {
                acc = min(acc, dp);
            }
        }
    }
    return acc;
}

fn eval_sdf_ramp(t: f32, stops: array<vec4<f32>, 4>, pos: vec4<f32>, space_code: f32) -> vec4<f32> {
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

/// Approximate signed distance to an ellipse with radii `radii` (exact for circles).
fn sd_ellipse(p: vec2<f32>, radii: vec2<f32>) -> f32 {
    let k0 = length(p / radii);
    let k1 = length(p / (radii * radii));
    if (k1 < 0.000001) {
        return -min(radii.x, radii.y);
    }
    return k0 * (k0 - 1.0) / k1;
}

const PI: f32 = 3.14159265359;

/// Signed distance to a regular polygon with `sides` sides and circumradius
/// `radius`, with a vertex pointing up (+Y).
///
/// The point is folded into one edge's frame: x runs from the centre to the edge
/// midpoint and y runs along the edge, so one edge and its end vertex decide the
/// distance.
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

/// Signed distance to a star with `points` tips. Tips lie at `outer` and notches
/// at `outer * ratio`, with a tip pointing up (+Y).
///
/// The point is folded onto the wedge between a tip and the next notch, so the
/// distance is the distance to one segment, signed by which side of it the point
/// lies on.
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

const MAX_POLYGON_VERTICES: i32 = 16;

fn polygon_vertex(index: i32) -> vec2<f32> {
    let pair = sdf.vertices[index / 2];
    return select(pair.xy, pair.zw, (index % 2) == 1);
}

/// Signed distance + `(s, perimeter)` to the polygon through the first `count` uniform vertices.
fn sd_polygon_loop_with_s(p: vec2<f32>, count: i32) -> vec3<f32> {
    let first = polygon_vertex(0);
    var d = dot(p - first, p - first);
    var s = 1.0;
    var best_s = 0.0;
    var perim = 0.0;
    var prev = count - 1;
    for (var i = 0; i < MAX_POLYGON_VERTICES; i = i + 1) {
        if (i >= count) {
            break;
        }
        let vi = polygon_vertex(i);
        let vj = polygon_vertex(prev);
        let e = vi - vj;
        let edge_len = length(e);
        let w = p - vj;
        let t = clamp(dot(w, e) / max(dot(e, e), 0.000001), 0.0, 1.0);
        let b = w - e * t;
        let dist_sq = dot(b, b);
        if (dist_sq < d) {
            d = dist_sq;
            best_s = perim + t * edge_len;
        }
        perim += edge_len;
        let wi = p - vi;
        let e_rev = vj - vi;
        let above = p.y >= vi.y;
        let below = p.y < vj.y;
        let left = e_rev.x * wi.y > e_rev.y * wi.x;
        if ((above && below && left) || (!above && !below && !left)) {
            s = -s;
        }
        prev = i;
    }
    return vec3<f32>(s * sqrt(d), best_s, perim);
}

/// Signed distance (positive inside) to the nearest edge of an angular sector,
/// measured in world units at the pixel's radius.
fn arc_inside_distance(p: vec2<f32>, start: f32, span: f32) -> f32 {
    var delta = atan2(p.y, p.x) - start;
    delta = delta - TAU * floor(delta / TAU);
    if (delta > 0.5 * (span + TAU)) {
        delta = delta - TAU;
    }
    return min(delta, span - delta) * length(p);
}

// --- Perimeter coordinate and dashes ---
// `s` runs counter-clockwise around the outline from +X, in world units, so a
// dash length means the same distance on every side. Disc and ellipse use the
// polar angle (exact for circles); the rounded rectangle traces its edges and
// corner arcs from the nearest outline point, so dashes stay square to long edges.

const QUARTER_PI: f32 = 0.78539816339;

fn wrap_to(x: f32, period: f32) -> f32 {
    return x - period * floor(x / period);
}

fn ellipse_perimeter(radii: vec2<f32>) -> f32 {
    let a = radii.x + radii.y;
    let h = (radii.x - radii.y) * (radii.x - radii.y) / max(a * a, 0.00001);
    return 3.14159265359 * a * (1.0 + 3.0 * h / (10.0 + sqrt(4.0 - 3.0 * h)));
}

/// Distance along a quarter of the outline (right-middle to top-middle) of the
/// point at `(ux, uy)` in the first quadrant.
fn quarter_coord(u: vec2<f32>, half_size: vec2<f32>, r: f32) -> f32 {
    let inner = half_size - vec2<f32>(r, r);
    let q = u - inner;
    if (q.x > 0.0 && q.y > 0.0) {
        return inner.y + r * atan2(q.y, q.x);
    }
    if (q.x > q.y) {
        return min(u.y, inner.y);
    }
    return inner.y + 1.57079632679 * r + (inner.x - min(u.x, inner.x));
}

fn rect_quarter_length(half_size: vec2<f32>, r: f32) -> f32 {
    return (half_size.x - r) + (half_size.y - r) + 1.57079632679 * r;
}

fn rect_perimeter_coord(p: vec2<f32>, half_size: vec2<f32>, r: f32) -> f32 {
    let quarter = rect_quarter_length(half_size, r);
    let sq = quarter_coord(abs(p), half_size, r);
    if (p.x >= 0.0 && p.y >= 0.0) {
        return sq;
    }
    if (p.x < 0.0 && p.y >= 0.0) {
        return 2.0 * quarter - sq;
    }
    if (p.x < 0.0) {
        return 2.0 * quarter + sq;
    }
    return 4.0 * quarter - sq;
}

/// Perimeter coordinate of the outline point in direction `theta`.
fn perimeter_at_angle(theta: f32, half_size: vec2<f32>, r: f32, kind: i32) -> f32 {
    if (kind == 1) {
        return ellipse_perimeter(half_size) * wrap_to(theta, TAU) / TAU;
    }
    let d = vec2<f32>(cos(theta), sin(theta));
    let t = min(
        half_size.x / max(abs(d.x), 0.000001),
        half_size.y / max(abs(d.y), 0.000001),
    );
    return rect_perimeter_coord(d * t, half_size, r);
}

/// `(s, perimeter)` of the outline point nearest to `p`.
fn perimeter_coord(p: vec2<f32>, half_size: vec2<f32>, r: f32, kind: i32) -> vec2<f32> {
    if (kind == 1) {
        let l = ellipse_perimeter(half_size);
        return vec2<f32>(l * wrap_to(atan2(p.y, p.x), TAU) / TAU, l);
    }
    let l = 4.0 * rect_quarter_length(half_size, r);
    return vec2<f32>(rect_perimeter_coord(p, half_size, r), l);
}

/// `(period, dash length)` after snapping, over `span` world units of outline.
/// Mirrors `Dash2d::pattern` in `src/sdf2d.rs`; keep both in sync.
fn dash_pattern(span: f32, is_open: bool, dash_scale: f32) -> vec2<f32> {
    let dash = sdf.dash;
    let snap = i32(round(dash.w));
    if (dash.x < 0.0) {
        let n = max(round(-dash.x), 1.0);
        let r = clamp(dash.y, 0.0, 0.95);
        var period = span / n;
        if (is_open && snap == 2) {
            period = span / (n - r);
        }
        return vec2<f32>(period, period * (1.0 - r));
    }
    let len = dash.x * dash_scale;
    let gap = max(dash.y, 0.0) * dash_scale;
    let t0 = len + gap;
    if (snap == 0) {
        return vec2<f32>(t0, len);
    }
    if (snap == 2 && is_open) {
        let n = max(round((span + gap) / t0), 1.0);
        let k = span / (n * len + (n - 1.0) * gap);
        return vec2<f32>(t0 * k, len * k);
    }
    let n = max(round(span / t0), 1.0);
    let k = span / (n * t0);
    return vec2<f32>(t0 * k, len * k);
}

fn dash_mask_from_s(s: f32, span: f32, perimeter: f32, is_open: bool, dash_scale: f32) -> f32 {
    var dsx = dpdx(s);
    var dsy = dpdy(s);
    if (!is_open && perimeter > 0.00001) {
        dsx = dsx - perimeter * round(dsx / perimeter);
        dsy = dsy - perimeter * round(dsy / perimeter);
    }
    let aa = max(sqrt(dsx * dsx + dsy * dsy), 0.00001);

    let pattern = dash_pattern(span, is_open, dash_scale);
    let period = pattern.x;
    let dash_len = pattern.y;
    if (period <= 0.00001 || period - dash_len <= period * 0.001) {
        return 1.0;
    }
    let q = wrap_to(s + sdf.dash.z * period, period);
    var dist = -min(q - dash_len, period - q);
    if (q < dash_len) {
        dist = min(q, dash_len - q);
    }
    var cover = clamp(0.5 + dist / aa, 0.0, 1.0);
    if (is_open && i32(round(sdf.dash.w)) == 1) {
        cover = cover * clamp((span - s) / aa - 0.5, 0.0, 1.0);
    }
    return cover;
}

/// Anti-aliased dash mask (1 inside a dash) for rect/ellipse rims.
fn dash_coverage(p: vec2<f32>, half_size: vec2<f32>, is_arc: bool, dash_scale: f32) -> f32 {
    let kind = i32(round(sdf.shape.x));
    let r = min(sdf.size.z, min(half_size.x, half_size.y));
    let pc = perimeter_coord(p, half_size, r, kind);
    let perimeter = pc.y;
    var s = pc.x;
    var span = perimeter;
    if (is_arc) {
        let s_a = perimeter_at_angle(sdf.shape.z, half_size, r, kind);
        s = wrap_to(s - s_a, perimeter);
        if (kind == 1) {
            span = perimeter * sdf.shape.w / TAU;
        } else {
            let s_b = perimeter_at_angle(sdf.shape.z + sdf.shape.w, half_size, r, kind);
            span = wrap_to(s_b - s_a, perimeter);
        }
    }
    return dash_mask_from_s(s, span, perimeter, is_arc, dash_scale);
}

fn eval_sdf_hatch(p: vec2<f32>, angle: f32, spacing: f32, stroke_w: f32, cross: bool) -> f32 {
    let d = vec2<f32>(cos(angle), sin(angle));
    let coord1 = dot(p, d);
    let aa1 = max(fwidth(coord1), 0.00001);
    let dist1 = abs(fract(coord1 / spacing + 0.5) - 0.5) * spacing - stroke_w * 0.5;
    let m1 = clamp(0.5 - dist1 / aa1, 0.0, 1.0);
    if (!cross) {
        return m1;
    }
    let perp = vec2<f32>(-d.y, d.x);
    let coord2 = dot(p, perp);
    let aa2 = max(fwidth(coord2), 0.00001);
    let dist2 = abs(fract(coord2 / spacing + 0.5) - 0.5) * spacing - stroke_w * 0.5;
    let m2 = clamp(0.5 - dist2 / aa2, 0.0, 1.0);
    return max(m1, m2);
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let size = sdf.size.xy;
    let extent = size + vec2<f32>(sdf.size.w * 2.0);
    // Local position in world units, centred, +Y up (mesh UV y points down).
    let p = vec2<f32>(in.uv.x - 0.5, 0.5 - in.uv.y) * extent;
    let half_size = size * 0.5;

    // World units per screen pixel at this fragment.
    let pixel = max(
        sqrt(0.5 * (dot(dpdx(p), dpdx(p)) + dot(dpdy(p), dpdy(p)))),
        0.00001,
    );

    let unit_bits = u32(round(max(sdf.flags.x, 0.0)));
    let rim_scale = select(1.0, pixel, (unit_bits & 1u) != 0u);
    let border_scale = select(1.0, pixel, (unit_bits & 2u) != 0u);
    let stroke_scale = select(1.0, pixel, (unit_bits & 4u) != 0u);
    let dash_scale = select(1.0, pixel, (unit_bits & 8u) != 0u);

    let kind = i32(round(sdf.shape.x));
    var d: f32;
    var path_s = 0.0;
    var path_span = 0.0;
    if (kind == 1) {
        d = sd_ellipse(p, half_size);
    } else if (kind == 2) {
        d = sd_regular_polygon(p, half_size.x, sdf.params.x);
    } else if (kind == 3) {
        d = sd_star(p, half_size.x, sdf.params.y, sdf.params.x);
    } else if (kind == 4) {
        let poly = sd_polygon_loop_with_s(p, i32(round(sdf.params.w)));
        d = poly.x;
        path_s = poly.y;
        path_span = poly.z;
    } else if (kind == 5) {
        let seg = sdf.vertices[0];
        let ba = seg.zw - seg.xy;
        let seg_len = length(ba);
        let h = clamp(dot(p - seg.xy, ba) / max(dot(ba, ba), 0.000001), 0.0, 1.0);
        d = length((p - seg.xy) - ba * h) - sdf.params.x * stroke_scale;
        path_s = h * seg_len;
        path_span = seg_len;
    } else if (kind == 6) {
        let v0 = sdf.vertices[0];
        let v1 = sdf.vertices[1];
        let qb = sd_quadratic_bezier_with_t(p, v0.xy, v0.zw, v1.xy);
        d = qb.x - v1.z * stroke_scale;
        let arc = quad_bezier_arc_length(v0.xy, v0.zw, v1.xy, qb.y);
        path_s = arc.x;
        path_span = arc.y;
    } else if (kind == 7) {
        d = sd_csg(p, i32(round(sdf.params.w)));
    } else {
        d = sd_rounded_rect(p, half_size, sdf.size.z);
    }

    let rim_width = sdf.shape.y * rim_scale;
    if (rim_width > 0.0) {
        // Hollow outline drawn inside the shape's edge.
        d = max(d, -(d + rim_width));
    }

    let span = sdf.shape.w;
    let is_arc = span < TAU - 0.0001;
    if (is_arc) {
        d = max(d, -arc_inside_distance(p, sdf.shape.z, span));
    }

    var dash_mask = 1.0;
    if (sdf.dash.x != 0.0) {
        if (rim_width > 0.0 && kind <= 1) {
            dash_mask = dash_coverage(p, half_size, is_arc, dash_scale);
        } else if (rim_width > 0.0 && kind == 4 && path_span > 0.00001) {
            dash_mask = dash_mask_from_s(path_s, path_span, path_span, false, dash_scale);
        } else if ((kind == 5 || kind == 6) && path_span > 0.00001) {
            dash_mask = dash_mask_from_s(path_s, path_span, path_span, true, dash_scale);
        }
    }

    let coverage = clamp(0.5 - d / pixel, 0.0, 1.0) * dash_mask;
    if (coverage <= 0.0) {
        discard;
    }

    let mode = i32(round(sdf.gradient.z));
    var progress = 0.0;
    let pn = p / max(half_size, vec2<f32>(0.00001));
    if (mode == 1) {
        var dir = sdf.gradient.xy;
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
        let turn = wrap_to(atan2(p.y, p.x) - sdf.gradient.x, TAU) / TAU;
        if (mode == 3) {
            progress = abs(2.0 * turn - 1.0);
        } else {
            progress = turn;
        }
    }

    var rgb = srgb_to_linear(sdf.color.rgb);
    var alpha = sdf.color.w;
    if (sdf.ramp_stops.w >= 0.0 && mode >= 1) {
        let ramp = eval_sdf_ramp(progress, sdf.ramp_colors, sdf.ramp_stops, sdf.gradient.w);
        rgb = ramp.rgb;
        alpha = ramp.a;
    } else if (mode >= 1) {
        rgb = mix_colors(sdf.color.rgb, sdf.secondary_color.rgb, progress, sdf.gradient.w);
        alpha = mix(sdf.color.w, sdf.secondary_color.w, progress);
    }

    // Optional procedural 2D hatch / cross-hatch overlay inside the fill.
    if (sdf.hatch_params.y > 0.0) {
        let h_mask = eval_sdf_hatch(
            p,
            sdf.hatch_params.x,
            sdf.hatch_params.y,
            max(sdf.hatch_params.z, 0.0001),
            sdf.hatch_params.w > 0.5,
        );
        let h_alpha = h_mask * sdf.hatch_color.w;
        let h_rgb = srgb_to_linear(sdf.hatch_color.rgb);
        rgb = mix(rgb, h_rgb, h_alpha);
        alpha = max(alpha, h_alpha);
    }

    // Single-pass fill + border compositing when border width > 0 and not in rim-only mode.
    let border_width = sdf.params.z * border_scale;
    if (border_width > 0.0 && rim_width <= 0.0) {
        let border_mix = clamp(0.5 + (d + border_width) / pixel, 0.0, 1.0);
        let b_rgb = srgb_to_linear(sdf.border_color.rgb);
        let b_alpha = sdf.border_color.w;
        rgb = mix(rgb, b_rgb, border_mix);
        alpha = mix(alpha, b_alpha, border_mix);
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
