// Shared blend mode, Bayer dither, and vertex deformation helpers for 3D shaders.

fn bayer_2x2(px: i32, py: i32) -> i32 {
    return px * 2 + py * 3 - px * py * 4;
}

/// 16x16 Bayer dither threshold in (0, 1) for alpha-to-coverage dithering.
fn dither_threshold(position: vec2<f32>) -> f32 {
    let px = i32(position.x) & 15;
    let py = i32(position.y) & 15;
    let rank = bayer_2x2(px & 1, py & 1) * 64 +
               bayer_2x2((px >> 1) & 1, (py >> 1) & 1) * 16 +
               bayer_2x2((px >> 2) & 1, (py >> 2) & 1) * 4 +
               bayer_2x2((px >> 3) & 1, (py >> 3) & 1);
    return f32(rank + 1) / 257.0;
}

fn apply_blend_mode(
    base_color: vec3<f32>,
    fragment_position: vec2<f32>,
    flags: vec4<f32>,
    color_w: f32,
) -> vec4<f32> {
    let blend_mode = i32(flags.y);
    var color = base_color;
    var alpha = color_w;

    if (blend_mode == 0) {
        alpha = 1.0;
    } else if (blend_mode == 1) {
        alpha = color_w;
    } else if (blend_mode == 2) {
        color = color * (1.0 + flags.z * 0.12);
        alpha = 1.0;
    } else if (blend_mode == 3) {
        color = color * 0.5;
        alpha = 1.0;
    } else if (blend_mode == 4) {
        color = color * 1.5;
        alpha = 1.0;
    } else if (blend_mode == 5) {
        let threshold = dither_threshold(fragment_position);
        if (alpha < threshold) {
            discard;
        }
        alpha = 1.0;
    } else if (blend_mode == 6) {
        color = color * 0.5;
        alpha = 1.0;
    } else if (blend_mode == 7) {
        color = color * 1.2;
        alpha = 1.0;
    } else if (blend_mode == 8) {
        color = color * 1.8;
        alpha = 1.0;
    } else if (blend_mode == 9) {
        color = color * 0.3;
        alpha = 1.0;
    } else if (blend_mode == 10) {
        color = color * 0.2;
        alpha = 1.0;
    } else if (blend_mode == 11) {
        color = color * 0.4;
        alpha = 1.0;
    }

    return vec4<f32>(color, alpha);
}

/// Apply per-instance deformation to a local-space vertex position.
/// Deformation params: x = type, y = amplitude, z = frequency, w = phase.
fn apply_deformation(
    local_pos: vec3<f32>,
    local_normal: vec3<f32>,
    deformation: vec4<f32>,
    time: f32,
) -> vec3<f32> {
    let deform_type = deformation.x;
    let amplitude = deformation.y;
    let frequency = deformation.z;
    let phase = deformation.w;

    if (deform_type <= 0.5) {
        return local_pos;
    }

    let t = sin(time * frequency * 6.28318530718 + phase * 6.28318530718);

    if (deform_type < 1.5) {
        return local_pos + t * amplitude * local_normal;
    } else if (deform_type < 2.5) {
        return local_pos * (1.0 + t * amplitude);
    } else {
        return local_pos + t * amplitude * local_normal;
    }
}
