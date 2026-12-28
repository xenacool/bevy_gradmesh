// Shared UV dash pattern and perimeter progress helpers for BevyGradmesh shaders.

const DASH_EPSILON: f32 = 1e-4;

fn dash_segment_mask(progress: f32, across: f32, dash: vec4<f32>) -> f32 {
    let total = dash.x;
    let visible_ratio = 1.0 - clamp(dash.z, 0.0, 1.0);
    let type_code = dash.y;
    let type_id = i32(round((type_code - 0.1) / 0.3));
    let center = 0.1 + f32(type_id) * 0.3;
    let modifier = clamp((type_code - center) / 0.075, -1.0, 1.0);

    var coordinate = progress * total + dash.w + (1.0 - visible_ratio) * 0.5;

    // Evaluate derivatives unconditionally in uniform control flow for strict WebGPU validation.
    let phase_per_across = fwidth(coordinate) / max(fwidth(across), 0.00001);

    if (type_id < 1) {
        coordinate += modifier * across * visible_ratio * 0.25;
    } else if (type_id < 2) {
        coordinate += abs(across) * phase_per_across * modifier;
    }

    let phase = fract(coordinate);
    let half_visible = visible_ratio * 0.5;
    var signed_distance = half_visible - abs(phase - 0.5);

    if (type_id > 1) {
        let profile = sqrt(max(1.0 - across * across, 0.0));
        let cap = clamp(phase_per_across, 0.0, half_visible);
        signed_distance = half_visible - cap * (1.0 - profile) - abs(phase - 0.5);
    }

    let width = fwidth(signed_distance);
    if (total <= 0.0 || visible_ratio >= 1.0 - DASH_EPSILON) {
        return 1.0;
    }
    return clamp(signed_distance / max(width, 0.00001) + 0.5, 0.0, 1.0);
}

/// Angular progress around center (for disc shapes) normalized to [0, 1).
fn angular_progress(uv: vec2<f32>) -> f32 {
    let p = uv * 2.0 - 1.0;
    let eps = 0.00001;
    let a = atan(p.y / max(abs(p.x), eps));
    let angle = select(a + 3.14159265359, a, p.x >= 0.0);
    return fract(angle / 6.28318530718 + 0.5);
}

/// Continuous loop progress around a rectangle outline: right -> top -> left -> bottom.
fn rectangle_perimeter_progress(uv: vec2<f32>) -> f32 {
    let p = uv * 2.0 - 1.0;
    let dist_right = abs(p.x - 1.0);
    let dist_left = abs(p.x + 1.0);
    let dist_top = abs(p.y - 1.0);
    let dist_bottom = abs(p.y + 1.0);

    let min_h = min(dist_right, dist_left);
    let min_v = min(dist_top, dist_bottom);

    if (min_h < min_v) {
        if (dist_right < dist_left) {
            return 0.25 * (p.y * 0.5 + 0.5);
        } else {
            return 0.5 + 0.25 * (0.5 - p.y * 0.5);
        }
    } else {
        if (dist_top < dist_bottom) {
            return 0.25 + 0.25 * (0.5 - p.x * 0.5);
        } else {
            return 0.75 + 0.25 * (p.x * 0.5 + 0.5);
        }
    }
}

/// Perimeter progress by shape type: 0 = generic diagonal, 1 = disc angular, 2 = rectangle.
fn compute_perimeter_progress(uv: vec2<f32>, shape_type: f32) -> f32 {
    if (shape_type > 0.5 && shape_type < 1.5) {
        return angular_progress(uv);
    } else if (shape_type > 1.5) {
        return rectangle_perimeter_progress(uv);
    }
    return (uv.x + uv.y) * 0.5;
}

/// Across-stroke coordinate in [-1, 1] by shape type.
fn compute_across(uv: vec2<f32>, shape_type: f32) -> f32 {
    if (shape_type > 1.5) {
        let p = uv * 2.0 - 1.0;
        let dist_from_edge = min(abs(p.x), abs(p.y));
        return clamp(dist_from_edge * 2.0 - 1.0, -1.0, 1.0);
    }
    let center = uv - vec2<f32>(0.5, 0.5);
    let dist_from_center = length(center) * 2.0;
    return clamp(dist_from_center * 2.0 - 1.0, -1.0, 1.0);
}
