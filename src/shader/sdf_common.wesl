// Shared 2D signed distance primitives and sector clipping helpers.

const SDF_PI: f32 = 3.14159265359;
const SDF_TAU: f32 = 6.28318530718;

fn wrap_to(x: f32, period: f32) -> f32 {
    return x - period * floor(x / period);
}

/// Signed distance to a rounded rectangle with half extents `half_size`.
fn sd_rounded_rect(p: vec2<f32>, half_size: vec2<f32>, radius: f32) -> f32 {
    let r = min(radius, min(half_size.x, half_size.y));
    let q = abs(p) - half_size + vec2<f32>(r, r);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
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

/// Signed distance to a regular polygon with `sides` sides and circumradius `radius`,
/// with a vertex pointing up (+Y).
fn sd_regular_polygon(p: vec2<f32>, radius: f32, sides: f32) -> f32 {
    let sector = SDF_TAU / sides;
    let angle = atan2(p.x, p.y);
    let fold = wrap_to(angle, sector) - 0.5 * sector;
    let q = length(p) * vec2<f32>(cos(fold), abs(sin(fold)));
    let apothem = radius * cos(SDF_PI / sides);
    let half_edge = radius * sin(SDF_PI / sides);
    let dx = q.x - apothem;
    let dy = max(q.y - half_edge, 0.0);
    return length(vec2<f32>(dx, dy)) * select(1.0, -1.0, dx < 0.0);
}

/// Signed distance to a star with `points` tips at `outer` and notches at `outer * ratio`,
/// with a tip pointing up (+Y).
fn sd_star(p: vec2<f32>, outer: f32, ratio: f32, points: f32) -> f32 {
    let sector = SDF_TAU / points;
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

/// Signed distance (positive inside) to the nearest edge of an angular sector.
fn arc_inside_distance(p: vec2<f32>, start: f32, span: f32) -> f32 {
    var delta = atan2(p.y, p.x) - start;
    delta = delta - SDF_TAU * floor(delta / SDF_TAU);
    if (delta > 0.5 * (span + SDF_TAU)) {
        delta = delta - SDF_TAU;
    }
    return min(delta, span - delta) * length(p);
}
