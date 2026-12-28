// Shared colour space conversion and gradient mixing helpers for BevyGradmesh shaders.
//
// `space_code` matches `MixSpace::gpu_code` in `src/mix_space.rs`:
// 0 = OKLAB (default), 1 = OKLCH, 2 = linear RGB, 3 = sRGB, 4 = Kubelka-Munk.

const TAU: f32 = 6.28318530718;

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
    return oklab_to_linear(mix(lab1, lab2, t));
}

/// Convert an sRGB-encoded colour (as supplied by `Color::srgb`) to linear RGB.
fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn oklch_mix(c1: vec3<f32>, c2: vec3<f32>, t: f32) -> vec3<f32> {
    let lab1 = linear_to_oklab(c1);
    let lab2 = linear_to_oklab(c2);
    let chroma1 = length(lab1.yz);
    let chroma2 = length(lab2.yz);
    var hue1 = atan2(lab1.z, lab1.y);
    var hue2 = atan2(lab2.z, lab2.y);
    if (chroma1 < 0.0001) {
        hue1 = hue2;
    } else if (chroma2 < 0.0001) {
        hue2 = hue1;
    }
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

/// Rotates the hue of a linear RGB colour by `angle` radians in OKLAB.
fn hue_rotate(c: vec3<f32>, angle: f32) -> vec3<f32> {
    let lab = linear_to_oklab(c);
    let cs = cos(angle);
    let sn = sin(angle);
    return oklab_to_linear(vec3<f32>(lab.x, lab.y * cs - lab.z * sn, lab.y * sn + lab.z * cs));
}
