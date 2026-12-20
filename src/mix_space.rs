//! Colour space used when blending two colours.
//!
//! The same [`MixSpace`] selects the space for shader gradients (dual
//! directional / dual radial) and for CPU-side blending ([`MixSpace::mix`],
//! `Style::lerp`), so a gradient and an animated blend of the same two colours
//! always agree.

use bevy::color::{Color, LinearRgba, Mix, Oklaba, Oklcha, Srgba};

/// Colour space in which two colours are interpolated.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum MixSpace {
    /// Perceptually uniform; avoids muddy midpoints. The default.
    #[default]
    Oklab,
    /// Perceptually uniform, interpolating hue around the colour wheel along
    /// the shortest arc. Keeps chroma, so blends stay vivid.
    Oklch,
    /// Physically correct light mixing.
    LinearRgb,
    /// Mixes the gamma-encoded components as picked in a colour picker. Cheap,
    /// but darkens midpoints between saturated colours.
    Srgb,
    /// Subtractive pigment mixing via 6-band spectral lift and Kubelka-Munk `(K, S)`
    /// reflectance blending (e.g. yellow + blue produces natural chromatic green).
    KubelkaMunk,
}

impl MixSpace {
    /// Every space, in GPU-code order.
    pub const ALL: [Self; 5] = [
        Self::Oklab,
        Self::Oklch,
        Self::LinearRgb,
        Self::Srgb,
        Self::KubelkaMunk,
    ];

    /// Code stored in the `w` component of the shader `flags` vector.
    ///
    /// `Oklab` is `0.0` on purpose: zero-initialised buffers get the default.
    #[must_use]
    pub const fn gpu_code(self) -> f32 {
        match self {
            Self::Oklab => 0.0,
            Self::Oklch => 1.0,
            Self::LinearRgb => 2.0,
            Self::Srgb => 3.0,
            Self::KubelkaMunk => 4.0,
        }
    }

    /// Inverse of [`MixSpace::gpu_code`]; unknown codes decode to the default.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn from_gpu_code(code: f32) -> Self {
        match code.round() as i32 {
            1 => Self::Oklch,
            2 => Self::LinearRgb,
            3 => Self::Srgb,
            4 => Self::KubelkaMunk,
            _ => Self::Oklab,
        }
    }

    /// Interpolates `a` towards `b` by `t` in this space (alpha included).
    #[must_use]
    pub fn mix(self, a: Color, b: Color, t: f32) -> Color {
        match self {
            Self::Oklab => Oklaba::from(a).mix(&Oklaba::from(b), t).into(),
            Self::Oklch => Oklcha::from(a).mix(&Oklcha::from(b), t).into(),
            Self::LinearRgb => LinearRgba::from(a).mix(&LinearRgba::from(b), t).into(),
            Self::Srgb => Srgba::from(a).mix(&Srgba::from(b), t).into(),
            Self::KubelkaMunk => {
                let la = LinearRgba::from(a);
                let lb = LinearRgba::from(b);
                let t = t.clamp(0.0, 1.0);
                let rgb = kubelka_munk_mix([la.red, la.green, la.blue], [lb.red, lb.green, lb.blue], t);
                let alpha = la.alpha + (lb.alpha - la.alpha) * t;
                LinearRgba::new(rgb[0], rgb[1], rgb[2], alpha).into()
            }
        }
    }
}

/// 6-band spectral lift + Kubelka-Munk `(K/S)` pigment mixing in linear RGB.
/// Kept in exact sync with `kubelka_munk_mix` in `gradmesh.wesl`, `gradmesh2d.wesl`, and `sdf2d.wesl`.
fn kubelka_munk_mix(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let lift = |c: [f32; 3]| -> [f32; 6] {
        let r = c[0].clamp(0.0, 1.0);
        let g = c[1].clamp(0.0, 1.0);
        let bl = c[2].clamp(0.0, 1.0);
        [
            bl,
            0.45 * g + 0.55 * bl,
            0.05 * r + 0.80 * g + 0.15 * bl,
            0.50 * r + 0.50 * g,
            0.85 * r + 0.15 * g,
            r,
        ]
    };
    let integrate = |s: [f32; 6]| -> [f32; 3] {
        [
            0.20 * s[3] + 0.35 * s[4] + 0.45 * s[5],
            0.30 * s[1] + 0.45 * s[2] + 0.25 * s[3],
            0.65 * s[0] + 0.30 * s[1] + 0.05 * s[2],
        ]
    };
    let r_to_ks = |r: f32| -> f32 {
        let rc = r.clamp(0.01, 0.999);
        (1.0 - rc) * (1.0 - rc) / (2.0 * rc)
    };
    let ks_to_r = |ks: f32| -> f32 { (1.0 + ks - (ks * ks + 2.0 * ks).sqrt()).clamp(0.0, 1.0) };

    let sa = lift(a);
    let sb = lift(b);
    let mut sm = [0.0_f32; 6];
    for i in 0..6 {
        let ks = r_to_ks(sa[i]) * (1.0 - t) + r_to_ks(sb[i]) * t;
        sm[i] = ks_to_r(ks);
    }
    let km = integrate(sm);
    let base_a = integrate(sa);
    let base_b = integrate(sb);
    let mut out = [0.0_f32; 3];
    for i in 0..3 {
        let err_a = a[i] - base_a[i];
        let err_b = b[i] - base_b[i];
        out[i] = (km[i] + err_a * (1.0 - t) + err_b * t).clamp(0.0, 1.0);
    }
    out
}

/// Most stops a [`Style::directional_ramp`](crate::Style::directional_ramp) or
/// [`Style::radial_ramp`](crate::Style::radial_ramp) can hold.
pub const MAX_RAMP_STOPS: usize = 4;

/// Multi-stop color ramp for directional or radial gradients.
///
/// Unused slots repeat the last stop's color and position so shaders evaluate
/// the ramp with zero extra uniform fields.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColorRamp {
    /// Stop colors, sorted by ascending position.
    pub colors: [Color; MAX_RAMP_STOPS],
    /// Normalized stop positions in `[0.0, 1.0]`, ascending.
    pub positions: [f32; MAX_RAMP_STOPS],
    /// Number of real stops (`1..=MAX_RAMP_STOPS`).
    pub count: usize,
}

impl ColorRamp {
    /// Builds a sorted, padded `ColorRamp` from `(position, color)` pairs.
    #[must_use]
    pub fn from_stops(stops: &[(f32, Color)]) -> Self {
        let mut sorted: Vec<(f32, Color)> = stops
            .iter()
            .map(|&(p, c)| (if p.is_finite() { p.clamp(0.0, 1.0) } else { 0.0 }, c))
            .collect();
        if sorted.is_empty() {
            sorted.push((0.0, Color::WHITE));
        }
        sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
        sorted.truncate(MAX_RAMP_STOPS);
        let count = sorted.len();
        let last = *sorted.last().unwrap();
        let mut colors = [last.1; MAX_RAMP_STOPS];
        let mut positions = [last.0; MAX_RAMP_STOPS];
        for (i, &(p, c)) in sorted.iter().enumerate() {
            colors[i] = c;
            positions[i] = p;
        }
        Self {
            colors,
            positions,
            count,
        }
    }

    /// Evaluates the ramp at `t` in `space`.
    #[must_use]
    pub fn sample(&self, t: f32, space: MixSpace) -> Color {
        let t = if t.is_finite() { t.clamp(0.0, 1.0) } else { 0.0 };
        if t <= self.positions[0] {
            return self.colors[0];
        }
        for i in 0..(MAX_RAMP_STOPS - 1) {
            let p0 = self.positions[i];
            let p1 = self.positions[i + 1];
            if t <= p1 {
                let u = ((t - p0) / (p1 - p0).max(1e-5)).clamp(0.0, 1.0);
                return space.mix(self.colors[i], self.colors[i + 1], u);
            }
        }
        self.colors[MAX_RAMP_STOPS - 1]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::color::Alpha;

    fn close(a: Color, b: Color) -> bool {
        let (a, b) = (a.to_srgba(), b.to_srgba());
        (a.red - b.red).abs() < 1e-3
            && (a.green - b.green).abs() < 1e-3
            && (a.blue - b.blue).abs() < 1e-3
            && (a.alpha - b.alpha).abs() < 1e-3
    }

    #[test]
    fn default_is_oklab_and_encodes_as_zero() {
        assert_eq!(MixSpace::default(), MixSpace::Oklab);
        assert_eq!(MixSpace::default().gpu_code(), 0.0);
    }

    #[test]
    fn gpu_code_round_trips() {
        for space in MixSpace::ALL {
            assert_eq!(MixSpace::from_gpu_code(space.gpu_code()), space);
        }
        assert_eq!(MixSpace::from_gpu_code(99.0), MixSpace::Oklab);
    }

    #[test]
    fn gpu_codes_are_unique() {
        for (i, a) in MixSpace::ALL.iter().enumerate() {
            for b in &MixSpace::ALL[i + 1..] {
                assert_ne!(a.gpu_code(), b.gpu_code());
            }
        }
    }

    #[test]
    fn endpoints_are_preserved_in_every_space() {
        let a = Color::srgb(1.0, 0.8, 0.9);
        let b = Color::srgb(0.2, 0.3, 0.9);
        for space in MixSpace::ALL {
            assert!(close(space.mix(a, b, 0.0), a), "{space:?} t=0");
            assert!(close(space.mix(a, b, 1.0), b), "{space:?} t=1");
        }
    }

    #[test]
    fn spaces_disagree_at_the_midpoint() {
        let a = Color::srgb(1.0, 0.0, 0.0);
        let b = Color::srgb(0.0, 1.0, 0.0);
        let mids: Vec<_> = MixSpace::ALL
            .iter()
            .map(|s| s.mix(a, b, 0.5).to_srgba())
            .collect();
        for (i, x) in mids.iter().enumerate() {
            for y in &mids[i + 1..] {
                assert!(
                    (x.red - y.red).abs() + (x.green - y.green).abs() + (x.blue - y.blue).abs()
                        > 1e-3
                );
            }
        }
    }

    #[test]
    fn oklch_takes_the_shortest_hue_arc() {
        // Red and blue-ish magenta sit either side of the hue wrap; the midpoint
        // must stay in the red-magenta range and not sweep through green.
        let a = Color::srgb(1.0, 0.0, 0.2);
        let b = Color::srgb(1.0, 0.0, 0.8);
        let mid = MixSpace::Oklch.mix(a, b, 0.5).to_srgba();
        assert!(mid.green < mid.red && mid.green < mid.blue + 0.2);
        assert!(mid.red > 0.5);
    }

    #[test]
    fn alpha_is_interpolated() {
        let a = Color::srgba(1.0, 1.0, 1.0, 0.0);
        let b = Color::srgba(1.0, 1.0, 1.0, 1.0);
        for space in MixSpace::ALL {
            assert!((space.mix(a, b, 0.5).alpha() - 0.5).abs() < 1e-3);
        }
    }

    #[test]
    fn kubelka_munk_yellow_and_blue_produce_green_in_bounds() {
        let yellow = Color::srgb(1.0, 1.0, 0.0);
        let blue = Color::srgb(0.0, 0.0, 1.0);
        let mid = MixSpace::KubelkaMunk.mix(yellow, blue, 0.5).to_linear();
        assert!(
            mid.red >= 0.0 && mid.red <= 1.0 && mid.green >= 0.0 && mid.green <= 1.0 && mid.blue >= 0.0 && mid.blue <= 1.0,
            "reflectance out of [0, 1]: {mid:?}"
        );
        assert!(
            mid.green > mid.red && mid.green > mid.blue,
            "expected green dominant (G > R and G > B), got {mid:?}"
        );
    }

    #[test]
    fn kubelka_munk_vec3_split_matches_6band_reference() {
        use bevy::math::Vec3;
        let lift_lo = |c: [f32; 3]| {
            let [r, g, b] = [c[0].clamp(0.0, 1.0), c[1].clamp(0.0, 1.0), c[2].clamp(0.0, 1.0)];
            Vec3::new(b, 0.45 * g + 0.55 * b, 0.05 * r + 0.80 * g + 0.15 * b)
        };
        let lift_hi = |c: [f32; 3]| {
            let [r, g] = [c[0].clamp(0.0, 1.0), c[1].clamp(0.0, 1.0)];
            Vec3::new(0.50 * r + 0.50 * g, 0.85 * r + 0.15 * g, r)
        };
        let r_to_ks3 = |r: Vec3| {
            let rc = r.clamp(Vec3::splat(0.01), Vec3::splat(0.999));
            let d = Vec3::ONE - rc;
            (d * d) / (2.0 * rc)
        };
        let ks_to_r3 = |ks: Vec3| {
            let inner = ks * ks + 2.0 * ks;
            (Vec3::ONE + ks - Vec3::new(inner.x.sqrt(), inner.y.sqrt(), inner.z.sqrt()))
                .clamp(Vec3::ZERO, Vec3::ONE)
        };
        let integrate = |lo: Vec3, hi: Vec3| {
            Vec3::new(
                0.20 * hi.x + 0.35 * hi.y + 0.45 * hi.z,
                0.30 * lo.y + 0.45 * lo.z + 0.25 * hi.x,
                0.65 * lo.x + 0.30 * lo.y + 0.05 * lo.z,
            )
        };

        let samples: &[[f32; 3]] = &[
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [0.12, 0.67, 0.89],
            [0.95, 0.23, 0.41],
        ];
        for &a in samples {
            for &b in samples {
                for &t in &[0.0_f32, 0.25, 0.5, 0.75, 1.0] {
                    let ref_rgb = kubelka_munk_mix(a, b, t);
                    let (sa_lo, sa_hi) = (lift_lo(a), lift_hi(a));
                    let (sb_lo, sb_hi) = (lift_lo(b), lift_hi(b));
                    let sm_lo = ks_to_r3(r_to_ks3(sa_lo).lerp(r_to_ks3(sb_lo), t));
                    let sm_hi = ks_to_r3(r_to_ks3(sa_hi).lerp(r_to_ks3(sb_hi), t));
                    let km = integrate(sm_lo, sm_hi);
                    let err_a = Vec3::from_array(a) - integrate(sa_lo, sa_hi);
                    let err_b = Vec3::from_array(b) - integrate(sb_lo, sb_hi);
                    let vec_rgb = (km + err_a.lerp(err_b, t)).clamp(Vec3::ZERO, Vec3::ONE);
                    for i in 0..3 {
                        assert!(
                            (ref_rgb[i] - vec_rgb[i]).abs() <= 1e-6,
                            "mismatch at a={a:?} b={b:?} t={t}: ref={ref_rgb:?} vec={vec_rgb:?}"
                        );
                    }
                }
            }
        }
    }
}
