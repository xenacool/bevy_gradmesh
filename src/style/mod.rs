//! Material style descriptors for procedural shading.
//!
//! Provides style methods: opaque, transparent, dual_directional, dual_radial.

use bevy::asset::Handle;
#[cfg(feature = "pbr")]
use bevy::asset::Assets;
use bevy::color::{Alpha, Color, LinearRgba};
use bevy::math::Vec3;
use bevy::prelude::Shader;
use bevy::render::render_resource::Face;
#[cfg(feature = "pbr")]
use bevy_material::AlphaMode;

#[cfg(feature = "pbr")]
use crate::material::{
    GradMeshMaterial, GradMeshExtension, presets,
};
use crate::mix_space::MixSpace;

/// Blend mode for material rendering.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum BlendMode {
    #[default]
    Opaque,
    Transparent,
    Additive,
    Multiplicative,
    Screen,
    Dither,
    Subtractive,
    Lighten,
    ColorDodge,
    LinearBurn,
    ColorBurn,
    Darken,
    /// Custom shader passthrough - uses the provided shader for fragment rendering.
    Custom(Handle<Shader>),
}

impl std::hash::Hash for BlendMode {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        if let BlendMode::Custom(handle) = self {
            handle.id().hash(state);
        }
    }
}

/// Color mode for gradient shading.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColorMode {
    #[default]
    Single,
    DualDirectional,
    DualRadial,
    /// Colour by the world height of each fragment (see [`Style::with_height_bands`]).
    HeightBands,
    /// Multi-stop directional color ramp (up to [`MAX_RAMP_STOPS`] stops; see [`Style::directional_ramp`]).
    DirectionalRamp,
    /// Multi-stop radial color ramp (up to [`MAX_RAMP_STOPS`] stops; see [`Style::radial_ramp`]).
    RadialRamp,
}

/// Dash type for outlined shapes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DashType {
    #[default]
    Normal,
    Chevron,
    Rounded,
}

/// Shape type for perimeter-aware dash patterns.
///
/// Tells the shader which perimeter progress function to use so dashes
/// follow the actual shape outline instead of a diagonal UV sweep.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ShapeType {
    #[default]
    /// No shape hint - uses generic diagonal UV progress.
    Generic,
    /// Disc/circle - uses angular progress around center.
    Disc,
    /// Rectangle - uses perimeter tracing around edges.
    Rectangle,
}

/// Coordinate space a gradient direction or procedural pattern is expressed in.
///
/// Used by [`Style::with_direction_space`] (which defaults to [`DirectionSpace::World`])
/// and [`Style::with_pattern_space`] for procedural [`Noise`] and [`Stripes`] (which
/// defaults to [`DirectionSpace::Local`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum DirectionSpace {
    /// Fixed world-space coordinates (the default for gradient directions).
    ///
    /// For gradients, rotating the entity does not rotate the gradient, so it behaves
    /// like a light that stays put. For procedural [`Noise`] and [`Stripes`], evaluating
    /// in world space tiles the pattern seamlessly across adjacent meshes and chunks.
    #[default]
    World,
    /// Entity-local coordinates (the default for procedural [`Noise`] and [`Stripes`]).
    ///
    /// For gradients, the direction is rotated by the entity's `GlobalTransform` every
    /// frame so it follows rotated pieces. For procedural patterns, positions are mapped
    /// back into the entity's local frame so the pattern sticks to the mesh as it moves,
    /// rotates, and scales.
    Local,
}

/// Dash pattern configuration.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Dash {
    /// Number of dashes (1-4096) or 0 for no dash.
    pub count: u32,
    /// Gap ratio between dashes (0.0-1.0).
    pub spacing: f32,
    /// Offset into the dash pattern.
    pub offset: f32,
    /// Dash shape style.
    pub style: DashType,
    /// Modifier that controls the intensity of chevron V-shape or rounded
    /// end-cap curvature.  Range: -1.0..1.0; 0.0 disables the effect.
    pub modifier: f32,
}

impl Dash {
    /// Creates a dash pattern with a fixed number of dashes.
    pub fn fixed(count: u32, spacing: f32) -> Self {
        Self {
            count,
            spacing,
            offset: 0.0,
            style: DashType::Normal,
            modifier: 0.0,
        }
    }

    /// Creates a dash pattern with chevron-style dashes.
    ///
    /// The `modifier` controls the V-shape intensity (default 0.8).
    /// Range: -1.0..1.0.
    pub fn chevron(count: u32, spacing: f32) -> Self {
        Self {
            count,
            spacing,
            offset: 0.0,
            style: DashType::Chevron,
            modifier: 0.8,
        }
    }

    /// Creates a dash pattern with rounded end-caps.
    ///
    /// The `modifier` controls the rounding intensity (default 0.6).
    /// Range: -1.0..1.0.
    pub fn rounded(count: u32, spacing: f32) -> Self {
        Self {
            count,
            spacing,
            offset: 0.0,
            style: DashType::Rounded,
            modifier: 0.6,
        }
    }

    /// Returns true if the dash pattern is enabled.
    pub fn is_enabled(&self) -> bool {
        self.count > 0
    }
}

/// Procedural tint variation: smooth value noise in local or world space.
///
/// Gives stone, plaster and thatch some variety without textures or extra
/// meshes. Set with [`Style::with_noise`]; choose local vs. world coordinates
/// with [`Style::with_pattern_space`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Noise {
    /// Noise cells per unit of pattern space (higher is finer grained).
    pub scale: f32,
    /// How strongly the noise darkens and brightens the colour (`0.0..=1.0`).
    pub amount: f32,
}

/// Procedural stripes: a sine pattern across local or world space.
///
/// Gives timber grain, thatch and bands without textures. Set with
/// [`Style::with_stripes`]; choose local vs. world coordinates with
/// [`Style::with_pattern_space`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stripes {
    /// Direction the stripes advance in, in [`Style::pattern_space`] (normalized).
    pub direction: Vec3,
    /// Stripe periods per unit of pattern space.
    pub frequency: f32,
    /// How strongly the stripes darken and brighten the colour (`0.0..=1.0`).
    pub amount: f32,
}

/// View-dependent rim light, added as emission towards the silhouette.
///
/// Set with [`Style::with_rim`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rim {
    /// Rim colour (linear; values above 1 glow).
    pub color: LinearRgba,
    /// Falloff exponent: higher values hug the silhouette more tightly.
    pub power: f32,
}

pub use crate::mix_space::{ColorRamp, MAX_RAMP_STOPS};

/// Most bands a [`Style::with_height_bands`] style can hold.
pub const MAX_HEIGHT_BANDS: usize = 4;

/// Colours chosen by world height, set with [`Style::with_height_bands`].
///
/// Unused slots repeat the last band's colour at an unreachable height, so the
/// shader needs no band count.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeightBands {
    /// Band colours (linear), lowest band first.
    pub colors: [LinearRgba; MAX_HEIGHT_BANDS],
    /// Height each band starts at, ascending. Unused slots hold `f32::MAX`.
    pub heights: [f32; MAX_HEIGHT_BANDS],
    /// Number of real bands (`1..=4`).
    pub count: usize,
}

/// Material style descriptor.
///
/// Describes how a primitive should be shaded. Use the factory methods
/// (`opaque`, `transparent`, `dual_directional`, `dual_radial`) to create styles.
#[derive(Debug, Clone, PartialEq)]
pub struct Style {
    pub blend_mode: BlendMode,
    pub color_mode: ColorMode,
    /// Primary color (or dark color for dual modes).
    pub color: Color,
    /// Secondary color (light/inner color for dual modes).
    pub secondary_color: Option<Color>,
    /// Direction vector for dual_directional shading (normalized).
    ///
    /// Interpreted in [`Style::direction_space`] (world space by default).
    pub direction: Vec3,
    /// Space `direction` is expressed in.
    pub direction_space: DirectionSpace,
    /// Colour space gradients are blended in (OKLAB by default).
    pub space: MixSpace,
    /// Dash pattern for outlined shapes.
    pub dash: Option<Dash>,
    /// Shape type hint for perimeter-aware dash patterns.
    pub shape_type: ShapeType,
    /// Perceptual roughness override (`None` keeps the constructor's default).
    pub perceptual_roughness: Option<f32>,
    /// Metallic factor, `0.0` (dielectric) to `1.0` (metal).
    pub metallic: f32,
    /// Emissive colour override (`None` keeps the constructor's default).
    pub emissive: Option<LinearRgba>,
    /// Procedural noise tint (`GradMeshMaterial` only).
    pub noise: Option<Noise>,
    /// Procedural stripe tint (`GradMeshMaterial` only).
    pub stripes: Option<Stripes>,
    /// Coordinate space for procedural [`Noise`] and [`Stripes`] ([`DirectionSpace::Local`] by default).
    pub pattern_space: DirectionSpace,
    /// View-dependent rim light (`GradMeshMaterial` only).
    pub rim: Option<Rim>,
    /// Colours by world height (`GradMeshMaterial` only), see [`Style::with_height_bands`].
    pub height_bands: Option<HeightBands>,
    /// Multi-stop gradient ramp (`ColorMode::DirectionalRamp` or `ColorMode::RadialRamp`).
    pub color_ramp: Option<ColorRamp>,
    /// Procedural micro-relief bump normal strength (`0.0` = disabled, default).
    pub relief_strength: f32,
    /// Bypass PBR lighting and render exact unshaded colours (`GradMeshMaterial` only).
    pub unlit: bool,
    /// Face culling mode (`None` = double-sided, the default; `GradMeshMaterial` only).
    pub cull_mode: Option<Face>,
}

impl Style {
    /// Creates a flat opaque style with a single color.
    pub fn opaque(color: Color) -> Self {
        Self {
            blend_mode: BlendMode::Opaque,
            color_mode: ColorMode::Single,
            color,
            secondary_color: None,
            direction: Vec3::Y,
            space: MixSpace::default(),
            dash: None,
            shape_type: ShapeType::Generic,
            direction_space: DirectionSpace::World,
            perceptual_roughness: None,
            metallic: 0.0,
            emissive: None,
            noise: None,
            stripes: None,
            pattern_space: DirectionSpace::Local,
            rim: None,
            height_bands: None,
            color_ramp: None,
            relief_strength: 0.0,
            unlit: false,
            cull_mode: None,
        }
    }

    /// Creates a transparent style with alpha blending.
    pub fn transparent(color: Color) -> Self {
        Self {
            blend_mode: BlendMode::Transparent,
            color_mode: ColorMode::Single,
            color,
            secondary_color: None,
            direction: Vec3::Y,
            space: MixSpace::default(),
            dash: None,
            shape_type: ShapeType::Generic,
            direction_space: DirectionSpace::World,
            perceptual_roughness: None,
            metallic: 0.0,
            emissive: None,
            noise: None,
            stripes: None,
            pattern_space: DirectionSpace::Local,
            rim: None,
            height_bands: None,
            color_ramp: None,
            relief_strength: 0.0,
            unlit: false,
            cull_mode: None,
        }
    }

    /// Creates a dual-directional gradient style.
    ///
    /// `negative` is the dark color (shadow side), `positive` is the light color (lit side).
    /// `direction` points from the dark side towards the lit side and is expressed
    /// in **world space** unless [`Style::with_direction_space`] selects
    /// [`DirectionSpace::Local`] (default direction: `Vec3::Y`). In world space the
    /// gradient does not follow the entity's rotation; in local space it does.
    pub fn dual_directional(negative: Color, positive: Color, direction: Vec3) -> Self {
        Self {
            blend_mode: BlendMode::Opaque,
            color_mode: ColorMode::DualDirectional,
            color: negative,
            secondary_color: Some(positive),
            direction: direction.normalize_or(Vec3::Y),
            space: MixSpace::default(),
            dash: None,
            shape_type: ShapeType::Generic,
            direction_space: DirectionSpace::World,
            perceptual_roughness: None,
            metallic: 0.0,
            emissive: None,
            noise: None,
            stripes: None,
            pattern_space: DirectionSpace::Local,
            rim: None,
            height_bands: None,
            color_ramp: None,
            relief_strength: 0.0,
            unlit: false,
            cull_mode: None,
        }
    }

    /// Creates a dual-directional gradient style with default light direction (Vec3::Y).
    pub fn dual_directional_up(negative: Color, positive: Color) -> Self {
        Self::dual_directional(negative, positive, Vec3::Y)
    }

    /// Creates a dual-directional gradient from a single colour.
    ///
    /// `color` is used on the lit side and `color * dark_factor` (linear RGB,
    /// alpha unchanged) on the shadow side, blended in the style's mix space.
    /// `dark_factor` is clamped to `0.0..=1.0`. The direction defaults to `Vec3::Y`;
    /// change it with [`Style::with_direction`].
    pub fn shaded(color: Color, dark_factor: f32) -> Self {
        let factor = if dark_factor.is_nan() {
            1.0
        } else {
            dark_factor.clamp(0.0, 1.0)
        };
        let lit = color.to_linear();
        let dark = Color::LinearRgba(LinearRgba {
            red: lit.red * factor,
            green: lit.green * factor,
            blue: lit.blue * factor,
            alpha: lit.alpha,
        });
        Self::dual_directional(dark, color, Vec3::Y)
    }

    /// Creates a dual-radial gradient style (inner/outer colors).
    pub fn dual_radial(inner: Color, outer: Color) -> Self {
        Self {
            blend_mode: BlendMode::Opaque,
            color_mode: ColorMode::DualRadial,
            color: inner,
            secondary_color: Some(outer),
            direction: Vec3::Y,
            space: MixSpace::default(),
            dash: None,
            shape_type: ShapeType::Generic,
            direction_space: DirectionSpace::World,
            perceptual_roughness: None,
            metallic: 0.0,
            emissive: None,
            noise: None,
            stripes: None,
            pattern_space: DirectionSpace::Local,
            rim: None,
            height_bands: None,
            color_ramp: None,
            relief_strength: 0.0,
            unlit: false,
            cull_mode: None,
        }
    }

    /// Creates a multiplicative blend style (darkens).
    pub fn multiplicative(color: Color) -> Self {
        Self {
            blend_mode: BlendMode::Multiplicative,
            color_mode: ColorMode::Single,
            color,
            secondary_color: None,
            direction: Vec3::Y,
            space: MixSpace::default(),
            dash: None,
            shape_type: ShapeType::Generic,
            direction_space: DirectionSpace::World,
            perceptual_roughness: None,
            metallic: 0.0,
            emissive: None,
            noise: None,
            stripes: None,
            pattern_space: DirectionSpace::Local,
            rim: None,
            height_bands: None,
            color_ramp: None,
            relief_strength: 0.0,
            unlit: false,
            cull_mode: None,
        }
    }

    /// Creates a screen blend style (lightens).
    pub fn screen(color: Color) -> Self {
        Self {
            blend_mode: BlendMode::Screen,
            color_mode: ColorMode::Single,
            color,
            secondary_color: None,
            direction: Vec3::Y,
            space: MixSpace::default(),
            dash: None,
            shape_type: ShapeType::Generic,
            direction_space: DirectionSpace::World,
            perceptual_roughness: None,
            metallic: 0.0,
            emissive: None,
            noise: None,
            stripes: None,
            pattern_space: DirectionSpace::Local,
            rim: None,
            height_bands: None,
            color_ramp: None,
            relief_strength: 0.0,
            unlit: false,
            cull_mode: None,
        }
    }

    /// Creates a dither blend style (alpha-to-coverage).
    pub fn dither(color: Color) -> Self {
        Self {
            blend_mode: BlendMode::Dither,
            color_mode: ColorMode::Single,
            color,
            secondary_color: None,
            direction: Vec3::Y,
            space: MixSpace::default(),
            dash: None,
            shape_type: ShapeType::Generic,
            direction_space: DirectionSpace::World,
            perceptual_roughness: None,
            metallic: 0.0,
            emissive: None,
            noise: None,
            stripes: None,
            pattern_space: DirectionSpace::Local,
            rim: None,
            height_bands: None,
            color_ramp: None,
            relief_strength: 0.0,
            unlit: false,
            cull_mode: None,
        }
    }

    /// Creates a subtractive blend style (subtracts color from background).
    pub fn subtractive(color: Color) -> Self {
        Self {
            blend_mode: BlendMode::Subtractive,
            color_mode: ColorMode::Single,
            color,
            secondary_color: None,
            direction: Vec3::Y,
            space: MixSpace::default(),
            dash: None,
            shape_type: ShapeType::Generic,
            direction_space: DirectionSpace::World,
            perceptual_roughness: None,
            metallic: 0.0,
            emissive: None,
            noise: None,
            stripes: None,
            pattern_space: DirectionSpace::Local,
            rim: None,
            height_bands: None,
            color_ramp: None,
            relief_strength: 0.0,
            unlit: false,
            cull_mode: None,
        }
    }

    /// Creates a lighten blend style (takes maximum of source and destination).
    pub fn lighten(color: Color) -> Self {
        Self {
            blend_mode: BlendMode::Lighten,
            color_mode: ColorMode::Single,
            color,
            secondary_color: None,
            direction: Vec3::Y,
            space: MixSpace::default(),
            dash: None,
            shape_type: ShapeType::Generic,
            direction_space: DirectionSpace::World,
            perceptual_roughness: None,
            metallic: 0.0,
            emissive: None,
            noise: None,
            stripes: None,
            pattern_space: DirectionSpace::Local,
            rim: None,
            height_bands: None,
            color_ramp: None,
            relief_strength: 0.0,
            unlit: false,
            cull_mode: None,
        }
    }

    /// Creates a color dodge blend style (brightens destination by source).
    pub fn color_dodge(color: Color) -> Self {
        Self {
            blend_mode: BlendMode::ColorDodge,
            color_mode: ColorMode::Single,
            color,
            secondary_color: None,
            direction: Vec3::Y,
            space: MixSpace::default(),
            dash: None,
            shape_type: ShapeType::Generic,
            direction_space: DirectionSpace::World,
            perceptual_roughness: None,
            metallic: 0.0,
            emissive: None,
            noise: None,
            stripes: None,
            pattern_space: DirectionSpace::Local,
            rim: None,
            height_bands: None,
            color_ramp: None,
            relief_strength: 0.0,
            unlit: false,
            cull_mode: None,
        }
    }

    /// Creates a linear burn blend style (darkens destination by source).
    pub fn linear_burn(color: Color) -> Self {
        Self {
            blend_mode: BlendMode::LinearBurn,
            color_mode: ColorMode::Single,
            color,
            secondary_color: None,
            direction: Vec3::Y,
            space: MixSpace::default(),
            dash: None,
            shape_type: ShapeType::Generic,
            direction_space: DirectionSpace::World,
            perceptual_roughness: None,
            metallic: 0.0,
            emissive: None,
            noise: None,
            stripes: None,
            pattern_space: DirectionSpace::Local,
            rim: None,
            height_bands: None,
            color_ramp: None,
            relief_strength: 0.0,
            unlit: false,
            cull_mode: None,
        }
    }

    /// Creates a color burn blend style (deepens destination by source).
    pub fn color_burn(color: Color) -> Self {
        Self {
            blend_mode: BlendMode::ColorBurn,
            color_mode: ColorMode::Single,
            color,
            secondary_color: None,
            direction: Vec3::Y,
            space: MixSpace::default(),
            dash: None,
            shape_type: ShapeType::Generic,
            direction_space: DirectionSpace::World,
            perceptual_roughness: None,
            metallic: 0.0,
            emissive: None,
            noise: None,
            stripes: None,
            pattern_space: DirectionSpace::Local,
            rim: None,
            height_bands: None,
            color_ramp: None,
            relief_strength: 0.0,
            unlit: false,
            cull_mode: None,
        }
    }

    /// Creates a darken blend style (takes minimum of source and destination).
    pub fn darken(color: Color) -> Self {
        Self {
            blend_mode: BlendMode::Darken,
            color_mode: ColorMode::Single,
            color,
            secondary_color: None,
            direction: Vec3::Y,
            space: MixSpace::default(),
            dash: None,
            shape_type: ShapeType::Generic,
            direction_space: DirectionSpace::World,
            perceptual_roughness: None,
            metallic: 0.0,
            emissive: None,
            noise: None,
            stripes: None,
            pattern_space: DirectionSpace::Local,
            rim: None,
            height_bands: None,
            color_ramp: None,
            relief_strength: 0.0,
            unlit: false,
            cull_mode: None,
        }
    }

    /// Creates a custom shader style.
    ///
    /// The provided shader handle replaces the built-in GradMesh fragment shader.
    /// The custom shader must accept the same vertex output as the built-in shader
    /// (`VertexOutput` from Bevy PBR).
    pub fn custom(shader: Handle<Shader>, color: Color) -> Self {
        Self {
            blend_mode: BlendMode::Custom(shader),
            color_mode: ColorMode::Single,
            color,
            secondary_color: None,
            direction: Vec3::Y,
            space: MixSpace::default(),
            dash: None,
            shape_type: ShapeType::Generic,
            direction_space: DirectionSpace::World,
            perceptual_roughness: None,
            metallic: 0.0,
            emissive: None,
            noise: None,
            stripes: None,
            pattern_space: DirectionSpace::Local,
            rim: None,
            height_bands: None,
            color_ramp: None,
            relief_strength: 0.0,
            unlit: false,
            cull_mode: None,
        }
    }

    /// Sets a dash pattern on this style.
    pub fn with_dash(mut self, dash: Dash) -> Self {
        self.dash = Some(dash);
        self
    }

    /// Sets the colour space gradients are blended in.
    #[must_use]
    pub fn with_mix_space(mut self, space: MixSpace) -> Self {
        self.space = space;
        self
    }

    /// Sets the gradient direction (normalized; falls back to `Vec3::Y` for a
    /// zero vector). See [`Style::with_direction_space`] for the space it uses.
    #[must_use]
    pub fn with_direction(mut self, direction: Vec3) -> Self {
        self.direction = direction.normalize_or(Vec3::Y);
        self
    }

    /// Chooses whether the gradient direction is a fixed world-space vector or
    /// rotates with the entity. See [`DirectionSpace`].
    #[must_use]
    pub fn with_direction_space(mut self, space: DirectionSpace) -> Self {
        self.direction_space = space;
        self
    }

    /// Overrides the perceptual roughness (`0.0` mirror-like, `1.0` fully matte).
    #[must_use]
    pub fn with_perceptual_roughness(mut self, roughness: f32) -> Self {
        self.perceptual_roughness = Some(roughness.clamp(0.0, 1.0));
        self
    }

    /// Sets the metallic factor (`0.0` dielectric, `1.0` metal).
    #[must_use]
    pub fn with_metallic(mut self, metallic: f32) -> Self {
        self.metallic = metallic.clamp(0.0, 1.0);
        self
    }

    /// Sets the emissive colour (linear RGB; values above 1 glow).
    #[must_use]
    pub fn with_emissive(mut self, emissive: LinearRgba) -> Self {
        self.emissive = Some(emissive);
        self
    }

    /// Adds procedural noise: smooth tint variation in [`Style::pattern_space`]
    /// ([`DirectionSpace::Local`] by default).
    ///
    /// `scale` is the number of noise cells per unit and `amount` (`0.0..=1.0`)
    /// how far the colour is pushed darker and lighter. In the default local
    /// space the pattern sticks to the entity as it moves, rotates and scales;
    /// pass [`DirectionSpace::World`] to [`Style::with_pattern_space`] so
    /// adjacent meshes share a continuous pattern without seam jumps.
    /// Applies to [`GradMeshMaterial`]; `Style::lerp` blends it.
    #[must_use]
    pub fn with_noise(mut self, scale: f32, amount: f32) -> Self {
        self.noise = Some(Noise {
            scale: scale.max(0.0),
            amount: amount.clamp(0.0, 1.0),
        });
        self
    }

    /// Adds procedural stripes along `direction` (normalized; falls back to
    /// `Vec3::Y` for a zero vector), evaluated in [`Style::pattern_space`]
    /// ([`DirectionSpace::Local`] by default).
    ///
    /// `frequency` is the number of stripe periods per unit and `amount`
    /// (`0.0..=1.0`) how far the colour is pushed darker and lighter. Pass
    /// [`DirectionSpace::World`] to [`Style::with_pattern_space`] so stripes
    /// align seamlessly across tiled or chunked entities.
    /// Applies to [`GradMeshMaterial`]; `Style::lerp` blends it.
    #[must_use]
    pub fn with_stripes(mut self, direction: Vec3, frequency: f32, amount: f32) -> Self {
        self.stripes = Some(Stripes {
            direction: direction.normalize_or(Vec3::Y),
            frequency: frequency.max(0.0),
            amount: amount.clamp(0.0, 1.0),
        });
        self
    }

    /// Chooses whether procedural [`Noise`] and [`Stripes`] are evaluated in
    /// entity-local space ([`DirectionSpace::Local`], the default) or fixed
    /// world space ([`DirectionSpace::World`], seamless across adjacent meshes).
    #[must_use]
    pub fn with_pattern_space(mut self, space: DirectionSpace) -> Self {
        self.pattern_space = space;
        self
    }

    /// Adds a view-dependent rim light: `color` is added as emission where the
    /// surface turns away from the camera, shaped by `power` (clamped to at
    /// least `0.1`; higher values give a thinner rim).
    ///
    /// Use it to highlight a shape (for example the nearest petal of a radial
    /// menu) without a second mesh. Applies to [`GradMeshMaterial`];
    /// `Style::lerp` fades it in and out.
    #[must_use]
    pub fn with_rim(mut self, color: Color, power: f32) -> Self {
        self.rim = Some(Rim {
            color: color.to_linear(),
            power: power.max(0.1),
        });
        self
    }

    /// Colours the shape by the world height of each fragment: a band's colour
    /// holds from its height up to the next band, with a hard step between them
    /// (no blending). Fragments below the first band take its colour.
    ///
    /// `bands` is `(height, colour)` pairs in any order (they are sorted by
    /// height). At most [`MAX_HEIGHT_BANDS`] (4) fit in the shader: given more,
    /// the four lowest are kept and a warning is logged, the same in debug and
    /// release builds. An empty slice leaves the style unchanged. The
    /// style's own colour no longer shows, but noise, stripes, rim light and
    /// vertex tints still apply. Heights are in world space, so it suits terrain
    /// that stays put. Applies to [`GradMeshMaterial`] only; the instanced,
    /// standalone and `Mesh2d` paths ignore it. [`Style::lerp`] blends band
    /// colours and heights when both styles have bands.
    ///
    /// To state the heights as fractions of a shape's own height, so that
    /// re-scaling the shape keeps the look, see [`Style::with_height_bands_on`].
    #[must_use]
    pub fn with_height_bands(mut self, bands: &[(f32, Color)]) -> Self {
        if bands.is_empty() {
            return self;
        }
        let mut sorted: Vec<(f32, LinearRgba)> = bands
            .iter()
            .map(|(h, c)| (if h.is_nan() { 0.0 } else { *h }, c.to_linear()))
            .collect();
        sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
        if sorted.len() > MAX_HEIGHT_BANDS {
            bevy::log::warn!(
                "height bands: {} given but at most {MAX_HEIGHT_BANDS} fit; keeping the lowest {MAX_HEIGHT_BANDS}",
                sorted.len()
            );
            sorted.truncate(MAX_HEIGHT_BANDS);
        }
        let last = sorted[sorted.len() - 1].1;
        let mut out = HeightBands {
            colors: [last; MAX_HEIGHT_BANDS],
            heights: [f32::MAX; MAX_HEIGHT_BANDS],
            count: sorted.len(),
        };
        for (i, (h, c)) in sorted.into_iter().enumerate() {
            out.colors[i] = c;
            out.heights[i] = h;
        }
        self.height_bands = Some(out);
        self.color_mode = ColorMode::HeightBands;
        self
    }

    /// Like [`Style::with_height_bands`], with each band's height given as a
    /// fraction of the vertical extent of the land of `shape` as placed by
    /// `transform`: `0.0` is its lowest point and `1.0` its highest, and
    /// fractions outside `0.0..=1.0` reach below or above it.
    ///
    /// The fractions are resolved here, against [`Shape::surface_bounds`](crate::Shape::surface_bounds), so
    /// they cannot be left unresolved in the style and the skirts of a
    /// heightfield (which hang below the land) never shift the bands. The
    /// resolved heights are world heights, like the absolute form: the
    /// `transform` should be the one the shape is shown with, and a shape that is
    /// tilted is measured along the world `Y` axis through its centre.
    /// A shape that is flat (or empty) has no extent to spread the fractions
    /// over, so all bands start at its height and only the highest shows.
    /// Build the style again when the shape's heights or transform change; the
    /// result is an ordinary style that [`Style::lerp`] blends and the pool shares.
    #[must_use]
    pub fn with_height_bands_on(
        self,
        bands: &[(f32, Color)],
        shape: &crate::shape::Shape,
        transform: &bevy::transform::components::Transform,
    ) -> Self {
        let b = shape.surface_bounds();
        let c = b.center();
        let world_height = |fraction: f32| {
            let fraction = if fraction.is_nan() { 0.0 } else { fraction };
            let local = b.min.y + (b.max.y - b.min.y) * fraction;
            transform.transform_point(Vec3::new(c.x, local, c.z)).y
        };
        let absolute: Vec<(f32, Color)> = bands.iter().map(|&(f, col)| (world_height(f), col)).collect();
        self.with_height_bands(&absolute)
    }

    /// Like [`Style::with_height_bands`], with each band's height given as a
    /// fraction of an explicit world height range `lowest..highest`: `0.0` is
    /// `lowest` and `1.0` is `highest`, and fractions outside `0.0..=1.0` reach
    /// below or above the range.
    ///
    /// Use it for terrain made of several chunks: the range belongs to the
    /// whole terrain, so every chunk resolves the same fractions to the same
    /// world heights and colours agree along shared edges, which
    /// [`Style::with_height_bands_on`] cannot promise because it measures one
    /// shape. Re-scaling the terrain's heights then only means changing the
    /// range. A range that is empty, reversed or not finite has nothing to
    /// spread the fractions over, so all bands start at `lowest` (or at `0.0`
    /// if that is not finite) and only the highest shows.
    #[must_use]
    pub fn with_height_bands_in(self, bands: &[(f32, Color)], lowest: f32, highest: f32) -> Self {
        let lowest = if lowest.is_finite() { lowest } else { 0.0 };
        let span = if highest.is_finite() { (highest - lowest).max(0.0) } else { 0.0 };
        let absolute: Vec<(f32, Color)> = bands
            .iter()
            .map(|&(f, col)| (lowest + span * if f.is_nan() { 0.0 } else { f }, col))
            .collect();
        self.with_height_bands(&absolute)
    }

    /// Multiplies the alpha of both gradient colours by `alpha` (clamped to
    /// `0.0..=1.0`). [`Style::lerp`] blends the resulting colours, so the alpha
    /// fades smoothly.
    ///
    /// An opaque single-colour style becomes a [`BlendMode::Transparent`] style
    /// when `alpha < 1`. Gradient styles render translucent whenever either
    /// colour has alpha below 1.
    ///
    /// # Shadows
    ///
    /// Translucent materials still render in Bevy's shadow pass (only alpha-tested
    /// there), so a ghost preview would cast a full shadow. Check
    /// [`Style::casts_shadows`] and add Bevy's `NotShadowCaster` component to the
    /// entity when it returns `false`.
    #[must_use]
    pub fn with_alpha(mut self, alpha: f32) -> Self {
        let alpha = if alpha.is_nan() {
            1.0
        } else {
            alpha.clamp(0.0, 1.0)
        };
        self.color = self.color.with_alpha(self.color.alpha() * alpha);
        if let Some(secondary) = self.secondary_color {
            self.secondary_color = Some(secondary.with_alpha(secondary.alpha() * alpha));
        }
        if alpha < 1.0
            && self.color_mode == ColorMode::Single
            && self.blend_mode == BlendMode::Opaque
        {
            self.blend_mode = BlendMode::Transparent;
        }
        self
    }

    /// Overrides the blend mode.
    ///
    /// Use this to switch an opaque style to additive, multiplicative, screen,
    /// or any other blend mode without changing the colour or gradient settings.
    #[must_use]
    pub fn with_blend_mode(mut self, blend_mode: BlendMode) -> Self {
        self.blend_mode = blend_mode;
        self
    }

    /// Enables or disables unlit rendering (`false` by default).
    ///
    /// When `true`, `GradMeshMaterial` bypasses PBR lighting and outputs the
    /// exact gradient/pattern/vertex-colored surface (plus emissive/rim)
    /// regardless of scene lights.
    #[must_use]
    pub fn with_unlit(mut self, unlit: bool) -> Self {
        self.unlit = unlit;
        self
    }

    /// Sets the face culling mode (`None` = double-sided by default).
    #[must_use]
    pub fn with_cull_mode(mut self, cull_mode: Option<Face>) -> Self {
        self.cull_mode = cull_mode;
        self
    }

    /// Sets procedural micro-relief normal perturbation strength (`0.0` = disabled).
    ///
    /// Uses finite differences of the active [`Noise`]/[`Stripes`] pattern in
    /// [`Style::pattern_space`] to perturb PBR shading normals without normal-map textures.
    #[must_use]
    pub fn with_relief_strength(mut self, strength: f32) -> Self {
        self.relief_strength = if strength.is_finite() {
            strength.max(0.0)
        } else {
            0.0
        };
        self
    }

    /// Creates a multi-stop directional color ramp (up to [`MAX_RAMP_STOPS`] stops)
    /// blended in [`Style::space`] along `direction`.
    #[must_use]
    pub fn directional_ramp(stops: &[(f32, Color)], direction: Vec3) -> Self {
        let ramp = ColorRamp::from_stops(stops);
        let mut s = Self::dual_directional(
            ramp.colors[0],
            ramp.colors[MAX_RAMP_STOPS - 1],
            direction,
        );
        s.color_mode = ColorMode::DirectionalRamp;
        s.color_ramp = Some(ramp);
        s
    }

    /// Creates a multi-stop radial color ramp (up to [`MAX_RAMP_STOPS`] stops)
    /// blended in [`Style::space`] from center (`0.0`) to outer edge (`1.0`).
    #[must_use]
    pub fn radial_ramp(stops: &[(f32, Color)]) -> Self {
        let ramp = ColorRamp::from_stops(stops);
        let mut s = Self::dual_radial(ramp.colors[0], ramp.colors[MAX_RAMP_STOPS - 1]);
        s.color_mode = ColorMode::RadialRamp;
        s.color_ramp = Some(ramp);
        s
    }

    /// Returns true if the built material blends with what is behind it.
    pub fn is_translucent(&self) -> bool {
        match self.blend_mode {
            BlendMode::Transparent | BlendMode::Dither => true,
            _ => {
                self.color_mode != ColorMode::Single
                    && (self.color.alpha() < 1.0
                        || self.secondary_color.is_some_and(|c| c.alpha() < 1.0)
                        || self.color_ramp.is_some_and(|r| {
                            r.colors[..r.count].iter().any(|c| c.alpha() < 1.0)
                        }))
            }
        }
    }

    /// Whether entities using this style should cast shadows.
    ///
    /// `false` for translucent styles (see [`Style::is_translucent`]): add
    /// `bevy::light::NotShadowCaster` to the entity in that case, because Bevy
    /// decides shadow casting per entity rather than per material.
    pub fn casts_shadows(&self) -> bool {
        !self.is_translucent()
    }

    /// Hash consistent with `PartialEq` for bit-identical styles, used by the
    /// material pool.
    #[cfg_attr(not(feature = "pbr"), allow(dead_code))]
    pub(crate) fn cache_hash(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.blend_mode.hash(&mut h);
        std::mem::discriminant(&self.color_mode).hash(&mut h);
        let mut color = |c: Color| {
            let c = c.to_srgba();
            for v in [c.red, c.green, c.blue, c.alpha] {
                v.to_bits().hash(&mut h);
            }
        };
        color(self.color);
        color(self.secondary_color.unwrap_or(Color::NONE));
        for v in [
            self.direction.x,
            self.direction.y,
            self.direction.z,
            self.metallic,
            self.perceptual_roughness.unwrap_or(-1.0),
        ] {
            v.to_bits().hash(&mut h);
        }
        if let Some(b) = &self.height_bands {
            b.count.hash(&mut h);
            for i in 0..MAX_HEIGHT_BANDS {
                b.heights[i].to_bits().hash(&mut h);
                let c = b.colors[i];
                for v in [c.red, c.green, c.blue, c.alpha] {
                    v.to_bits().hash(&mut h);
                }
            }
        }
        self.direction_space.hash(&mut h);
        self.pattern_space.hash(&mut h);
        if let Some(n) = self.noise {
            [1.0, n.scale, n.amount].map(f32::to_bits).hash(&mut h);
        }
        if let Some(st) = self.stripes {
            [
                2.0,
                st.direction.x,
                st.direction.y,
                st.direction.z,
                st.frequency,
                st.amount,
            ]
            .map(f32::to_bits)
            .hash(&mut h);
        }
        if let Some(r) = self.rim {
            [
                3.0,
                r.color.red,
                r.color.green,
                r.color.blue,
                r.color.alpha,
                r.power,
            ]
            .map(f32::to_bits)
            .hash(&mut h);
        }
        if let Some(e) = self.emissive {
            [4.0, e.red, e.green, e.blue, e.alpha]
                .map(f32::to_bits)
                .hash(&mut h);
        }
        self.unlit.hash(&mut h);
        self.cull_mode.hash(&mut h);
        self.relief_strength.to_bits().hash(&mut h);
        if let Some(ramp) = &self.color_ramp {
            ramp.count.hash(&mut h);
            for i in 0..MAX_RAMP_STOPS {
                ramp.positions[i].to_bits().hash(&mut h);
                let c = ramp.colors[i].to_srgba();
                for v in [c.red, c.green, c.blue, c.alpha] {
                    v.to_bits().hash(&mut h);
                }
            }
        }
        self.space.hash(&mut h);
        std::mem::discriminant(&self.shape_type).hash(&mut h);
        if let Some(d) = self.dash {
            d.count.hash(&mut h);
            d.spacing.to_bits().hash(&mut h);
            d.offset.to_bits().hash(&mut h);
            d.modifier.to_bits().hash(&mut h);
            std::mem::discriminant(&d.style).hash(&mut h);
        }
        h.finish()
    }

    /// Roughness the constructors use when none is set explicitly.
    fn default_roughness(&self) -> f32 {
        match (self.color_mode, &self.blend_mode) {
            (ColorMode::DualRadial, _) | (ColorMode::Single, BlendMode::Additive) => 0.3,
            _ => 0.7,
        }
    }

    /// Emissive colour the constructors use when none is set explicitly.
    fn default_emissive(&self) -> LinearRgba {
        if self.color_mode == ColorMode::Single && self.blend_mode == BlendMode::Additive {
            let c = self.color.to_linear();
            LinearRgba::rgb(c.red, c.green, c.blue) * 2.5
        } else {
            LinearRgba::BLACK
        }
    }

    /// Blends this style towards `other` by `t` (clamped to `0.0..=1.0`).
    ///
    /// * Colours mix in `self.space`; the result keeps that space.
    /// * Continuous values (direction, dash spacing, offset and modifier,
    ///   roughness, metallic and emissive) interpolate.
    /// * Discrete values (blend mode, colour mode, direction space, dash count
    ///   and style, shape type) follow whichever endpoint is nearer.
    /// * Colour alpha blends with the colours, so `with_alpha` styles fade smoothly.
    /// * A missing secondary colour mixes as if it equalled the primary colour.
    ///
    /// `t == 0.0` reproduces `self` and `t == 1.0` reproduces `other`, up to
    /// colour-space round-trip error (the blended colours are returned in
    /// `self.space`'s colour type) and except that `space` always stays
    /// `self.space`.
    #[must_use]
    pub fn lerp(&self, other: &Self, t: f32) -> Self {
        let t = if t.is_nan() { 0.0 } else { t.clamp(0.0, 1.0) };
        let near = if t < 0.5 { self } else { other };
        let mix = |a: f32, b: f32| a * (1.0 - t) + b * t;

        let color = self.space.mix(self.color, other.color, t);
        let secondary_color = match (self.secondary_color, other.secondary_color) {
            (None, None) => None,
            (a, b) => Some(
                self.space
                    .mix(a.unwrap_or(self.color), b.unwrap_or(other.color), t),
            ),
        };
        let direction = self
            .direction
            .lerp(other.direction, t)
            .normalize_or(near.direction);
        let perceptual_roughness = match (self.perceptual_roughness, other.perceptual_roughness) {
            (None, None) => None,
            (a, b) => Some(mix(
                a.unwrap_or_else(|| self.default_roughness()),
                b.unwrap_or_else(|| other.default_roughness()),
            )),
        };
        let emissive = match (self.emissive, other.emissive) {
            (None, None) => None,
            (a, b) => {
                let a = a.unwrap_or_else(|| self.default_emissive());
                let b = b.unwrap_or_else(|| other.default_emissive());
                Some(LinearRgba {
                    red: mix(a.red, b.red),
                    green: mix(a.green, b.green),
                    blue: mix(a.blue, b.blue),
                    alpha: mix(a.alpha, b.alpha),
                })
            }
        };
        let dash = match (self.dash, other.dash) {
            (Some(a), Some(b)) => Some(Dash {
                count: near.dash.map_or(a.count, |d| d.count),
                spacing: mix(a.spacing, b.spacing),
                offset: mix(a.offset, b.offset),
                style: near.dash.map_or(a.style, |d| d.style),
                modifier: mix(a.modifier, b.modifier),
            }),
            _ => near.dash,
        };

        // Surface detail fades in and out: a missing effect counts as the other
        // endpoint's effect with zero strength.
        let noise = if t <= 0.0 {
            self.noise
        } else if t >= 1.0 {
            other.noise
        } else {
            match (self.noise, other.noise) {
                (None, None) => None,
                (a, b) => {
                    let fill = |n: Option<Noise>, o: Option<Noise>| {
                        n.unwrap_or(Noise {
                            scale: o.map_or(1.0, |o| o.scale),
                            amount: 0.0,
                        })
                    };
                    let (a, b) = (fill(a, b), fill(b, a));
                    Some(Noise {
                        scale: mix(a.scale, b.scale),
                        amount: mix(a.amount, b.amount),
                    })
                }
            }
        };
        let stripes = if t <= 0.0 {
            self.stripes
        } else if t >= 1.0 {
            other.stripes
        } else {
            match (self.stripes, other.stripes) {
                (None, None) => None,
                (a, b) => {
                    let fill = |n: Option<Stripes>, o: Option<Stripes>| {
                        n.unwrap_or(Stripes {
                            direction: o.map_or(Vec3::Y, |o| o.direction),
                            frequency: o.map_or(1.0, |o| o.frequency),
                            amount: 0.0,
                        })
                    };
                    let (a, b) = (fill(a, b), fill(b, a));
                    Some(Stripes {
                        direction: a
                            .direction
                            .lerp(b.direction, t)
                            .normalize_or(near.stripes.map_or(a.direction, |s| s.direction)),
                        frequency: mix(a.frequency, b.frequency),
                        amount: mix(a.amount, b.amount),
                    })
                }
            }
        };
        let rim = if t <= 0.0 {
            self.rim
        } else if t >= 1.0 {
            other.rim
        } else {
            match (self.rim, other.rim) {
                (None, None) => None,
                (a, b) => {
                    let fill = |n: Option<Rim>, o: Option<Rim>| {
                        n.unwrap_or(Rim {
                            color: LinearRgba::BLACK,
                            power: o.map_or(1.0, |o| o.power),
                        })
                    };
                    let (a, b) = (fill(a, b), fill(b, a));
                    Some(Rim {
                        color: LinearRgba {
                            red: mix(a.color.red, b.color.red),
                            green: mix(a.color.green, b.color.green),
                            blue: mix(a.color.blue, b.color.blue),
                            alpha: mix(a.color.alpha, b.color.alpha),
                        },
                        power: mix(a.power, b.power),
                    })
                }
            }
        };
        let height_bands = if t <= 0.0 {
            self.height_bands
        } else if t >= 1.0 {
            other.height_bands
        } else {
            match (self.height_bands, other.height_bands) {
                (Some(a), Some(b)) => {
                    let mut out = a;
                    for i in 0..MAX_HEIGHT_BANDS {
                        let (ca, cb) = (a.colors[i], b.colors[i]);
                        out.colors[i] = LinearRgba {
                            red: mix(ca.red, cb.red),
                            green: mix(ca.green, cb.green),
                            blue: mix(ca.blue, cb.blue),
                            alpha: mix(ca.alpha, cb.alpha),
                        };
                        out.heights[i] = if a.heights[i] == f32::MAX || b.heights[i] == f32::MAX {
                            near.height_bands.map_or(f32::MAX, |n| n.heights[i])
                        } else {
                            mix(a.heights[i], b.heights[i])
                        };
                    }
                    out.count = near.height_bands.map_or(a.count, |n| n.count);
                    Some(out)
                }
                _ => near.height_bands,
            }
        };

        Self {
            blend_mode: near.blend_mode.clone(),
            color_mode: near.color_mode,
            color,
            secondary_color,
            direction,
            direction_space: near.direction_space,
            space: self.space,
            dash,
            shape_type: near.shape_type,
            perceptual_roughness,
            metallic: mix(self.metallic, other.metallic),
            emissive,
            noise,
            stripes,
            pattern_space: near.pattern_space,
            rim,
            height_bands,
            color_ramp: match (self.color_ramp, other.color_ramp) {
                (Some(a), Some(b)) => {
                    let mut colors = [Color::WHITE; MAX_RAMP_STOPS];
                    let mut positions = [0.0_f32; MAX_RAMP_STOPS];
                    for i in 0..MAX_RAMP_STOPS {
                        colors[i] = self.space.mix(a.colors[i], b.colors[i], t);
                        positions[i] = mix(a.positions[i], b.positions[i]);
                    }
                    Some(ColorRamp {
                        colors,
                        positions,
                        count: near.color_ramp.map_or(a.count, |r| r.count),
                    })
                }
                _ => near.color_ramp,
            },
            relief_strength: mix(self.relief_strength, other.relief_strength),
            unlit: near.unlit,
            cull_mode: near.cull_mode,
        }
    }

    /// Sets the shape type for perimeter-aware dash patterns.
    ///
    /// When a dash pattern is applied, the shape type tells the shader which
    /// perimeter progress function to use so dashes follow the actual shape
    /// outline (e.g., angular progress for discs, edge tracing for rectangles).
    pub fn with_shape_type(mut self, shape_type: ShapeType) -> Self {
        self.shape_type = shape_type;
        self
    }

    /// Builds a `GradMeshMaterial` from this style and registers it in the asset server.
    ///
    /// Returns a handle to the newly created material.
    #[cfg(feature = "pbr")]
    pub fn build_material(
        &self,
        materials: &mut Assets<GradMeshMaterial>,
    ) -> Handle<GradMeshMaterial> {
        let material = self.build();
        materials.add(material)
    }

    /// Builds a `GradMeshMaterial` from this style without registering it.
    ///
    /// Roughness, metallic and emissive are written to the `StandardMaterial`
    /// base, translucent gradients use alpha blending, and the direction space is
    /// encoded for the shader.
    #[cfg(feature = "pbr")]
    pub fn build(&self) -> GradMeshMaterial {
        let mut material = self.build_base();

        let uniforms = &mut material.extension.uniforms;
        self.apply_height_bands(uniforms);
        self.apply_color_ramp(uniforms);
        if self.direction_space == DirectionSpace::Local {
            uniforms.direction.w = 1.0;
        }
        if let Some(n) = self.noise {
            uniforms.noise = crate::material::Vec4::new(n.scale, n.amount, 0.0, 0.0);
        }
        if self.pattern_space == DirectionSpace::World {
            uniforms.noise.z = 1.0;
        }
        if let Some(st) = self.stripes {
            uniforms.stripes = crate::material::Vec4::new(
                st.direction.x,
                st.direction.y,
                st.direction.z,
                st.frequency,
            );
            uniforms.stripes_amount =
                crate::material::Vec4::new(st.amount, self.relief_strength, 0.0, 0.0);
        } else if self.relief_strength > 0.0 {
            uniforms.stripes_amount.y = self.relief_strength;
        }
        if let Some(r) = self.rim {
            uniforms.rim =
                crate::material::Vec4::new(r.color.red, r.color.green, r.color.blue, r.power);
        }
        if self.color_mode != ColorMode::Single && self.is_translucent() {
            let a = self.color.alpha();
            let sa = self.secondary_color.map_or(a, |c| c.alpha());
            uniforms.color.w = a;
            uniforms.secondary_color.w = sa;
            if uniforms.flags.y == 0.0 {
                uniforms.flags.y = 1.0;
            }
            material.base.alpha_mode = AlphaMode::Blend;
            material.base.base_color = material.base.base_color.with_alpha(a);
        }

        if let Some(roughness) = self.perceptual_roughness {
            material.base.perceptual_roughness = roughness;
        }
        material.base.metallic = self.metallic;
        if let Some(emissive) = self.emissive {
            material.base.emissive = emissive;
        }
        material.base.unlit = self.unlit;
        material.base.cull_mode = self.cull_mode;
        // Encode mix space in flags.w
        material.extension.uniforms.flags.w = self.space.gpu_code();
        material
    }

    /// Writes the height-band mode code, colours and heights into `uniforms`.
    fn apply_height_bands(&self, uniforms: &mut crate::material::GradMeshUniformBuffer) {
        use crate::material::Vec4;
        let Some(bands) = self.height_bands.filter(|_| self.color_mode == ColorMode::HeightBands)
        else {
            return;
        };
        uniforms.flags.x = 3.0;
        for (slot, c) in uniforms.bands.iter_mut().zip(bands.colors) {
            *slot = Vec4::new(c.red, c.green, c.blue, c.alpha);
        }
        uniforms.band_heights = Vec4::from_array(bands.heights);
    }

    /// Writes multi-stop ramp colors (sRGB + alpha) and stop positions into `uniforms`.
    fn apply_color_ramp(&self, uniforms: &mut crate::material::GradMeshUniformBuffer) {
        use crate::material::Vec4;
        let code = match self.color_mode {
            ColorMode::DirectionalRamp => 4.0,
            ColorMode::RadialRamp => 5.0,
            _ => return,
        };
        let Some(ramp) = self.color_ramp else {
            return;
        };
        uniforms.flags.x = code;
        for (slot, c) in uniforms.bands.iter_mut().zip(ramp.colors) {
            let s = c.to_srgba();
            *slot = Vec4::new(s.red, s.green, s.blue, s.alpha);
        }
        uniforms.band_heights = Vec4::from_array(ramp.positions);
    }

    /// Builds the shader uniforms for this style without any `bevy_pbr` types.
    ///
    /// This is what the 2D materials use; it matches the uniforms that
    /// [`Style::build`] writes into the extended material.
    pub fn build_uniforms(&self) -> crate::material::GradMeshUniformBuffer {
        use crate::material::{Vec4, presets};

        let srgba = self.color.to_srgba();
        let (r, g, b, a) = (srgba.red, srgba.green, srgba.blue, srgba.alpha);
        let (sr, sg, sb, sa) = self.secondary_color.map_or((r, g, b, a), |c| {
            let s = c.to_srgba();
            (s.red, s.green, s.blue, s.alpha)
        });

        let mut uniforms = 'base: {
            if let Some(dash) = self.dash.as_ref().filter(|d| d.is_enabled()) {
                let dash_type_code = match dash.style {
                    DashType::Normal => 0,
                    DashType::Chevron => 1,
                    DashType::Rounded => 2,
                };
                let shape_type_code = match self.shape_type {
                    ShapeType::Generic => 0,
                    ShapeType::Disc => 1,
                    ShapeType::Rectangle => 2,
                };
                break 'base presets::dashed(
                    r,
                    g,
                    b,
                    dash.count,
                    dash.spacing,
                    dash.offset,
                    dash_type_code,
                    dash.modifier,
                    shape_type_code,
                );
            }
            let mut u = match self.color_mode {
                ColorMode::DualDirectional | ColorMode::DirectionalRamp => presets::dual_directional(
                    [r, g, b],
                    [sr, sg, sb],
                    [self.direction.x, self.direction.y, self.direction.z],
                ),
                ColorMode::DualRadial | ColorMode::RadialRamp => {
                    if a < 1.0 || sa < 1.0 {
                        presets::dual_radial_alpha([r, g, b, a], [sr, sg, sb, sa])
                    } else {
                        presets::dual_radial([r, g, b], [sr, sg, sb])
                    }
                }
                ColorMode::Single | ColorMode::HeightBands => match &self.blend_mode {
                    BlendMode::Opaque | BlendMode::Custom(_) => presets::opaque(r, g, b),
                    BlendMode::Transparent => presets::transparent(r, g, b, a),
                    BlendMode::Additive => presets::additive(r, g, b),
                    BlendMode::Multiplicative => presets::multiplicative(r, g, b),
                    BlendMode::Screen => presets::screen(r, g, b),
                    BlendMode::Dither => presets::dither(r, g, b, a),
                    BlendMode::Subtractive => presets::subtractive(r, g, b),
                    BlendMode::Lighten => presets::lighten(r, g, b),
                    BlendMode::ColorDodge => presets::color_dodge(r, g, b),
                    BlendMode::LinearBurn => presets::linear_burn(r, g, b),
                    BlendMode::ColorBurn => presets::color_burn(r, g, b),
                    BlendMode::Darken => presets::darken(r, g, b),
                },
            };
            if self.color_mode != ColorMode::Single {
                u.flags.w = self.space.gpu_code();
            }
            u
        };

        if self.direction_space == DirectionSpace::Local {
            uniforms.direction.w = 1.0;
        }
        if let Some(n) = self.noise {
            uniforms.noise = Vec4::new(n.scale, n.amount, 0.0, 0.0);
        }
        if self.pattern_space == DirectionSpace::World {
            uniforms.noise.z = 1.0;
        }
        if let Some(st) = self.stripes {
            uniforms.stripes =
                Vec4::new(st.direction.x, st.direction.y, st.direction.z, st.frequency);
            uniforms.stripes_amount = Vec4::new(st.amount, self.relief_strength, 0.0, 0.0);
        } else if self.relief_strength > 0.0 {
            uniforms.stripes_amount.y = self.relief_strength;
        }
        if let Some(r) = self.rim {
            uniforms.rim = Vec4::new(r.color.red, r.color.green, r.color.blue, r.power);
        }
        if self.color_mode != ColorMode::Single && self.is_translucent() {
            let a = self.color.alpha();
            let sa = self.secondary_color.map_or(a, |c| c.alpha());
            uniforms.color.w = a;
            uniforms.secondary_color.w = sa;
            if uniforms.flags.y == 0.0 {
                uniforms.flags.y = 1.0;
            }
        }
        self.apply_height_bands(&mut uniforms);
        self.apply_color_ramp(&mut uniforms);
        uniforms
    }

    #[cfg(feature = "pbr")]
    fn build_base(&self) -> GradMeshMaterial {
        use bevy::pbr::StandardMaterial;

        // Extract color components using to_srgba() which handles all Color variants
        let srgba = self.color.to_srgba();
        let (r, g, b, a) = (srgba.red, srgba.green, srgba.blue, srgba.alpha);
        let (sr, sg, sb, sa) = self.secondary_color.map_or((r, g, b, a), |c| {
            let s = c.to_srgba();
            (s.red, s.green, s.blue, s.alpha)
        });

        // Build uniforms based on color mode and blend mode
        let uniforms = match self.color_mode {
            ColorMode::DualDirectional | ColorMode::DirectionalRamp => presets::dual_directional(
                [r, g, b],
                [sr, sg, sb],
                [self.direction.x, self.direction.y, self.direction.z],
            ),
            ColorMode::DualRadial | ColorMode::RadialRamp => {
                if a < 1.0 || sa < 1.0 {
                    presets::dual_radial_alpha([r, g, b, a], [sr, sg, sb, sa])
                } else {
                    presets::dual_radial([r, g, b], [sr, sg, sb])
                }
            }
            ColorMode::Single | ColorMode::HeightBands => match &self.blend_mode {
                BlendMode::Opaque => presets::opaque(r, g, b),
                BlendMode::Transparent => presets::transparent(r, g, b, a),
                BlendMode::Additive => presets::additive(r, g, b),
                BlendMode::Multiplicative => presets::multiplicative(r, g, b),
                BlendMode::Screen => presets::screen(r, g, b),
                BlendMode::Dither => presets::dither(r, g, b, a),
                BlendMode::Subtractive => presets::subtractive(r, g, b),
                BlendMode::Lighten => presets::lighten(r, g, b),
                BlendMode::ColorDodge => presets::color_dodge(r, g, b),
                BlendMode::LinearBurn => presets::linear_burn(r, g, b),
                BlendMode::ColorBurn => presets::color_burn(r, g, b),
                BlendMode::Darken => presets::darken(r, g, b),
                BlendMode::Custom(_) => presets::opaque(r, g, b),
            },
        };

        // Apply dash pattern if set
        let uniforms = if let Some(ref dash) = self.dash {
            if dash.is_enabled() {
                let dash_type_code = match dash.style {
                    DashType::Normal => 0,
                    DashType::Chevron => 1,
                    DashType::Rounded => 2,
                };
                let shape_type_code = match self.shape_type {
                    ShapeType::Generic => 0,
                    ShapeType::Disc => 1,
                    ShapeType::Rectangle => 2,
                };
                presets::dashed(
                    r, g, b,
                    dash.count, dash.spacing, dash.offset,
                    dash_type_code, dash.modifier, shape_type_code,
                )
            } else {
                uniforms
            }
        } else {
            uniforms
        };

        // Build StandardMaterial base
        let mut base = StandardMaterial {
            base_color: bevy::color::Color::srgba(r, g, b, a).into(),
            perceptual_roughness: self.perceptual_roughness.unwrap_or(0.7),
            cull_mode: None,
            ..StandardMaterial::default()
        };

        // Additive mode sets emissive glow
        if let BlendMode::Additive = &self.blend_mode {
            base.perceptual_roughness = 0.3;
            base.emissive = bevy::color::LinearRgba::rgb(r, g, b) * 2.5;
        }

        // Dual radial uses lower roughness
        if self.color_mode == ColorMode::DualRadial {
            base.perceptual_roughness = 0.3;
        }

        // Translucent materials use alpha blending
        if self.is_translucent() {
            base.alpha_mode = AlphaMode::Blend;
        }

        GradMeshMaterial {
            base,
            extension: GradMeshExtension { uniforms },
        }
    }
}

/// The shader uniforms of a style, without any `bevy_pbr` types. Same as [`Style::build_uniforms`].
impl From<&Style> for crate::material::GradMeshUniformBuffer {
    fn from(style: &Style) -> Self {
        style.build_uniforms()
    }
}

/// The PBR material of a style. Same as [`Style::build`].
#[cfg(feature = "pbr")]
impl From<&Style> for GradMeshMaterial {
    fn from(style: &Style) -> Self {
        style.build()
    }
}


#[cfg(test)]
mod tests;
